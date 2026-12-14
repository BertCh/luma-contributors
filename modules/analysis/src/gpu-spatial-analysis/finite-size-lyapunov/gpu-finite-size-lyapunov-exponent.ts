// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  type GPUSpatialContext,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  type GPUTemporalContext,
  type GPUTemporalContextSupport,
  resolveGPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  FINITE_SIZE_LYAPUNOV_OPERATION,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS,
  GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH
} from './finite-size-lyapunov-parameters';
import {getFiniteSizeLyapunovExponentWGSL} from './finite-size-lyapunov-kernels';

const TEMPORAL_SUPPORT = {
  encodings: ['float32-relative']
} as const satisfies GPUTemporalContextSupport;

/** Caller-owned result views, one row per input seed. */
export type GPUFiniteSizeLyapunovExponentOutput = {
  /** ln(separationRatio) / first passage time, in inverse field time units. NaN on other exits. */
  fsle: GraphDataView<'float32'>;
  /**
   * One terminal flag per seed: reached (1), timeLimitReached (2), leftDomain (4),
   * invalidParameters (8), numericalFailure (16). leftDomain includes missing or nonfinite field
   * samples and nonfinite seeds. numericalFailure includes unresolvable float32 seed separation or an exhausted search.
   */
  status: GraphDataView<'uint32'>;
};

/** Inputs of a forward finite-size Lyapunov exponent trace on a packed velocity grid. */
export type GPUFiniteSizeLyapunovExponentProps = {
  /** Prefix for generated node IDs. Defaults to GPUFiniteSizeLyapunovExponent. */
  id?: string;
  /** Native Euclidean planar positions, by default. */
  spatialContext?: GPUSpatialContext;
  /** Unit of elapsed time when declared. Time zero is always release at the first snapshot. */
  temporalContext?: GPUTemporalContext;
  /** Packed positions in the same local planar frame as the field placement. */
  seeds: GraphDataView<'float32x2'>;
  /** Packed row-major velocities at release, in planar units per field time unit. */
  velocitiesStart: GraphDataView<'float32x2'>;
  /** Optional second snapshot on the same grid. A missing snapshot means steady flow. */
  velocitiesEnd?: GraphDataView<'float32x2'>;
  /** Packed per-cell validity of velocitiesStart. Zero marks a missing velocity. */
  validityStart?: GraphDataView<'uint32'>;
  /** Packed per-cell validity of velocitiesEnd. Zero marks a missing velocity. */
  validityEnd?: GraphDataView<'uint32'>;
  /** Width of each velocity snapshot in cells. */
  fieldWidth: number;
  /** Height of each velocity snapshot in cells. */
  fieldHeight: number;
  /** Number of midpoint time steps spanning the full time budget if no earlier event stops a seed. */
  maximumSteps: number;
  /** Packed float32 settings from getGPUFiniteSizeLyapunovExponentParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUFiniteSizeLyapunovExponentOutput;
};

type FiniteSizeLyapunovBindings = Pick<
  GPUFiniteSizeLyapunovExponentProps,
  'seeds' | 'velocitiesStart' | 'velocitiesEnd' | 'validityStart' | 'validityEnd' | 'parameters'
>;

/**
 * Trace one cluster per invocation with midpoint RK2 and bilinear velocity sampling. The four
 * neighbours start at the cardinal offsets of length initialSeparation. The maximum of their
 * distances to the central particle defines threshold passage. An optional second snapshot is
 * interpolated in time and held constant after its timestamp.
 *
 * Integrates neighbour offsets with velocity differences. Each midpoint step defines a
 * quadratic trajectory. Bounded subdivision searches it in time order and checks its swept
 * bilinear footprints. Steps split at the second snapshot timestamp. Unresolved ordering or
 * exhausted search bounds report numericalFailure. The first passage describes the integrated
 * trajectory. Use a local float32 frame and choose maximumSteps to resolve the flow.
 *
 * Per-frame: contents of seeds, velocity and validity views, and parameters.
 * Compile-time: id, spatialContext, temporalContext, fieldWidth, fieldHeight, maximumSteps,
 * view shapes and presence of optional views. Every submission overwrites both outputs.
 */
export class GPUFiniteSizeLyapunovExponent implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly inputs: Readonly<FiniteSizeLyapunovBindings>;
  private readonly output: Readonly<GPUFiniteSizeLyapunovExponentOutput>;
  private readonly fieldWidth: number;
  private readonly fieldHeight: number;
  private readonly maximumSteps: number;

  constructor(props: GPUFiniteSizeLyapunovExponentProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'temporalContext',
      'seeds',
      'velocitiesStart',
      'velocitiesEnd',
      'validityStart',
      'validityEnd',
      'fieldWidth',
      'fieldHeight',
      'maximumSteps',
      'parameters',
      'output'
    ]);
    const id = construction.id ?? FINITE_SIZE_LYAPUNOV_OPERATION;
    const {fieldWidth, fieldHeight, maximumSteps, temporalContext} = construction;
    resolveGPUSpatialContext(`${id} spatialContext`, construction.spatialContext, {
      coordinateSpaces: ['planar'],
      measure: 'distance'
    });
    if (temporalContext !== undefined) {
      validateRequirement(
        id,
        temporalContext != null,
        'temporalContext must declare float32-relative time'
      );
      resolveGPUTemporalContext(
        `${id} temporalContext`,
        captureConstructionFields(temporalContext, [
          'axis',
          'encoding',
          'epoch',
          'unit',
          'timeZone'
        ]),
        TEMPORAL_SUPPORT
      );
    }
    const inputs = captureConstructionFields(construction, [
      'seeds',
      'velocitiesStart',
      'velocitiesEnd',
      'validityStart',
      'validityEnd',
      'parameters'
    ]);
    validateRequirement(
      id,
      construction.output != null,
      'output must supply fsle and status views'
    );
    const output = captureConstructionFields(construction.output, ['fsle', 'status']);
    validateCapacity(id, 'fieldWidth', fieldWidth, 1, GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS);
    validateCapacity(
      id,
      'fieldHeight',
      fieldHeight,
      1,
      GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS
    );
    validateCapacity(id, 'maximumSteps', maximumSteps, 1, GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS);
    const fieldRows = fieldWidth * fieldHeight;
    validateMaximumCount(
      id,
      'fieldWidth * fieldHeight',
      fieldRows,
      GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS
    );
    validateSinglePackedView(inputs.seeds, ['float32x2'], `${id} seeds`, id);
    validateMaximumCount(
      id,
      'seeds.length',
      inputs.seeds.length,
      GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS
    );
    validateSinglePackedView(inputs.velocitiesStart, ['float32x2'], `${id} velocitiesStart`, id);
    validateViewLength(id, 'velocitiesStart', inputs.velocitiesStart, fieldRows);
    if (inputs.velocitiesEnd !== undefined) {
      validateSinglePackedView(inputs.velocitiesEnd, ['float32x2'], `${id} velocitiesEnd`, id);
      validateViewLength(id, 'velocitiesEnd', inputs.velocitiesEnd, fieldRows);
    }
    validateRequirement(
      id,
      inputs.validityEnd === undefined || inputs.velocitiesEnd !== undefined,
      'validityEnd requires velocitiesEnd'
    );
    for (const [name, view] of [
      ['validityStart', inputs.validityStart],
      ['validityEnd', inputs.validityEnd]
    ] as const) {
      if (view !== undefined) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
        validateViewLength(id, name, view, fieldRows);
      }
    }
    validateSinglePackedView(inputs.parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      inputs.parameters,
      GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH
    );
    validateSinglePackedView(output.fsle, ['float32'], `${id} output.fsle`, id);
    validateSinglePackedView(output.status, ['uint32'], `${id} output.status`, id);
    validateViewLength(id, 'output.fsle', output.fsle, inputs.seeds.length);
    validateViewLength(id, 'output.status', output.status, inputs.seeds.length);
    const outputs = {'output.fsle': output.fsle, 'output.status': output.status};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);

    this.id = id;
    this.inputs = inputs;
    this.output = output;
    this.fieldWidth = fieldWidth;
    this.fieldHeight = fieldHeight;
    this.maximumSteps = maximumSteps;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const {seeds, velocitiesStart, velocitiesEnd, validityStart, validityEnd, parameters} = inputs;
    if (seeds.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, [
        seeds,
        velocitiesStart,
        velocitiesEnd,
        validityStart,
        validityEnd,
        parameters,
        output.fsle,
        output.status
      ]);
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, {
      ...inputs,
      'output.fsle': output.fsle,
      'output.status': output.status
    });
    const {declarations, body} = getFiniteSizeLyapunovExponentWGSL(
      this.fieldWidth,
      this.fieldHeight,
      this.maximumSteps,
      {
        hasEndSnapshot: velocitiesEnd !== undefined,
        hasStartValidity: validityStart !== undefined,
        hasEndValidity: validityEnd !== undefined
      }
    );
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-trace`,
        operation: FINITE_SIZE_LYAPUNOV_OPERATION,
        invocationCount: seeds.length,
        bindings: [
          {name: 'seeds', view: seeds, type: 'f32', access: 'read'},
          {name: 'velocitiesStart', view: velocitiesStart, type: 'f32', access: 'read'},
          ...(velocitiesEnd
            ? [{name: 'velocitiesEnd', view: velocitiesEnd, type: 'f32', access: 'read'} as const]
            : []),
          ...(validityStart
            ? [{name: 'validityStart', view: validityStart, type: 'u32', access: 'read'} as const]
            : []),
          ...(validityEnd
            ? [{name: 'validityEnd', view: validityEnd, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'fsle', view: output.fsle, type: 'f32', access: 'read_write'},
          {name: 'status', view: output.status, type: 'u32', access: 'read_write'}
        ],
        declarations,
        body
      })
    ];
  }
}
