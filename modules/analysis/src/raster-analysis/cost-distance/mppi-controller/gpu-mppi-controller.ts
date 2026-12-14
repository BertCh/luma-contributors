// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {snapshotRasterGrid} from '../../../analysis-core/graph-support/raster-grid-metadata';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getParticleFootprintInverseAxes} from '../../particle-footprint/particle-footprint-parameters';
import {validateReactionDiffusionGridUnits} from '../../reaction-diffusion/reaction-diffusion-grid';
import {
  getMPPIRolloutBody,
  getMPPIRolloutDeclarations,
  MPPI_CENTER_SCORE_BODY,
  MPPI_CENTER_SCORE_DECLARATIONS,
  MPPI_CONTRIBUTION_BODY,
  MPPI_CONTRIBUTION_DECLARATIONS,
  MPPI_PUBLISH_CONTROLS_BODY,
  MPPI_PUBLISH_CONTROLS_DECLARATIONS,
  MPPI_PUBLISH_WEIGHTS_BODY,
  MPPI_ROLLOUT_COUNT_DECLARATION,
  MPPI_SUM_PREFIX_LENGTH
} from './mppi-controller-kernels';
import {
  GPU_MPPI_CONTROLLER_PARAMETER_LENGTH,
  MAXIMUM_MPPI_GRID_AXIS,
  MPPI_CONTROLLER_ID,
  validateMPPICounts
} from './mppi-controller-parameters';
import {getMPPIAffineError} from './mppi-controller-sweep';

const OPERATION = 'GPUMPPIController';
/** The installed published reduction primitives both use 256 lanes. */
const REDUCTION_WORKGROUP_SIZE = 256;
/** Two constant uploads, five local compute nodes and two segmented reductions. */
const FIXED_COMMAND_NODE_COUNT = 9;
/** Two 256-way levels for up to 8192 rows, plus scalar finalization. */
const MAXIMUM_MINIMUM_REDUCTION_NODES = 3;
export const MPPI_STATUS_FIELDS = ['complete', 'invalidCount', 'approximation'] as const;

export type GPUMPPIControllerStatus = {
  /** 1 if the aggregate control update has at least one admissible, finite-energy rollout. */
  complete: GPUStatusScalar;
  /** Number of inadmissible rollouts, including uncertifiable sweeps and numeric limit failures. */
  invalidCount: GPUStatusScalar;
  /** 1 if the controls are a finite-sample MPPI estimate, 0 if no update is available. */
  approximation: GPUStatusScalar;
};

export type GPUMPPIControllerOutput = {
  /** Weighted mean of raw proposals, clamped to the velocity bound. NaN pairs on failure. */
  controls: GraphDataView<'float32x2'>;
  /** Normalized rollout weights. Inadmissible or numerically underflowed weights are zero. */
  weights: GraphDataView<'float32'>;
  /** One float32 row holding 1 / sum(weights squared), or zero on failure. */
  effectiveSupport: GraphDataView<'float32'>;
  /**
   * Optional rollout-major positions. Each rollout has stepCount + 1 rows including its start.
   * Its simulated prefix is followed by NaN pairs after a step fails. A terminal cost failure
   * can leave a complete geometric prefix with zero weight.
   */
  trajectories?: GraphDataView<'float32x2'>;
  /** Caller-owned one-row words. */
  status: GPUMPPIControllerStatus;
};

export type GPUMPPIControllerProps = {
  /** Node and scratch ID prefix. Defaults to 'mppi-controller'. */
  id?: string;
  /** Area-pixel raster in the positions' local planar coordinates. */
  grid: GPURasterMetadata;
  /** Declared planar linear context. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Float32 row-major raster band. Validity, raw no-data and calibration are honored. */
  field: GPURasterBufferBand<'float32'>;
  /** Interpret field values as running cost or clearance distance. */
  fieldMode: 'cost' | 'distance';
  /** Applied velocity steps per rollout. */
  stepCount: number;
  /** Number of independently sampled rollouts. */
  rolloutCount: number;
  /** Nominal planar velocities, one float32x2 row per step. */
  controls: GraphDataView<'float32x2'>;
  /** Uint32 words from getGPUMPPIControllerParameterValues; contents can change between executions. */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs, separate from the input buffers. */
  output: GPUMPPIControllerOutput;
};

type ControllerSnapshot = Readonly<
  Omit<GPUMPPIControllerProps, 'output'> & {output: Readonly<GPUMPPIControllerOutput>}
>;

/**
 * One bounded MPPI update for a planar point with component-clamped velocity and a fixed time step.
 * Each rollout integrates in order, tests each swept segment against the touched raster cells,
 * and contributes a temperature- and likelihood-weighted raw proposal to each horizon step.
 * The weighted mean is clamped to the velocity bound after reduction.
 * The mean control sequence can cross obstacles even when all its contributing rollouts were
 * admissible. `status.complete` certifies the sampled update's availability.
 *
 * Compile-time: ID, grid, spatial context, field metadata, field mode, step and rollout counts,
 * packed view layouts and optional view presence. Per-frame: contents of fields, nominal controls
 * and the parameter view. The raster affine sets placement in planar units (uniform metric).
 * Sampled distances and clearance settings use the same units. Contact tests cover the positional
 * error bounds and reject sweeps whose uncertainty exceeds 1/8 pixel on either axis.
 */
export class GPUMPPIController implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = FIXED_COMMAND_NODE_COUNT + MAXIMUM_MINIMUM_REDUCTION_NODES;
  private readonly props: ControllerSnapshot;
  private readonly model: Float32Array;

  constructor(suppliedProps: GPUMPPIControllerProps) {
    const captured = captureConstructionFields(suppliedProps, [
      'id',
      'grid',
      'spatialContext',
      'field',
      'fieldMode',
      'stepCount',
      'rolloutCount',
      'controls',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? MPPI_CONTROLLER_ID;
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    const field = captureConstructionFields(captured.field, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const storage = captureConstructionFields(field.storage, ['kind', 'values']);
    const output = captureConstructionFields(captured.output, [
      'controls',
      'weights',
      'effectiveSupport',
      'trajectories',
      'status'
    ]);
    const status = captureWritableStatusFields(id, output.status, MPPI_STATUS_FIELDS);
    validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, captured.spatialContext);
    const props = {
      ...captured,
      grid,
      field: {...field, storage},
      output: {...output, status}
    };
    this.props = props;
    const {stepCount, rolloutCount, fieldMode} = props;
    validateMPPICounts(id, stepCount, rolloutCount);
    validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_MPPI_GRID_AXIS);
    validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_MPPI_GRID_AXIS);
    validateCapacity(id, 'grid cell count', grid.width * grid.height, 1, 0xffffffff);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area',
      "grid.pixelInterpretation must be 'area'"
    );
    validateRequirement(
      id,
      fieldMode === 'cost' || fieldMode === 'distance',
      "fieldMode must be 'cost' or 'distance'"
    );
    validateRequirement(
      id,
      field.format === 'float32' && storage.kind === 'buffer',
      'field must be a float32 buffer band'
    );
    validateRequirement(
      id,
      typeof field.id === 'string' && field.id.length > 0,
      'field.id must be a nonempty string'
    );
    const inverseAxes = getParticleFootprintInverseAxes(id, grid.affine);
    const inverseError = getMPPIAffineError(id, grid.affine, inverseAxes);
    validateFiniteNumber(id, 'grid.affine[2]', grid.affine[2]);
    validateFiniteNumber(id, 'grid.affine[5]', grid.affine[5]);
    // Store subnormal origins as zero and include the full residual in the error bound.
    const originX = Math.abs(grid.affine[2]) < 2 ** -126 ? 0 : Math.fround(grid.affine[2]);
    const originY = Math.abs(grid.affine[5]) < 2 ** -126 ? 0 : Math.fround(grid.affine[5]);
    validateFiniteNumber(id, 'field.scale', field.scale ?? 1);
    validateFiniteNumber(id, 'field.offset', field.offset ?? 0);
    const noDataValue = field.noDataValue;
    if (noDataValue !== undefined) {
      validateRequirement(
        id,
        typeof noDataValue === 'number' &&
          (!Number.isFinite(noDataValue) || Number.isFinite(Math.fround(noDataValue))),
        'field.noDataValue must be representable in float32'
      );
    }
    this.model = Float32Array.of(
      ...inverseAxes,
      originX,
      originY,
      field.scale ?? 1,
      field.offset ?? 0,
      noDataValue ?? NaN,
      Math.abs(grid.affine[2] - originX) * (1 + 2 ** -20),
      Math.abs(grid.affine[5] - originY) * (1 + 2 ** -20),
      inverseError
    );

    const cellCount = grid.width * grid.height;
    const views = [
      ['field.storage.values', storage.values, 'float32', cellCount],
      ...(field.validity ? [['field.validity', field.validity, 'uint32', cellCount] as const] : []),
      ['controls', props.controls, 'float32x2', stepCount],
      ['parameters', props.parameters, 'uint32', GPU_MPPI_CONTROLLER_PARAMETER_LENGTH],
      ['output.controls', output.controls, 'float32x2', stepCount],
      ['output.weights', output.weights, 'float32', rolloutCount],
      ['output.effectiveSupport', output.effectiveSupport, 'float32', 1],
      ...(output.trajectories
        ? [
            [
              'output.trajectories',
              output.trajectories,
              'float32x2',
              rolloutCount * (stepCount + 1)
            ] as const
          ]
        : []),
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1],
      ['output.status.approximation', status.approximation, 'uint32', 1]
    ] as const;
    for (const [name, view, format, length] of views) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const inputs = getInputViews(props);
    const outputs = getOutputViews(props.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    // The publications can run separately, but weights, support and status are co-bound.
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.weights': output.weights,
      'output.effectiveSupport': output.effectiveSupport,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.approximation': status.approximation
    });
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {controls, parameters, field, fieldMode, grid, output, rolloutCount, stepCount} = props;
    const {limits} = graph.device;
    validateGraphChunkBindingRanges(graph, id, {
      ...getInputViews(props),
      ...getOutputViews(output)
    });
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= REDUCTION_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= REDUCTION_WORKGROUP_SIZE,
      `rollout reductions require ${REDUCTION_WORKGROUP_SIZE} invocations per workgroup in X`
    );
    const storageBindingCount = Math.max(
      7,
      6 + Number(Boolean(field.validity)) + Number(Boolean(output.trajectories))
    );
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= storageBindingCount,
      `field and output ports require a device with ${storageBindingCount} storage bindings per stage`
    );
    const segmentCount = MPPI_SUM_PREFIX_LENGTH + 2 * stepCount;
    const contributionCount = segmentCount * rolloutCount;
    // The contribution matrix also bounds the sizes of score parts, proposals and sums.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'contribution scratch',
      contributionCount * Float32Array.BYTES_PER_ELEMENT,
      'reduce stepCount or rolloutCount'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'segment offsets',
      (segmentCount + 1) * Uint32Array.BYTES_PER_ELEMENT,
      'reduce stepCount'
    );

    const model = createSpatialStatisticsParameterNodes(graph, `${id}-model`, this.model);
    const segmentOffsets = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-segments`,
      Uint32Array.from({length: segmentCount + 1}, (_, index) => index * rolloutCount)
    );
    const scoreParts = createTransientView(graph, `${id}-score-parts`, 'uint32', 3 * rolloutCount);
    const costs = graph.createDataView(scoreParts.buffer, {
      format: 'uint32',
      length: 2 * rolloutCount
    });
    const costOffsets = graph.createDataView(segmentOffsets.parameters.buffer, {
      format: 'uint32',
      length: 3
    });
    const costMinima = createTransientView(graph, `${id}-cost-minima`, 'uint32', 2);
    const scores = createTransientView(graph, `${id}-scores`, 'uint32', rolloutCount);
    const minimumScore = createTransientView(graph, `${id}-minimum-score`, 'uint32', 1);
    const proposals = createTransientView(
      graph,
      `${id}-proposals`,
      'float32x2',
      stepCount * rolloutCount
    );
    const contributions = createTransientView(
      graph,
      `${id}-contributions`,
      'float32',
      contributionCount
    );
    const sums = createTransientView(graph, `${id}-sums`, 'float32', segmentCount);
    const rolloutConstants = {ROLLOUT_COUNT: rolloutCount};
    const addCostMinima = new GPUSegmentedReduction({
      id: `${id}-minimize-cost-components`,
      input: costs,
      segmentOffsets: costOffsets,
      output: costMinima,
      operation: 'min'
    });
    const addMinimum = new GPUReduction({
      id: `${id}-minimize-score`,
      input: scores,
      output: minimumScore,
      operation: 'min'
    });
    const addSums = new GPUSegmentedReduction({
      id: `${id}-sum-contributions`,
      input: contributions,
      segmentOffsets: segmentOffsets.parameters,
      output: sums,
      operation: 'sum'
    });

    return [
      ...model.nodes,
      ...segmentOffsets.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-integrate`,
        operation: OPERATION,
        variant: 'integrate',
        invocationCount: rolloutCount,
        constants: {
          ...rolloutConstants,
          STEP_COUNT: stepCount,
          GRID_WIDTH: grid.width,
          GRID_HEIGHT: grid.height
        },
        bindings: [
          getWGSLKernelBinding('settings', parameters),
          getWGSLKernelBinding('model', model.parameters),
          getWGSLKernelBinding('controls', controls),
          getWGSLKernelBinding('fieldValues', field.storage.values),
          ...(field.validity ? [getWGSLKernelBinding('fieldValidity', field.validity)] : []),
          getWGSLKernelBinding('proposals', proposals, 'read_write'),
          getWGSLKernelBinding('scoreParts', scoreParts, 'read_write'),
          ...(output.trajectories
            ? [getWGSLKernelBinding('trajectories', output.trajectories, 'read_write')]
            : [])
        ],
        declarations: getMPPIRolloutDeclarations({
          distanceField: fieldMode === 'distance',
          hasValidity: Boolean(field.validity),
          hasNoData: Number.isFinite(field.noDataValue)
        }),
        body: getMPPIRolloutBody(Boolean(output.trajectories))
      }),
      ...addCostMinima.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-center-scores`,
        operation: OPERATION,
        variant: 'center-scores',
        invocationCount: rolloutCount,
        constants: rolloutConstants,
        bindings: [
          getWGSLKernelBinding('scoreParts', scoreParts),
          getWGSLKernelBinding('costMinima', costMinima),
          getWGSLKernelBinding('scores', scores, 'read_write')
        ],
        declarations: MPPI_CENTER_SCORE_DECLARATIONS,
        body: MPPI_CENTER_SCORE_BODY
      }),
      ...addMinimum.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-weight-contributions`,
        operation: OPERATION,
        variant: 'weight-contributions',
        invocationCount: (stepCount + 1) * rolloutCount,
        constants: rolloutConstants,
        bindings: [
          getWGSLKernelBinding('scores', scores),
          getWGSLKernelBinding('minimumScore', minimumScore),
          getWGSLKernelBinding('proposals', proposals),
          getWGSLKernelBinding('contributions', contributions, 'read_write')
        ],
        declarations: MPPI_CONTRIBUTION_DECLARATIONS,
        body: MPPI_CONTRIBUTION_BODY
      }),
      ...addSums.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-weights`,
        operation: OPERATION,
        variant: 'publish-weights',
        invocationCount: rolloutCount,
        constants: rolloutConstants,
        bindings: [
          getWGSLKernelBinding('contributions', contributions),
          getWGSLKernelBinding('sums', sums),
          getWGSLKernelBinding('weights', output.weights, 'read_write'),
          getWGSLKernelBinding('effectiveSupport', output.effectiveSupport, 'read_write'),
          getWGSLKernelBinding('resultComplete', output.status.complete, 'read_write'),
          getWGSLKernelBinding('invalidCount', output.status.invalidCount, 'read_write'),
          getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
        ],
        declarations: MPPI_ROLLOUT_COUNT_DECLARATION,
        body: MPPI_PUBLISH_WEIGHTS_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-controls`,
        operation: OPERATION,
        variant: 'publish-controls',
        invocationCount: stepCount,
        bindings: [
          getWGSLKernelBinding('settings', parameters),
          getWGSLKernelBinding('sums', sums),
          getWGSLKernelBinding('updatedControls', output.controls, 'read_write')
        ],
        declarations: MPPI_PUBLISH_CONTROLS_DECLARATIONS,
        body: MPPI_PUBLISH_CONTROLS_BODY
      })
    ];
  }
}

function getInputViews(props: ControllerSnapshot) {
  return {
    controls: props.controls,
    parameters: props.parameters,
    'field.storage.values': props.field.storage.values,
    'field.validity': props.field.validity
  };
}

function getOutputViews(output: GPUMPPIControllerOutput) {
  return {
    'output.controls': output.controls,
    'output.weights': output.weights,
    'output.effectiveSupport': output.effectiveSupport,
    'output.trajectories': output.trajectories,
    'output.status.complete': output.status.complete,
    'output.status.invalidCount': output.status.invalidCount,
    'output.status.approximation': output.status.approximation
  };
}
