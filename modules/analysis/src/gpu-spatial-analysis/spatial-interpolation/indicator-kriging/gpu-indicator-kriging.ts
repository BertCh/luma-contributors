// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGraphChunkGroupKernelSupport} from '../../../analysis-core/kernels/graph-chunk-groups';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPULocalKriging,
  GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT,
  type GPUPredictionCovariance
} from '../gpu-local-kriging';
import {INTERPOLATION_GRID_COMMAND_NODE_ALLOWANCE} from '../interpolation-sample-index';
import {
  createLocalKrigingParameterNodes,
  type LocalKrigingParameterState
} from '../local-kriging-parameters';
import {
  INDICATOR_KRIGING_COLLECT_WGSL,
  INDICATOR_KRIGING_EMPTY_WGSL,
  INDICATOR_KRIGING_PROJECT_WGSL,
  getIndicatorKrigingEncodeWGSL
} from './indicator-kriging-kernels';
import {
  getIndicatorKrigingOutputLength,
  getIndicatorKrigingParameterValues,
  INDICATOR_KRIGING_MODEL_WORD_COUNT,
  validateIndicatorKrigingSampleCount
} from './indicator-kriging-parameters';

const INDICATOR_KRIGING_WORKGROUP_SIZE = 32;
// Local grid candidates use at most 64 u32 words per query and two per sample. The single
// float32x4 sample/query bindings each fit the storage limit B. At least B/2 bytes are therefore
// available for candidate rows, and a nonempty tile fits at least floor(B/512) rows. With at most
// floor(B/16) queries, even after flooring the tile capacity, there are at most 64 query tiles.
const INDICATOR_KRIGING_MAXIMUM_GRID_TILES = 2 * GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT;

/** Three packed query-major columns, indexed as queryRow * thresholds.length + thresholdIndex. */
export type GPUIndicatorKrigingOutput = {
  /** Unconstrained estimate of P(Z <= threshold). NaN on failure. */
  rawProbabilities: GraphDataView<'float32'>;
  /** Bounded, nondecreasing estimates of P(Z <= threshold) over the valid lanes. NaN on failure. */
  values: GraphDataView<'float32'>;
  /** 1 for a successful finite local prediction, 0 for an invalid query or failed solve. */
  validity: GraphDataView<'uint32'>;
};

export type GPUIndicatorKrigingProps = {
  id?: string;
  /** Native planar Euclidean context of both position views. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** One observation per original sample position. Nonfinite and subnormal float32 values are missing. */
  observations: GraphDataView<'float32'>;
  /** Optional nonzero keep mask, one word per observation. */
  mask?: GraphDataView<'uint32'>;
  queries: GraphDataView<'float32x2'>;
  /** 1–15 finite nondecreasing thresholds. Each encoded float32 must be zero or normal. */
  thresholds: readonly number[] | Float32Array;
  /** One declared local-kriging model per threshold, with the local route's effective ranges. */
  covariance: readonly GPUPredictionCovariance[];
  /** Largest number of nearest usable observations in a solve. Defaults to 16. */
  neighborCount?: number;
  output: GPUIndicatorKrigingOutput;
};

/**
 * Local ordinary indicator kriging. Fits the binary event Z <= threshold at the original sample
 * locations, then projects the valid predictions onto the bounded CDF at the supplied thresholds.
 * The strict exceedance probability P(Z > threshold) is 1 minus the corrected probability.
 *
 * Compile-time: packed view shapes, presence of mask, threshold count, neighborCount, spatialContext.
 * Per-frame: view contents and the threshold/variogram values (see setThresholdModels).
 * The local route selects a bounded scan or spatial grid and can report an unsuccessful solve.
 * Each threshold uses that result independently. A failed lane stays NaN and is skipped by the
 * order-relation correction, even if another lane at the same threshold succeeds.
 */
export class GPUIndicatorKriging implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly positions: GraphDataView<'float32x2'>;
  private readonly observations: GraphDataView<'float32'>;
  private readonly mask?: GraphDataView<'uint32'>;
  private readonly queries: GraphDataView<'float32x2'>;
  private readonly spatialContext: GPUSpatialContext;
  private readonly output: Readonly<GPUIndicatorKrigingOutput>;
  private readonly neighborCount: number;
  private readonly thresholdCount: number;
  private readonly outputLength: number;
  private readonly parameterState: LocalKrigingParameterState;

  constructor(props: GPUIndicatorKrigingProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'observations',
      'mask',
      'queries',
      'thresholds',
      'covariance',
      'neighborCount',
      'output'
    ]);
    const id = snapshot.id ?? 'indicator-kriging';
    this.id = id;
    this.positions = snapshot.positions;
    this.observations = snapshot.observations;
    this.mask = snapshot.mask;
    this.queries = snapshot.queries;
    validateRequirement(id, snapshot.output != null, 'output must supply three packed views');
    this.output = captureConstructionFields(snapshot.output, [
      'rawProbabilities',
      'values',
      'validity'
    ]);
    this.spatialContext = resolveIndicatorKrigingSpatialContext(id, snapshot.spatialContext);
    this.neighborCount = validateIndicatorKrigingNeighborCount(id, snapshot.neighborCount);
    const parameterValues = getIndicatorKrigingParameterValues(
      id,
      snapshot.thresholds,
      snapshot.covariance
    );
    this.parameterState = {values: parameterValues, buffers: new Set()};
    this.thresholdCount = parameterValues.length / (1 + INDICATOR_KRIGING_MODEL_WORD_COUNT);

    const identity = {id, contributor: 'GPUIndicatorKriging'};
    validateSinglePackedView(this.positions, ['float32x2'], identity, 'positions');
    validateSinglePackedView(this.observations, ['float32'], identity, 'observations');
    validateSinglePackedView(this.queries, ['float32x2'], identity, 'queries');
    validateIndicatorKrigingSampleCount(id, this.positions.length);
    validateViewLength(id, 'observations', this.observations, this.positions.length);
    if (this.mask !== undefined) {
      validateSinglePackedView(this.mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', this.mask, this.positions.length);
    }
    this.outputLength = getIndicatorKrigingOutputLength(
      id,
      this.queries.length,
      this.thresholdCount
    );
    validateSinglePackedView(
      this.output.rawProbabilities,
      ['float32'],
      identity,
      'output.rawProbabilities'
    );
    validateSinglePackedView(this.output.values, ['float32'], identity, 'output.values');
    validateSinglePackedView(this.output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(
      id,
      'output.rawProbabilities',
      this.output.rawProbabilities,
      this.outputLength
    );
    validateViewLength(id, 'output.values', this.output.values, this.outputLength);
    validateViewLength(id, 'output.validity', this.output.validity, this.outputLength);

    const {rawProbabilities, values, validity} = this.output;
    const outputViews = {
      'output.rawProbabilities': rawProbabilities,
      'output.values': values,
      'output.validity': validity
    };
    validateDisjointWritableViews(id, outputViews);
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      positions: this.positions,
      observations: this.observations,
      mask: this.mask,
      queries: this.queries
    });
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.values': values},
      {'output.rawProbabilities': rawProbabilities, 'output.validity': validity}
    );

    const localCommandAllowance =
      INTERPOLATION_GRID_COMMAND_NODE_ALLOWANCE + 2 * INDICATOR_KRIGING_MAXIMUM_GRID_TILES;
    this.estimatedCommandNodeCount =
      this.outputLength === 0
        ? 0
        : this.positions.length === 0
          ? 1
          : 2 + this.thresholdCount * (2 + localCommandAllowance);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Replaces values without changing the lane count. Submit earlier encodings before updating. */
  setThresholdModels(
    thresholds: GPUIndicatorKrigingProps['thresholds'],
    covariance: GPUIndicatorKrigingProps['covariance']
  ): void {
    validateRequirement(
      this.id,
      thresholds?.length === this.thresholdCount,
      `thresholds.length must remain ${this.thresholdCount}`
    );
    const values = getIndicatorKrigingParameterValues(this.id, thresholds, covariance);
    for (const buffer of this.parameterState.buffers) buffer.write(values);
    this.parameterState.values = values;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, positions, observations, mask, queries, output, thresholdCount} = this;
    const outputViews = {
      'output.rawProbabilities': output.rawProbabilities,
      'output.values': output.values,
      'output.validity': output.validity
    };
    const views = {positions, observations, mask, queries, ...outputViews};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    if (this.outputLength === 0) return [];
    // Empty sample views can legally end at the end of their buffers. The fill binds only outputs.
    validateGraphChunkBindingRanges(graph, id, positions.length === 0 ? outputViews : views);
    const {rawProbabilities, values, validity} = output;
    const rawWrite = {
      name: 'rawProbabilities',
      view: rawProbabilities,
      type: 'f32',
      access: 'read_write'
    } as const;
    const correctedWrite = {
      name: 'values',
      view: values,
      type: 'f32',
      access: 'read_write'
    } as const;
    const validityWrite = {
      name: 'validity',
      view: validity,
      type: 'u32',
      access: 'read_write'
    } as const;
    const kernelOptions = {
      operation: 'GPUIndicatorKriging',
      workgroupSize: INDICATOR_KRIGING_WORKGROUP_SIZE
    };
    if (positions.length === 0) {
      return [
        createWGSLKernelNode(graph, {
          ...kernelOptions,
          id: `${id}-empty`,
          variant: 'empty',
          invocationCount: this.outputLength,
          bindings: [rawWrite, correctedWrite, validityWrite],
          declarations: GET_NAN_WGSL,
          body: INDICATOR_KRIGING_EMPTY_WGSL
        })
      ];
    }

    const queryCount = queries.length;
    validateGraphChunkGroupKernelSupport(graph, id, 6, INDICATOR_KRIGING_WORKGROUP_SIZE);
    for (const [name, byteLength] of Object.entries({
      'positions.length (indicator observation scratch)': positions.length * 16,
      'queries.length (local prediction scratch)': queryCount * 16,
      'queries.length (local status scratch)': queryCount * 4,
      'thresholds.length (parameter scratch)': this.parameterState.values.byteLength
    })) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the packed input or threshold count'
      );
      validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
    }

    const indicatorObservations = this.createScratch(
      graph,
      'observations',
      'float32x4',
      positions.length
    );
    const predictions = this.createScratch(graph, 'predictions', 'float32x4', queryCount);
    const solveStatus = this.createScratch(graph, 'solve-status', 'uint32', queryCount);
    const parameters = this.createScratch(
      graph,
      'parameters',
      'float32',
      this.parameterState.values.length,
      Buffer.STORAGE | Buffer.COPY_DST
    );
    const parameterRead = {
      name: 'parameters',
      view: parameters,
      type: 'f32',
      access: 'read'
    } as const;
    const {nodes} = createLocalKrigingParameterNodes(graph, id, this.parameterState, {
      destination: parameters,
      operation: kernelOptions.operation,
      nodeId: `${id}-upload-parameters`,
      sourceId: `${id}-internal-parameter-source`
    });
    const laneDeclaration = `const THRESHOLD_COUNT: u32 = ${thresholdCount}u;`;
    const indexDeclaration = 'override THRESHOLD_INDEX: u32;';
    for (let thresholdIndex = 0; thresholdIndex < thresholdCount; thresholdIndex++) {
      const thresholdId = `${id}-internal-threshold-${thresholdIndex}`;
      const constants = {THRESHOLD_INDEX: thresholdIndex};
      nodes.push(
        createWGSLKernelNode(graph, {
          ...kernelOptions,
          id: `${thresholdId}-encode`,
          variant: 'encode-indicator',
          invocationCount: positions.length,
          bindings: [
            {name: 'values', view: observations, type: 'u32', access: 'read'},
            parameterRead,
            {name: 'observations', view: indicatorObservations, type: 'f32', access: 'read_write'},
            ...(mask ? [{name: 'mask', view: mask, type: 'u32', access: 'read'} as const] : [])
          ],
          declarations: `${IS_FINITE_VALUE_BITS_WGSL}\n${indexDeclaration}`,
          constants,
          body: getIndicatorKrigingEncodeWGSL(Boolean(mask))
        })
      );

      const local = new GPULocalKriging({
        id: thresholdId,
        spatialContext: this.spatialContext,
        positions,
        observations: indicatorObservations,
        supports: queries,
        mode: 'ordinary',
        neighborCount: this.neighborCount,
        parameters: graph.createDataView(parameters.buffer, {
          format: 'float32',
          length: INDICATOR_KRIGING_MODEL_WORD_COUNT,
          byteOffset: (thresholdCount + thresholdIndex * INDICATOR_KRIGING_MODEL_WORD_COUNT) * 4
        }),
        output: {values: predictions, status: solveStatus}
      });
      nodes.push(...local.getCommandNodes(graph));
      nodes.push(
        createWGSLKernelNode(graph, {
          ...kernelOptions,
          id: `${thresholdId}-collect`,
          variant: 'collect-probability',
          invocationCount: queryCount,
          bindings: [
            {name: 'predictions', view: predictions, type: 'f32', access: 'read'},
            {name: 'solveStatus', view: solveStatus, type: 'u32', access: 'read'},
            rawWrite,
            validityWrite
          ],
          declarations: `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${laneDeclaration}\n${indexDeclaration}`,
          constants,
          body: INDICATOR_KRIGING_COLLECT_WGSL
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernelOptions,
        id: `${id}-project`,
        variant: 'project-cdf',
        invocationCount: queryCount,
        bindings: [
          {...rawWrite, access: 'read'},
          {...validityWrite, access: 'read'},
          correctedWrite,
          parameterRead
        ],
        declarations: `${GET_NAN_WGSL}\n${laneDeclaration}`,
        body: INDICATOR_KRIGING_PROJECT_WGSL
      })
    );
    return nodes;
  }

  private createScratch<Parameters, Format extends 'float32' | 'float32x4' | 'uint32'>(
    graph: GPUCommandGraph<Parameters>,
    name: string,
    format: Format,
    length: number,
    usage?: number
  ): GraphDataView<Format> {
    return createContributorTransientView(graph, `${this.id}-internal-${name}`, format, length, {
      usage
    });
  }
}

/** Shared shape preflight for the contributor and operation form. */
export function validateIndicatorKrigingNeighborCount(id: string, neighborCount = 16): number {
  validateCapacity(id, 'neighborCount', neighborCount, 1, GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT);
  return neighborCount;
}

/** The source and query positions use the ordinary local kriging distance context. */
export function resolveIndicatorKrigingSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  return resolveGPUSpatialContext(id, spatialContext, {
    ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
    measure: 'distance'
  });
}
