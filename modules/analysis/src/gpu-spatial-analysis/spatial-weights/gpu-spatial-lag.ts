// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSpatialStatisticsBindings} from './spatial-statistics-bindings';
import {createSpatialWeightsSuppressionNodes} from './spatial-weights-suppression';
import {
  createWeightsLossNodes,
  getWeightsLossSources,
  validateWeightsOverflowEvidence
} from './spatial-weights-loss';
import {snapshotWeightsDescription} from './weights-construction-snapshot';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createLoadBalancedForEachNode,
  createLoadBalancedSegmentSumNodes,
  getLoadBalancedTileCount
} from '../../analysis-core/kernels/load-balanced-for-each';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFloat32ValuesNodes,
  type GPUFloat32OrUint32Values,
  validateFloat32OrUint32Values
} from './float32-values';
import type {GPUSpatialWeights} from './spatial-weights';
import {
  getGPUSpatialWeightsChunkDispatches,
  getGPUSpatialWeightsChunks,
  getGPUSpatialWeightsOrChunksViews,
  validateGPUSpatialWeightsOrChunks,
  type GPUChunkedSpatialWeights
} from './gpu-chunked-spatial-weights';

const OPERATION = 'GPUSpatialLag';
/** A load-balanced dispatch is encoded with uint32 invocation indices and 256 lanes. */
const SPATIAL_LAG_MAXIMUM_WORKGROUP_COUNT = Math.floor(0xffffffff / 256);
/** Merge-path diagonal and interleaved output addressing use uint32 indices. */
const SPATIAL_LAG_MAXIMUM_MERGE_STEPS = 0xffffffff;

// Each word stores two flags, occupied exponent ranges, and six bits of sum headroom.
// A nonzero finite f32 has a frexp exponent in [-148, 128]. A product adds two such
// exponents, so 24 bins of width 24 starting at -300 cover both weights and products.
const SPATIAL_LAG_EXPONENT_BINS_WGSL = /* wgsl */ `
const LAG_SCALE_CANDIDATE: u32 = 0x40000000u;
const LAG_TINY_TERM: u32 = 0x80000000u;

fn getLagExponentBin(exponent: i32) -> u32 {
  return 1u << (6u + u32((exponent + 300i) / 24i));
}

fn getLagMagnitude(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}

fn getLagFiniteNonzero(value: f32) -> bool {
  let magnitude = getLagMagnitude(value);
  return magnitude > 0u && magnitude < 0x7f800000u;
}
`;

const SPATIAL_LAG_SCALE_WGSL = /* wgsl */ `
fn getLagScaleShift(state: u32, unscaled: f32) -> i32 {
  let bins = (state & 0x3fffffffu) >> 6u;
  if (bins == 0u) { return 0i; }
  let magnitude = getLagMagnitude(unscaled);
  let sumHeadroom = i32(state & 63u);
  let maximumExponent = i32(31u - countLeadingZeros(bins)) * 24i - 277i;
  let safeShift = 127i - maximumExponent - sumHeadroom;
  if (magnitude >= 0x7f800000u) {
    return min(-1i, safeShift);
  }
  if (magnitude < 0x00800000u && (state & LAG_TINY_TERM) != 0u) {
    let minimumExponent = i32(countTrailingZeros(bins)) * 24i - 300i;
    // Scale tiny products up only. A row with large cancelling terms can still have a
    // meaningful ordinary sum, even when its full exponent range cannot fit in one f32 sum.
    return max(0i, min(safeShift, -124i - minimumExponent));
  }
  return 0i;
}
`;

/**
 * Properties for {@link GPUSpatialLag}.
 *
 * Compile-time: `normalize`, row count, view lengths and which optional views exist. Per-frame: the
 * contents of `values`, `mask` and `weights`.
 */
export type GPUSpatialLagProps = {
  /** Prefix for generated node IDs. Defaults to `'spatial-lag'`. */
  id?: string;
  /**
   * Per-source values `y`, row-major with `columnCount` columns, `float32` or `uint32` (counts,
   * exact below 2^24). Its row count (`values.length / columnCount`) is the neighbor-ID space: the
   * weights row count for square weights, or the source-value rows of cross weights (for example
   * the area-share weights of `GPUArealInterpolation`, whose CSR rows are targets and neighbors
   * are sources). Neighbors at or above that row count are skipped.
   * `mask` requires square weights.
   */
  values: GPUFloat32OrUint32Values;
  /**
   * Number of value columns lagged at once. Defaults to 1. Column `c` of row `i` is
   * `output[i * columnCount + c]`; `normalize` divides each row by the same weight sum.
   */
  columnCount?: number;
  /**
   * Weights `W` whose neighbor IDs index `values`. Chunked weights run one lag per row chunk,
   * each writing its rows of `output`, with the same per-row result as the whole matrix.
   */
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  /** Optional selection (`rows` entries): zero rows output 0 and zero neighbors are skipped. */
  mask?: GraphDataView<'uint32'>;
  /**
   * When true, divides by the sum of the weights of the included neighbors, which gives the lag
   * under row-standardized weights without writing a transformed copy. Rows whose included
   * weight sum is zero output 0. Defaults to false.
   */
  normalize?: boolean;
  /** Caller-owned lag output with `rows * columnCount` entries; NaN on either supplied neighborhood loss flag. */
  output: GraphDataView<'float32'>;
  /**
   * Optional caller-owned scalar uint32 loss causes. Each supplied word is rewritten on every
   * submission: `overflow` ORs final-edge loss, `candidateOverflow` ORs candidate loss, across
   * the outer port and all chunks. Either cause still suppresses the complete `output` to NaN.
   * These words do not certify uploaded CSR validity. Run weights validation with the declared
   * source-row bound and diagonal policy, then inspect its `invalidCount` on the host before
   * submitting this lag.
   * A supplied `weights.status.requiredCount` needs a final `overflow` word covering the same
   * slots. At chunk scope this can be the outer aggregate `overflow`. Construction rejects
   * `complete`, `converged`, `iterationLimitReached` and `unresolvedCount` at either scope.
   */
  status?: {
    overflow?: GraphDataView<'uint32'>;
    candidateOverflow?: GraphDataView<'uint32'>;
  };
};

/**
 * Spatial lag `lag_i = sum_j w_ij y_j` (PySAL `lag_spatial`) for a {@link GPUSpatialWeights}.
 *
 * Neighbors `j` with a zero mask, or outside the value rows, are skipped. With `normalize` the
 * result is `sum_j w_ij y_j / sum_j w_ij` over the included neighbors. Rows are summed with the
 * shared load-balanced CSR loop, so hub rows (one row with 1e5 neighbors) spread over many
 * workgroups. The association depends only on the offsets, so the result is bitwise reproducible
 * and matches a sequential CPU sum within f32 rounding. This is a single-purpose row loop.
 *
 * Uploaded CSR can be checked with `GPUSpatialWeightsValidation` (or its chunked form): declare
 * `columnCount` as the source-row count (square by default) and `diagonal` as `forbid` (default),
 * `allow` or `require-unit`. The last policy requires one exactly unit-weight diagonal per
 * target row. Read `output.status.invalidCount` on the host after validation and before use.
 * For two square rows, offsets `[0, 1, 1]`, neighbor `[2]` and weight `[1]` contain one invalid
 * row under the default square policy, not a genuine island.
 * Cross-weight neighbor IDs instead index `values.length / columnCount` source rows: a one-row
 * CSR with offsets `[0, 1]` and neighbor `[2]` validly selects source row 2 from three values.
 * Validate that cross CSR with `columnCount: 3`, checking its own target-row offsets and slot
 * capacity. An attached `invalidCount` is metadata, not an automatic GPU gate. Validation failures
 * and deliberately excluded coordinates/values are distinct from final-edge and candidate capacity loss; neither sets
 * these optional loss words merely because a row was rejected or excluded.
 */
export class GPUSpatialLag implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSpatialLagProps;
  private readonly lossSources: ReturnType<typeof getWeightsLossSources>;

  constructor(input: GPUSpatialLagProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'values',
      'columnCount',
      'weights',
      'mask',
      'normalize',
      'output',
      'status'
    ]);
    const props = Object.freeze({
      ...captured,
      // Wider weights descriptions may also carry status views used by the alias check.
      weights: snapshotWeightsDescription(captured.weights),
      status:
        captured.status &&
        captureConstructionFields(captured.status, ['overflow', 'candidateOverflow'])
    });
    const id = props.id ?? 'spatial-lag';
    this.id = id;
    this.props = props;
    const rows = validateGPUSpatialWeightsOrChunks(id, props.weights);
    validateWeightsOverflowEvidence(id, props.weights);
    this.lossSources = getWeightsLossSources([props.weights], id);
    const valueCount = validateFloat32OrUint32Values(props.values, `${id} values`);
    validateSinglePackedView(props.output, ['float32'], `${id} output`);
    const status = getSpatialLagStatusOutputs(props);
    for (const [name, view] of Object.entries(status)) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} status.${name}`);
        validateCapacity(id, `status.${name} length`, view.length, 1, 1);
      }
    }
    const columnCount = props.columnCount ?? 1;
    validateCapacity(id, 'columnCount', columnCount);
    for (const dispatch of getGPUSpatialWeightsChunkDispatches(props.weights)) {
      validateCapacity(
        id,
        'columnCount * merge steps (SPATIAL_LAG_MAXIMUM_MERGE_STEPS)',
        columnCount * (dispatch.rowCount + dispatch.weights.neighbors.length),
        1,
        SPATIAL_LAG_MAXIMUM_MERGE_STEPS
      );
      validateCapacity(
        id,
        'load-balanced workgroups (SPATIAL_LAG_MAXIMUM_WORKGROUP_COUNT)',
        columnCount *
          getLoadBalancedTileCount(dispatch.rowCount, dispatch.weights.neighbors.length),
        1,
        SPATIAL_LAG_MAXIMUM_WORKGROUP_COUNT
      );
    }
    validateRequirement(
      id,
      valueCount > 0 && valueCount % columnCount === 0,
      'values length must be a positive multiple of columnCount'
    );
    validateRequirement(
      id,
      props.output.length === rows * columnCount,
      'output length must equal rows * columnCount'
    );
    if (props.mask) {
      const maskRows = valueCount / columnCount;
      validateRequirement(id, maskRows === rows, 'mask requires square weights');
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      validateCapacity(id, 'mask length', props.mask.length, maskRows, maskRows);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output, ...Object.values(status)],
      [
        props.values,
        props.mask,
        ...getGPUSpatialWeightsOrChunksViews(props.weights),
        ...[
          props.weights,
          ...getGPUSpatialWeightsChunks(props.weights).map(chunk => chunk.weights)
        ].flatMap(part => Object.values(part.status ?? {}))
      ]
    );
    validateDisjointWritableViews(
      id,
      {output: props.output, ...status},
      {separateDispatches: true}
    );
  }

  /** Number of value rows, the neighbor-ID space of `weights`. */
  getValueRowCount(): number {
    return this.props.values.length / (this.props.columnCount ?? 1);
  }

  /** Returns the load-balanced lag and, when requested, the scaling and normalization passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const status = getSpatialLagStatusOutputs(this.props);
    validateSpatialStatisticsBindings(
      graph,
      this.id,
      {...this.props, status},
      {
        'row scratch': this.props.output.length * 4,
        'load-balanced carry scratch': Math.max(
          ...getGPUSpatialWeightsChunkDispatches(this.props.weights).map(
            dispatch =>
              getLoadBalancedTileCount(dispatch.rowCount, dispatch.weights.neighbors.length) *
              (this.props.columnCount ?? 1) *
              2 *
              4
          )
        )
      }
    );
    const {id, props} = this;
    const {mask, output} = props;
    const columnCount = props.columnCount ?? 1;
    validateGraphViewsBelongToGraph(id, graph, [
      props.values,
      mask,
      output,
      ...Object.values(status),
      ...getGPUSpatialWeightsOrChunksViews(props.weights)
    ]);
    // The complete port was validated at construction. Its outer flag can cover every chunk,
    // so suppression and status publishing run over the complete port after writing all rows.
    const statusNodes = (['overflow', 'candidateOverflow'] as const).flatMap(name =>
      status[name]
        ? createWeightsLossNodes(
            graph,
            `${id}-status-${name}`,
            this.lossSources[name],
            status[name]
          )
        : []
    );
    const nodes = getGPUSpatialWeightsChunkDispatches(props.weights).flatMap(dispatch =>
      this.getPackedLagNodes(
        graph,
        id + dispatch.idSuffix,
        dispatch.weights,
        dispatch.rowStart,
        dispatch.isWhole
          ? output
          : graph.createDataView(output.buffer, {
              format: 'float32',
              length: dispatch.rowCount * columnCount,
              byteOffset: output.byteOffset + dispatch.rowStart * columnCount * 4
            })
      )
    );
    return [
      ...nodes,
      ...createSpatialWeightsSuppressionNodes(graph, id, OPERATION, props.weights, {output}),
      ...statusNodes
    ];
  }

  private getPackedLagNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    id: string,
    weights: GPUSpatialWeights,
    rowStart: number,
    output: GraphDataView<'float32'>
  ): GPUCommandNode<Parameters>[] {
    const {props} = this;
    const {mask} = props;
    const columnCount = props.columnCount ?? 1;
    const rows = weights.offsets.length - 1;
    const valueRowCount = this.getValueRowCount();
    const values = createFloat32ValuesNodes(graph, `${id}-values`, props.values);
    const rowIncluded = mask ? `mask[maskOffset + ${rowStart}u + row] != 0u` : 'true';
    const neighborIncluded = mask ? 'mask[maskOffset + neighbor] != 0u' : 'true';
    const skipExcluded = `let neighbor = neighbors[neighborsOffset + item];
  if (!(${rowIncluded}) || neighbor >= ${valueRowCount}u || !(${neighborIncluded}))`;
    const weightBindings: WGSLKernelBinding[] = [
      {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
      {name: 'weights', view: weights.weights, type: 'f32', access: 'read'},
      ...(mask ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}] : [])
    ];
    const valueBinding: WGSLKernelBinding = {
      name: 'values',
      view: values.view,
      type: 'f32',
      access: 'read'
    };
    // Load-balanced CSR sum (algorithms roadmap decision 3): a hub row spreads over many
    // workgroups instead of one thread. One lane per value column and one weight sum per row.
    // Separate scalar buffers keep the binding sizes bounded; interleaved scratch would double
    // the caller's binding size and exceed the device limit for otherwise valid outputs.
    const sumProps = {
      operation: OPERATION,
      offsets: weights.offsets,
      itemCapacity: weights.neighbors.length,
      accumulatorType: 'f32' as const
    };
    const createLagSumNodes = (destination: GraphDataView<'float32'>, shifts?: WGSLKernelBinding) =>
      createLoadBalancedSegmentSumNodes<Parameters>(graph, {
        ...sumProps,
        id: `${id}-${shifts ? 'scaled-lag' : 'lag'}`,
        variant: shifts ? 'scaled-normalized' : props.normalize ? 'normalized' : 'sum',
        laneCount: columnCount,
        output: destination,
        bindings: [...weightBindings, valueBinding, ...(shifts ? [shifts] : [])],
        declarations: `${shifts ? SPATIAL_LAG_EXPONENT_BINS_WGSL : ''}
const COLUMNS: u32 = ${columnCount}u;
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> f32 {
  ${
    shifts
      ? `let shift = bitcast<i32>(lagBins[lagBinsOffset + row * COLUMNS + lane]);
  if (shift == 0i) { return 0.0; }`
      : ''
  }
  ${skipExcluded} { return 0.0; }
  let weight = weights[weightsOffset + item];
  let value = values[valuesOffset + neighbor * COLUMNS + lane];
  ${
    shifts
      ? `if (getLagFiniteNonzero(weight) && getLagFiniteNonzero(value)) {
    let weightParts = frexp(weight);
    let valueParts = frexp(value);
    return ldexp(weightParts.fract * valueParts.fract, weightParts.exp + valueParts.exp + shift);
  }`
      : ''
  }
  return weight * value;
}`
      });
    const nodes: GPUCommandNode<Parameters>[] = [...values.nodes, ...createLagSumNodes(output)];
    if (!props.normalize) return nodes;

    const createWeightSumNodes = (
      destination: GraphDataView<'float32'>,
      shifts?: WGSLKernelBinding
    ) =>
      createLoadBalancedSegmentSumNodes<Parameters>(graph, {
        ...sumProps,
        id: `${id}-${shifts ? 'scaled-weights' : 'weights'}`,
        output: destination,
        bindings: [...weightBindings, ...(shifts ? [shifts] : [])],
        declarations: `${shifts ? SPATIAL_LAG_EXPONENT_BINS_WGSL : ''}
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> f32 {
  ${
    shifts
      ? `let shift = bitcast<i32>(weightBins[weightBinsOffset + row]);
  if (shift == 0i) { return 0.0; }`
      : ''
  }
  ${skipExcluded} { return 0.0; }
  let weight = weights[weightsOffset + item];
  ${
    shifts
      ? `if (getLagFiniteNonzero(weight)) {
    let parts = frexp(weight);
    return ldexp(parts.fract, parts.exp + shift);
  }`
      : ''
  }
  return weight;
}`
      });
    const weightSums = createTransientView(graph, `${id}-weight-sums`, 'float32', rows);
    const weightSumsBinding = {
      name: 'weightSums',
      view: weightSums,
      type: 'f32',
      access: 'read'
    } as const;
    const lagBinding = {name: 'lag', view: output, type: 'f32', access: 'read'} as const;
    const powerBins = createSpatialLagNormalizationBins(
      graph,
      id,
      weights,
      columnCount,
      [...weightBindings, valueBinding],
      lagBinding,
      weightSumsBinding,
      skipExcluded
    );
    const scaledLag = createTransientView(graph, `${id}-scaled-lag-sums`, 'float32', output.length);
    const scaledWeights = createTransientView(graph, `${id}-scaled-weight-sums`, 'float32', rows);
    nodes.push(
      ...createWeightSumNodes(weightSums),
      ...powerBins.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-select-normalization-shifts`,
        operation: OPERATION,
        bindings: [
          {...powerBins.lag, access: 'read_write'},
          {...powerBins.weights, access: 'read_write'},
          weightSumsBinding,
          lagBinding
        ],
        invocationCount: output.length,
        declarations: `${SPATIAL_LAG_EXPONENT_BINS_WGSL}${SPATIAL_LAG_SCALE_WGSL}`,
        body: `let lagIndex = lagBinsOffset + index;
  lagBins[lagIndex] = bitcast<u32>(getLagScaleShift(lagBins[lagIndex], lag[lagOffset + index]));
  if (index % ${columnCount}u == 0u) {
    let row = index / ${columnCount}u;
    let weightIndex = weightBinsOffset + row;
    weightBins[weightIndex] = bitcast<u32>(getLagScaleShift(weightBins[weightIndex], weightSums[weightSumsOffset + row]));
  }`
      }),
      ...createLagSumNodes(scaledLag, powerBins.lag),
      ...createWeightSumNodes(scaledWeights, powerBins.weights),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-normalize`,
        operation: OPERATION,
        variant: 'normalize',
        bindings: [
          powerBins.lag,
          powerBins.weights,
          weightSumsBinding,
          {name: 'scaledLag', view: scaledLag, type: 'f32', access: 'read'},
          {name: 'scaledWeights', view: scaledWeights, type: 'f32', access: 'read'},
          {name: 'output', view: output, type: 'f32', access: 'read_write'}
        ],
        invocationCount: output.length,
        declarations: SPATIAL_LAG_EXPONENT_BINS_WGSL,
        body: `let row = index / ${columnCount}u;
  let lagShift = bitcast<i32>(lagBins[lagBinsOffset + index]);
  let weightShift = bitcast<i32>(weightBins[weightBinsOffset + row]);
  let lag = select(output[outputOffset + index], scaledLag[scaledLagOffset + index], lagShift != 0i);
  let weightSum = select(weightSums[weightSumsOffset + row], scaledWeights[scaledWeightsOffset + row], weightShift != 0i);
  let relativeShift = weightShift - lagShift;
  if (relativeShift == 0i || !(weightSum > 0.0) ||
      !getLagFiniteNonzero(lag) || !getLagFiniteNonzero(weightSum)) {
    output[outputOffset + index] = select(0.0, lag / weightSum, weightSum > 0.0);
    return;
  }
  let numerator = frexp(lag);
  let denominator = frexp(weightSum);
  let quotient = frexp(numerator.fract / denominator.fract);
  let exponent = quotient.exp + numerator.exp - denominator.exp + relativeShift;
  if (exponent > 128i) {
    // A weighted average of finite values is bounded by those values. Rounding can
    // round a result at the float32 limit up to 2^128.
    output[outputOffset + index] = sign(quotient.fract) * 3.4028234663852886e38f;
    return;
  }
  output[outputOffset + index] = ldexp(quotient.fract, exponent);`
      })
    );
    return nodes;
  }
}

/** Find the ranges over included CSR slots when the unscaled reduction leaves the normal range. */
function createSpatialLagNormalizationBins<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  weights: GPUSpatialWeights,
  columnCount: number,
  inputBindings: readonly WGSLKernelBinding[],
  lagBinding: WGSLKernelBinding,
  weightSumsBinding: WGSLKernelBinding,
  skipExcluded: string
) {
  const rows = weights.offsets.length - 1;
  const outputLength = rows * columnCount;
  const lagBins = createTransientView(graph, `${id}-lag-bins`, 'uint32', outputLength);
  const weightBins = createTransientView(graph, `${id}-weight-bins`, 'uint32', rows);
  return {
    lag: {name: 'lagBins', view: lagBins, type: 'u32', access: 'read'} satisfies WGSLKernelBinding,
    weights: {
      name: 'weightBins',
      view: weightBins,
      type: 'u32',
      access: 'read'
    } satisfies WGSLKernelBinding,
    nodes: [
      createWGSLKernelNode(graph, {
        id: `${id}-clear-normalization-bins`,
        operation: OPERATION,
        invocationCount: outputLength,
        bindings: [
          {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
          lagBinding,
          weightSumsBinding,
          {name: 'lagBins', view: lagBins, type: 'u32', access: 'read_write'},
          {name: 'weightBins', view: weightBins, type: 'u32', access: 'read_write'}
        ],
        declarations: `${SPATIAL_LAG_EXPONENT_BINS_WGSL}
fn getScaleCandidate(value: f32) -> u32 {
  let magnitude = getLagMagnitude(value);
  return select(0u, LAG_SCALE_CANDIDATE, magnitude < 0x00800000u || magnitude >= 0x7f800000u);
}`,
        // ceil(log2(max(rowLength, 1))) bounds sum growth, even when all slots are included.
        body: `let row = index / ${columnCount}u;
  let begin = min(offsets[offsetsOffset + row], ${weights.neighbors.length}u);
  let end = min(offsets[offsetsOffset + row + 1u], ${weights.neighbors.length}u);
  let count = max(end, begin) - begin;
  let headroom = 32u - countLeadingZeros(max(1u, count) - 1u);
  lagBins[lagBinsOffset + index] = headroom | getScaleCandidate(lag[lagOffset + index]);
  if (index % ${columnCount}u == 0u) {
    weightBins[weightBinsOffset + row] = headroom | getScaleCandidate(weightSums[weightSumsOffset + row]);
  }`
      }),
      createLoadBalancedForEachNode(graph, {
        id: `${id}-normalization-bins`,
        operation: OPERATION,
        offsets: weights.offsets,
        itemCapacity: weights.neighbors.length,
        laneCount: columnCount,
        bindings: [
          ...inputBindings,
          {name: 'lagBins', view: lagBins, type: 'atomic<u32>', access: 'read_write'},
          {name: 'weightBins', view: weightBins, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations: `${SPATIAL_LAG_EXPONENT_BINS_WGSL}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  ${skipExcluded} { return; }
  let lagIndex = lagBinsOffset + row * ${columnCount}u + lane;
  let lagState = atomicLoad(&lagBins[lagIndex]);
  let weightIndex = weightBinsOffset + row;
  var weightState = 0u;
  if (lane == 0u) { weightState = atomicLoad(&weightBins[weightIndex]); }
  let checkLag = (lagState & LAG_SCALE_CANDIDATE) != 0u;
  let checkWeights = (weightState & LAG_SCALE_CANDIDATE) != 0u;
  if (!checkLag && !checkWeights) { return; }
  let weight = weights[weightsOffset + item];
  if (!getLagFiniteNonzero(weight)) { return; }
  let weightExponent = frexp(weight).exp;
  if (checkWeights) {
    let flags = getLagExponentBin(weightExponent) |
      select(0u, LAG_TINY_TERM, getLagMagnitude(weight) < 0x00800000u);
    if ((weightState & flags) != flags) {
      atomicOr(&weightBins[weightIndex], flags);
    }
  }
  if (!checkLag) { return; }
  let value = values[valuesOffset + neighbor * ${columnCount}u + lane];
  if (getLagFiniteNonzero(value)) {
    let exponent = weightExponent + frexp(value).exp;
    var flags = getLagExponentBin(exponent);
    if (exponent <= -124i && getLagMagnitude(weight * value) < 0x00800000u) {
      flags |= LAG_TINY_TERM;
    }
    if ((lagState & flags) != flags) {
      atomicOr(&lagBins[lagIndex], flags);
    }
  }
}`
      })
    ]
  };
}

/** Select supported output ports so a structurally wider status object remains read-only. */
function getSpatialLagStatusOutputs(props: GPUSpatialLagProps) {
  return {overflow: props.status?.overflow, candidateOverflow: props.status?.candidateOverflow};
}
