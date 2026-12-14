import {validateAndSnapshotWeightsAlgebraProps} from './spatial-weights-operation-name';
import {createWeightsCountNodes} from './spatial-weights-count';
// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSpatialStatisticsBindings} from './spatial-statistics-bindings';
import {snapshotWeightsPort} from './weights-construction-snapshot';
import {
  createWeightsCompleteNodes,
  createWeightsInputIncompleteNodes,
  getWeightsInputIncompleteDestination,
  type GPUWeightsInputStatus,
  createWeightsLossNodes,
  getWeightsLossSources,
  validateWeightsLossSources
} from './spatial-weights-loss';
import {
  assertCompatibleGPUSpatialContexts,
  validateGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUSpatialWeightsOrChunksViews} from './gpu-chunked-spatial-weights';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUSpatialWeightsProducerStatus,
  describeGPUSpatialWeights,
  getGPUSpatialWeightsStatusViews,
  getGPUSpatialWeightsViews,
  type GPUSpatialWeights,
  type GPUSpatialWeightsInformation,
  type GPUSpatialWeightsProducerOutput,
  type GPUSpatialWeightsTransformState,
  validateGPUSpatialWeights,
  validateGPUSpatialWeightsOutput,
  validateGPUSpatialWeightsStoppingStatus
} from './spatial-weights';
import {
  createCSRStages,
  getContainsFunctionWGSL,
  getMergeVisitWGSL,
  type SpatialWeightsMergeOperation
} from './spatial-weights-algebra-wgsl';
import {
  getSpaceTimeStages,
  type GPUSpaceTimeWeightsLayout,
  type GPUSpatialWeightsSpaceTimeLag
} from './spatial-weights-space-time-stages';
import {
  getBinaryMergeStages,
  getSelfWeightStages,
  getSubgraphStages
} from './spatial-weights-row-local-stages';

const OPERATION = 'GPUSpatialWeightsAlgebra';

type GPUSpatialWeightsOutput = GPUSpatialWeightsProducerOutput & {status: GPUWeightsInputStatus};

/** Maximum `order` of the `'higherOrder'` operation (one expansion level is added to the graph per order). */
export const GPU_SPATIAL_WEIGHTS_MAXIMUM_ORDER = 32;

/**
 * How `'union'` and `'intersection'` combine the weights of a neighbor that both operands list.
 * A neighbor listed by one operand only keeps that operand's weight.
 *
 * - `'left'` (default): the weight of `left`.
 * - `'right'`: the weight of `right`.
 * - `'sum'`, `'min'`, `'max'`, `'product'`: the named combination of the two weights.
 * - `'binary'`: every output weight is 1 for every operation, including `difference` and
 *   `symmetric-difference`. This is what libpysal 4.15 `Graph.union/intersection/difference/
 *   symmetric_difference` return (verified: they ignore the operands' weights and give 1.0).
 */
export type GPUSpatialWeightsCombineRule =
  | 'left'
  | 'right'
  | 'sum'
  | 'min'
  | 'max'
  | 'product'
  | 'binary';

/** Properties shared by every {@link GPUSpatialWeightsAlgebra} operation. */
export type GPUSpatialWeightsAlgebraBaseProps = {
  /** Prefix for generated node IDs. Defaults to `'spatial-weights-algebra'`. */
  id?: string;
  /**
   * Destination CSR with `rows + 1` offsets and the result capacity (`neighbors.length`). It must
   * not share buffers with the inputs. `output.distances` is written only when present, and is
   * not supported by `'higherOrder'` and `'block'` (they have no geometric distances).
   *
   * `status.overflow` (required) is set to 1 when the result needs more than the output capacity,
   * else 0. On overflow the output is still a valid CSR: offsets are clamped to the capacity, so
   * the leading rows are complete, the row in which the capacity runs out is a sorted prefix and
   * the following rows are empty. `status.requiredCount` (optional) receives the slot count the
   * retained computation needs, even past the capacity. After input or intermediate loss this
   * is not a bound on the complete result: an exact-order search can forget a shorter path and
   * rediscover its neighbor at a later order. `outputWeights.status` does not publish it for
   * `'higherOrder'` with `order > 1`; raise `workCapacity` and retry instead.
   */
  output: GPUSpatialWeightsOutput;
};

/**
 * Set operation of two weights on the same row set. Row `i` of the result is the sorted merge of
 * row `i` of `left` and `right`, keeping the neighbor IDs that satisfy the operation:
 * - `'union'`: IDs in either operand.
 * - `'intersection'`: IDs in both.
 * - `'difference'`: IDs in `left` but not `right` (weights from `left`).
 * - `'symmetric-difference'`: IDs in exactly one operand (weights from the operand that has it).
 *
 * Distances come from `left` where it lists the neighbor, else from `right`.
 */
export type GPUSpatialWeightsBinaryProps = GPUSpatialWeightsAlgebraBaseProps & {
  /** Set operation. */
  operation: SpatialWeightsMergeOperation;
  /** Left operand. */
  left: GPUSpatialWeights;
  /** Right operand, with the same row count as `left`. */
  right: GPUSpatialWeights;
  /** Weight rule for neighbors both operands list (only `'union'` and `'intersection'`). Defaults to `'left'`. */
  weightRule?: GPUSpatialWeightsCombineRule;
};

/**
 * Exactly-`order`-step neighbors (libpysal `Graph.higher_order`): `j` is in row `i` when the
 * shortest directed path from `i` to `j` in `weights` has exactly `order` steps. Row `i` itself is
 * never listed, even when `weights` lists self weights or `j` can return to `i`. Every weight is 1.
 * With `cumulative` the result lists all neighbors within `order` steps (libpysal `lower_order=True`).
 *
 * Each level expands the previous frontier through `weights` and drops IDs seen at lower orders,
 * then insertion-sorts the row. Work grows with the squared frontier degree, which suits the
 * sparse contiguity and k-nearest-neighbor weights this entry produces, not dense graphs.
 */
export type GPUSpatialWeightsHigherOrderProps = GPUSpatialWeightsAlgebraBaseProps & {
  operation: 'higherOrder';
  /** Base weights (square). Only the sparsity pattern is used. */
  weights: GPUSpatialWeights;
  /** Step count, an integer in `[1, GPU_SPATIAL_WEIGHTS_MAXIMUM_ORDER]`. */
  order: number;
  /** Include all lower orders too. Defaults to false. */
  cumulative?: boolean;
  /**
   * Slot capacity of the intermediate frontier and visited sets. Defaults to the output capacity.
   * Exact lower-order sets can be larger than an exact-`order` output. Intermediate truncation
   * sets candidateOverflow; raise this budget for that cause, not the final destination capacity.
   */
  workCapacity?: number;
};

/**
 * Adds or replaces the self entry of every row (the diagonal `w_ii`). This relaxes the
 * `w_ii = 0` invariant of {@link GPUSpatialWeights}, see the class documentation for which
 * consumers accept the result. The self distance is 0.
 */
export type GPUSpatialWeightsSelfWeightProps = GPUSpatialWeightsAlgebraBaseProps & {
  operation: 'selfWeight';
  /** Weights to extend. */
  weights: GPUSpatialWeights;
  /**
   * Self weight: one non-negative finite number for every row, or a per-row float32 view (so it
   * can change between encodings without recompiling). A row that already lists itself has that
   * weight replaced.
   */
  selfWeight: number | GraphDataView<'float32'>;
};

/**
 * Restricts weights to the rows selected by `mask` (libpysal `Graph.subgraph`). Row and neighbor
 * IDs are not renumbered: a masked-out row becomes empty and every slot pointing to a masked-out
 * row is dropped, so the result still indexes the same row space. Renumber with `GPUCompaction`
 * when a dense subset is needed.
 */
export type GPUSpatialWeightsSubgraphProps = GPUSpatialWeightsAlgebraBaseProps & {
  operation: 'subgraph';
  /** Weights to restrict. */
  weights: GPUSpatialWeights;
  /** One uint32 per row; nonzero keeps the row. */
  mask: GraphDataView<'uint32'>;
};

/**
 * Block weights from group IDs (libpysal `Graph.build_block_contiguity`): row `i` lists every
 * other row with the same group ID, with weight 1. Rows whose ID is `>= groupCount` have no group
 * and stay empty. The output size is the sum of squared group sizes minus the row count.
 */
export type GPUSpatialWeightsBlockProps = GPUSpatialWeightsAlgebraBaseProps & {
  operation: 'block';
  /** Group ID per row, one uint32 each. The row count is `groupIds.length`. */
  groupIds: GraphDataView<'uint32'>;
  /** Group IDs are in `[0, groupCount)`; larger values mean no group. */
  groupCount: number;
};

/**
 * Space-time weights `T (x) W` (STX-02): a spatial weights matrix `W` crossed with a temporal lag
 * matrix `T`. The result has `cellCount * periodCount` rows; row (cell `i`, period `t`) lists, for
 * every lag `l` of `lags`, the cells `j` of row `i` of `W` at period `t - l` with weight
 * `T[t, t - l] * w_ij`. Contemporaneous neighbors are the lag 0 entry, lagged neighbors are lags
 * above 0, and `includeSelf` adds the same cell at a lagged period (`(I + W)` for that lag). It
 * is the sparse CSR of {@link GPUSpatialWeights}, so the permutation tests, spatial lag, global
 * statistics and multiple testing read it unchanged.
 *
 * `layout` fixes the row order of the cube the weights index: `'period-major'` is
 * `period * cellCount + cell`, `'cell-major'` is `cell * periodCount + period` (see
 * `GPUCubeLayoutTranspose`). Neighbor IDs stay ascending within each row in both. Rows with no
 * entry (the first `max(lag)` periods of a pure lag matrix) are islands. `output.distances` is
 * not supported: there is no geometric distance across periods.
 */
export type GPUSpatialWeightsSpaceTimeProps = GPUSpatialWeightsAlgebraBaseProps & {
  operation: 'spaceTime';
  /** Spatial weights `W`, square over `cellCount` cells (`weights.offsets.length - 1`). */
  weights: GPUSpatialWeights;
  /** Number of periods, at least 1. The output has `cellCount * periodCount` rows. */
  periodCount: number;
  /** Row order of the space-time cube: `'period-major'` or `'cell-major'`. */
  layout: GPUSpaceTimeWeightsLayout;
  /** Distinct integer lags (at most 16), see {@link GPUSpatialWeightsSpaceTimeLag}. */
  lags: readonly GPUSpatialWeightsSpaceTimeLag[];
};

/** Properties for {@link GPUSpatialWeightsAlgebra}. */
export type GPUSpatialWeightsAlgebraProps =
  | GPUSpatialWeightsSpaceTimeProps
  | GPUSpatialWeightsBinaryProps
  | GPUSpatialWeightsHigherOrderProps
  | GPUSpatialWeightsSelfWeightProps
  | GPUSpatialWeightsSubgraphProps
  | GPUSpatialWeightsBlockProps;

export const COMBINE_RULES: Record<GPUSpatialWeightsCombineRule, string> = {
  left: 'leftValue',
  right: 'rightValue',
  sum: 'leftValue + rightValue',
  min: 'min(leftValue, rightValue)',
  max: 'max(leftValue, rightValue)',
  product: 'leftValue * rightValue',
  binary: '1.0'
};

/** Transform state of a result whose weights come from operands of the given states. */
export function combineAlgebraTransforms(
  ...states: (GPUSpatialWeightsTransformState | undefined)[]
): GPUSpatialWeightsTransformState {
  // Only unscaled states survive dropping or merging slots; row sums and totals change otherwise.
  const first = states[0] ?? 'unknown';
  return (first === 'raw' || first === 'binary') && states.every(state => state === first)
    ? first
    : 'unknown';
}

/** Returns whether every operand is known to be symmetric. */
function allSymmetric(...operands: GPUSpatialWeights[]): boolean | 'unknown' {
  return operands.every(operand => operand.information?.symmetric === true) ? true : 'unknown';
}

/** Describes the result of an algebra operation for `outputWeights.information`. */
function getAlgebraOutputInformation(
  props: GPUSpatialWeightsAlgebraProps,
  rowCount: number
): GPUSpatialWeightsInformation {
  const provenance = {source: OPERATION, criterion: props.operation};
  switch (props.operation) {
    case 'union':
    case 'intersection':
    case 'difference':
    case 'symmetric-difference': {
      const operands = props.operation === 'difference' ? [props.left] : [props.left, props.right];
      return {
        rowCount,
        transform:
          props.weightRule === 'binary'
            ? 'binary'
            : props.weightRule === 'sum'
              ? combineAlgebraTransforms(
                  ...operands.map(operand =>
                    operand.information?.transform === 'binary'
                      ? 'unknown'
                      : operand.information?.transform
                  )
                )
              : combineAlgebraTransforms(
                  ...operands.map(operand => operand.information?.transform)
                ),
        // Difference of two symmetric operands is symmetric too, so both are required.
        symmetric: allSymmetric(props.left, props.right),
        hasSelfWeights:
          props.operation === 'intersection' &&
          operands.some(operand => operand.information?.hasSelfWeights === false)
            ? false
            : operands.some(operand => operand.information?.hasSelfWeights)
              ? true
              : operands.every(operand => operand.information?.hasSelfWeights === false)
                ? false
                : undefined,
        provenance
      };
    }
    case 'higherOrder':
      return {
        rowCount,
        transform: 'binary',
        symmetric: allSymmetric(props.weights),
        hasSelfWeights: false,
        provenance: {...provenance, order: props.order}
      };
    case 'selfWeight':
      return {
        rowCount,
        // The self weight is arbitrary, so only an unscaled input stays unscaled.
        transform: props.weights.information?.transform === 'raw' ? 'raw' : 'unknown',
        symmetric: allSymmetric(props.weights),
        hasSelfWeights: true,
        provenance
      };
    case 'spaceTime': {
      const unitWeights = props.lags.every(
        entry => (entry.weight ?? 1) === 1 && !entry.includeSelf
      );
      const transform = props.weights.information?.transform;
      return {
        rowCount,
        // Row sums and totals change with the lag count, so only unit temporal weights keep a state.
        transform:
          unitWeights && (transform === 'raw' || transform === 'binary') ? transform : 'unknown',
        symmetric: 'unknown',
        hasSelfWeights: props.weights.information?.hasSelfWeights,
        provenance: {...provenance, order: props.lags.length}
      };
    }
    case 'subgraph':
      return {
        rowCount,
        transform: combineAlgebraTransforms(props.weights.information?.transform),
        symmetric: allSymmetric(props.weights),
        hasSelfWeights: props.weights.information?.hasSelfWeights,
        provenance
      };
    default:
      return {rowCount, transform: 'binary', symmetric: true, hasSelfWeights: false, provenance};
  }
}

/**
 * Algebra on {@link GPUSpatialWeights}: set operations, higher orders, self weights, subgraphs and
 * block weights, producing a new CSR on the GPU with a bounded output and an overflow flag. This
 * is the libpysal `Graph` algebra (`union`, `intersection`, `difference`, `symmetric_difference`,
 * `higher_order`, `subgraph`, `build_block_contiguity`, `fill_diagonal`) over our CSR.
 *
 * Invariants preserved in the output: `offsets` non-decreasing from 0 with
 * `offsets[rows] <= capacity`, strictly ascending neighbor IDs per row (no duplicates), finite
 * non-negative weights. Binary operations are per-row two-pointer merges, so they are
 * deterministic and need both operands to satisfy those invariants.
 *
 * Weight rules: libpysal 4.15 set operations return weight 1 for every link (use
 * `weightRule: 'binary'` to match). By default we keep information instead: `union` and
 * `intersection` keep the left operand's weight where both list a link (see `weightRule`),
 * `difference` keeps left weights, `symmetric-difference` keeps the weight of the operand that has
 * the link. `higherOrder` and `block` give weight 1 (as libpysal `higher_order`); `subgraph`
 * keeps weights unchanged. For a binary operation the left operand's row count defines the row
 * space; both operands need the same count.
 *
 * Self weights: `'selfWeight'` writes `w_ii != 0`, which relaxes the `w_ii = 0` invariant. Consumers
 * that sum over slots keep the self term and accept it: `GPUSpatialLag` (a lag with the self
 * weight gives Getis-Ord G* style sums), `GPUSpatialWeightsTransform` (row, binary, kernel,
 * average-reciprocal, double, variance) and this class's own operations. The permutation tests,
 * `GPUGlobalSpatialStatistics`, the local spatial-autocorrelation kernels, `GPUCategoryPairCounts`
 * (and `GPUSpatialEntropy`), `GPUColocationQuotient`, `GPULocalCategoryDependence`,
 * `GPUSegregation` and `GPUSpatialEmpiricalBayesRates` skip `neighbor == row` entries by design
 * (the shared active-slot rule), so passing self weights to them silently ignores the diagonal.
 *
 * Metadata: {@link GPUSpatialWeightsAlgebra.outputWeights} is `output` with `information` (row count,
 * transform state, symmetric flag, provenance) and `status` (`overflow`, `requiredCount`)
 * attached. `symmetric` is `true` only when it is guaranteed by the operands' `information.symmetric`
 * (union, intersection, difference and symmetric difference of two symmetric operands, a symmetric
 * `higherOrder`, `selfWeight` or `subgraph` input, and `block`), else `'unknown'`. The
 * outputWeights folds operand overflow and candidateOverflow into candidateOverflow.
 * If an operand supplies complete, outputWeights publishes a derived complete word accounting
 * for all supplied certificates and both output loss flags.
 * `candidateOverflow` reports capacity loss only. A failed input certificate clears
 * `outputWeights.status.complete` and sets optional `output.status.inputIncomplete`.
 * Operands carrying iterationLimitReached or converged are unsupported. Destination overflow reports
 * only this operation's final capacity; candidateOverflow also carries higher-order work loss.
 * Both flags are overwritten on every submission; requiredCount describes the retained
 * computation after loss and is not a bound on the complete result.
 *
 * Capacity grow loop: pass `output.status.requiredCount`, read it and `overflow` after a frame;
 * when `overflow` is 1 reallocate the output with
 * `getGPUSpatialWeightsCapacityPlan({rowCount, capacity, requiredCount}).capacity` slots and
 * rebuild.
 *
 * Capacity: row counts run first, then an exclusive scan and clamped offsets, so an operation
 * that fits reproduces the CPU result exactly and an overflowing one is flagged and truncated.
 * Optional output.status.count is written from the terminal CSR offset; tails beyond it are unspecified.
 */
export class GPUSpatialWeightsAlgebra implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSpatialWeightsAlgebraProps;
  /** The `output` CSR with `information` and `status` attached, for consumers. */
  readonly outputWeights: GPUSpatialWeights;

  constructor(props: GPUSpatialWeightsAlgebraProps) {
    props = validateAndSnapshotWeightsAlgebraProps(props);
    validateGPUSpatialWeightsProducerStatus(
      props.id ?? 'spatial-weights-algebra',
      props.output.status,
      true,
      true
    );
    const id = props.id ?? 'spatial-weights-algebra';
    this.id = id;
    this.props = props;
    const {inputIncomplete, ...status} = props.output.status;
    const output = {...props.output, status};
    const outputRows = validateGPUSpatialWeightsOutput(id, output, undefined, true);
    const inputs = this.getInputWeights();
    const inputNames = inputs.length === 2 ? ['left', 'right'] : ['weights'];
    inputs.forEach((input, index) => {
      const name = inputNames[index];
      validateRequirement(
        id,
        !('chunks' in input),
        `${name}.chunks is unsupported for packed algebra; use GPUChunkedSpatialWeightsAlgebra`
      );
      validateGPUSpatialWeightsStoppingStatus(id, input.status, `${name}.status`);
    });
    const inputLossViews = validateWeightsLossSources(id, inputs, true);
    let spatialContext: GPUSpatialContext | undefined;
    for (const input of inputs) {
      if (spatialContext && input.spatialContext) {
        assertCompatibleGPUSpatialContexts(id, spatialContext, input.spatialContext, {
          purpose: 'metric-results'
        });
      }
      spatialContext ??= input.spatialContext;
    }
    if (spatialContext) validateGPUSpatialContext(id, spatialContext);
    const checkRows = (weights: GPUSpatialWeights, name: string) => {
      const rows = validateGPUSpatialWeights(id, weights, name);
      if (rows !== outputRows) {
        throw new Error(`${id} ${name}.offsets length must equal output.offsets length`);
      }
    };
    switch (props.operation) {
      case 'union':
      case 'intersection':
      case 'difference':
      case 'symmetric-difference':
        checkRows(props.left, 'left');
        checkRows(props.right, 'right');
        if (props.weightRule && !(props.weightRule in COMBINE_RULES)) {
          throw new Error(`${id} unknown weightRule ${props.weightRule}`);
        }
        if (props.output.distances) {
          const needsRight =
            props.operation === 'union' || props.operation === 'symmetric-difference';
          if (!props.left.distances || (needsRight && !props.right.distances)) {
            throw new Error(`${id} output.distances needs operand distances`);
          }
        }
        break;
      case 'higherOrder':
        checkRows(props.weights, 'weights');
        validateCapacity(id, 'order', props.order, 1, GPU_SPATIAL_WEIGHTS_MAXIMUM_ORDER);
        if (props.workCapacity !== undefined) {
          validateCapacity(id, 'workCapacity', props.workCapacity);
        }
        break;
      case 'selfWeight':
        checkRows(props.weights, 'weights');
        if (typeof props.selfWeight === 'number') {
          validateFiniteNumber(id, 'selfWeight', props.selfWeight);
          validateRequirement(id, props.selfWeight >= 0, 'selfWeight must be >= 0');
        } else {
          validateSinglePackedView(props.selfWeight, ['float32'], `${id} selfWeight`);
          validateRequirement(
            id,
            props.selfWeight.length === outputRows,
            'selfWeight view length must equal the row count'
          );
        }
        break;
      case 'subgraph':
        checkRows(props.weights, 'weights');
        validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
        if (props.mask.length !== outputRows) {
          throw new Error(`${id} mask length must equal the row count`);
        }
        break;
      case 'spaceTime': {
        const cellCount = validateGPUSpatialWeights(id, props.weights, 'weights');
        validateCapacity(id, 'periodCount', props.periodCount);
        if (cellCount * props.periodCount !== outputRows) {
          throw new Error(`${id} output.offsets length must equal cellCount * periodCount + 1`);
        }
        if (props.layout !== 'period-major' && props.layout !== 'cell-major') {
          throw new Error(`${id} layout must be 'period-major' or 'cell-major'`);
        }
        validateCapacity(id, 'lags length', props.lags.length, 1, 16);
        if (new Set(props.lags.map(entry => entry.lag)).size !== props.lags.length) {
          throw new Error(`${id} lags must be distinct`);
        }
        for (const entry of props.lags) {
          validateCapacity(id, 'lag', entry.lag, -0x7fffffff, 0x7fffffff);
          if (
            !(entry.weight === undefined || (Number.isFinite(entry.weight) && entry.weight > 0))
          ) {
            throw new Error(`${id} lag weight must be positive and finite`);
          }
          if (entry.includeSelf && entry.lag === 0) {
            throw new Error(`${id} includeSelf is not allowed at lag 0`);
          }
        }
        break;
      }
      case 'block':
        validateSinglePackedView(props.groupIds, ['uint32'], `${id} groupIds`);
        if (props.groupIds.length !== outputRows) {
          throw new Error(`${id} groupIds length must equal the row count`);
        }
        validateCapacity(id, 'groupCount', props.groupCount);
        break;
      default:
        throw new Error(`${id} unknown operation`);
    }
    if (
      props.output.distances &&
      (props.operation === 'higherOrder' ||
        props.operation === 'block' ||
        props.operation === 'spaceTime')
    ) {
      throw new Error(`${id} '${props.operation}' has no distances: omit output.distances`);
    }
    if (
      props.output.distances &&
      (props.operation === 'selfWeight' || props.operation === 'subgraph') &&
      !props.weights.distances
    ) {
      throw new Error(`${id} output.distances requires weights.distances`);
    }
    this.outputWeights = describeGPUSpatialWeights(output, {
      spatialContext,
      information: getAlgebraOutputInformation(props, outputRows),
      status: {
        ...status,
        requiredCount:
          props.operation === 'higherOrder' && props.order > 1
            ? undefined
            : props.output.status.requiredCount
      }
    });
    const outputViews = [
      ...getGPUSpatialWeightsViews(props.output),
      ...getGPUSpatialWeightsStatusViews(props.output, true)
    ];
    const inputViews = [
      ...inputs.flatMap(getGPUSpatialWeightsViews),
      ...inputLossViews,
      props.operation === 'subgraph' ? props.mask : undefined,
      props.operation === 'block' ? props.groupIds : undefined,
      props.operation === 'selfWeight' && typeof props.selfWeight !== 'number'
        ? props.selfWeight
        : undefined
    ];
    getWeightsInputIncompleteDestination(id, {inputIncomplete}, [
      ...inputViews,
      ...inputs.flatMap(input => [
        ...getGPUSpatialWeightsOrChunksViews(input, true),
        ...Object.values(input.status ?? {})
      ]),
      ...outputViews
    ]);
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    if (
      props.output.status.candidateOverflow ||
      inputLossViews.length ||
      props.operation === 'higherOrder'
    ) {
      const graph = props.output.offsets.buffer.graph as GPUCommandGraph;
      const statusId = `${id}-${props.output.offsets.buffer.id}-${props.output.offsets.byteOffset}`;
      this.outputWeights = {
        ...this.outputWeights,
        status: {
          ...this.outputWeights.status,
          candidateOverflow:
            props.output.status.candidateOverflow ??
            createTransientView(graph, `${statusId}-candidate-overflow`, 'uint32', 1),
          ...(inputs.some(input => input.status?.complete)
            ? {complete: createTransientView(graph, `${statusId}-complete`, 'uint32', 1)}
            : {})
        }
      };
    }
    this.outputWeights = snapshotWeightsPort(this.outputWeights);
  }

  /** Returns every input weights structure. */
  private getInputWeights(): GPUSpatialWeights[] {
    const {props} = this;
    switch (props.operation) {
      case 'union':
      case 'intersection':
      case 'difference':
      case 'symmetric-difference':
        return [props.left, props.right];
      case 'higherOrder':
      case 'selfWeight':
      case 'subgraph':
      case 'spaceTime':
        return [props.weights];
      default:
        return [];
    }
  }

  /** Returns the algebra nodes in dependency order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return [
      ...this.getWeightsCommandNodes(graph),
      ...createWeightsCountNodes(graph, this.id, this.props.output)
    ];
  }

  private getWeightsCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateSpatialStatisticsBindings(graph, this.id, this.props, {
      'row scratch': this.props.output.offsets.length * 4,
      'work scratch':
        (this.props.operation === 'higherOrder'
          ? (this.props.workCapacity ?? this.props.output.neighbors.length)
          : this.props.output.neighbors.length) * 4
    });
    const {id} = this;
    const props = {
      ...this.props,
      output: {
        ...this.props.output,
        status: {
          ...this.props.output.status,
          candidateOverflow: this.outputWeights.status?.candidateOverflow
        }
      }
    } as GPUSpatialWeightsAlgebraProps;
    validateGraphViewsBelongToGraph(id, graph, [
      ...this.getInputWeights().flatMap(getGPUSpatialWeightsViews),
      ...validateWeightsLossSources(id, this.getInputWeights(), true),
      ...getGPUSpatialWeightsViews(props.output),
      ...getGPUSpatialWeightsStatusViews(props.output, true),
      props.output.status.inputIncomplete,
      props.operation === 'subgraph' ? props.mask : undefined,
      props.operation === 'block' ? props.groupIds : undefined,
      props.operation === 'selfWeight' && typeof props.selfWeight !== 'number'
        ? props.selfWeight
        : undefined
    ]);
    const nodes = (() => {
      switch (props.operation) {
        case 'higherOrder':
          return this.getHigherOrderNodes(graph, props);
        case 'selfWeight':
          return this.getSelfWeightNodes(graph, props);
        case 'subgraph':
          return this.getSubgraphNodes(graph, props);
        case 'spaceTime':
          return getSpaceTimeStages(graph, this.getStageBase(props.output), {
            ...props,
            cellCount: props.weights.offsets.length - 1
          });
        case 'block':
          return this.getBlockNodes(graph, props);
        default:
          return this.getBinaryNodes(graph, props);
      }
    })();
    const sources = getWeightsLossSources(this.getInputWeights(), id, true);
    const candidate = props.output.status.candidateOverflow;
    return [
      ...(candidate ? createWeightsLossNodes(graph, `${id}-candidate-clear`, [], candidate) : []),
      ...nodes,
      ...(candidate
        ? createWeightsLossNodes(
            graph,
            `${id}-inherited-candidate`,
            [...sources.overflow, ...sources.candidateOverflow],
            candidate,
            true
          )
        : []),
      ...createWeightsCompleteNodes(
        graph,
        `${id}-complete`,
        sources.complete,
        this.outputWeights.status!
      ),
      ...createWeightsInputIncompleteNodes(
        graph,
        id,
        sources.complete,
        props.output.status.inputIncomplete
      )
    ];
  }

  private getBinaryNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUSpatialWeightsBinaryProps
  ): GPUCommandNode<Parameters>[] {
    const {left, right, output, operation} = props;
    const rule = props.weightRule ?? 'left';
    return getBinaryMergeStages(graph, this.getStageBase(output), {
      operation,
      left,
      right,
      output,
      isBinaryRule: rule === 'binary',
      combineExpression: COMBINE_RULES[rule]
    });
  }

  /** The count/scan/emit settings of a whole-CSR stage; chunked weights add `chunk`. */
  private getStageBase(output: GPUSpatialWeightsOutput) {
    return {
      id: this.id,
      operation: OPERATION,
      rows: output.offsets.length - 1,
      targetOffsets: output.offsets,
      capacity: output.neighbors.length,
      overflow: output.status.overflow,
      initializesOverflow: true,
      totalNeighbors: output.status.requiredCount
    };
  }

  private getHigherOrderNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUSpatialWeightsHigherOrderProps
  ): GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {weights, output, order} = props;
    const cumulative = props.cumulative ?? false;
    const rows = output.offsets.length - 1;
    const workCapacity = props.workCapacity ?? output.neighbors.length;
    const nodes: GPUCommandNode<Parameters>[] = [];
    type Pattern = {offsets: GraphDataView<'uint32'>; neighbors: GraphDataView<'uint32'>};
    const createPattern = (name: string): Pattern => ({
      offsets: createTransientView(graph, `${id}-${name}-offsets`, 'uint32', rows + 1),
      neighbors: createTransientView(graph, `${id}-${name}-neighbors`, 'uint32', workCapacity)
    });
    const outputPattern: Pattern = {offsets: output.offsets, neighbors: output.neighbors};
    let initializesOverflow = true;
    const stageBase = (name: string, target: Pattern, last: boolean) => {
      const stage = {
        id: `${id}-${name}`,
        operation: OPERATION,
        rows,
        targetOffsets: target.offsets,
        capacity: target.neighbors.length,
        overflow: last ? props.output.status.overflow : props.output.status.candidateOverflow!,
        initializesOverflow: last ? true : initializesOverflow,
        totalNeighbors: last ? props.output.status.requiredCount : undefined,
        attributes: [
          {name: 'neighbors', output: target.neighbors, type: 'u32' as const, value: 'id'}
        ]
      };
      initializesOverflow = false;
      return stage;
    };
    const readBinding = (name: string, view: GraphDataView) => ({
      name,
      view,
      type: 'u32' as const,
      access: 'read' as const
    });

    // Level 1: the pattern of `weights` without the diagonal.
    const first = order === 1 ? outputPattern : createPattern('exact-1');
    nodes.push(
      ...createCSRStages(graph, {
        ...stageBase('exact-1', first, order === 1),
        bindings: [
          readBinding('baseOffsets', weights.offsets),
          readBinding('baseNeighbors', weights.neighbors)
        ],
        visit:
          onItem => `for (var slot = baseOffsets[baseOffsetsOffset + index]; slot < baseOffsets[baseOffsetsOffset + index + 1u]; slot++) {
    let id = baseNeighbors[baseNeighborsOffset + slot];
    if (id != index && id < ROWS) {
      ${onItem}
    }
  }`
      })
    );
    let frontier = first;
    let visited = first;
    for (let level = 2; level <= order; level++) {
      const isLast = level === order;
      const frontierTarget =
        isLast && !cumulative ? outputPattern : createPattern(`exact-${level}`);
      nodes.push(
        ...createCSRStages(graph, {
          ...stageBase(`exact-${level}`, frontierTarget, isLast && !cumulative),
          bindings: [
            readBinding('baseOffsets', weights.offsets),
            readBinding('baseNeighbors', weights.neighbors),
            readBinding('frontierOffsets', frontier.offsets),
            readBinding('frontierNeighbors', frontier.neighbors),
            readBinding('visitedOffsets', visited.offsets),
            readBinding('visitedNeighbors', visited.neighbors)
          ],
          declarations: `${getContainsFunctionWGSL('baseContains', 'baseNeighbors')}
${getContainsFunctionWGSL('visitedContains', 'visitedNeighbors')}`,
          // Candidates c of row i come from the frontier rows. Keep c when it is not i, not
          // visited at a lower order, and not already produced by an earlier frontier neighbor.
          visit: onItem => `let frontierBegin = frontierOffsets[frontierOffsetsOffset + index];
  let frontierEnd = frontierOffsets[frontierOffsetsOffset + index + 1u];
  let visitedBegin = visitedOffsets[visitedOffsetsOffset + index];
  let visitedEnd = visitedOffsets[visitedOffsetsOffset + index + 1u];
  for (var frontierSlot = frontierBegin; frontierSlot < frontierEnd; frontierSlot++) {
    let middle = frontierNeighbors[frontierNeighborsOffset + frontierSlot];
    if (middle >= ROWS) {
      continue;
    }
    for (var slot = baseOffsets[baseOffsetsOffset + middle]; slot < baseOffsets[baseOffsetsOffset + middle + 1u]; slot++) {
      let id = baseNeighbors[baseNeighborsOffset + slot];
      if (id == index || id >= ROWS || visitedContains(visitedBegin, visitedEnd, id)) {
        continue;
      }
      var seen = false;
      for (var earlier = frontierBegin; earlier < frontierSlot; earlier++) {
        let earlierMiddle = frontierNeighbors[frontierNeighborsOffset + earlier];
        if (earlierMiddle < ROWS && baseContains(baseOffsets[baseOffsetsOffset + earlierMiddle], baseOffsets[baseOffsetsOffset + earlierMiddle + 1u], id)) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        ${onItem}
      }
    }
  }`,
          sortRows: true
        })
      );
      if (isLast && !cumulative) {
        frontier = frontierTarget;
        break;
      }
      const visitedTarget = isLast ? outputPattern : createPattern(`visited-${level}`);
      nodes.push(
        ...createCSRStages(graph, {
          ...stageBase(`visited-${level}`, visitedTarget, isLast),
          bindings: [
            readBinding('leftOffsets', visited.offsets),
            readBinding('leftNeighbors', visited.neighbors),
            readBinding('rightOffsets', frontierTarget.offsets),
            readBinding('rightNeighbors', frontierTarget.neighbors)
          ],
          visit: onItem => getMergeVisitWGSL('union', onItem)
        })
      );
      frontier = frontierTarget;
      visited = visitedTarget;
    }
    nodes.push(createFillWeightsNode(graph, `${id}-weights`, output));
    return nodes;
  }

  private getSelfWeightNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUSpatialWeightsSelfWeightProps
  ): GPUCommandNode<Parameters>[] {
    return getSelfWeightStages(graph, this.getStageBase(props.output), props);
  }

  private getSubgraphNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUSpatialWeightsSubgraphProps
  ): GPUCommandNode<Parameters>[] {
    return getSubgraphStages(graph, this.getStageBase(props.output), props);
  }

  private getBlockNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUSpatialWeightsBlockProps
  ): GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {output, groupIds, groupCount} = props;
    const rows = output.offsets.length - 1;
    const sortKeys = createTransientView(graph, `${id}-sort-keys`, 'uint32', rows);
    const sortRowIds = createTransientView(graph, `${id}-sort-rows`, 'uint32', rows);
    const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', rows);
    const sortedRows = createTransientView(graph, `${id}-sorted-rows`, 'uint32', rows);
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sort-prepare`,
        operation: OPERATION,
        variant: 'sort-prepare',
        bindings: [
          {name: 'groupIds', view: groupIds, type: 'u32', access: 'read'},
          {name: 'sortKeys', view: sortKeys, type: 'u32', access: 'read_write'},
          {name: 'sortRows', view: sortRowIds, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: `const GROUP_COUNT: u32 = ${groupCount}u;`,
        body: `sortKeys[sortKeysOffset + index] = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  sortRows[sortRowsOffset + index] = index;`
      }),
      // The sort is stable, so each group lists its rows in ascending ID order.
      ...new GPUSort({
        id: `${id}-sort`,
        keys: sortKeys,
        values: sortRowIds,
        outputKeys: sortedKeys,
        outputValues: sortedRows,
        keyBits: getSortKeyBits(groupCount)
      }).getCommandNodes(graph),
      ...createCSRStages(graph, {
        id,
        operation: OPERATION,
        rows,
        targetOffsets: output.offsets,
        capacity: output.neighbors.length,
        overflow: props.output.status.overflow,
        initializesOverflow: true,
        totalNeighbors: props.output.status.requiredCount,
        bindings: [
          {name: 'groupIds', view: groupIds, type: 'u32', access: 'read'},
          {name: 'sortedKeys', view: sortedKeys, type: 'u32', access: 'read'},
          {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read'}
        ],
        declarations: `const GROUP_COUNT: u32 = ${groupCount}u;
fn lowerBound(key: u32) -> u32 {
  var low = 0u;
  var high = ${rows}u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`,
        visit: onItem => `let group = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  if (group < GROUP_COUNT) {
    let groupEnd = lowerBound(group + 1u);
    for (var position = lowerBound(group); position < groupEnd; position++) {
      let id = sortedRows[sortedRowsOffset + position];
      if (id != index) {
        ${onItem}
      }
    }
  }`,
        attributes: [
          {name: 'neighbors', output: output.neighbors, type: 'u32', value: 'id'},
          {name: 'weights', output: output.weights, type: 'f32', value: '1.0'}
        ]
      })
    ];
  }
}

/** Writes weight 1 into every used slot of `output`. */
function createFillWeightsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUSpatialWeights
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id,
    operation: OPERATION,
    variant: 'weights',
    bindings: [
      {name: 'offsets', view: output.offsets, type: 'u32', access: 'read'},
      {name: 'weights', view: output.weights, type: 'f32', access: 'read_write'}
    ],
    invocationCount: output.offsets.length - 1,
    body: `for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    weights[weightsOffset + slot] = 1.0;
  }`
  });
}
