// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSpatialStatisticsBindings} from './spatial-statistics-bindings';
import {
  createForwardedWeightsCompleteNodes,
  createForwardedWeightsCompleteView,
  createWeightsInputIncompleteNodes,
  getWeightsInputIncompleteDestination,
  getWeightsLossSources,
  type GPUWeightsInputStatus
} from './spatial-weights-loss';
import {getSpatialWeightsTransformBindingViews} from './spatial-weights-transform-bindings';
import {resolveKernelShapeName} from '../shared/kernel-shape-name';
import {
  assertCompatibleGPUSpatialContexts,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateGraphViewsBelongToGraph,
  validateGraphOutputsDisjointFromInputs,
  validateCapacity,
  validateRequirement,
  validateFiniteNumber,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  describeGPUSpatialWeights,
  type GPUSpatialWeights,
  type GPUSpatialWeightsInformation,
  type GPUSpatialWeightsTransformState,
  validateGPUSpatialWeights
} from './spatial-weights';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {SPATIAL_WEIGHTS_TRANSFORM_ARITHMETIC_WGSL} from './spatial-weights-transform-arithmetic';
import {validateWeightsLogicalAliases} from './spatial-weights-aliases';
import {
  snapshotWeightsFields,
  snapshotWeightsPort,
  snapshotWeightsSpatialContext
} from './weights-construction-snapshot';

import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  getGPUSpatialWeightsTransformParameterValues,
  GPU_SPATIAL_WEIGHTS_TRANSFORM_PARAMETER_LENGTH
} from './spatial-weights-parameters';

const OPERATION = 'GPUSpatialWeightsTransform';
/** Smallest positive float32 bandwidth: division must retain a positive denominator. */
const MINIMUM_KERNEL_BANDWIDTH = 2 ** -149;

/** Kernel profile `K(z)` of a `'kernel'` transform, with `z = d / h`. */
export type GPUSpatialWeightsKernel =
  | 'gaussian'
  | 'triangular'
  | 'epanechnikov'
  | 'bisquare'
  | 'quartic'
  | 'uniform';

const SPATIAL_WEIGHTS_KERNEL_SHAPES = [
  'gaussian',
  'triangular',
  'epanechnikov',
  'quartic',
  'uniform'
] as const;

/**
 * Factor libpysal `Kernel` multiplies the k-th neighbor distance by to get an adaptive bandwidth
 * (`eps = 1.0000001`), so the k-th neighbor keeps a tiny positive weight. In float32 the literal
 * rounds to `1 + 2^-23`, which is still above 1.
 */
export const GPU_SPATIAL_WEIGHTS_ADAPTIVE_BANDWIDTH_EPSILON = 1.0000001;

/**
 * Kernel value `K(z)` in float64 for the profiles of {@link GPUSpatialWeightsTransform}, the CPU
 * counterpart of the GPU kernel. `z = d / h` is the distance relative to the bandwidth; a
 * negative or non-finite `z` gives 0.
 *
 * Use `getGPUSpatialWeightsKernelValue(kernel, 0)` for the self weight `K(0)` of a kernel Gi*:
 * weights never list self slots, so pass it as `selfWeight` to `GPUHotSpotAnalysis`
 * (`1` for triangular, `0.75` epanechnikov, `0.9375` bisquare, `0.5` uniform, `1 / sqrt(2 pi)`
 * gaussian).
 */
export function getGPUSpatialWeightsKernelValue(
  kernel: GPUSpatialWeightsKernel,
  z: number
): number {
  const shape = resolveKernelShapeName(
    'getGPUSpatialWeightsKernelValue',
    kernel,
    SPATIAL_WEIGHTS_KERNEL_SHAPES
  );
  if (!(Number.isFinite(z) && z >= 0)) {
    return 0;
  }
  switch (shape) {
    case 'gaussian':
      return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    case 'triangular':
      return Math.max(1 - z, 0);
    case 'epanechnikov':
      return 0.75 * Math.max(1 - z * z, 0);
    case 'quartic':
      return 0.9375 * Math.max(1 - z * z, 0) ** 2;
    case 'uniform':
      return z <= 1 ? 0.5 : 0;
    default:
      throw new Error(`unknown kernel ${kernel}`);
  }
}

/** Transform applied to the weights of a {@link GPUSpatialWeights}. */
export type GPUSpatialWeightsTransformOperation =
  | 'row'
  | 'binary'
  | 'kernel'
  | 'average-reciprocal'
  | 'double'
  | 'variance';

/**
 * Properties for {@link GPUSpatialWeightsTransform}.
 *
 * Compile-time: operation, kernel profile, adaptive versus fixed bandwidth, and view shapes.
 * Per-frame: the contents of `weights`, `output` and a bandwidth parameter view. Numeric
 * bandwidths are uploaded defaults; pass a GPUParameterBuffer view to update without recompiling.
 */
export type GPUSpatialWeightsTransformProps = {
  /** Prefix for generated node IDs. Defaults to `'spatial-weights-transform'`. */
  id?: string;
  /**
   * - `'row'`: row standardization `w_ij / sum_j w_ij` (the PySAL `R` transform). A row whose
   *   weights sum to zero (or to a non-finite value) stays all zero; such a row has no active
   *   neighbor and is an island for every statistic (it is not given a uniform weight).
   * - `'binary'`: `w_ij > 0 ? 1 : 0` (PySAL `B`). Slots are kept, so a zero weight stays an explicit slot.
   * - `'kernel'`: replace each weight by `K(d_ij / h_i)` from `weights.distances` (see `kernel`, `bandwidth`).
   * - `'average-reciprocal'`: `(w_ij + w_ji) / 2`, with a missing reverse slot counting as 0. The sparsity pattern
   *   is not changed, so it needs a symmetric pattern (contiguity, lattice, distance band) to give
   *   a symmetric result. `output` must be a different view than `weights.weights`.
   * - `'double'`: double standardization `w_ij / S0` with `S0 = sum_ij w_ij` (the PySAL `D`
   *   transform, all weights sum to 1; see `doubleSum` for the sum-to-`n` variant). A zero or
   *   non-finite `S0` gives all-zero weights.
   * - `'variance'`: variance-stabilizing transform (PySAL `V`, Tiefelsdorf, Boots and Kozak
   *   1999): `s_ij = w_ij / sqrt(sum_j w_ij^2)`, `Q = sum_ij s_ij`, `w'_ij = s_ij * n / Q` with `n`
   *   the row count. Rows with no positive weight stay zero; a zero `Q` gives all-zero weights.
   *
   * `'double'` and `'variance'` need one global sum: per-row partials, a fixed-order `GPUReduction`
   * sum, then an apply pass, so results are deterministic.
   */
  operation: GPUSpatialWeightsTransformOperation;
  /** Weights to transform. Only `weights.weights` is written (to `output`). */
  weights: GPUSpatialWeights;
  /**
   * Destination for the transformed weights, one float per slot of `weights.neighbors` (the length
   * must equal `weights.neighbors.length`). Defaults to
   * `weights.weights` (in place). Only slots below `offsets[rows]` are written. Use a separate
   * buffer to keep the original weights. Views in the source buffer must cover the exact same
   * byte range for in-place execution; distinct ranges in that buffer are refused except for
   * `'kernel'`, which reads only distances and never binds the old weights. Use a graph
   * view with its own buffer when `weights` is also read by other nodes in the same graph.
   * Supply the destination as `output.weights` to also request `output.status.inputIncomplete`.
   */
  output?:
    | GraphDataView<'float32'>
    | {weights?: GraphDataView<'float32'>; status?: GPUWeightsInputStatus};
  /**
   * Total of the `'double'` transform: `'one'` (default) scales by `1 / S0` so all weights sum to
   * 1, as the libpysal `W.transform = 'D'` formula; `'rows'` scales by `n / S0` so they sum to the
   * row count `n` (the Anselin double standardization, same mean row sum as `'row'`).
   */
  doubleSum?: 'one' | 'rows';
  /** Kernel profile for `'kernel'`. Defaults to `'triangular'`. */
  kernel?: GPUSpatialWeightsKernel;
  /**
   * Bandwidth `h` of `'kernel'`. Required for `'kernel'`; there is no default, because the right
   * bandwidth depends on how the neighbors were chosen. Its unit is that of `weights.distances`,
   * the length unit of `weights.spatialContext`. Either:
   * - a positive number: the same `h` for every row, in the units of `weights.distances` (the
   *   fixed bandwidth of PySAL `Kernel`; use the distance-band radius for band weights); or
   * - a packed float32 view from `getGPUSpatialWeightsTransformParameterValues`, hosted in a
   *   `GPUParameterBuffer`, for a fixed bandwidth that changes between encodings; or
   * - `'adaptive'`: PySAL's adaptive bandwidth, `h_i` is the distance to the k-th nearest
   *   neighbor times `eps = 1.0000001` (see {@link GPU_SPATIAL_WEIGHTS_ADAPTIVE_BANDWIDTH_EPSILON}),
   *   so the k-th neighbor keeps a tiny positive weight. On the CSR that is the largest distance of
   *   row `i`, but only for rows that list exactly the k nearest neighbors, so `'adaptive'`
   *   requires `weights.information.provenance.criterion === 'knn'` and throws otherwise. On
   *   distance-band weights pass the band radius as a number.
   */
  bandwidth?: number | 'adaptive' | GraphDataView<'float32'>;
  /** Context of the numeric bandwidth, checked against `weights.spatialContext` when both exist. */
  spatialContext?: GPUSpatialContext;
};

const OPERATION_STATES: Record<
  GPUSpatialWeightsTransformOperation,
  GPUSpatialWeightsTransformState
> = {
  row: 'row',
  binary: 'binary',
  kernel: 'kernel',
  'average-reciprocal': 'symmetric',
  double: 'double',
  variance: 'variance'
};

const TRANSFORM_OPERATIONS = Object.keys(OPERATION_STATES);

/** @internal Validate the operation at construction for whole and chunked weights. */
export function validateSpatialWeightsTransformOperation(id: string, operation: string): void {
  validateRequirement(
    id,
    TRANSFORM_OPERATIONS.includes(operation),
    `operation received ${String(operation)}; expected one of ${TRANSFORM_OPERATIONS.join(', ')}. 'average-reciprocal' averages w_ij and w_ji.`
  );
}

/** Describes the transformed weights: the operation's state and only the guaranteed symmetry. */
function getTransformOutputInformation(
  props: GPUSpatialWeightsTransformProps
): GPUSpatialWeightsInformation {
  const input = props.weights.information;
  const symmetric = input?.symmetric === true;
  const preserved =
    props.operation === 'binary' ||
    props.operation === 'double' ||
    props.operation === 'average-reciprocal';
  return {
    rowCount: props.weights.offsets.length - 1,
    transform: OPERATION_STATES[props.operation],
    symmetric: symmetric && preserved ? true : 'unknown',
    hasSelfWeights: input?.hasSelfWeights,
    provenance: {
      ...input?.provenance,
      source: OPERATION,
      ...(props.operation === 'kernel' && typeof props.bandwidth === 'number'
        ? {radius: props.bandwidth}
        : {})
    }
  };
}

/**
 * Transforms spatial weights on the GPU: row standardization, binarization, distance kernels and
 * reciprocal weight averaging over the stored links of a {@link GPUSpatialWeights}.
 *
 * Kernel formulas, with `z = d / h` (`z = 0` when `h <= 0`), match PySAL's `Kernel` and
 * `GPUNeighborSearch`:
 * - `gaussian`: `exp(-z^2 / 2) / sqrt(2 pi)`, no cutoff.
 * - `triangular`: `max(1 - z, 0)`.
 * - `epanechnikov` (PySAL `quadratic`): `3/4 max(1 - z^2, 0)`.
 * - `bisquare` or `quartic`: `15/16 max(1 - z^2, 0)^2`.
 * - `uniform`: `1/2` for `z <= 1`, else 0.
 *
 * Non-finite or negative results are written as 0, so the non-negativity invariant holds.
 *
 * Kernel semantics (libpysal `Kernel`): only the stored neighbors take part, so the Gaussian is
 * truncated at the neighbor set (kNN or distance band) rather than running to infinity. Self slots
 * do not exist in weights, so a self weight `K(0)` is not written; compute it with
 * {@link getGPUSpatialWeightsKernelValue} and pass it as `selfWeight` to `GPUHotSpotAnalysis`
 * for a kernel Gi*. Weights are not row-standardized by the kernel; chain a `'row'` transform for
 * that, and note that statistics that find `information.transform === 'row'` re-standardize the rows over
 * their unmasked neighbors, so `kernel` then `row` is also the recipe to restore row
 * standardization after `GPUSpatialWeightsAlgebra` `'subgraph'` removed neighbors.
 *
 * {@link GPUSpatialWeightsTransform.outputWeights} is the transformed weights with `information`
 * attached: `transform` is the operation (`'average-reciprocal'` gives `'symmetric'`), `symmetric` is
 * kept only where guaranteed (`binary` and `double` keep the input flag,
 * reciprocal averaging of symmetric weights keeps `true`; everything else is
 * `'unknown'`, notably `row`, which makes a symmetric pattern asymmetric unless all rows have
 * equal sums), and the input `status` is carried over.
 * Downstream weights algebra combines those views into its own status.
 * `candidateOverflow` reports capacity loss only. A failed input certificate clears
 * `outputWeights.status.complete` and sets optional `output.status.inputIncomplete`.
 * Row sums run in slot order and results are deterministic. `row`, `binary` and `kernel` work in
 * place or to `output`; chain two transforms (for example `kernel` then `row`) by adding two
 * instances in order.
 */
export class GPUSpatialWeightsTransform implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSpatialWeightsTransformProps;
  private readonly transformOutput?: GraphDataView<'float32'>;
  private readonly inputIncomplete?: GraphDataView<'uint32'>;
  /** The transformed weights (`output` or in place) with `information` and `status` attached. */
  readonly outputWeights: GPUSpatialWeights;
  private readonly bandwidthValues?: Float32Array;

  constructor(rawProps: GPUSpatialWeightsTransformProps) {
    const captured = snapshotWeightsFields(rawProps, [
      'id',
      'operation',
      'weights',
      'output',
      'doubleSum',
      'kernel',
      'bandwidth',
      'spatialContext'
    ]);
    const rawOutput = captured.output;
    const destination =
      rawOutput && !('buffer' in rawOutput)
        ? snapshotWeightsFields(rawOutput, ['weights', 'status'])
        : undefined;
    const normalized = Object.freeze({
      ...captured,
      output: rawOutput && 'buffer' in rawOutput ? rawOutput : destination?.weights,
      weights: snapshotWeightsPort(captured.weights),
      ...(captured.spatialContext
        ? {spatialContext: snapshotWeightsSpatialContext(captured.spatialContext)}
        : {})
    });
    const props = normalized;
    const id = props.id ?? 'spatial-weights-transform';
    this.id = id;
    this.transformOutput = props.output;
    if (props.kernel !== undefined) {
      resolveKernelShapeName(id, props.kernel, SPATIAL_WEIGHTS_KERNEL_SHAPES);
    }
    validateSpatialWeightsTransformOperation(id, props.operation);
    validateGPUSpatialWeights(id, props.weights);
    validateWeightsLogicalAliases(
      id,
      {output: props.output ?? props.weights.weights},
      {
        offsets: props.weights.offsets,
        neighbors: props.weights.neighbors,
        distances: props.weights.distances,
        ...Object.fromEntries(
          Object.entries(props.weights.status ?? {}).map(([name, view]) => [`status.${name}`, view])
        )
      }
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output ?? props.weights.weights],
      [
        props.weights.offsets,
        props.operation === 'average-reciprocal' ? props.weights.neighbors : undefined,
        props.operation === 'kernel' ? props.weights.distances : undefined
      ]
    );
    if (props.weights.spatialContext && props.spatialContext) {
      assertCompatibleGPUSpatialContexts(id, props.weights.spatialContext, props.spatialContext, {
        purpose: props.operation === 'kernel' ? 'metric-results' : 'coordinates'
      });
    }
    if (props.output) {
      validateSinglePackedView(props.output, ['float32'], `${id} output`);
      if (props.output.length !== props.weights.neighbors.length) {
        throw new Error(`${id} output length must equal the slot capacity`);
      }
      if (props.operation !== 'kernel') {
        validateRequirement(
          id,
          props.output.buffer !== props.weights.weights.buffer ||
            props.output.byteOffset === props.weights.weights.byteOffset,
          'output in the source buffer must use the same byte range; use the exact source view or a separate buffer'
        );
        if (props.output.buffer !== props.weights.weights.buffer) {
          validateGraphOutputsDisjointFromInputs(
            id,
            {output: props.output},
            {'weights.weights': props.weights.weights}
          );
        }
      }
    }
    if (props.operation === 'kernel') {
      if (!props.weights.distances) {
        throw new Error(`${id} 'kernel' needs weights.distances`);
      }
      const {bandwidth} = props;
      if (bandwidth === undefined) {
        throw new Error(`${id} 'kernel' needs a bandwidth`);
      }
      if (typeof bandwidth === 'number') {
        validateFiniteNumber(id, 'bandwidth', bandwidth, MINIMUM_KERNEL_BANDWIDTH);
        this.bandwidthValues = getGPUSpatialWeightsTransformParameterValues({bandwidth});
      } else if (bandwidth !== 'adaptive') {
        validateSinglePackedView(bandwidth, ['float32'], `${id} bandwidth`);
        validateCapacity(
          id,
          'bandwidth.length',
          bandwidth.length,
          GPU_SPATIAL_WEIGHTS_TRANSFORM_PARAMETER_LENGTH
        );
        validateGraphOutputsDisjointFromInputs(
          id,
          [props.output ?? props.weights.weights],
          [bandwidth]
        );
      }
      if (bandwidth === 'adaptive' && props.weights.information?.provenance?.criterion !== 'knn') {
        // Adaptive bandwidths are the k-th neighbor distance; use a number for distance bands.
        throw new Error(`${id} bandwidth 'adaptive' needs kNN weights`);
      }
    }
    if (props.doubleSum !== undefined && !['one', 'rows'].includes(props.doubleSum)) {
      throw new Error(`${id} doubleSum must be 'one' or 'rows'`);
    }
    if (
      props.operation === 'average-reciprocal' &&
      (!props.output ||
        (props.output.buffer === props.weights.weights.buffer &&
          props.output.byteOffset === props.weights.weights.byteOffset))
    ) {
      throw new Error(`${id} 'average-reciprocal' needs a separate output`);
    }
    const sources = getWeightsLossSources([props.weights], id, true);
    this.inputIncomplete = getWeightsInputIncompleteDestination(id, destination?.status, [
      props.weights.offsets,
      props.weights.neighbors,
      props.weights.weights,
      props.weights.distances,
      (props.weights as GPUSpatialWeights & {neighborCounts?: GraphDataView<'uint32'>})
        .neighborCounts,
      ...Object.values(props.weights.status ?? {}),
      props.output,
      typeof props.bandwidth === 'object' ? props.bandwidth : undefined
    ]);
    this.props = destination
      ? Object.freeze({
          ...props,
          output: Object.freeze({
            weights: props.output,
            ...(destination.status
              ? {status: Object.freeze({inputIncomplete: this.inputIncomplete})}
              : {})
          })
        })
      : props;
    const complete = createForwardedWeightsCompleteView(
      id,
      props.weights.offsets,
      sources,
      props.weights.status?.complete
    );
    const described = describeGPUSpatialWeights(
      {...props.weights, weights: props.output ?? props.weights.weights},
      {information: getTransformOutputInformation(props), status: props.weights.status}
    );
    this.outputWeights = complete
      ? {...described, status: {...described.status, complete}}
      : described;
  }

  /** Returns whether the transform writes `weights.weights` itself. */
  isInPlace(): boolean {
    const {weights} = this.props;
    const output = this.transformOutput;
    return (
      !output ||
      (output.buffer === weights.weights.buffer &&
        output.byteOffset === weights.weights.byteOffset &&
        output.length === weights.weights.length)
    );
  }

  /** Returns the transform nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, inputIncomplete} = this;
    const sources = getWeightsLossSources([props.weights], id, true);
    validateGraphViewsBelongToGraph(id, graph, [inputIncomplete]);
    const statusNodes = [
      ...createForwardedWeightsCompleteNodes(
        graph,
        id,
        sources,
        this.outputWeights.status?.complete
      ),
      ...createWeightsInputIncompleteNodes(graph, id, sources.complete, inputIncomplete)
    ];
    return [...this.getTransformNodes(graph), ...statusNodes];
  }

  private getTransformNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateSpatialStatisticsBindings(
      graph,
      this.id,
      getSpatialWeightsTransformBindingViews({...this.props, output: this.transformOutput}),
      {
        'row scratch':
          this.props.operation === 'double' || this.props.operation === 'variance'
            ? (this.props.weights.offsets.length - 1) * 4
            : 0
      }
    );
    const {id, props} = this;
    const {weights, operation} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      weights.offsets,
      weights.neighbors,
      weights.weights,
      weights.distances,
      ...Object.values(weights.status ?? {}),
      this.transformOutput,
      typeof props.bandwidth === 'object' ? props.bandwidth : undefined
    ]);
    const rows = weights.offsets.length - 1;
    const capacity = weights.neighbors.length;
    const inPlace = this.isInPlace();
    // A kernel that reads and writes one buffer binds it once, read-write.
    const source = inPlace ? 'values' : 'source';
    const bindings = [
      {name: 'offsets', view: weights.offsets, type: 'u32' as const, access: 'read' as const},
      ...(inPlace
        ? [
            {
              name: 'values',
              view: weights.weights,
              type: 'f32' as const,
              access: 'read_write' as const
            }
          ]
        : [
            {name: 'source', view: weights.weights, type: 'f32' as const, access: 'read' as const},
            {
              name: 'values',
              view: this.transformOutput!,
              type: 'f32' as const,
              access: 'read_write' as const
            }
          ])
    ];
    const read = (slot: string) => `${source}[${source}Offset + ${slot}]`;
    const write = (slot: string, value: string) => `values[valuesOffset + ${slot}] = ${value};`;
    const rowBounds = `let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];`;
    const finite = IS_FINITE_FLOAT_WGSL;

    if (operation === 'row') {
      return [
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-row`,
          operation: OPERATION,
          variant: 'row',
          bindings,
          invocationCount: rows,
          declarations: finite,
          body: `${rowBounds}
  var sum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    sum += ${read('slot')};
  }
  let scale = select(0.0, 1.0 / sum, sum > 0.0 && isFiniteFloat(sum));
  for (var slot = begin; slot < end; slot++) {
    ${write('slot', `${read('slot')} * scale`)}
  }`
        })
      ];
    }
    if (operation === 'double' || operation === 'variance') {
      // Per-row partial, fixed-order global sum, then one apply pass over the rows.
      const partials = createTransientView(graph, `${id}-partials`, 'float32', rows);
      const total = createTransientView(graph, `${id}-total`, 'float32', 1);
      const variance = operation === 'variance';
      const squareSum = `var squares = 0.0;
  var sum = 0.0;
  var maximum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    let value = ${read('slot')};
    sum += value;
    squares += value * value;
    maximum = max(maximum, value);
  }
  var norm = sqrt(squares);
  var valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  var normalizationScale = 1.0;
  // Preserve the established arithmetic for ordinary rows. Rescale only when
  // the squared norm overflows or enters the float32 underflow range.
  if ((!valid || squares < 1.1754943508222875e-38) && maximum > 0.0 && isFiniteFloat(maximum)) {
    normalizationScale = maximum;
    squares = 0.0;
    sum = 0.0;
    for (var slot = begin; slot < end; slot++) {
      let value = ${read('slot')} / maximum;
      sum += value;
      squares += value * value;
    }
    norm = sqrt(squares);
    valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  }`;
      const factor = variance
        ? `let totalValue = total[totalOffset];
  let scale = select(0.0, f32(ROWS) / totalValue, totalValue > 0.0 && isFiniteFloat(totalValue));`
        : `let totalValue = total[totalOffset];
  let normalization = getSpatialWeightsDoubleScale(totalValue, ${
    props.doubleSum === 'rows' ? 'f32(ROWS)' : '1.0'
  });
  let scale = normalization.value;`;
      return [
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-partials`,
          operation: OPERATION,
          variant: `${operation}-partials`,
          bindings: [
            ...bindings,
            {name: 'partials', view: partials, type: 'f32', access: 'read_write'}
          ],
          invocationCount: rows,
          declarations: finite,
          body: `${rowBounds}
  ${
    variance
      ? `${squareSum}
  partials[partialsOffset + index] = select(0.0, sum / norm, valid);`
      : `var sum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    sum += ${read('slot')};
  }
  // Retain a nonfinite partial so the global total suppresses every row.
  partials[partialsOffset + index] = sum;`
  }`
        }),
        ...new GPUReduction({
          id: `${id}-reduce`,
          input: partials,
          output: total,
          operation: 'sum'
        }).getCommandNodes(graph),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-apply`,
          operation: OPERATION,
          variant: `${operation}-apply`,
          bindings: [...bindings, {name: 'total', view: total, type: 'f32', access: 'read'}],
          invocationCount: rows,
          declarations: `${finite}\n${variance ? '' : SPATIAL_WEIGHTS_TRANSFORM_ARITHMETIC_WGSL}\nconst ROWS: u32 = ${rows}u;`,
          body: `${rowBounds}
  ${factor}
  ${
    variance
      ? `${squareSum}
  let rowScale = select(0.0, scale / norm, valid);`
      : 'let rowScale = scale;'
  }
  for (var slot = begin; slot < end; slot++) {
    var value = ${read('slot')};
    ${variance ? 'if (normalizationScale != 1.0) { value = value / normalizationScale; }' : ''}
    var result = value * rowScale;
    ${
      variance
        ? ''
        : `if (normalization.useScaledQuotient != 0u) {
      result = getScaledQuotient(value, totalValue, 1.0, 0i) * ${props.doubleSum === 'rows' ? 'f32(ROWS)' : '1.0'};
    }`
    }
    ${write('slot', 'select(0.0, result, isFiniteFloat(result) && result >= 0.0)')}
  }`
        })
      ];
    }
    if (operation === 'binary') {
      return [
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-binary`,
          operation: OPERATION,
          variant: 'binary',
          bindings,
          invocationCount: rows,
          body: `${rowBounds}
  for (var slot = begin; slot < end; slot++) {
    ${write('slot', `select(0.0, 1.0, ${read('slot')} > 0.0)`)}
  }`
        })
      ];
    }
    if (operation === 'kernel') {
      const kernel = resolveKernelShapeName(
        id,
        props.kernel ?? 'triangular',
        SPATIAL_WEIGHTS_KERNEL_SHAPES
      );
      const bandwidth = props.bandwidth!;
      const runtime =
        bandwidth === 'adaptive'
          ? undefined
          : createSpatialStatisticsParameterNodes(
              graph,
              `${id}-parameters`,
              typeof bandwidth === 'number' ? this.bandwidthValues! : bandwidth
            );
      // The kernel reads distances, not the old weights, so the source binding is not needed.
      const kernelBindings = [
        bindings[0],
        {
          name: 'distances',
          view: weights.distances!,
          type: 'f32' as const,
          access: 'read' as const
        },
        {
          name: 'values',
          view: this.transformOutput ?? weights.weights,
          type: 'f32' as const,
          access: 'read_write' as const
        },
        ...(runtime
          ? [
              {
                name: 'parameters',
                view: runtime.parameters,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : [])
      ];
      const profile = {
        gaussian: 'exp(-0.5 * z * z) * 0.3989422804014327',
        triangular: 'max(1.0 - z, 0.0)',
        epanechnikov: '0.75 * max(1.0 - z * z, 0.0)',
        quartic: '0.9375 * max(1.0 - z * z, 0.0) * max(1.0 - z * z, 0.0)',
        uniform: 'select(0.0, 0.5, z <= 1.0)'
      }[kernel];
      return [
        ...(runtime?.nodes ?? []),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-kernel`,
          operation: OPERATION,
          variant: 'kernel',
          bindings: kernelBindings,
          invocationCount: rows,
          declarations: finite,
          body: `${rowBounds}
  ${
    bandwidth === 'adaptive'
      ? `var bandwidth = 0.0;
  for (var slot = begin; slot < end; slot++) {
    bandwidth = max(bandwidth, distances[distancesOffset + slot]);
  }
  // libpysal Kernel: h_i = (distance of the k-th neighbor) * eps, eps = 1.0000001.
  bandwidth = bandwidth * ${getWGSLFloatLiteral(GPU_SPATIAL_WEIGHTS_ADAPTIVE_BANDWIDTH_EPSILON)};`
      : 'let bandwidth = parameters[parametersOffset];'
  }
  for (var slot = begin; slot < end; slot++) {
    let z = select(0.0, distances[distancesOffset + slot] / bandwidth, bandwidth > 0.0);
    let weight = ${profile};
    ${write('slot', 'select(0.0, weight, isFiniteFloat(z) && z >= 0.0 && isFiniteFloat(weight) && weight >= 0.0)')}
  }`
        })
      ];
    }
    // average-reciprocal: one invocation per slot; both rows are found by binary search.
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-average-reciprocal`,
        operation: OPERATION,
        variant: 'average-reciprocal',
        bindings: [
          bindings[0],
          {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
          bindings[1],
          bindings[2]
        ],
        invocationCount: capacity,
        declarations: `${finite}\n${SPATIAL_WEIGHTS_TRANSFORM_ARITHMETIC_WGSL}\nconst ROWS: u32 = ${rows}u;`,
        body: `if (index >= offsets[offsetsOffset + ROWS]) {
    return;
  }
  var row = 0u;
  var high = ROWS;
  while (row + 1u < high) {
    let middle = (row + high) / 2u;
    if (offsets[offsetsOffset + middle] <= index) {
      row = middle;
    } else {
      high = middle;
    }
  }
  let neighbor = neighbors[neighborsOffset + index];
  var reverse = 0.0;
  if (neighbor < ROWS) {
    var low = offsets[offsetsOffset + neighbor];
    var upper = offsets[offsetsOffset + neighbor + 1u];
    while (low < upper) {
      let middle = (low + upper) / 2u;
      let candidate = neighbors[neighborsOffset + middle];
      if (candidate == row) {
        reverse = source[sourceOffset + middle];
        break;
      }
      if (candidate < row) {
        low = middle + 1u;
      } else {
        upper = middle;
      }
    }
  }
  values[valuesOffset + index] = averageSpatialWeights(source[sourceOffset + index], reverse);`
      })
    ];
  }
}
