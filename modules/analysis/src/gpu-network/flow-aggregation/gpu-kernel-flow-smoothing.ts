// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateNetworkViewBindings,
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkWritableViews
} from '../network-view-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  getGPUGreatCircleRadius,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateMaximumCount,
  validateSinglePackedView,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getMovementDistanceWGSL} from '../../gpu-spatial-analysis/trajectory-staypoints/movement-common';
import {
  getFlowSmoothingMeanConstantsWGSL,
  FLOW_SMOOTHING_MEAN_STEP_WGSL,
  FLOW_SMOOTHING_MEAN_FINISH_WGSL,
  FLOW_SMOOTHING_TILED_MAXIMUM_ZONES
} from './kernel-flow-smoothing-tiled-kernels';
import {
  createTiledFlowSmoothingMeanNodes,
  createTiledFlowSmoothingRadiusNodes,
  getTiledFlowSmoothingPlan,
  preflightTiledFlowSmoothing,
  type TiledFlowSmoothingPlan
} from './kernel-flow-smoothing-tiled-nodes';

const OPERATION = 'GPUKernelFlowSmoothing';

// In units of 2^-149, a finite float32 has at most 277 bits. Each sign's sum of up to
// 1024 weights and one threshold fits in nine uint32 words (288 bits).
const EXACT_NEIGHBORHOOD_WEIGHT_WGSL = /* wgsl */ `
fn addWeight(total: ptr<function, array<u32, 9>>, magnitude: u32) {
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  let low = significand << offset;
  let high = select(0u, significand >> ((32u - offset) % 32u), offset != 0u);
  let previousLow = (*total)[word];
  (*total)[word] = previousLow + low;
  var addend = high + u32((*total)[word] < previousLow);
  for (var nextWord = word + 1u; nextWord < 9u && addend != 0u; nextWord++) {
    let previous = (*total)[nextWord];
    (*total)[nextWord] = previous + addend;
    addend = u32((*total)[nextWord] < previous);
  }
}

fn meetsExactSize(center: u32, radius: f32, sizeBits: u32, approximateResult: bool) -> bool {
  let sizeMagnitude = sizeBits & 0x7fffffffu;
  if (sizeMagnitude >= 0x7f800000u) { return approximateResult; }
  var positive: array<u32, 9>;
  var negative: array<u32, 9>;
  // Compare sum(weights) - size to zero.
  if (sizeBits >> 31u == 0u) {
    addWeight(&negative, sizeMagnitude);
  } else {
    addWeight(&positive, sizeMagnitude);
  }
  for (var zone = 0u; zone < ZONE_COUNT; zone++) {
    if (rowDistance(center, zone) <= radius) {
      let bits = locationWeights[locationWeightsOffset + zone];
      let magnitude = bits & 0x7fffffffu;
      if (magnitude >= 0x7f800000u) { return approximateResult; }
      if (bits >> 31u == 0u) {
        addWeight(&positive, magnitude);
      } else {
        addWeight(&negative, magnitude);
      }
    }
  }
  for (var remaining = 9u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (positive[word] != negative[word]) { return positive[word] > negative[word]; }
  }
  return true;
}
`;

function getFlowWeightedMeanWGSL(weightRow: string, value: string, output: string) {
  return /* wgsl */ `${getFlowSmoothingMeanConstantsWGSL(11)}
  let origin = index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  var sum = 0.0;
  var total = 0.0;
  var valueScale = 1.0;
  for (var neighbour = 0u; neighbour < ZONE_COUNT; neighbour = neighbour + 1u) {
    let weight = kernelWeights[kernelWeightsOffset + ${weightRow} * ZONE_COUNT + neighbour];
    total = total + weight;
    if (weight != 0.0) {
      let value = ${value};
${FLOW_SMOOTHING_MEAN_STEP_WGSL}
    }
  }
${FLOW_SMOOTHING_MEAN_FINISH_WGSL}
  ${output} = mean;`;
}

/** The incumbent reference path bounds its serial radius search and weighted means. */
const REFERENCE_MAXIMUM_ZONES = 1024;

/**
 * Largest accepted zone count. The tiled path caps the dense float32 binding at 16 MiB and
 * the two weighted passes at 2 × 2048³ neighbour terms before excluding zero-weight ranges.
 */
export const GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES = FLOW_SMOOTHING_TILED_MAXIMUM_ZONES;

/** Number of float32 elements in a {@link GPUKernelFlowSmoothing} parameter view. */
export const GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH = 4;

/** Per-frame settings of {@link GPUKernelFlowSmoothing}. */
export type GPUKernelFlowSmoothingSettings = {
  /**
   * Weighted size `p` of a zone's neighbourhood, in the unit of `locationWeights`: the nearest
   * zones are taken until a complete shell's weights sum to at least `p`. A value of 0 or less
   * reproduces the input when no two distinct zones have a computed distance of zero and
   * location weights are finite and nonnegative. Coincident zones receive equal kernel weight.
   */
  neighborhoodSize: number;
  /**
   * Gaussian standard deviation as a fraction of the neighbourhood radius: `sigma = ratio * radius`.
   * Defaults to 0.5.
   */
  bandwidthRatio?: number;
};

/**
 * Packs the float parameters of {@link GPUKernelFlowSmoothing}.
 *
 * Layout: `[neighborhoodSize, bandwidthRatio, 0, 0]` as float32.
 *
 * @param settings Per-frame settings.
 * @param target Optional destination of at least 4 elements.
 */
export function getGPUKernelFlowSmoothingParameterValues(
  settings: GPUKernelFlowSmoothingSettings,
  target: Float32Array = new Float32Array(GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH) {
    throw new Error(
      `${OPERATION} parameter target must hold ${GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH} elements`
    );
  }
  const bandwidthRatio = settings.bandwidthRatio ?? 0.5;
  validateFiniteNumber(OPERATION, 'neighborhoodSize', settings.neighborhoodSize);
  validateFiniteNumber(OPERATION, 'bandwidthRatio', bandwidthRatio, Number.MIN_VALUE);
  target.set([settings.neighborhoodSize, bandwidthRatio, 0, 0]);
  return target;
}

/**
 * Dense zone-by-zone flows or compact OD pairs. In-range OD pairs in the live prefix must
 * be distinct, as in the output of `GPUFlowAggregation`.
 */
export type GPUKernelFlowSmoothingFlows =
  | {
      kind: 'matrix';
      /** `zoneCount^2` rows, row `i * zoneCount + j` is the flow from zone `i` to zone `j`. */
      matrix: GraphDataView<'float32'>;
    }
  | {
      kind: 'pairs';
      /** Origin zone of each pair (`flowOriginZoneIds` of `GPUFlowAggregation`). */
      originZoneIds: GraphDataView<'uint32'>;
      /** Destination zone of each pair (`flowDestinationZoneIds`). */
      destinationZoneIds: GraphDataView<'uint32'>;
      /** Weight of each pair (`flowWeights`). Non-finite weights count as 0. */
      weights: GraphDataView<'float32'>;
      /**
       * At least one row (word zero is read): the number of live pairs for an imported table.
       * Pairs with a zone at or above `zoneCount` are ignored.
       */
      count?: GraphDataView<'uint32'>;
      completeness?: 'known-complete';
      /** Producer evidence; count bounds the readable compact prefix. Candidate loss is unknown
       * without candidateOverflow, pairOverflow, or an explicit no-candidate-loss guarantee.
       */
      status?: {
        count: GraphDataView<'uint32'>;
        overflow: GraphDataView<'uint32'>;
        candidateOverflow?: GraphDataView<'uint32'>;
        /** GPUFlowAggregation's original candidate-loss spelling. */
        pairOverflow?: GraphDataView<'uint32'>;
        /** Optional one-row certificate; zero means that the producer did not certify its result. */
        complete?: GraphDataView<'uint32'>;
        /** Explicit guarantee for producers whose candidate construction cannot lose rows. */
        completeness?: 'no-candidate-loss';
      };
    };

/** Properties for {@link GPUKernelFlowSmoothing}. */
export type GPUKernelFlowSmoothingProps = {
  /** Prefix for generated node IDs. Defaults to `'kernel-flow-smoothing'`. */
  id?: string;
  /** Planar, or longitude and latitude great-circle (haversine). Defaults to planar. */
  spatialContext?: GPUSpatialContext;
  /**
   * Zone centroids, one row per zone (`zoneCount` is derived from this view).
   * The planar distance uses an unscaled float32 squared norm. For overflow-safe planar input,
   * keep the absolute value of each coordinate at or below 2^62 in the chosen units.
   * Very small nonzero separations can round to zero in the squared norm.
   */
  positions: GraphDataView<'float32x2'>;
  /**
   * Weight of each zone in the neighbourhood size, for example its population or its number of
   * trips. Use ones for a neighbourhood of `p` zones. Signed weights are allowed and can make
   * successive shell totals decrease. Per-frame contents.
   */
  locationWeights: GraphDataView<'float32'>;
  flows: GPUKernelFlowSmoothingFlows;
  /** Per-frame parameters, at least 4 float32 rows, from {@link getGPUKernelFlowSmoothingParameterValues}. */
  parameters: GraphDataView<'float32'>;
  output: {
    /** `zoneCount^2` smoothed flows, laid out like the input matrix. */
    smoothed: GraphDataView<'float32'>;
    /** Optional `zoneCount` rows: the neighbourhood radius of each zone. */
    radii?: GraphDataView<'float32'>;
    /** Optional one-word completeness certificate. Without it, incomplete results become NaN. */
    status?: {complete: GraphDataView<'uint32'>};
  };
};

/**
 * Kernel smoothing of origin-destination flows: a flow is re-estimated as the kernel-weighted mean
 * of the flows between neighbouring origins and neighbouring destinations (a Nadaraya-Watson
 * estimator on the product of two adaptive zone kernels). The idea of smoothing flows over
 * neighbourhoods of both ends is shared with Guo and Zhu (2014, DOI 10.1109/TVCG.2014.2346271).
 * Their estimator fractionally weights the last location to reach an exact size threshold,
 * calibrates the Gaussian weights by location sizes, and sums weighted flows between
 * non-overlapping endpoint neighbourhoods. The estimator here uses the full boundary shell,
 * divides by the product of the sums of kernel weights, and smooths every OD cell.
 *
 * The estimate is a mean, so it does not conserve the total flow: each weight row is normalised
 * to sum to 1, the columns are not. A zone that is a neighbour of many zones spreads its flows
 * into all of them and the total grows; a zone that is nobody's neighbour loses part of its
 * flows and the total shrinks. With zones at x = 0, 1 and 10, unit weights, neighbourhood size 2
 * and ratio 0.5, a flow of 100 inside the middle zone sums to 125.3 after smoothing and a flow of
 * 100 inside the far zone to 77.6. Rescale the output if totals must match.
 *
 * Definition used here:
 * 1. The neighbourhood of zone `i` is every zone within the smallest distance `h_i` at which the
 *    weights of the zones within `h_i` (zone `i` included) sum to at least `p`. Zones at distance
 *    exactly `h_i` belong to it. If no complete shell qualifies, `h_i` is the largest comparable
 *    distance.
 * 2. The Gaussian weight is `K_ik = exp(-d_ik^2 / (2 sigma_i^2))` for `d_ik <= h_i * 1.000001`
 *    and zero outside that range. The multiplier admits a small shell beyond the radius to
 *    cover float32 rounding across the separate radius and weight kernels. It applies only
 *    to membership in this pass. The bandwidth is `sigma_i = bandwidthRatio * h_i`. A zone
 *    at distance zero has weight one. Positive distances use `(d_ik / sigma_i)^2`, with zero
 *    weight if the bandwidth rounds to zero.
 * 3. `S_ij = sum_a sum_b K_ia K_jb M_ab / (sum_a K_ia * sum_b K_jb)`, a weighted mean of the
 *    flows `M_ab` over the pairs of neighbouring origins and neighbouring destinations. Pairs
 *    without a flow count as 0, so smoothing also spreads mass into empty pairs.
 *
 * The weighting is separable, so it is computed as two passes (rows, then columns).
 * The neighbourhood size, the kernel and the bandwidth ratio are this contributor's own choices.
 * Tests use a binary64 reference written from the definition above, a three-zone case worked by
 * hand, and closed-form limits (identity for a zero-size neighbourhood with nonnegative weights
 * and no computed zero-distance neighbours other than the zone itself, and the global mean for
 * a very wide kernel). Compact pairs must be distinct within the live prefix.
 *
 * Through 1,024 zones, the reference route retains its original accumulation. Above 1,024
 * zones, sorted distance tiles select radii using exact sums of finite location weights.
 * The two weighted passes sum rounded float32 products exactly in integer limbs, carry the
 * float32 denominator across blocks, and divide after normalizing the exact numerator. Product
 * rounding, denominator rounding and final division can still affect the result. The dense
 * input, output and kernel matrix each need to fit individual storage bindings. See
 * {@link GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES}.
 *
 * Per-frame: positions, location weights, flow columns and evidence, and parameter contents.
 * Compile-time: layouts, zone count, spatial context, flow representation and optional ports.
 */
export class GPUKernelFlowSmoothing implements GPUCommandNodeProducer {
  /** Prefix for graph node IDs. */
  readonly id: string;
  /** Number of zones. */
  readonly zoneCount: number;
  /** Resolved spatial context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on graph command nodes for the validated shape. */
  readonly estimatedCommandNodeCount: number;
  /** Validated properties. */
  readonly props: Readonly<ReturnType<typeof snapshotKernelFlowSmoothingProps>>;
  private readonly tiledPlan: TiledFlowSmoothingPlan | undefined;

  constructor(originalProps: GPUKernelFlowSmoothingProps) {
    const props = snapshotKernelFlowSmoothingProps(originalProps);
    const id = props.id ?? 'kernel-flow-smoothing';
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    this.zoneCount = props.positions.length;
    validateCapacity(id, 'zoneCount', this.zoneCount, 1);
    validateMaximumCount(id, 'zoneCount', this.zoneCount, GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES);
    validateSinglePackedView(props.locationWeights, ['float32'], `${id} locationWeights`);
    validateViewLength(id, 'locationWeights', props.locationWeights, this.zoneCount);
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      props.parameters.length >= GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH,
      `parameters must contain ${GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH} float32 rows`
    );
    const {flows, output} = props;
    const matrixLength = this.zoneCount * this.zoneCount;
    if (flows.kind === 'matrix') {
      validateSinglePackedView(flows.matrix, ['float32'], `${id} flows.matrix`);
      validateViewLength(id, 'flows.matrix', flows.matrix, matrixLength);
    } else {
      validateRequirement(id, flows.kind === 'pairs', "flows.kind must be 'matrix' or 'pairs'");
      validateSinglePackedView(flows.originZoneIds, ['uint32'], `${id} flows.originZoneIds`);
      validateSinglePackedView(
        flows.destinationZoneIds,
        ['uint32'],
        `${id} flows.destinationZoneIds`
      );
      validateSinglePackedView(flows.weights, ['float32'], `${id} flows.weights`);
      validateRequirement(
        id,
        (flows.status !== null && typeof flows.status === 'object') ||
          flows.completeness === 'known-complete',
        "flows requires producer status or completeness: 'known-complete' with count"
      );
      validateRequirement(
        id,
        flows.completeness === undefined || flows.completeness === 'known-complete',
        "flows.completeness must be 'known-complete'"
      );
      validateRequirement(
        id,
        !flows.status || (flows.completeness === undefined && flows.count === undefined),
        'flows.status must not conflict with imported counts or completeness'
      );
      if (flows.status !== undefined) {
        validateRequirement(
          id,
          flows.status !== null && typeof flows.status === 'object',
          'flows.status must be a producer status object with count and overflow views'
        );
        validateRequirement(
          id,
          Boolean(flows.status?.count && flows.status?.overflow),
          'flows.status requires count and overflow views'
        );
        validateRequirement(
          id,
          flows.status?.completeness === undefined ||
            flows.status.completeness === 'no-candidate-loss',
          "flows.status.completeness must be 'no-candidate-loss'"
        );
      }
      for (const [name, view] of getSmoothingPairEvidence(flows)) {
        const path: string = flows.status ? `flows.status.${name}` : 'flows.count';
        validateSinglePackedView(view, ['uint32'], {id, contributor: OPERATION}, path);
        if (flows.status) {
          validateViewLength(id, path, view, 1);
        } else {
          validateRequirement(id, view.length >= 1, 'flows.count must have at least 1 uint32 row');
        }
      }
      validateViewLength(
        id,
        'flows.destinationZoneIds',
        flows.destinationZoneIds,
        flows.originZoneIds.length
      );
      validateViewLength(id, 'flows.weights', flows.weights, flows.originZoneIds.length);
      validateRequirement(
        id,
        Boolean(flows.status?.count ?? flows.count),
        'flows.count must have at least 1 uint32 row'
      );
    }
    validateSinglePackedView(output.smoothed, ['float32'], `${id} output.smoothed`);
    validateViewLength(id, 'output.smoothed', output.smoothed, matrixLength);
    if (output.radii) {
      validateSinglePackedView(output.radii, ['float32'], `${id} output.radii`);
      validateViewLength(id, 'output.radii', output.radii, this.zoneCount);
    }
    if (output.status) {
      validateSinglePackedView(output.status.complete, ['uint32'], `${id} output.status.complete`);
      validateViewLength(id, 'output.status.complete', output.status.complete, 1);
    }
    validateNetworkWritableViews(
      id,
      {...props.output, status: undefined, complete: output.status?.complete},
      []
    );
    validateNetworkOutputsDisjointFromInputs(
      id,
      [output.smoothed, output.radii, output.status?.complete],
      [
        props.positions,
        props.locationWeights,
        props.parameters,
        ...(flows.kind === 'matrix'
          ? [flows.matrix]
          : [
              flows.originZoneIds,
              flows.destinationZoneIds,
              flows.weights,
              ...getSmoothingPairEvidence(flows).map(([, view]) => view)
            ])
      ]
    );
    const tiledPlan =
      this.zoneCount > REFERENCE_MAXIMUM_ZONES
        ? getTiledFlowSmoothingPlan(this.zoneCount)
        : undefined;
    const estimatedCommandNodeCount =
      (tiledPlan?.commandNodeCount ?? 3) +
      1 + // Gaussian weights
      (flows.kind === 'pairs' ? 2 : 0) +
      Number(Boolean(output.status) || flows.kind === 'pairs');
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.tiledPlan = tiledPlan;
    this.id = id;
    this.props = Object.freeze({
      ...props,
      ...(props.spatialContext ? {spatialContext: this.spatialContext} : {})
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, zoneCount, tiledPlan} = this;
    const {flows, output} = props;
    validateNetworkViewBindings(
      id,
      graph,
      [
        props.positions,
        props.locationWeights,
        props.parameters,
        output.smoothed,
        output.radii,
        output.status?.complete,
        ...(flows.kind === 'matrix'
          ? [flows.matrix]
          : [
              flows.originZoneIds,
              flows.destinationZoneIds,
              flows.weights,
              ...getSmoothingPairEvidence(flows).map(([, view]) => view)
            ])
      ],
      {
        radii: zoneCount * 4,
        kernelWeights: zoneCount * zoneCount * 4,
        denseMatrix: flows.kind === 'pairs' ? zoneCount * zoneCount * 4 : 4,
        ...(tiledPlan?.scratchByteLengths ?? {rowSmoothed: zoneCount * zoneCount * 4})
      }
    );
    const matrixLength = zoneCount * zoneCount;
    if (tiledPlan) {
      const evidenceCount = flows.kind === 'pairs' ? getSmoothingPairEvidence(flows).length : 0;
      preflightTiledFlowSmoothing(
        graph,
        id,
        tiledPlan,
        evidenceCount + 1,
        flows.kind === 'pairs' ? flows.originZoneIds.length : 0
      );
    }
    const radii = output.radii ?? createTransientView(graph, `${id}-radii`, 'float32', zoneCount);
    const kernelWeights = createTransientView(graph, `${id}-kernel`, 'float32', matrixLength);
    const rowSmoothed = tiledPlan
      ? undefined
      : createTransientView(graph, `${id}-rows`, 'float32', matrixLength);
    const nodes: GPUCommandNode<Parameters>[] = [];
    let matrix: GraphDataView<'float32'>;
    if (flows.kind === 'matrix') {
      matrix = flows.matrix;
    } else {
      matrix = createTransientView(graph, `${id}-dense`, 'float32', matrixLength);
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-dense-reset`,
          operation: OPERATION,
          view: matrix,
          type: 'f32',
          value: '0.0'
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-dense-scatter`,
          operation: OPERATION,
          variant: 'scatter',
          invocationCount: flows.originZoneIds.length,
          bindings: [
            {name: 'originZoneIds', view: flows.originZoneIds, type: 'u32', access: 'read'},
            {
              name: 'destinationZoneIds',
              view: flows.destinationZoneIds,
              type: 'u32',
              access: 'read'
            },
            {name: 'weights', view: flows.weights, type: 'f32', access: 'read'},
            {
              name: 'pairCount',
              view: (flows.status?.count ?? flows.count)!,
              type: 'u32',
              access: 'read'
            },
            {name: 'dense', view: matrix, type: 'f32', access: 'read_write'}
          ],
          body: /* wgsl */ `
  let origin = originZoneIds[originZoneIdsOffset + index];
  let destination = destinationZoneIds[destinationZoneIdsOffset + index];
  let weight = weights[weightsOffset + index];
  let isFinite = (bitcast<u32>(weight) & 0x7f800000u) != 0x7f800000u;
  if (index < pairCount[pairCountOffset] && origin < ${zoneCount}u && destination < ${zoneCount}u) {
    dense[denseOffset + origin * ${zoneCount}u + destination] = select(0.0, weight, isFinite);
  }`
        })
      );
    }
    const distanceSource = getMovementDistanceWGSL(getGPUGreatCircleRadius(this.spatialContext));
    if (tiledPlan) {
      nodes.push(
        ...createTiledFlowSmoothingRadiusNodes(graph, {
          id,
          operation: OPERATION,
          plan: tiledPlan,
          positions: props.positions,
          locationWeights: props.locationWeights,
          parameters: props.parameters,
          radii,
          distanceSource
        })
      );
    } else {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-radii`,
          operation: OPERATION,
          variant: 'radii',
          invocationCount: zoneCount,
          bindings: [
            {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
            {name: 'locationWeights', view: props.locationWeights, type: 'u32', access: 'read'},
            {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
            {name: 'radii', view: radii, type: 'f32', access: 'read_write'}
          ],
          declarations: `${distanceSource}
const ZONE_COUNT: u32 = ${zoneCount}u;
${EXACT_NEIGHBORHOOD_WEIGHT_WGSL}`,
          body: /* wgsl */ `
  let sizeBits = parameters[parametersOffset];
  let size = bitcast<f32>(sizeBits);
  var best = -1.0;
  var farthest = 0.0;
  for (var candidate = 0u; candidate < ZONE_COUNT; candidate = candidate + 1u) {
    let radius = rowDistance(index, candidate);
    farthest = max(farthest, radius);
    if (best >= 0.0 && radius >= best) { continue; }
    var weight = 0.0;
    var absoluteWeight = 0.0;
    var needsExactSum = false;
    for (var zone = 0u; zone < ZONE_COUNT; zone = zone + 1u) {
      if (rowDistance(index, zone) <= radius) {
        let bits = locationWeights[locationWeightsOffset + zone];
        let magnitude = bits & 0x7fffffffu;
        if (magnitude > bitcast<u32>(0x1p127 / f32(ZONE_COUNT)) && magnitude < 0x7f800000u) {
          needsExactSum = true;
          break;
        }
        let value = bitcast<f32>(bits);
        weight = weight + value;
        absoluteWeight = absoluteWeight + abs(value);
      }
    }
    // Allow for accumulated rounding, the rounded comparison difference and subnormal flushing.
    // Halve the distance to the threshold and the bound so the difference cannot overflow.
    let roundingBound = f32(ZONE_COUNT) * (0x1p-22 * absoluteWeight + 0x1p-125);
    var meetsSize = weight >= size;
    if (needsExactSum || abs(0.5 * weight - 0.5 * size) <= 0.5 * roundingBound) {
      meetsSize = meetsExactSize(index, radius, sizeBits, meetsSize);
    }
    if (meetsSize && (best < 0.0 || radius < best)) {
      best = radius;
    }
  }
  radii[radiiOffset + index] = select(farthest, best, best >= 0.0);`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-kernel`,
        operation: OPERATION,
        variant: 'weights',
        invocationCount: matrixLength,
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'radii', view: radii, type: 'f32', access: 'read'},
          {name: 'kernelWeights', view: kernelWeights, type: 'f32', access: 'read_write'}
        ],
        declarations: `${distanceSource}
const ZONE_COUNT: u32 = ${zoneCount}u;
const RADIUS_MEMBERSHIP_MARGIN: f32 = 1.000001;`,
        body: /* wgsl */ `
  let zone = index / ZONE_COUNT;
  let neighbour = index % ZONE_COUNT;
  let distance = rowDistance(zone, neighbour);
  let radius = radii[radiiOffset + zone];
  let sigma = radius * parameters[parametersOffset + 1u];
  var weight = 0.0;
  // The radius is a distance the radii kernel computed in another pipeline. A compiler may round
  // the same expression differently there (fused multiply-add), so the zone that defines the
  // radius is admitted with a margin of a few rounding steps instead of an exact comparison.
  // The zone itself (and any coincident zone) has weight one before any division: a tiny
  // positive sigma can square to zero in float32 (NET-112). The other weights use the scaled
  // ratio distance / sigma, which overflows to infinity (weight 0) rather than dividing by zero;
  // sigma 0 with a positive distance is the Gaussian's narrow limit, weight 0.
  if (distance <= radius * RADIUS_MEMBERSHIP_MARGIN) {
    if (distance == 0.0) {
      weight = 1.0;
    } else if (sigma > 0.0) {
      let scaled = distance / sigma;
      weight = exp(-0.5 * scaled * scaled);
    }
  }
  kernelWeights[kernelWeightsOffset + index] = weight;`
      })
    );
    if (tiledPlan) {
      nodes.push(
        ...createTiledFlowSmoothingMeanNodes(graph, {
          id,
          operation: OPERATION,
          plan: tiledPlan,
          kernelWeights,
          matrix,
          smoothed: output.smoothed
        })
      );
    } else if (rowSmoothed) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-rows`,
          operation: OPERATION,
          variant: 'origins',
          invocationCount: matrixLength,
          bindings: [
            {name: 'kernelWeights', view: kernelWeights, type: 'f32', access: 'read'},
            {name: 'matrix', view: matrix, type: 'f32', access: 'read'},
            {name: 'rowSmoothed', view: rowSmoothed, type: 'f32', access: 'read_write'}
          ],
          declarations: `const ZONE_COUNT: u32 = ${zoneCount}u;`,
          body: getFlowWeightedMeanWGSL(
            'origin',
            'matrix[matrixOffset + neighbour * ZONE_COUNT + destination]',
            'rowSmoothed[rowSmoothedOffset + index]'
          )
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-columns`,
          operation: OPERATION,
          variant: 'destinations',
          invocationCount: matrixLength,
          bindings: [
            {name: 'kernelWeights', view: kernelWeights, type: 'f32', access: 'read'},
            {name: 'rowSmoothed', view: rowSmoothed, type: 'f32', access: 'read'},
            {name: 'smoothed', view: output.smoothed, type: 'f32', access: 'read_write'}
          ],
          declarations: `const ZONE_COUNT: u32 = ${zoneCount}u;`,
          body: getFlowWeightedMeanWGSL(
            'destination',
            'rowSmoothed[rowSmoothedOffset + origin * ZONE_COUNT + neighbour]',
            'smoothed[smoothedOffset + index]'
          )
        })
      );
    }
    const evidence = flows.kind === 'pairs' ? getSmoothingPairEvidence(flows) : [];
    const completeExpression =
      flows.kind === 'matrix'
        ? 'true'
        : [
            `count[countOffset] <= ${flows.originZoneIds.length}u`,
            ...evidence.flatMap(([name]) =>
              name === 'count'
                ? []
                : name === 'complete'
                  ? ['inputComplete[inputCompleteOffset] != 0u']
                  : [`${name}[${name}Offset] == 0u`]
            ),
            ...(flows.status &&
            !flows.status.candidateOverflow &&
            !flows.status.pairOverflow &&
            flows.status.completeness !== 'no-candidate-loss'
              ? ['false']
              : [])
          ].join(' && ');
    if (output.status || flows.kind === 'pairs')
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-completeness`,
          operation: OPERATION,
          variant: 'completeness',
          invocationCount: output.status ? 1 : matrixLength,
          bindings: [
            ...evidence.map(([name, view]) => ({
              name: name === 'complete' ? 'inputComplete' : name,
              view,
              type: 'u32' as const,
              access: 'read' as const
            })),
            ...(!output.status
              ? [
                  {
                    name: 'smoothed',
                    view: output.smoothed,
                    type: 'f32' as const,
                    access: 'read_write' as const
                  }
                ]
              : []),
            ...(output.status
              ? [
                  {
                    name: 'complete',
                    view: output.status.complete,
                    type: 'u32' as const,
                    access: 'read_write' as const
                  }
                ]
              : [])
          ],
          body: `let isComplete = ${completeExpression};
${output.status ? 'if (index == 0u) { complete[completeOffset] = select(0u, 1u, isComplete); }' : 'if (!isComplete) { var missingBits = 0x7fc00000u; smoothed[smoothedOffset + index] = bitcast<f32>(missingBits); }'}`
        })
      );
    return nodes;
  }
}

function getSmoothingPairEvidence(flows: Extract<GPUKernelFlowSmoothingFlows, {kind: 'pairs'}>) {
  if (flows.status)
    return (['count', 'overflow', 'candidateOverflow', 'pairOverflow', 'complete'] as const)
      .map(name => [name, flows.status?.[name]] as const)
      .filter(
        (entry): entry is readonly [(typeof entry)[0], GraphDataView<'uint32'>] =>
          entry[1] !== undefined
      );
  const count = flows.count;
  return count ? [['count', count] as const] : [];
}

function snapshotKernelFlowSmoothingProps(originalProps: GPUKernelFlowSmoothingProps) {
  const settings = captureConstructionFields(originalProps, [
    'id',
    'spatialContext',
    'positions',
    'locationWeights',
    'flows',
    'parameters',
    'output'
  ]);
  const {flows} = settings;
  // Use the captured tag for both branch selection and the stored discriminant.
  const discriminant: Readonly<{kind: 'matrix'}> | Readonly<{kind: 'pairs'}> =
    captureConstructionFields(flows, ['kind']);
  const flowSettings =
    discriminant.kind === 'matrix'
      ? {
          ...discriminant,
          ...captureConstructionFields(
            flows as Extract<GPUKernelFlowSmoothingFlows, {kind: 'matrix'}>,
            ['matrix']
          )
        }
      : {
          ...discriminant,
          ...captureConstructionFields(
            flows as Extract<GPUKernelFlowSmoothingFlows, {kind: 'pairs'}>,
            ['originZoneIds', 'destinationZoneIds', 'weights', 'count', 'completeness', 'status']
          )
        };
  const outputSettings = captureConstructionFields(settings.output, [
    'smoothed',
    'radii',
    'status'
  ]);
  return Object.freeze({
    ...settings,
    flows: Object.freeze({
      ...flowSettings,
      ...(flowSettings.kind === 'pairs' &&
      flowSettings.status &&
      typeof flowSettings.status === 'object'
        ? {
            status: captureConstructionFields(flowSettings.status, [
              'count',
              'overflow',
              'candidateOverflow',
              'pairOverflow',
              'complete',
              'completeness'
            ])
          }
        : {})
    }),
    output: Object.freeze({
      ...outputSettings,
      ...(outputSettings.status
        ? {
            status: captureWritableStatusFields(
              settings.id ?? 'kernel-flow-smoothing',
              outputSettings.status,
              ['complete']
            )
          }
        : {})
    })
  });
}
