// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureContributorProps,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getPairHistogramNodes, validatePairHistogramShape} from './pair-histogram';
import {
  getPairStatisticsInputNodes,
  getPairStatisticsWindowParameterNodes,
  PAIR_STATISTICS_FLOAT_WGSL,
  validatePairStatisticsInputs,
  validatePairStatisticsRowCount
} from './pair-statistics-grid';
import {GPU_RIPLEY_PARAMETER_LENGTH} from './ripley-parameters';

import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';

import {
  resolveGPUStudyWindow,
  type GPUStudyWindow
} from '../../analysis-core/contracts/study-window';

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {EXACT_GEOMETRY_WGSL} from '../../analysis-core/kernels/exact-geometry-wgsl';
import {
  getStudyWindowBinding,
  getStudyWindowWGSL,
  getStudyWindowWGSLOptions
} from '../../analysis-core/kernels/study-window-wgsl';

import {validatePairStatisticsBindings} from './pair-statistics-preflight';

import {RECTANGLE_ISOTROPIC_WEIGHT_WGSL} from './rectangle-isotropic-weight-wgsl';

const OPERATION = 'GPURipley';

/** Largest `radiusCount`. */
const MAXIMUM_RADIUS_COUNT = 256;

/** Accumulator channels per radius: border plus, border minus, border focus, raw pairs, isotropic. */
const CHANNEL_COUNT = 5;

/** Fixed-point scale of one isotropic weight, `2^17`: weights up to the cap stay below `2^24`. */
const ISOTROPIC_SCALE = 131072;

/** Largest isotropic edge-correction weight (smallest circle fraction is `1 / cap`). */
export const GPU_RIPLEY_WEIGHT_CAP = 100;

/** Caller-owned output views of {@link GPURipley}. */
export type GPURipleyOutput = {
  /** Caller-owned Ripley's K per radius, `radiusCount` rows. Quiet NaN where undefined. */
  k: GraphDataView<'float32'>;
  /** Optional caller-owned Besag's L, `sqrt(K / pi)`, per radius. */
  l?: GraphDataView<'float32'>;
  /** Optional caller-owned `L(r) - r` per radius (zero under complete spatial randomness). */
  lMinusR?: GraphDataView<'float32'>;
  /**
   * Optional caller-owned pair-correlation estimate per annulus,
   * `(K(r_b) - K(r_b-1)) / (pi (r_b^2 - r_b-1^2))` with `r_-1 = 0` and `K(0) = 0`.
   */
  pairCorrelation?: GraphDataView<'float32'>;
  /**
   * Optional caller-owned uncorrected count of ordered pairs `(i, j)` whose distance falls in
   * annulus `b`, `radiusCount` rows. Saturates at `2^32 - 1`.
   */
  pairCounts?: GraphDataView<'uint32'>;
  /** Optional caller-owned radii, `radiusCount` rows. */
  radii?: GraphDataView<'float32'>;
};

/**
 * Properties for {@link GPURipley}.
 *
 * Per-frame (no rebuild or recompile): the contents of `positions`, `mask` and `parameters`
 * (window bounds, maximum distance, edge-correction mode). Compile-time: the row count,
 * `gridSize`, `radiusCount` and which optional `output` views are present.
 */
export type GPURipleyProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'ripley'`. */
  id?: string;
  /**
   * Coordinate and metric descriptor of `positions`. Omitted means native planar coordinates.
   * Only planar contexts are supported: distances and areas are Euclidean, so a
   * `longitude-latitude` context throws at construction (project positions to a planar frame
   * first).
   * Measures both distance and window area, so neither local frame is exact: use an
   * azimuthal-equidistant frame for study areas small enough that its area distortion is
   * negligible, or a projected CRS.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Compile-time study window, default 'rectangle'. Polygon windows are prepared with
   * GPUStudyWindowPreparation from @luma-contributors/analysis/gpu-spatial-analysis and must be valid
   * (non-self-intersecting, non-overlapping polygons) in the same planar frame. Require
   * bounds: 'study-window' in polygon mode; that setting gives NaN statistics in rectangle mode.
   */
  studyWindow?: GPUStudyWindow;
  /** Packed planar points, one row per event. At least one and fewer than 2^24 rows. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Per-frame parameters: packed float32 view of at least `GPU_RIPLEY_PARAMETER_LENGTH` elements
   * written with `getGPURipleyParameterValues`. Invalid bounds or a non-positive maximum distance
   * exclude every row.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Maximum `[columns, rows]` of the neighbor-search cell lattice. Compile-time. Results never
   * depend on it, only speed.
   */
  gridSize: readonly [number, number];
  /**
   * Number of radii. Compile-time, an integer in `[1, 256]`. Radius `b` is
   * `maximumDistance * (b + 1) / radiusCount`.
   */
  radiusCount: number;
  /** Optional row selection: nonzero includes the row. */
  mask?: GraphDataView<'uint32'>;
  /** Caller-owned output views. */
  output: GPURipleyOutput;
};

/**
 * Ripley's K, Besag's L and the annulus pair-correlation function of a planar point pattern in a
 * rectangle or prepared polygon window (spatstat `Kest`, `Lest`, `pcf`), from one
 * deterministic pass over every ordered pair within the per-frame maximum distance.
 * This class publishes no overflow word. Internal pair accumulation uses 64-bit integers;
 * the optional uint32 `pairCounts` output saturates at `0xffffffff`.
 *
 * Definition, which the GPU result matches within the bounds below:
 * - The window is the per-frame bounds rectangle or prepared polygon with area `A`. Included rows
 *   have a nonzero mask (when given) and a finite position inside the window. `n` is the included row count.
 * - Each ordered pair `(i, j)`, `i != j`, with `d_ij <= maximumDistance` (f32 `sqrt(dx^2 + dy^2)`)
 *   falls in annulus `a = clamp(ceil(d / maximumDistance * radiusCount) - 1, 0, radiusCount - 1)`,
 *   so it counts toward `K(r_b)` exactly for `b >= a`.
 * - `'none'`: `K(r) = A / (n (n - 1)) * #{(i, j): d_ij <= r}`.
 * - `'border'` (reduced sample, spatstat `Kborder`): with `b_i` the distance from `i` to the
 *   window boundary, `K(r) = sum_i 1{b_i >= r} #{j != i: d_ij <= r} / (lambda * sum_i 1{b_i >= r})`
 *   with `lambda = n / A`, so `K(r) = A * numerator / (n * #{i: b_i >= r})`. This is spatstat's
 *   `Kest` border estimator (`lambda <- npts / areaW`, `denKb <- lambda * denom.count`;
 *   Baddeley, Rubak and Turner 2015, Spatial Point Patterns: Methodology and Applications with R,
 *   section 7.4). Earlier versions used `(n - 1) / A`, which is larger than `n / A` by the factor
 *   `n / (n - 1)` and made the border `K` smaller than spatstat's by `(n - 1) / n`; the border
 *   estimator therefore no longer equals `'none'` when no focus point is near the boundary.
 *   `K(r)` is NaN when no point is farther than `r` from the boundary.
 *   Implemented with per-focus difference arrays over radius indices in integer channels, with
 *   the prefix sums in the finishing kernel.
 * - `'isotropic'` (Ripley 1977): each pair is weighted `e_ij = 1 / f` where `f` is the fraction of
 *   the circle centered at `i` with radius `d_ij` that lies inside the window, computed exactly
 *   for polygons by an oriented-edge fan sum, and for a rectangle from the arcs cut off by each
 *   side, minus the overlap of arcs of adjacent sides (the corner is inside the circle). `f` is floored at `1 / GPU_RIPLEY_WEIGHT_CAP` (cap 100, the
 *   `maxweight = 100` default of spatstat.explore `edge.Ripley`), so `e_ij <= 100`.
 *   `K(r) = A / (n (n - 1)) * sum_{d_ij <= r} e_ij`. The arc formula is exact for a center inside
 *   the rectangle at every radius, not only up to half the shorter side: the arcs cut off by two
 *   opposite sides can never overlap (each spans less than a half circle), so only adjacent sides
 *   need the overlap term (checked against brute-force circle sampling to 1e-5 at radii up to 25
 *   times a 12 x 7 window's half side). The estimator is unbiased in expectation at any radius; the
 *   practical limits are variance, which grows as the fraction `f` shrinks, and the weight cap,
 *   which biases `K` low once `f < 1 / 100`. spatstat's default `rmax` is therefore 0.25 of the
 *   shorter side; keep `maximumDistance` well below the window size.
 * - `L(r) = sqrt(K(r) / pi)`, `L(r) - r`, and the pair correlation per annulus from differences
 *   of `K` (a noisy, unsmoothed estimator; spatstat's `pcf` smooths with a kernel).
 * - Undefined results (`n < 2`, an empty border set, zero window area) are quiet NaN.
 *
 * Determinism and precision: internal pair counts are exact 64-bit integer sums. The optional
 * uint32 `pairCounts` is exact only up to `0xffffffff` per annulus and saturates above that limit.
 * The `'none'` and `'border'` estimators use the internal counts, giving `K` exactly up to f32
 * rounding of the final division.
 * Isotropic weights are accumulated as `round(e * 2^17)`, an error of at most `2^-18` per pair
 * plus the f32 error of the weight itself. Results are bitwise reproducible.
 *
 * Monte Carlo CSR envelopes are provided by {@link GPURipleyEnvelope}; cross-type K is not
 * implemented. Inhomogeneous K is provided by `GPUInhomogeneousPointPattern`. Polygon windows support holes and disjoint components.
 */
export class GPURipley implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPURipleyProps;
  /** Resolved spatial context (native planar unless the props say otherwise). */
  readonly spatialContext: GPUSpatialContext;
  /** Resolved compile-time rectangle or polygon window. */
  readonly studyWindow: GPUStudyWindow;

  constructor(inputProps: GPURipleyProps) {
    const {id, props} = captureContributorProps(inputProps, 'ripley', {
      spatialContext: snapshotConstructionSpatialContext,
      studyWindow: true,
      positions: true,
      parameters: true,
      gridSize: values => Object.freeze([...values] as const),
      radiusCount: true,
      mask: true,
      output: {
        k: true,
        l: true,
        lMinusR: true,
        pairCorrelation: true,
        pairCounts: true,
        radii: true
      }
    });
    this.id = id;
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext);
    this.studyWindow = resolveGPUStudyWindow(id, props.studyWindow, this.spatialContext);
    validatePairStatisticsInputs(id, {...props, parameterLength: GPU_RIPLEY_PARAMETER_LENGTH});
    const {radiusCount, output} = props;
    validateCapacity(id, 'radiusCount', radiusCount, 1, MAXIMUM_RADIUS_COUNT);
    validatePairHistogramShape(id, radiusCount, CHANNEL_COUNT);
    for (const [name, view] of [
      ['output.k', output.k],
      ['output.l', output.l],
      ['output.lMinusR', output.lMinusR],
      ['output.pairCorrelation', output.pairCorrelation],
      ['output.radii', output.radii]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} ${name}`);
        validateRequirement(
          id,
          view.length >= radiusCount,
          `${name} length ${view.length} must be at least radiusCount (${radiusCount})`
        );
      }
    }
    if (output.pairCounts) {
      validateAnalysisIndexView(output.pairCounts, `${id} output.pairCounts`);
      validateRequirement(
        id,
        output.pairCounts.length >= radiusCount,
        `output.pairCounts length ${output.pairCounts.length} must be at least radiusCount (${radiusCount})`
      );
    }
    validateDisjointWritableViews(id, output);
    validateGraphOutputsDisjointFromInputs(
      id,
      [output.k, output.l, output.lMinusR, output.pairCorrelation, output.pairCounts, output.radii],
      [props.positions, props.parameters, props.mask]
    );
  }

  /** Returns the Ripley nodes in dependency order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, parameters: callerParameters, gridSize, radiusCount, output} = props;
    validatePairStatisticsRowCount(id, graph.device, positions.length);
    validateGraphViewsBelongToGraph(id, graph, [
      positions,
      callerParameters,
      props.mask,
      output.k,
      output.l,
      output.lMinusR,
      output.pairCorrelation,
      output.pairCounts,
      output.radii
    ]);
    // Window lookup uses graph identity only, independent of the graph's per-frame parameter type.
    const studyWindow =
      this.studyWindow === 'rectangle'
        ? undefined
        : this.studyWindow.getViews(graph as unknown as GPUCommandGraph<unknown>);
    if (studyWindow) {
      validateGraphViewsBelongToGraph(id, graph, [
        studyWindow.edges,
        studyWindow.summary,
        studyWindow.slabs.params,
        studyWindow.slabs.slabOffsets,
        studyWindow.slabs.slabEntries,
        studyWindow.sampleCells,
        studyWindow.sampleCellCount,
        studyWindow.packed
      ]);
    }
    validatePairStatisticsBindings(graph, id, {
      rows: positions.length,
      gridSize,
      slots: radiusCount,
      channels: CHANNEL_COUNT,
      views: {
        positions,
        mask: props.mask,
        parameters: callerParameters,
        window: studyWindow?.packed,
        k: output.k,
        l: output.l,
        lMinusR: output.lMinusR,
        pairCorrelation: output.pairCorrelation,
        pairCounts: output.pairCounts,
        radii: output.radii
      }
    });
    const windowParameters = studyWindow
      ? getPairStatisticsWindowParameterNodes(graph, {
          id,
          operation: OPERATION,
          parameters: callerParameters,
          parameterLength: callerParameters.length,
          window: studyWindow
        })
      : undefined;
    const parameters = windowParameters?.parameters ?? callerParameters;
    const inputs = getPairStatisticsInputNodes<Parameters>(graph, {
      id,
      operation: OPERATION,
      positions,
      parameters,
      gridSize,
      mask: props.mask,
      studyWindow
    });
    const nodes = [...(windowParameters?.nodes ?? []), ...inputs.nodes];
    const constantsWGSL = /* wgsl */ `
const RADIUS_COUNT: u32 = ${radiusCount}u;
const ISOTROPIC_SCALE: f32 = ${ISOTROPIC_SCALE}.0;
const WEIGHT_CAP: f32 = ${GPU_RIPLEY_WEIGHT_CAP}.0;
// The raw per-annulus pair counts feed K only for the uncorrected estimator, so the other modes
// tally them only when the caller asked for pairCounts.
const RAW_PAIRS: bool = ${Boolean(output.pairCounts)};
const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;
`;
    const windowWGSL = studyWindow
      ? `${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${getStudyWindowWGSL(getStudyWindowWGSLOptions(studyWindow))}`
      : '';
    const histogram = getPairHistogramNodes<Parameters>(graph, {
      id: `${id}-histogram`,
      operation: OPERATION,
      positions,
      parameters,
      gridSize,
      sortedRows: inputs.sortedRows,
      cellOffsets: inputs.cellOffsets,
      slotCount: radiusCount,
      channelCount: CHANNEL_COUNT,
      pairOrder: 'ordered',
      extraBindings: studyWindow ? [getStudyWindowBinding(studyWindow)] : undefined,
      declarations: /* wgsl */ `${constantsWGSL}${windowWGSL}${RECTANGLE_ISOTROPIC_WEIGHT_WGSL}`,
      focusPrologue: `let mode = u32(readParameter(5u) + 0.5);
    ${
      studyWindow
        ? `var boundaryDistance = lattice.maximumDistance;
    if (mode == 1u || mode == 2u) {
      boundaryDistance = getStudyWindowBoundaryDistance(vec2f(x, y), lattice.maximumDistance);
    }`
        : `let left = x - lattice.minimumX;
    let bottom = y - lattice.minimumY;
    let right = lattice.maximumX - x;
    let top = lattice.maximumY - y;`
    }
    var borderCount = 0u;
    // Border estimator: pairs of this focus below its border count, tallied in a register and
    // added once per focus instead of once per pair (integer sums, so the result is identical).
    var borderPairs = 0u;
    if (mode == 1u) {
      let borderDistance = ${studyWindow ? 'min(boundaryDistance, lattice.maximumDistance)' : 'min(min(left, right), min(bottom, top))'};
      borderCount = min(u32(floor(borderDistance / lattice.maximumDistance * f32(RADIUS_COUNT))), RADIUS_COUNT);
    }`,
      pairAction: `let scaled = pairDistance / lattice.maximumDistance * f32(RADIUS_COUNT);
            let annulus = min(u32(max(ceil(scaled) - 1.0, 0.0)), RADIUS_COUNT - 1u);
            if (RAW_PAIRS || mode == 0u) {
              accumulate(annulus, 3u, 1u);
            }
            if (mode == 1u) {
              if (annulus < borderCount) {
                accumulate(annulus, 0u, 1u);
                borderPairs++;
              }
            } else if (mode == 2u) {
              ${
                studyWindow
                  ? `var weight = 1.0;
              if (boundaryDistance < pairDistance) {
                weight = 1.0 / max(getStudyWindowCircleFraction(vec2f(x, y), pairDistance), 1.0 / WEIGHT_CAP);
              }
              accumulate(annulus, 4u, quantizePairAmount(weight * ISOTROPIC_SCALE));`
                  : 'accumulate(annulus, 4u, quantizePairAmount(getIsotropicWeight(left, bottom, right, top, pairDistance) * ISOTROPIC_SCALE));'
              }
            }`,
      focusEpilogue: `if (mode == 1u) {
      accumulate(borderCount, 1u, borderPairs);
      accumulate(borderCount, 2u, 1u);
    }`
    });
    nodes.push(...histogram.nodes);

    const finishBindings: WGSLKernelBinding[] = [
      ...(studyWindow ? [getStudyWindowBinding(studyWindow)] : []),
      {name: 'accumulators', view: histogram.accumulators, type: 'u32', access: 'read'},
      {name: 'cellOffsets', view: inputs.cellOffsets, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'k', view: output.k, type: 'f32', access: 'read_write'}
    ];
    if (output.pairCounts) {
      finishBindings.push({
        name: 'pairCounts',
        view: output.pairCounts,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finish`,
        operation: OPERATION,
        variant: 'finish',
        bindings: finishBindings,
        invocationCount: radiusCount,
        declarations: /* wgsl */ `${PAIR_STATISTICS_FLOAT_WGSL}${windowWGSL}
${constantsWGSL}
const CELL_COUNT: u32 = ${gridSize[0] * gridSize[1]}u;

fn readAccumulator(slot: u32, channel: u32) -> vec2<u32> {
  let word = (slot * ${CHANNEL_COUNT}u + channel) * 2u;
  return vec2<u32>(accumulators[accumulatorsOffset + word], accumulators[accumulatorsOffset + word + 1u]);
}

fn add64(first: vec2<u32>, second: vec2<u32>) -> vec2<u32> {
  let low = first.x + second.x;
  return vec2<u32>(low, first.y + second.y + select(0u, 1u, low < first.x));
}

fn subtract64(first: vec2<u32>, second: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(first.x - second.x, first.y - second.y - select(0u, 1u, first.x < second.x));
}

fn toFloat64(value: vec2<u32>) -> f32 {
  return f32(value.y) * 4294967296.0 + f32(value.x);
}

// Exact 64-bit prefix sum of one channel over slots [0, last].
fn getPrefix(channel: u32, last: u32) -> vec2<u32> {
  var sum = vec2<u32>(0u, 0u);
  for (var slot = 0u; slot <= last; slot++) {
    sum = add64(sum, readAccumulator(slot, channel));
  }
  return sum;
}`,
        body: `let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let area = ${
    studyWindow
      ? 'studyWindowSummaryValue(4u)'
      : `(parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u])`
  };
  let mode = u32(parameters[parametersOffset + 5u] + 0.5);
  var kValue = getQuietNaN(index);
  if (n >= 2.0 && isFiniteValue(area) && area > 0.0) {
    if (mode == 1u) {
      let numerator = subtract64(getPrefix(0u, index), getPrefix(1u, index));
      let borderCount = n - toFloat64(getPrefix(2u, index));
      if (borderCount >= 1.0) {
        // spatstat Kest border: lambda = n / A.
        kValue = area * toFloat64(numerator) / (n * borderCount);
      }
    } else if (mode == 2u) {
      kValue = area / (n * (n - 1.0)) * (toFloat64(getPrefix(4u, index)) / ISOTROPIC_SCALE);
    } else {
      kValue = area / (n * (n - 1.0)) * toFloat64(getPrefix(3u, index));
    }
  }
  k[kOffset + index] = kValue;
  ${
    output.pairCounts
      ? `let annulusCount = readAccumulator(index, 3u);
  pairCounts[pairCountsOffset + index] = select(annulusCount.x, 0xffffffffu, annulusCount.y != 0u);`
      : ''
  }`
      })
    );

    const deriveBindings: WGSLKernelBinding[] = [
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'k', view: output.k, type: 'f32', access: 'read'}
    ];
    for (const [name, view] of [
      ['l', output.l],
      ['lMinusR', output.lMinusR],
      ['pairCorrelation', output.pairCorrelation],
      ['radii', output.radii]
    ] as const) {
      if (view) {
        deriveBindings.push({name, view, type: 'f32', access: 'read_write'});
      }
    }
    if (deriveBindings.length > 2) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-derive`,
          operation: OPERATION,
          variant: 'derive',
          bindings: deriveBindings,
          invocationCount: radiusCount,
          declarations: /* wgsl */ `${PAIR_STATISTICS_FLOAT_WGSL}
${constantsWGSL}`,
          body: `let nan = getQuietNaN(index);
  let maximumDistance = parameters[parametersOffset + 4u];
  let radius = maximumDistance * f32(index + 1u) / f32(RADIUS_COUNT);
  let kValue = k[kOffset + index];
  let finite = isFiniteValue(kValue);
  let lValue = select(nan, sqrt(max(kValue, 0.0) / PI), finite);
  ${output.l ? 'l[lOffset + index] = lValue;' : ''}
  ${output.lMinusR ? 'lMinusR[lMinusROffset + index] = select(nan, lValue - radius, finite);' : ''}
  ${output.radii ? 'radii[radiiOffset + index] = radius;' : ''}
  ${
    output.pairCorrelation
      ? `var previousK = 0.0;
  var previousFinite = true;
  if (index > 0u) {
    previousK = k[kOffset + index - 1u];
    previousFinite = isFiniteValue(previousK);
  }
  let previousRadius = maximumDistance * f32(index) / f32(RADIUS_COUNT);
  let annulusArea = PI * (radius - previousRadius) * (radius + previousRadius);
  pairCorrelation[pairCorrelationOffset + index] =
    select(nan, (kValue - previousK) / annulusArea, finite && previousFinite);`
      : ''
  }`
        })
      );
    }
    return nodes;
  }
}
