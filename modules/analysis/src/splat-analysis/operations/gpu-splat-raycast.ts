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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCandidateStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatDepthStatistic} from './gpu-splat-depth';
import {
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA
} from './splat-limits';
import type {GPUSplatRayGridPort} from './splat-ray-grid-port';
import {
  getSplatRayWalkNodes,
  prepareSplatRayWalk,
  SPLAT_RAY_MAXIMUM_DISTANCE,
  type SplatRayWalkDispatch,
  type SplatRayWalkPlan
} from './splat-ray-walk-nodes';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

export {
  GPU_SPLAT_DEFAULT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_DEFAULT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_DEFAULT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS
} from './splat-ray-walk-nodes';

const IDENTIFIER = 'gpu-splat-raycast';
const STATUS_FIELDS = ['candidateOverflow'] as const;
const OUTPUT_NAMES = [
  'transmittances',
  'opacities',
  'hitDistances',
  'hitRows',
  'hitPositions',
  'hitNormals',
  'densityIntegrals',
  'rowStatus'
] as const satisfies readonly (keyof GPUSplatRaycastOutput)[];
const OUTPUT_FORMATS = {
  transmittances: 'float32',
  opacities: 'float32',
  hitDistances: 'float32',
  hitRows: 'uint32',
  hitPositions: 'float32x3',
  hitNormals: 'float32x3',
  densityIntegrals: 'float32',
  rowStatus: 'uint32'
} as const satisfies Record<(typeof OUTPUT_NAMES)[number], string>;

/** Number of float32 words in a raycast settings view. */
export const GPU_SPLAT_RAYCAST_PARAMETER_LENGTH = 5;

/** Bits in each ray's status word. Multiple bits may be set. */
export const GPU_SPLAT_RAYCAST_STATUS = Object.freeze({
  /** A ray or its segment contained nonfinite, zero-direction, or reversed interval data. */
  INVALID_RAY: 1,
  /** A usable nonzero-length ray segment did not intersect the ray grid. */
  MISSED_GRID: 2,
  /**
   * The requested ordered hit is missing. With no hit columns, the full segment has no
   * positive response or falls short of the selected opacity threshold.
   */
  NO_HIT: 4,
  /** Grid or numerical loss, malformed grid settings/lists, or an exceeded walk cap. */
  TRUNCATED: 8,
  /** Finite identical endpoints. Transmittance is one and opacity and density are zero. */
  ZERO_LENGTH: 16
});

/** Per-frame settings for a batch of rays. */
export type GPUSplatRaycastSettings = {
  /** Smallest accepted response alpha in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest opacity needed for a hit, in [0, 1]. Defaults to 1 / 255. */
  minimumOpacity?: number;
  /** First-surface accumulated opacity threshold in [0, 1]. Defaults to 0.5. */
  firstSurfaceOpacity?: number;
  /** Inclusive minimum distance in scene units. Defaults to zero. Used without a segment view. */
  tMin?: number;
  /** Inclusive maximum distance. Defaults to the largest finite float32. Used without a segment view. */
  tMax?: number;
};

/** Packs `[minimumAlpha, minimumOpacity, firstSurfaceOpacity, tMin, tMax]` for a float32 parameter view. */
export function getGPUSplatRaycastParameterValues(
  settings: GPUSplatRaycastSettings = {}
): Float32Array {
  return packRaycastSettings(IDENTIFIER, settings);
}

function packRaycastSettings(id: string, settings: GPUSplatRaycastSettings): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumOpacity = settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const firstSurfaceOpacity =
    settings.firstSurfaceOpacity ?? GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY;
  const tMin = settings.tMin ?? 0;
  const tMax = settings.tMax ?? SPLAT_RAY_MAXIMUM_DISTANCE;
  for (const [name, value] of Object.entries({minimumAlpha, minimumOpacity, firstSurfaceOpacity})) {
    validateFiniteNumber(id, name, value);
    validateRequirement(id, value >= 0 && value <= 1, `${name} must be in [0, 1]`);
  }
  validateFiniteNumber(id, 'tMin', tMin);
  validateFiniteNumber(id, 'tMax', tMax);
  validateRequirement(
    id,
    Math.fround(tMin) <= Math.fround(tMax),
    'tMin must be at most tMax in float32'
  );
  return new Float32Array([minimumAlpha, minimumOpacity, firstSurfaceOpacity, tMin, tMax]);
}

/** Caller-owned packed ray results and optional scalar status. Supply at least one view. */
export type GPUSplatRaycastOutput = {
  /** Product of all eligible response complements in the walked segment. */
  transmittances?: GraphDataView<'float32'>;
  /** One minus segment transmittance. */
  opacities?: GraphDataView<'float32'>;
  /** Selected hit distance in scene units, or NaN for an absent hit. */
  hitDistances?: GraphDataView<'float32'>;
  /** Selected scene row, or 0xffffffff. Expected mode returns the maximum-weight row. */
  hitRows?: GraphDataView<'uint32'>;
  /** Scene point `origin + distance * direction`, or NaN in all components for an absent hit. */
  hitPositions?: GraphDataView<'float32x3'>;
  /** Selected row's shortest axis facing the ray origin, or NaN in all components. */
  hitNormals?: GraphDataView<'float32x3'>;
  /** Opacity-weighted Gaussian line integral in scene length units. */
  densityIntegrals?: GraphDataView<'float32'>;
  /** Per-ray bitwise combination of {@link GPU_SPLAT_RAYCAST_STATUS}. Rewritten on every run. */
  rowStatus?: GraphDataView<'uint32'>;
  /** Optional one-row candidate loss flag, rewritten even for empty batches. */
  status?: Pick<GPUCandidateStatusPort, (typeof STATUS_FIELDS)[number]>;
};

/** Batch shape, scene, ray inputs, per-frame settings and output destinations. */
export type GPUSplatRaycastProps = GPUSplatRaycastSettings & {
  /** Optional contributor and graph node ID prefix. */
  id?: string;
  /** Local planar Cartesian scene context. */
  spatialContext?: GPUSpatialContext;
  /** Packed Gaussian scene columns matching the ray grid. */
  scene: GPUSplatScene;
  /** Grid lists and supplied status over the same scene. Update the grid when geometry changes. */
  rayGrid: GPUSplatRayGridPort;
  /** Packed origins in scene units. */
  origins: GraphDataView<'float32x3'>;
  /** Compile-time hit definition. Defaults to expected. */
  hitMode?: GPUSplatDepthStatistic;
  /** Per-frame settings view. Overrides literal settings when supplied. */
  parameters?: GraphDataView<'float32'>;
  /** Compile-time maximum number of visited cells per response or density walk. Defaults to 1024. */
  maximumRayCells?: number;
  /** Compile-time list prefix bound per cell. Defaults to 256. */
  maximumCellSplats?: number;
  /** Compile-time maximum retained responses per cell for ordered hits. Defaults to 32. */
  maximumCellResponses?: number;
  /** Each requested destination must have its own buffer, disjoint from all inputs. */
  output: GPUSplatRaycastOutput;
} & (
    | {
        /** Supply origins and directions. This is the default form. */
        rayForm?: 'origin-direction';
        /** Packed finite directions, normalized in the kernel. */
        directions: GraphDataView<'float32x3'>;
        /** Packed inclusive distance pairs. Overrides scalar tMin and tMax. */
        segments?: GraphDataView<'float32x2'>;
        targets?: never;
      }
    | {
        /** Supply origins and segment endpoints. */
        rayForm: 'segment-endpoints';
        /** Packed targets in scene units. */
        targets: GraphDataView<'float32x3'>;
        directions?: never;
        segments?: never;
      }
  );

/**
 * Queries a batch of finite ray segments in a local Cartesian Gaussian scene, in float32.
 * With inverse covariance P and unit direction d, the maximum lies at
 * `t* = dᵀP(centre - origin) / (dᵀPd)`. The response is
 * `alpha = min(0.99, opacity * exp(-m²/2))` for the squared Mahalanobis distance m² at
 * that point. Eligible maxima lie in the half-open grid and the inclusive segment, within
 * the support cutoff, and reach minimumAlpha. The cap is decimal 0.99, including when an
 * opacity threshold has that float32 encoding. A finite list cannot reach an opacity
 * threshold of one. Segment transmittance is the product of all eligible complements and
 * opacity is one minus that product. Density sums the original-segment line integral per row:
 * `opacity * exp(-m²/2) * sqrt(pi/(2a)) * (erf((tMax-t*)*sqrt(a/2)) - erf((tMin-t*)*sqrt(a/2)))`,
 * with `a = dᵀPd`. Density searches the entire line through the supplied grid for rows
 * within the Mahalanobis support cutoff. Its candidate search includes rows before or after
 * the segment. Cover the relevant support boxes with the grid. Density uses the linear
 * input opacity without the response cap or the minimumAlpha filter.
 *
 * Hit modes composite nearest first (ties by row) with weight `T * alpha`, stopping below
 * T = 1e-4. Expected distance is the weighted mean (its row and normal come from the
 * maximum-weight response). Median and first surface select the first response to reach 50%
 * and firstSurfaceOpacity, respectively. Maximum weight selects the largest weight. Ties
 * in weights keep the first response. Both thresholds use inclusive two-word complement
 * comparisons. NO_HIT describes the selected ordered hit when any hit column is requested.
 * Without hit columns it tests full-segment opacity and the mode's threshold without sorting.
 * For the corresponding GPUSplatDepth settings, use firstSurfaceOpacity 0.5 and
 * minimumOpacity 1/255. In a zero-low-pass orthographic frame, projected alpha
 * equals ray alpha for rows eligible in both walks. The frame
 * tests alpha throughout each listed tile, while the ray also tests Mahalanobis support.
 * Frame ordering uses centre depth, while ray ordering uses the peak's distance.
 *
 * Per-frame: scene and rayGrid view contents, origins, directions, segments, targets,
 * parameters, their threshold and distance words, and all output view contents.
 * Constructor settings are uploaded to graph-owned parameter storage when parameters are omitted.
 * Compile-time: id, spatialContext, scene and grid shapes and view identities, rayForm,
 * hitMode, batch size, requested views, maximumRayCells, maximumCellSplats and
 * maximumCellResponses. Packed columns only. Use local coordinates near the origin
 * (apply GPUSplatTransform first to rebase distant scenes).
 *
 * GPU_SPLAT_MAXIMUM_RAY_CELLS (24576) bounds each response or density walk up to the
 * sum of grid axis limits.
 * GPU_SPLAT_MAXIMUM_CELL_SPLATS (4096) bounds the ascending-row list prefix inspected per
 * cell. GPU_SPLAT_MAXIMUM_CELL_RESPONSES (128) bounds ordered per-thread scratch; over
 * capacity, hits retain the nearest responses with ties by row. GPU_SPLAT_MAXIMUM_RAY_COUNT
 * and GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS (2097152 each) bound packed batch and scene storage.
 * The grid port limits each axis to 8192 cells and the product to 33554432 cells; packed
 * views and scratch must also fit the device's storage-binding budget.
 *
 * Masked and invalid scene rows contribute nothing. A producer's optional grid invalidCount
 * describes excluded scene rows. Grid pair overflow, candidate overflow, unresolved rows and
 * an incomplete grid certificate all propagate as candidate loss. Unsupported loss and
 * certificate fields are rejected at construction. The rowStatus view reports invalid ray, grid
 * miss, no hit, truncation and zero-length endpoints using GPU_SPLAT_RAYCAST_STATUS.
 * The optional output.status.candidateOverflow scalar is rewritten even for zero rays. When either loss
 * destination is supplied, truncated rays publish partial results; without either, they
 * publish NaN outputs and the missing row sentinel. Unusable rays have neutral opacity,
 * zero density and no hit. Subnormal grid cells, subnormal splat scales, and unresolved
 * numerical work beyond the traversal or density range signal truncation. A segment that
 * misses the grid may still have density from
 * support discovered elsewhere along its line.
 *
 * General projected peak distances within a relative 2^-43 can tie in ordering and at
 * segment endpoints. On an oblique ray, a peak within projection uncertainty of an outer
 * face can be classified on the wrong side unless the walk can resolve it from the centre.
 * For a general ray and a cutoff equal to the encoded row opacity,
 * a tiny off-centre falloff can round away in the minimumAlpha test.
 * Hit positions normally use the published distance. Rebase distant rays when cancellation
 * would erase a significant offset from that distance. An axial hit on a sphere keeps its
 * distance residual if rounding would put the position beyond the sphere's axial support.
 * Normalized direction components below 2^-126 in magnitude are treated as parallel during
 * grid traversal. Use directions whose components that cross grid planes remain normal.
 * Very distant Gaussian tails may round to zero before the density integral is multiplied
 * by the scene scale. Ordered visit weights below 2^-103 can round to zero when recovered
 * from their complements.
 *
 * This is a volumetric maximum-response model without triangle intersection, rendering,
 * scene reprojection, or infinite Gaussian tails from rows outside the grid or support walk.
 */
export class GPUSplatRaycast implements GPUCommandNodeProducer {
  /** Contributor and graph node ID prefix. */
  readonly id: string;
  /** Resolved local planar scene context. */
  readonly spatialContext: GPUSpatialContext;
  /** Exact command node count for this batch and output shape. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatRayWalkPlan;

  /** Validates and snapshots the ray, scene, grid and output layout. */
  constructor(props: GPUSplatRaycastProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'scene',
      'rayGrid',
      'rayForm',
      'origins',
      'directions',
      'segments',
      'targets',
      'hitMode',
      'parameters',
      'minimumAlpha',
      'minimumOpacity',
      'firstSurfaceOpacity',
      'tMin',
      'tMax',
      'maximumRayCells',
      'maximumCellSplats',
      'maximumCellResponses',
      'output'
    ]);
    const {parameters, origins, directions, segments, targets} = captured;
    const id = captured.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    const rayForm = captured.rayForm ?? 'origin-direction';
    validateRequirement(
      id,
      rayForm === 'origin-direction' || rayForm === 'segment-endpoints',
      "rayForm must be 'origin-direction' or 'segment-endpoints'"
    );
    const setting = (word: number) => ({parameterIndex: word});
    let dispatch: SplatRayWalkDispatch;
    if (rayForm === 'segment-endpoints') {
      validateRequirement(id, targets != null, 'targets must be given in segment-endpoints form');
      validateRequirement(
        id,
        directions === undefined && segments === undefined,
        'directions and segments are only supported in origin-direction form'
      );
      dispatch = {kind: 'views', origins, targets};
    } else {
      validateRequirement(
        id,
        directions != null,
        'directions must be given in origin-direction form'
      );
      validateRequirement(
        id,
        targets === undefined,
        'targets is only supported in segment-endpoints form'
      );
      dispatch = {
        kind: 'views',
        origins,
        directions,
        segments,
        tMin: setting(3),
        tMax: setting(4)
      };
    }
    const hitMode = captured.hitMode ?? 'expected';
    validateRequirement(
      id,
      ['expected', 'median', 'first-surface', 'maximum-weight'].includes(hitMode),
      "hitMode must be 'expected', 'median', 'first-surface' or 'maximum-weight'"
    );
    validateRequirement(id, captured.output != null, 'output must be given');
    validateRequirement(id, !('candidateOverflow' in props), 'use output.status.candidateOverflow');
    const suppliedStatus = captured.output.status;
    if (suppliedStatus !== undefined)
      validateSplatWritableStatus(id, suppliedStatus, STATUS_FIELDS);
    const candidateOverflow = suppliedStatus
      ? captureConstructionFields(suppliedStatus, STATUS_FIELDS).candidateOverflow
      : undefined;
    const outputs: Record<
      string,
      NonNullable<GPUSplatRaycastOutput[keyof typeof OUTPUT_FORMATS]>
    > = {};
    const output = captureConstructionFields(captured.output, OUTPUT_NAMES);
    for (const name of OUTPUT_NAMES) {
      const view = output[name];
      if (view === undefined) continue;
      validateSinglePackedView(view, [OUTPUT_FORMATS[name]], `${id} output.${name}`);
      outputs[name] = view;
    }
    validateRequirement(
      id,
      Object.keys(outputs).length > 0 || candidateOverflow !== undefined,
      'output must include at least one destination'
    );
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_RAYCAST_PARAMETER_LENGTH);
    }
    const values = parameters
      ? undefined
      : packRaycastSettings(id, {
          ...captured,
          tMin: segments || targets ? undefined : captured.tMin,
          tMax: segments || targets ? undefined : captured.tMax
        });
    const ordered = Boolean(
      output.hitDistances || output.hitRows || output.hitPositions || output.hitNormals
    );
    this.plan = prepareSplatRayWalk({
      id,
      operation: 'GPUSplatRaycast',
      scene: captured.scene,
      rayGrid: captured.rayGrid,
      dispatch,
      walk: ordered ? 'ordered' : 'unordered',
      includeSegmentTransmittance: Boolean(output.transmittances),
      includeSegmentOpacity: Boolean(output.opacities),
      integrateDensity: Boolean(output.densityIntegrals),
      responses:
        ordered ||
        Boolean(output.transmittances || output.opacities || output.rowStatus) ||
        (candidateOverflow !== undefined && !output.densityIntegrals),
      parameters,
      parameterValues: values,
      minimumAlpha: setting(0),
      maximumRayCells: captured.maximumRayCells,
      maximumCellSplats: captured.maximumCellSplats,
      maximumCellResponses: captured.maximumCellResponses,
      outputs,
      candidateOverflow,
      ...getRaycastHooks(output, hitMode, ordered, Boolean(candidateOverflow))
    });
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Adds replayable GPU packing, traversal and publication nodes to the graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSplatRayWalkNodes(graph, this.plan);
  }
}

function getRaycastHooks(
  output: GPUSplatRaycastOutput,
  hitMode: GPUSplatDepthStatistic,
  ordered: boolean,
  aggregateLoss: boolean
) {
  const needDistance = Boolean(output.hitDistances || output.hitPositions);
  const needsSelectedDistance = needDistance || Boolean(output.hitNormals);
  const meanDistance = hitMode === 'expected' && needDistance;
  const needStatus = Boolean(output.rowStatus);
  const filterResults = !needStatus && !aggregateLoss;
  const maximumWeight = hitMode === 'maximum-weight' || hitMode === 'expected';
  const hitThreshold =
    hitMode === 'median' ? '0.5' : hitMode === 'first-surface' ? 'readParameters(2u)' : '0.0';
  const recordDistance = [
    needsSelectedDistance ? 'selectedDistance = t;' : '',
    output.hitPositions ? 'selectedDistanceResidual = responsePeak.y;' : ''
  ].join(' ');
  const selectHit = maximumWeight
    ? `if (rayLess(bestWeight, preciseWeight)) { bestWeight = preciseWeight; hitRow = row; ${recordDistance} }`
    : `if (hitRow == 0xffffffffu && rayLess(vec2f(0.0), preciseWeight) &&
      rayReachesOpacity(transparencyAfterResponse, ${hitThreshold})) {
    hitRow = row;
    ${recordDistance}
  }`;
  const statusCodes = GPU_SPLAT_RAYCAST_STATUS;
  return {
    initialize: ordered
      ? [
          'var hitRow = 0xffffffffu;',
          needsSelectedDistance ? 'var selectedDistance = 0.0;' : '',
          output.hitPositions ? 'var selectedDistanceResidual = 0.0;' : '',
          maximumWeight ? 'var bestWeight = vec2f(0.0);' : '',
          meanDistance ? 'var weightedDistance = 0.0; var weightSum = 0.0;' : ''
        ].join('\n')
      : '',
    visit: ordered
      ? [
          meanDistance ? 'weightedDistance += weight * t; weightSum += weight;' : '',
          selectHit
        ].join('\n')
      : '',
    finish: /* wgsl */ `
${ordered ? `let hasHit: bool = hitRow != 0xffffffffu && rayReachesOpacity(remainingTransparency, readParameters(1u));` : ''}
${filterResults ? 'let publishResults = !truncated;' : 'let publishResults = true;'}
var rayMissingWord = 0x7fc00000u;
let rayMissing = bitcast<f32>(rayMissingWord);
${output.transmittances ? 'writeTransmittances(index, select(rayMissing, segmentTransmittance, publishResults));' : ''}
${output.opacities ? 'writeOpacities(index, select(rayMissing, segmentOpacity, publishResults));' : ''}
${output.densityIntegrals ? 'writeDensityIntegrals(index, select(rayMissing, densityIntegral, publishResults));' : ''}
${
  needDistance
    ? `
var hitDistance = ${meanDistance ? 'rayMissing' : 'selectedDistance'};
${
  meanDistance
    ? `
// A single positive weight cancels analytically. Keep the selected peak exactly.
if (contributionCount == 1u) { hitDistance = selectedDistance; }
else if (weightSum >= 0x1p-126f) { hitDistance = weightedDistance / weightSum; }`
    : ''
}
let hasHitDistance: bool = hasHit && isSplatFinite(hitDistance);
`
    : ''
}
${
  output.hitPositions
    ? `
var hitPosition = fma(vec3f(hitDistance), direction, origin);
// For an axial sphere, repair cancellation if the rounded distance put the
// selected point beyond the sphere's axial support. Keep the ordinary FMA path.
if (hasHitDistance && exactAxis < 3u && selectedDistanceResidual != 0.0${meanDistance ? ' && contributionCount == 1u' : ''}) {
  let scale = readRaySceneScales(hitRow);
  let centre = readRayScenePositions(hitRow);
  if (all(scale == vec3f(scale.x)) &&
      abs(hitPosition[rayAxis] - centre[rayAxis]) > supportSigma * scale.x) {
    hitPosition[rayAxis] = fma(selectedDistanceResidual, axialDirection, hitPosition[rayAxis]);
  }
}
if (!hasHitDistance || !isRayVectorFinite(hitPosition) || !publishResults) { hitPosition = vec3f(rayMissing); }
writeHitPositions(index, hitPosition);
`
    : ''
}
${output.hitDistances ? 'writeHitDistances(index, select(rayMissing, hitDistance, hasHitDistance && publishResults));' : ''}
${output.hitRows ? 'writeHitRows(index, select(0xffffffffu, hitRow, hasHit && publishResults));' : ''}
${
  output.hitNormals
    ? `
var hitNormal = vec3f(rayMissing);
if (hasHit && publishResults) {
  hitNormal = getSplatShortestAxis(readRaySceneScales(hitRow), readRaySceneRotations(hitRow));
  let towardOrigin = select(-direction, direction, selectedDistance < 0.0);
  if (dot(hitNormal, towardOrigin) < 0.0) { hitNormal = -hitNormal; }
}
writeHitNormals(index, hitNormal);
`
    : ''
}
${
  needStatus
    ? `
${
  ordered
    ? `let statusHasHit = ${needDistance ? 'hasHitDistance' : 'hasHit'};`
    : `let statusHasHit = segmentHasResponse && rayReachesOpacity(segmentTransparency, readParameters(1u))
  && rayReachesOpacity(segmentTransparency, ${hitThreshold});`
}
let rayStatus = (select(0u, ${statusCodes.INVALID_RAY}u, invalidRay) |
  select(0u, ${statusCodes.MISSED_GRID}u, missedGrid) |
  select(0u, ${statusCodes.NO_HIT}u, !statusHasHit) |
  select(0u, ${statusCodes.TRUNCATED}u, truncated) |
  select(0u, ${statusCodes.ZERO_LENGTH}u, zeroLength));
writeRowStatus(index, rayStatus);`
    : ''
}
`
  };
}
