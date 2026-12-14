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
import type {
  GPUCandidateStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSolarExposureRayPlan, SOLAR_SUM_WGSL} from './gpu-splat-solar-exposure-numerics';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  getSplatDirectionParameterExpression,
  getSplatDirectionTransmittanceNodes,
  MAXIMUM_SPLAT_DIRECTION_COUNT,
  packSplatDirectionTransmittanceSettings,
  prepareSplatDirectionTransmittance,
  SPLAT_DIRECTION_STATUS,
  type SplatDirectionTransmittancePlan
} from './splat-direction-transmittance-nodes';
import type {GPUSplatRayGridPort} from './splat-ray-grid-port';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

const IDENTIFIER = 'gpu-splat-solar-exposure';
const OPERATION = 'GPUSplatSolarExposure';
const STATUS_FIELDS = ['candidateOverflow', 'invalidCount'] as const;

/** Number of float32 words in the per-frame solar exposure settings view. */
export const GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH = 4;

/** Maximum scheduled directions in one batch. Bounds the serial fold for each target. */
export const GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS = MAXIMUM_SPLAT_DIRECTION_COUNT;

/** Bits in a target's solar exposure status. Multiple bits may be set. */
export const GPU_SPLAT_SOLAR_EXPOSURE_STATUS = Object.freeze({
  /** Nonfinite target, invalid surface normal or parameters, or nonfinite sum. */
  INVALID_TARGET: SPLAT_DIRECTION_STATUS.invalidTarget,
  /** Target lies outside the ray grid bounds. */
  OUTSIDE_GRID: SPLAT_DIRECTION_STATUS.outsideGrid,
  /** The candidate grid or walk lost information. */
  TRUNCATED: SPLAT_DIRECTION_STATUS.truncatedWalk
});

/** Per-frame ray settings and direct-sun threshold. */
export type GPUSplatSolarExposureSettings = {
  /** Nonnegative distance from the target to the ray start along the sun direction. Default zero. */
  startOffset?: number;
  /** Positive finite ray length from the offset origin, in scene units. Default 1000. */
  maximumDistance?: number;
  /** Smallest contributing Gaussian response, in [0, 1]. Default 1 / 255. */
  minimumAlpha?: number;
  /** Inclusive transmittance threshold for sunlit weight, in [0, 1]. Default 0.5. */
  sunlitThreshold?: number;
};

/** Packs [startOffset, maximumDistance, minimumAlpha, sunlitThreshold] for a float32 parameter view. */
export function getGPUSplatSolarExposureParameterValues(
  settings: GPUSplatSolarExposureSettings = {}
): Float32Array {
  return packSolarSettings(IDENTIFIER, settings);
}

function packSolarSettings(id: string, settings: GPUSplatSolarExposureSettings): Float32Array {
  const segment = packSplatDirectionTransmittanceSettings(id, settings);
  const sunlitThreshold = settings.sunlitThreshold ?? 0.5;
  validateRequirement(
    id,
    sunlitThreshold >= 0 && sunlitThreshold <= 1,
    'sunlitThreshold must be in [0, 1]'
  );
  return new Float32Array([...segment, sunlitThreshold]);
}

/** Caller-owned per-target columns and one-row status summaries. */
export type GPUSplatSolarExposureOutput = {
  /** Transmittance-weighted daylight exposure with the chosen incidence, or NaN for a missing target. */
  exposures: GraphDataView<'float32'>;
  /** Daylight exposure without attenuation. Exposure divided by this is the shading factor when positive. */
  unobstructedExposures?: GraphDataView<'float32'>;
  /** Sum of daylight weights whose two-word transmittance reaches sunlitThreshold, independent of incidence. */
  sunlitWeights?: GraphDataView<'float32'>;
  /** One when the target result is complete within the supplied grid, zero when any status bit is set. */
  validity: GraphDataView<'uint32'>;
  /** Bitwise combination of {@link GPU_SPLAT_SOLAR_EXPOSURE_STATUS}. */
  targetStatus: GraphDataView<'uint32'>;
  /** Candidate loss and unmasked invalid scene row count. */
  status: GPUSplatSolarExposureStatus;
};

/** One-row uint32 summaries rewritten on every graph execution. */
export type GPUSplatSolarExposureStatus = Required<
  Pick<GPUCandidateStatusPort & GPUInvalidStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Packed inputs, scheduling shape, per-frame settings and output destinations. */
export type GPUSplatSolarExposureProps = GPUSplatSolarExposureSettings & {
  /** Contributor and graph node ID prefix. */
  id?: string;
  /** Local planar scene context with native distances. */
  spatialContext?: GPUSpatialContext;
  /** Packed Gaussian columns in the same local frame as the targets. */
  scene: GPUSplatScene;
  /** Grid lists over the same scene. Update the grid when scene geometry changes. */
  rayGrid: GPUSplatRayGridPort;
  /** Sample positions in the local scene. */
  targets: GraphDataView<'float32x3'>;
  /** Per-target normals. Normalized in surface mode and ignored in none mode. */
  normals?: GraphDataView<'float32x3'>;
  /** Per-frame directions toward the sun (xyz), with hours or irradiance times hours in w. */
  sunDirections: GraphDataView<'float32x4'>;
  /** Number of rows in sunDirections, including zero for a wholly nighttime schedule. */
  directionCount: number;
  /** Surface cosine or beam availability. Defaults to surface with normals and none otherwise. */
  incidence?: 'surface' | 'none';
  /** Settings view from getGPUSplatSolarExposureParameterValues, overriding literal settings. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum cells per ray, default 1024. */
  maximumRayCells?: number;
  /** Maximum listed splat rows tested per visited cell, default 256. */
  maximumCellSplats?: number;
  /** Packed per-target results. Each writable view needs a separate buffer. */
  output: GPUSplatSolarExposureOutput;
};

/**
 * Computes float32 potential solar exposure through a Gaussian scene in local Cartesian
 * coordinates with +z up. For each target, exposure is `sum(weight * incidence * T)`.
 * `T = prod(1 - alpha)` over eligible ray responses inside the supplied grid, where
 * `alpha = min(0.99, opacity * exp(-m² / 2))` at the closest point in the Gaussian's metric.
 * The incidence factor is `max(0, dot(unitNormal, unitSunDirection))` for surfaces or one
 * for beam availability. With 'surface' and no normals, the normal is +z. Each ray uses
 * the interval [startOffset, startOffset + maximumDistance] from its target in scene units,
 * clipped to the supplied half-open grid. The endpoint must be finite and greater than the
 * start in float32. Cover all relevant occluders with the grid for full-scene exposure.
 *
 * Per-frame: scene and rayGrid data, targets, normals and sunDirections contents, settings
 * in parameters (startOffset, maximumDistance, minimumAlpha, sunlitThreshold), and output
 * contents. Constructor settings are uploaded when no parameter view is supplied.
 * Compile-time: id, spatialContext, view shapes and identities, directionCount, incidence,
 * maximumRayCells, maximumCellSplats, and which optional views exist. Supply single packed
 * views and rebase distant scenes with GPUSplatTransform to retain local float32 precision.
 *
 * GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS (8192) bounds the fixed-order fold per target.
 * GPU_SPLAT_MAXIMUM_RAY_COUNT (2097152) bounds the dispatch at one invocation per pair,
 * or one validation invocation per target for an empty schedule.
 * The public GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS (2097152) bounds packed scene storage.
 * Use `validateSplatRayGridQueryCompatibility(scene.positions.length)` before building
 * a grid for a ray query, as independently usable ray grids can support more rows.
 * GPU_SPLAT_MAXIMUM_RAY_CELLS (24576) bounds grid traversal, and
 * GPU_SPLAT_MAXIMUM_CELL_SPLATS (4096) bounds each inspected cell list prefix.
 * The inherited grid caps are 8192 cells per axis and 33554432 total cells for CSR indexing.
 * Actual dispatch and scratch must also fit the device limits.
 *
 * Masked and invalid scene rows contribute nothing. Directions on or below the horizon, with
 * nonpositive or nonfinite weight, or with nonfinite vectors contribute nothing.
 * An empty schedule publishes zero for valid targets. Invalid and outside-grid targets
 * publish NaN. Validity certifies results within the indexed grid. Grid loss or a truncated walk
 * sets the per-target TRUNCATED bit, clears validity, and can leave partial sums. Grid loss is
 * any nonzero overflow, candidateOverflow or unresolvedCount, or a supplied complete of zero.
 * Missing optional views add no loss evidence. Aggregate candidateOverflow reports grid loss
 * and walk truncation, including grid loss with zero targets. Aggregate invalidCount counts
 * unmasked invalid scene rows, using the grid's count when supplied. Target and settings errors
 * are recorded in targetStatus.
 * All requested outputs and statuses are rewritten on replay.
 *
 * The weights describe potential direct sun. This calculation excludes atmospheric refraction,
 * diffuse sky light, weather, and solar irradiance modeling. For host solar ephemerides, use
 * getSplatSunDirections and rotate their east, north, up vectors if the scene axes differ.
 */
export class GPUSplatSolarExposure implements GPUCommandNodeProducer {
  /** Contributor and graph node ID prefix. */
  readonly id: string;
  /** Resolved planar scene context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on the declared nodes, including integer reductions. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatDirectionTransmittancePlan;

  /** Validates and snapshots all construction fields. */
  constructor(props: GPUSplatSolarExposureProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'scene',
      'rayGrid',
      'targets',
      'normals',
      'sunDirections',
      'directionCount',
      'incidence',
      'parameters',
      'startOffset',
      'maximumDistance',
      'minimumAlpha',
      'sunlitThreshold',
      'maximumRayCells',
      'maximumCellSplats',
      'output'
    ]);
    const id = captured.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    const incidence = captured.incidence ?? (captured.normals ? 'surface' : 'none');
    validateRequirement(
      id,
      incidence === 'surface' || incidence === 'none',
      "incidence must be 'surface' or 'none'"
    );
    const {sunDirections, parameters} = captured;
    const {directionCount} = captured;
    validateCapacity(
      id,
      'directionCount',
      directionCount,
      0,
      GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
      'GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS'
    );
    validateRequirement(id, sunDirections != null, 'sunDirections must be given');
    validateSinglePackedView(sunDirections, ['float32x4'], `${id} sunDirections`);
    validateViewLength(id, 'sunDirections', sunDirections, directionCount);
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH);
    }
    const parameterValues = parameters ? undefined : packSolarSettings(id, captured);
    validateRequirement(id, captured.output != null, 'output must be given');
    const {exposures, unobstructedExposures, sunlitWeights, validity, targetStatus, status} =
      captureConstructionFields(captured.output, [
        'exposures',
        'unobstructedExposures',
        'sunlitWeights',
        'validity',
        'targetStatus',
        'status'
      ]);
    validateSplatWritableStatus(id, status, STATUS_FIELDS);
    const {candidateOverflow, invalidCount} = captureConstructionFields(status, STATUS_FIELDS);
    const normals = incidence === 'surface' ? captured.normals : undefined;
    if (captured.normals && !normals) {
      validateSinglePackedView(captured.normals, ['float32x3'], `${id} normals`);
    }
    const threshold = getSplatDirectionParameterExpression(parameterValues, 3);
    const plan = prepareSplatDirectionTransmittance({
      ...captured,
      id,
      operation: OPERATION,
      normals,
      parameterValues,
      // The shared reducer needs one sample per target to publish diagnostics for an empty schedule.
      directionCount: Math.max(1, directionCount),
      directionInputs: directionCount ? {sunDirections} : undefined,
      generateDirection: directionCount
        ? /* wgsl */ `
let sun = readSunDirections(directionIndex);
direction = sun.xyz;
sampleWeight = select(0.0, sun.w, sun.z > 0.0);
`
        : 'sampleWeight = 0.0;',
      outputs: {
        exposures: {view: exposures},
        ...(unobstructedExposures ? {unobstructedExposures: {view: unobstructedExposures}} : {}),
        ...(sunlitWeights ? {sunlitWeights: {view: sunlitWeights}} : {})
      },
      validity,
      targetStatus,
      candidateOverflow,
      invalidCount,
      countInvalidSceneRows: true,
      reductionDeclarations: `${normals ? '' : SPLAT_COVARIANCE_WGSL}\n${SOLAR_SUM_WGSL}`,
      initialize: /* wgsl */ `
var exposureSum = vec2f(0.0);
${unobstructedExposures ? 'var unobstructedSum = vec2f(0.0);' : ''}
${sunlitWeights ? 'var sunlitSum = vec2f(0.0);' : ''}
let sunlitThreshold = ${threshold};
`,
      accumulate: /* wgsl */ `
if (sampleWeight > 0.0) {
  let potential = ${incidence === 'surface' ? 'sampleWeight * incidence' : 'sampleWeight'};
  exposureSum = addSolarTerm(exposureSum, potential * transmission);
  ${unobstructedExposures ? 'unobstructedSum = addSolarTerm(unobstructedSum, potential);' : ''}
  ${sunlitWeights ? 'if (sampleSector != 0u) { sunlitSum = addSolarTerm(sunlitSum, sampleWeight); }' : ''}
}
`,
      finish: /* wgsl */ `
let exposure = exposureSum.x + exposureSum.y;
${unobstructedExposures ? 'let unobstructedExposure = unobstructedSum.x + unobstructedSum.y;' : ''}
${sunlitWeights ? 'let sunlitWeight = sunlitSum.x + sunlitSum.y;' : ''}
let invalidSum = !isSplatFinite(exposure) ${unobstructedExposures ? '|| !isSplatFinite(unobstructedExposure)' : ''}
  ${sunlitWeights ? '|| !isSplatFinite(sunlitWeight)' : ''};
let invalidThreshold = !isSplatFinite(sunlitThreshold) || sunlitThreshold < 0.0 || sunlitThreshold > 1.0;
if (invalidThreshold || invalidSum) {
  statusCode |= ${GPU_SPLAT_SOLAR_EXPOSURE_STATUS.INVALID_TARGET}u;
  targetStatus[targetStatusOffset + index] = statusCode;
  targetValidity[targetValidityOffset + index] = 0u;
}
let publishExposure = (statusCode & ${GPU_SPLAT_SOLAR_EXPOSURE_STATUS.INVALID_TARGET | GPU_SPLAT_SOLAR_EXPOSURE_STATUS.OUTSIDE_GRID}u) == 0u;
exposures[exposuresOffset + index] = select(missingValue, exposure, publishExposure);
${unobstructedExposures ? 'unobstructedExposures[unobstructedExposuresOffset + index] = select(missingValue, unobstructedExposure, publishExposure);' : ''}
${sunlitWeights ? 'sunlitWeights[sunlitWeightsOffset + index] = select(missingValue, sunlitWeight, publishExposure);' : ''}
`
    });
    if (captured.normals && !normals) {
      validateViewLength(id, 'normals', captured.normals, plan.targetCount);
    }
    // Preserve disjointness even for input views omitted from the dispatch.
    const inactiveInputs = {
      normals: normals ? undefined : captured.normals,
      sunDirections: directionCount ? undefined : sunDirections
    };
    validateGraphOutputsDisjointFromInputs(id, plan.destinations, inactiveInputs);
    const upstream = {...plan.upstream, normals: captured.normals, sunDirections};
    this.plan = {
      ...plan,
      upstream,
      ray: getSolarExposureRayPlan(plan, directionCount > 0, Boolean(sunlitWeights))
    };
    this.estimatedCommandNodeCount = plan.estimatedCommandNodeCount;
  }

  /** Declares the shared pair rays, deterministic target sums and integer status diagnostics. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSplatDirectionTransmittanceNodes(graph, this.plan);
  }
}
