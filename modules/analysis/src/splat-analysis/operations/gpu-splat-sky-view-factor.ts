// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSplatDirectionTransmittanceNodes,
  MAXIMUM_SPLAT_DIRECTION_COUNT,
  packSplatDirectionTransmittanceSettings,
  prepareSplatDirectionTransmittance,
  SPLAT_DIRECTION_STATUS,
  type SplatDirectionTransmittancePlan
} from './splat-direction-transmittance-nodes';
import type {GPUSplatRayGridPort} from './splat-ray-grid-port';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

const IDENTIFIER = 'gpu-splat-sky-view-factor';
const OPERATION = 'GPUSplatSkyViewFactor';
const STATUS_FIELDS = ['candidateOverflow', 'invalidCount', 'approximation'] as const;
const AZIMUTH_STEP_WORD = 0x61c88647;
const AZIMUTH_TURN_WORDS = 4294967296;

/** Number of float32 words in the live sky-view settings. */
export const GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH = 3;

/** Caps the serial direction fold per target after the parallel ray walk. */
export const GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT = MAXIMUM_SPLAT_DIRECTION_COUNT;

/** Caps per-target storage and the serial publication loop for the optional horizon rose. */
export const GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT = 32;

/** Per-target bit flags. A zero status means the target has a complete sky-view result. */
export const GPU_SPLAT_SKY_VIEW_STATUS = SPLAT_DIRECTION_STATUS;

/** Per-frame ray settings, in local scene units. */
export type GPUSplatSkyViewFactorSettings = {
  /** Shift the origin this far toward the sky sample to avoid self-occlusion. Defaults to 0. */
  startOffset?: number;
  /**
   * Trace this far from the shifted origin. Defaults to 1000. Positive finite normal float32.
   * The encoded endpoint must be finite and strictly greater than the encoded startOffset.
   */
  maximumDistance?: number;
  /** Ignore Gaussian responses below this alpha in [0, 1]. Defaults to 1/255. */
  minimumAlpha?: number;
};

/** Packs [startOffset, maximumDistance, minimumAlpha] for a float32 GPUParameterBuffer. */
export function getGPUSplatSkyViewFactorParameterValues(
  settings: GPUSplatSkyViewFactorSettings = {}
): Float32Array {
  return packSplatDirectionTransmittanceSettings(IDENTIFIER, settings);
}

/**
 * Returns the float64 unit vector for an upper-hemisphere sample. The height is the midpoint
 * `(directionIndex + 0.5) / directionCount` of an equal-solid-angle band. The azimuth advances
 * by the golden angle rounded to a 32-bit fraction of a turn, starting at +x and turning toward
 * +y. Modular integer arithmetic keeps azimuth phase uniform with index and matches WGSL.
 */
export function getSplatSkyDirectionOnCPU(
  directionCount: number,
  directionIndex: number
): [number, number, number] {
  validateCapacity(
    IDENTIFIER,
    'directionCount',
    directionCount,
    1,
    GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT,
    'GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT'
  );
  validateCapacity(IDENTIFIER, 'directionIndex', directionIndex, 0, directionCount - 1);
  const height = (directionIndex + 0.5) / directionCount;
  const azimuth =
    ((Math.imul(directionIndex, AZIMUTH_STEP_WORD) >>> 0) / AZIMUTH_TURN_WORDS) * 2 * Math.PI;
  const radius = Math.sqrt(1 - height ** 2);
  return [radius * Math.cos(azimuth), radius * Math.sin(azimuth), height];
}

/** Fixed-length outputs in input target order. Every view must have its own buffer. */
export type GPUSplatSkyViewFactorOutput = {
  /** Fraction in [0, 1], or NaN when validity is zero. */
  skyViewFactors: GraphDataView<'float32'>;
  /**
   * Optional unweighted mean transmittance per azimuth sector, target-major. Sectors start at
   * +x and progress toward +y. Empty sectors and unusable targets contain NaN.
   */
  openness?: GraphDataView<'float32'>;
  /** One when the target and ray settings are valid and all walks are complete; zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Bit mask: 1 invalid target, normal or ray settings; 2 outside the grid; 4 truncated walk. */
  targetStatus: GraphDataView<'uint32'>;
  /**
   * One-row uint32 diagnostics. invalidCount counts unmasked invalid splat rows.
   * The optional approximation flag is always one because the hemisphere integral uses quadrature.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, 'candidateOverflow' | 'invalidCount'>> &
    Pick<GPUBoundedResultStatusPort, 'approximation'>;
};

/** Scene, query positions, hemisphere quadrature and destinations. */
export type GPUSplatSkyViewFactorProps = GPUSplatSkyViewFactorSettings & {
  /** Contributor and graph node prefix. */
  id?: string;
  /** Planar/native Cartesian scene context with +z up. */
  spatialContext?: GPUSpatialContext;
  /** Packed, local scene columns in the row order indexed by rayGrid. */
  scene: GPUSplatScene;
  /** Spatial index and diagnostics from a ray-query-compatible GPUSplatRayGrid. */
  rayGrid: GPUSplatRayGridPort;
  /** One packed float32x3 position per target. */
  targets: GraphDataView<'float32x3'>;
  /** Optional finite nonzero surface normals, normalized on the GPU. Defaults to +z. */
  normals?: GraphDataView<'float32x3'>;
  /** Number of upper hemisphere directions sampled per target. */
  directionCount: number;
  /** 'cosine' for radiative view factor (default), 'uniform' for a solid-angle fraction. */
  weighting?: 'cosine' | 'uniform';
  /** Number of equally wide azimuth sectors when openness is requested. Defaults to 8. */
  sectorCount?: number;
  /** Packed per-frame settings; overrides the literal settings when given. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum cells visited per ray. Defaults to 1024, at most 24576. */
  maximumRayCells?: number;
  /** Maximum row candidates inspected per cell. Defaults to 256, at most 4096. */
  maximumCellSplats?: number;
  /** Caller-owned results, disjoint from all inputs and each other. */
  output: GPUSplatSkyViewFactorOutput;
};

/**
 * Estimates float32 sky visibility over the upper scene hemisphere. For each direction, it
 * walks the ray grid and multiplies the complements of the Gaussian responses to get T.
 * Uniform weighting estimates the solid-angle fraction `(1 / (2 pi)) integral T d omega`.
 * Cosine weighting estimates the radiative factor `(1 / pi) integral T max(0, n·d) d omega`.
 * The cosine-weighted mean of T is scaled by the analytic unobstructed value `(1 + n.z) / 2`
 * for unit normal n, which integrates the clear hemisphere exactly. If no sampled direction
 * projects onto the normal, the result is the analytic unobstructed value. Increasing
 * directionCount resolves smaller obstructions. Optional sector openness is a uniform mean.
 *
 * Per-frame: scene, rayGrid, targets, normals, parameters and output contents. Parameters supply
 * startOffset, maximumDistance and minimumAlpha. Literal settings are uploaded into the same
 * parameter layout. Compile-time: id, spatialContext, directionCount, weighting, sectorCount,
 * maximumRayCells, maximumCellSplats, packed view shapes and bindings, and optional view presence.
 * Inputs are single packed views, in local Cartesian coordinates near the origin (+z up).
 * Rebase distant positions with GPUSplatTransform before building the grid.
 *
 * GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT (8192) bounds the fixed-order per-target fold.
 * GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT (32) bounds the rose's private arrays.
 * GPU_SPLAT_MAXIMUM_RAY_COUNT and GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS (2097152 each)
 * bound target-direction pairs and allocated scene rows, including masked rows. Use
 * `validateSplatRayGridQueryCompatibility(scene.positions.length)` before building a grid
 * for this query. GPU_SPLAT_MAXIMUM_RAY_CELLS (24576)
 * and GPU_SPLAT_MAXIMUM_CELL_SPLATS (4096) bound the DDA and candidate-list prefix.
 * The grid port limits each axis to 8192 cells and the product to 33554432 cells.
 * Scratch and external views must fit the device storage and dispatch limits.
 *
 * Masked and invalid scene rows contribute nothing. Per-target status bit 1 marks nonfinite
 * positions, nonfinite or zero normals, and unusable ray settings. Bit 2 marks a usable target
 * outside the grid's half-open spatial extent (lower faces included, upper faces excluded).
 * Bit 4 marks incomplete walks or upstream grid loss. Any of these bits clears validity and
 * writes NaN outputs. candidateOverflow is one on upstream grid loss or any truncated ray.
 * invalidCount counts invalid unmasked scene rows, using the grid's count when supplied.
 * Target errors are reported in targetStatus. Optional approximation is one
 * for both weightings, including empty batches. All status outputs are rewritten.
 *
 * The supplied scene, normals and ray segments define visibility. The result accounts for
 * splats eligible for the bounded maximum-response walk inside the supplied grid.
 */
export class GPUSplatSkyViewFactor implements GPUCommandNodeProducer {
  /** Contributor and graph node prefix. */
  readonly id: string;
  /** Resolved local Cartesian context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on command nodes, including diagnostic reductions. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatDirectionTransmittancePlan;

  /** Snapshots the bindings, shape, quadrature and fixed defaults. */
  constructor(props: GPUSplatSkyViewFactorProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'scene',
      'rayGrid',
      'targets',
      'normals',
      'directionCount',
      'weighting',
      'sectorCount',
      'parameters',
      'startOffset',
      'maximumDistance',
      'minimumAlpha',
      'maximumRayCells',
      'maximumCellSplats',
      'output'
    ]);
    const {directionCount, parameters} = captured;
    const id = captured.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    const weighting = captured.weighting ?? 'cosine';
    validateRequirement(
      id,
      weighting === 'cosine' || weighting === 'uniform',
      "weighting must be 'cosine' or 'uniform'"
    );
    validateCapacity(
      id,
      'directionCount',
      directionCount,
      1,
      GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT,
      'GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT'
    );
    validateRequirement(id, captured.output != null, 'output must be given');
    const {skyViewFactors, openness, validity, targetStatus, status} = captureConstructionFields(
      captured.output,
      ['skyViewFactors', 'openness', 'validity', 'targetStatus', 'status']
    );
    validateSplatWritableStatus(id, status, STATUS_FIELDS);
    const statusViews = captureConstructionFields(status, STATUS_FIELDS);
    validateRequirement(
      id,
      captured.sectorCount === undefined || openness != null,
      'sectorCount requires output.openness'
    );
    const sectorCount = openness ? (captured.sectorCount ?? 8) : 0;
    if (openness) {
      validateCapacity(
        id,
        'sectorCount',
        sectorCount,
        1,
        GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT,
        'GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT'
      );
    }
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH);
    }
    const hasCosine = weighting === 'cosine';
    this.plan = prepareSplatDirectionTransmittance({
      ...captured,
      id,
      operation: OPERATION,
      parameterValues: parameters
        ? undefined
        : packSplatDirectionTransmittanceSettings(id, captured),
      generateDirection: /* wgsl */ `
let height = (f32(directionIndex) + 0.5) / ${directionCount}.0;
let turnWord = directionIndex * ${AZIMUTH_STEP_WORD}u;
let azimuth = f32(turnWord) * ${(2 * Math.PI) / AZIMUTH_TURN_WORDS};
let radius = sqrt(max(0.0, 1.0 - height * height));
direction = vec3f(radius * cos(azimuth), radius * sin(azimuth), height);
${
  sectorCount
    ? `
sampleSector = (((turnWord >> 16u) * ${sectorCount}u) +
  (((turnWord & 65535u) * ${sectorCount}u) >> 16u)) >> 16u;`
    : ''
}
`,
      initialize: /* wgsl */ `
var unobstructed = true;
${hasCosine ? 'var projectedTransmission = 0.0; var projectedWeights = 0.0;' : 'var totalTransmission = 0.0;'}
${
  sectorCount
    ? `
var sectorTransmission: array<f32, ${sectorCount}>;
var sectorSamples: array<u32, ${sectorCount}>;`
    : ''
}
`,
      accumulate: /* wgsl */ `
unobstructed = unobstructed && transmission == 1.0;
${hasCosine ? 'projectedTransmission += incidence * transmission; projectedWeights += incidence;' : 'totalTransmission += transmission;'}
${sectorCount ? 'sectorTransmission[sampleSector] += transmission; sectorSamples[sampleSector]++;' : ''}
`,
      finish: /* wgsl */ `
${
  hasCosine
    ? `
let clampedUp = clamp(normalUp, -1.0, 1.0);
var openSky = 0.5 * (1.0 + clampedUp);
if (clampedUp < 0.0) {
  // Rationalize 1 + n.z to retain the grazing cap of a nearly downward surface.
  let horizontal = unitTargetNormal.xy;
  openSky = dot(horizontal, horizontal) / (2.0 * (1.0 - clampedUp));
}
var skyFactor = openSky;
if (!unobstructed && projectedWeights >= 0x1p-126f) {
  skyFactor = openSky * (projectedTransmission / projectedWeights);
}
`
    : `let skyFactor = select(totalTransmission / ${directionCount}.0, 1.0, unobstructed);`
}
skyViewFactors[skyViewFactorsOffset + index] = select(missingValue, clamp(skyFactor, 0.0, 1.0), targetValid);
${
  sectorCount
    ? `
for (var sectorIndex = 0u; sectorIndex < ${sectorCount}u; sectorIndex++) {
  var meanTransmission = missingValue;
  if (targetValid && sectorSamples[sectorIndex] != 0u) {
    meanTransmission = sectorTransmission[sectorIndex] / f32(sectorSamples[sectorIndex]);
  }
  openness[opennessOffset + index * ${sectorCount}u + sectorIndex] = meanTransmission;
}`
    : ''
}
`,
      outputs: {
        skyViewFactors: {view: skyViewFactors},
        ...(openness ? {openness: {view: openness, stride: sectorCount}} : {})
      },
      validity,
      targetStatus,
      countInvalidSceneRows: true,
      ...statusViews
    });
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  /** Declares shared ray traversal and deterministic hemisphere reduction for replay. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSplatDirectionTransmittanceNodes(graph, this.plan);
  }
}
