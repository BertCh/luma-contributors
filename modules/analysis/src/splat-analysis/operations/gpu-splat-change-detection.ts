// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateSplatImageSize} from './splat-camera';
import {
  createSplatChangeDetectionNodes,
  getSplatChangeLossNodeCount,
  type SplatChangeEpochInput,
  type SplatChangeLossPort,
  type SplatChangeNodeProps
} from './gpu-splat-change-detection-nodes';
import type {GPUSplatDepthRasterPort} from './gpu-splat-depth';
import type {GPUSplatDepthVariancePort} from './gpu-splat-depth-variance';
import {createSplatInputStatusReader, validateSplatDepthStatus} from './splat-frame-port';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from './splat-limits';
import {validateSplatWritableStatus} from './splat-scene';

const IDENTIFIER = 'gpu-splat-change-detection';
const MINIMUM_NORMAL_FLOAT = 2 ** -126;

/** Caps packed inputs and scratch on core WebGPU and leaves at most 23 fixed-point headroom bits. */
export const GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS = 4_194_304;

/** Number of float32 words in the runtime settings view. */
export const GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH = 5;

/** Maximum absolute z score, including nonzero changes with zero detection level. */
export const GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE = 1_000_000;

/** Class 0: comparable surfaces whose absolute change does not exceed the detection level. */
export const GPU_SPLAT_CHANGE_CLASS_UNCHANGED = 0;
/** Class 1: positive change above the detection level. */
export const GPU_SPLAT_CHANGE_CLASS_GAIN = 1;
/** Class 2: negative change below the negated detection level. */
export const GPU_SPLAT_CHANGE_CLASS_LOSS = 2;
/** Class 3: valid only after. */
export const GPU_SPLAT_CHANGE_CLASS_APPEARED = 3;
/** Class 4: valid only before. */
export const GPU_SPLAT_CHANGE_CLASS_DISAPPEARED = 4;
/** Class 5: neither epoch is valid, or a participating input is unusable. */
export const GPU_SPLAT_CHANGE_CLASS_NO_DATA = 5;

/** Loss evidence and diagnostic counts from a raster producer. Precision culls indicate loss. */
export type GPUSplatChangeDetectionInputStatus = Partial<
  Pick<
    GPUBoundedResultStatusPort,
    'candidateOverflow' | 'overflow' | 'complete' | 'count' | 'requiredCount' | 'invalidCount'
  >
> & {
  /** Nonzero when the raster frame culled projections for precision. */
  precisionCullCount?: GPUStatusScalar;
  /** Optional tally of valid DSM cells. */
  validCount?: GPUStatusScalar;
  /** Optional ambiguity tally from GPUSplatDepthVariance. */
  ambiguousCount?: GPUStatusScalar;
};

type EpochBands = {
  /** Optional coverage opacity in [0, 1], checked for validity. */
  opacity?: GraphDataView<'float32'>;
  /** Zero skips the opacity sample without affecting surface presence. */
  opacityValidity?: GraphDataView<'uint32'>;
  /** Optional RGBA raster. Supply straight RGB for an opacity-independent comparison. */
  colors?: GraphDataView<'float32x4'>;
  /** Zero excludes this color sample from RGB comparison. */
  colorValidity?: GraphDataView<'uint32'>;
  /** Shorthand for a single source's loss evidence. Additive with the per-band maps. */
  status?: GPUSplatChangeDetectionInputStatus;
  /** Coverage producer status. */
  opacityStatus?: GPUSplatChangeDetectionInputStatus;
  /** Orthomosaic producer status. */
  colorStatus?: GPUSplatChangeDetectionInputStatus;
};

type RawVarianceBand = {
  /** Optional variance in squared surface units, with the same sampling as the surface. */
  variance?: GraphDataView<'float32'>;
  /** Zero withholds significance when both surfaces are present. */
  varianceValidity?: GraphDataView<'uint32'>;
  /** Producer status for the raw variance raster. */
  varianceStatus?: GPUSplatChangeDetectionInputStatus;
  varianceRaster?: never;
};

type TypedVarianceBand = {
  /** A variance-bearing descriptor with its own validity, sampling, units and status. Omit this property for no band. */
  varianceRaster: GPUSplatDepthVariancePort;
  variance?: never;
  varianceValidity?: never;
  varianceStatus?: never;
};

type RawSurface = {
  /** Elevation or camera-space z in local scene units. */
  surface: GraphDataView<'float32'>;
  /** Nonzero marks the presence of a surface. */
  validity: GraphDataView<'uint32'>;
  /** Surface producer status. */
  surfaceStatus?: GPUSplatChangeDetectionInputStatus;
  depthRaster?: never;
};

type ElevationEpoch = EpochBands &
  RawSurface &
  (
    | (RawVarianceBand & {splatDepth?: GPUSplatDepthRasterPort['splatDepth']})
    | (TypedVarianceBand & {
        /** The DSM's Gaussian depth sample mode, required to pair with typed variance. */
        splatDepth: GPUSplatDepthRasterPort['splatDepth'];
      })
  );

type DepthEpoch = EpochBands &
  (RawVarianceBand | TypedVarianceBand) &
  (
    | (RawSurface & Pick<GPUSplatDepthRasterPort, 'depthKind' | 'cameraKind' | 'splatDepth'>)
    | {
        /** One typed product such as GPUSplatDepth.port.firstSurface. */
        depthRaster: GPUSplatDepthRasterPort;
        surface?: never;
        validity?: never;
        surfaceStatus?: never;
      }
  );

/** One capture's aligned, packed raster views and optional producer evidence. */
export type GPUSplatChangeDetectionEpoch = ElevationEpoch | DepthEpoch;

/** Per-frame numeric settings for comparing two captures. */
export type GPUSplatChangeDetectionSettings = {
  /** Positive confidence multiplier, default 1.96. */
  confidenceMultiplier?: number;
  /** Nonnegative standard deviation of residual registration error in scene units, default 0. */
  registrationError?: number;
  /** Nonnegative minimum level of detection in scene units, default 0. */
  minimumLevelOfDetection?: number;
  /** Nonnegative RGB distance threshold for colorChanged, default 0.05. */
  colorChangeThreshold?: number;
  /** Nonnegative uniform area in squared scene units. Zero, the default, disables volume. */
  cellArea?: number;
};

/**
 * Packs five float32 settings in this order: confidence multiplier, registration error,
 * detection floor, color threshold, and cell area. The confidence multiplier must be a positive
 * normal float32 number. All other settings must encode to finite nonnegative float32 numbers.
 */
export function getGPUSplatChangeDetectionParameterValues(
  settings: GPUSplatChangeDetectionSettings = {}
): Float32Array {
  const {
    confidenceMultiplier = 1.96,
    registrationError = 0,
    minimumLevelOfDetection = 0,
    colorChangeThreshold = 0.05,
    cellArea = 0
  } = settings;
  for (const [name, value, minimum] of [
    ['confidenceMultiplier', confidenceMultiplier, MINIMUM_NORMAL_FLOAT],
    ['registrationError', registrationError, 0],
    ['minimumLevelOfDetection', minimumLevelOfDetection, 0],
    ['colorChangeThreshold', colorChangeThreshold, 0],
    ['cellArea', cellArea, 0]
  ] as const) {
    validateFiniteNumber(IDENTIFIER, name, value, minimum);
  }
  return new Float32Array([
    confidenceMultiplier,
    registrationError,
    minimumLevelOfDetection,
    colorChangeThreshold,
    cellArea
  ]);
}

/** Caller-owned one-row status views, rewritten on each submission. */
export type GPUSplatChangeDetectionStatus = Pick<GPUCandidateStatusPort, 'candidateOverflow'> & {
  /** Number of changed pixels (classes 1–4), in any position in the fixed raster. */
  changedCount: GPUStatusScalar;
  /** Number of class-5 pixels with a nonfinite raster value in an unmasked epoch. */
  nonfinitePixelCount: GPUStatusScalar;
  /** Number of pixels in class 1. */
  gainCount: GPUStatusScalar;
  /** Number of pixels in class 2. */
  lossCount: GPUStatusScalar;
  /** Optional positive class-1 elevation volume in cubic scene units. */
  gainVolume?: GraphDataView<'float32'>;
  /** Optional signed, negative class-2 elevation volume in cubic scene units. */
  lossVolume?: GraphDataView<'float32'>;
};

/** Caller-owned packed, row-major comparison rasters and status scalars. */
export type GPUSplatChangeDetectionOutput = {
  /** After minus before in scene units, including when a required variance sample is missing. */
  difference: GraphDataView<'float32'>;
  /** Detection level in scene units. */
  levelOfDetection: GraphDataView<'float32'>;
  /** Signed z score, bounded by GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE. */
  significance: GraphDataView<'float32'>;
  /** One of the six GPU_SPLAT_CHANGE_CLASS_* codes. */
  changeClass: GraphDataView<'uint32'>;
  /** One where a numeric comparison was possible (classes 0–2), zero elsewhere. */
  validity: GraphDataView<'uint32'>;
  /** Optional RGB distance between two usable surface and color samples. Zero when unavailable. */
  colorDifference?: GraphDataView<'float32'>;
  /** Optional one-bit raster: RGB distance exceeds the threshold and changeClass is 0. */
  colorChanged?: GraphDataView<'uint32'>;
  /** Class totals, nonfinite-input count, optional upstream loss flag and optional volumes. */
  status: GPUSplatChangeDetectionStatus;
};

/** Construction shape and caller-owned views for {@link GPUSplatChangeDetection}. */
export type GPUSplatChangeDetectionProps = {
  /** Optional graph ID. */
  id?: string;
  /** Number of columns in both captures. */
  width: number;
  /** Number of rows in both captures. */
  height: number;
  /** Elevation gain is positive. Positive depth change means movement away from the camera. */
  surfaceKind: 'elevation' | 'depth';
  /** Float32 view populated by {@link getGPUSplatChangeDetectionParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned output views. */
  output: GPUSplatChangeDetectionOutput;
} & (
  | {surfaceKind: 'elevation'; before: ElevationEpoch; after: ElevationEpoch}
  | {surfaceKind: 'depth'; before: DepthEpoch; after: DepthEpoch}
);

const LOSS_FIELDS = ['candidateOverflow', 'overflow', 'complete', 'precisionCullCount'] as const;
const RASTER_FIELDS = [
  'difference',
  'levelOfDetection',
  'significance',
  'changeClass',
  'validity',
  'colorDifference',
  'colorChanged'
] as const;
const STATUS_FIELDS = [
  'changedCount',
  'gainCount',
  'lossCount',
  'nonfinitePixelCount',
  'candidateOverflow',
  'gainVolume',
  'lossVolume'
] as const;

function getRasterPorts(epoch: SplatChangeEpochInput, prefix: string) {
  return [
    [`${prefix}.surface`, epoch.surface, 'float32'],
    [`${prefix}.validity`, epoch.validity, 'uint32'],
    ...(epoch.variance !== undefined
      ? [[`${prefix}.variance`, epoch.variance, 'float32'] as const]
      : []),
    ...(epoch.varianceValidity !== undefined
      ? [[`${prefix}.varianceValidity`, epoch.varianceValidity, 'uint32'] as const]
      : []),
    ...(epoch.opacity !== undefined
      ? [[`${prefix}.opacity`, epoch.opacity, 'float32'] as const]
      : []),
    ...(epoch.opacityValidity !== undefined
      ? [[`${prefix}.opacityValidity`, epoch.opacityValidity, 'uint32'] as const]
      : []),
    ...(epoch.colors !== undefined
      ? [[`${prefix}.colors`, epoch.colors, 'float32x4'] as const]
      : []),
    ...(epoch.colorValidity !== undefined
      ? [[`${prefix}.colorValidity`, epoch.colorValidity, 'uint32'] as const]
      : [])
  ] as const;
}

function resolveEpoch(
  id: string,
  name: 'before' | 'after',
  props: Readonly<
    Pick<GPUSplatChangeDetectionProps, 'before' | 'after' | 'surfaceKind' | 'width' | 'height'>
  >,
  readStatus: ReturnType<typeof createSplatInputStatusReader>
) {
  const epoch = props[name];
  const hasVarianceRaster = 'varianceRaster' in epoch;
  const sourceDepthRaster = epoch.depthRaster;
  const depthRaster =
    sourceDepthRaster &&
    captureConstructionFields(sourceDepthRaster, [
      'width',
      'height',
      'cameraKind',
      'cameraParameters',
      'depthKind',
      'splatDepth',
      'statistic',
      'depth',
      'validity',
      'status'
    ]);
  const sourceVarianceRaster = epoch.varianceRaster;
  const varianceRaster =
    sourceVarianceRaster &&
    captureConstructionFields(sourceVarianceRaster, [
      'width',
      'height',
      'cameraKind',
      'cameraParameters',
      'depthKind',
      'splatDepth',
      'variance',
      'validity',
      'status'
    ]);
  const variance = varianceRaster?.variance;
  validateRequirement(
    id,
    (varianceRaster === undefined && !hasVarianceRaster) || variance != null,
    `${name}.varianceRaster.variance must be given when varianceRaster is supplied`
  );
  const statistic = depthRaster?.statistic;
  const depthStatus = depthRaster?.status;
  const varianceStatus = varianceRaster?.status;
  const rawDepth = props.surfaceKind === 'depth' ? props[name] : undefined;
  const cameraKind =
    depthRaster?.cameraKind ??
    (rawDepth && 'cameraKind' in rawDepth ? rawDepth.cameraKind : undefined);
  const depthKind =
    depthRaster?.depthKind ??
    (rawDepth && 'depthKind' in rawDepth ? rawDepth.depthKind : undefined);
  const splatDepth =
    depthRaster?.splatDepth ?? ('splatDepth' in epoch ? epoch.splatDepth : undefined);
  const metadataViews: [string, GraphDataView][] = [];
  const lossPorts: SplatChangeLossPort[] = [];

  if (props.surfaceKind === 'depth') {
    validateRequirement(
      id,
      depthKind === 'z',
      `${name}.depthKind must be 'z' for change detection`
    );
    validateRequirement(
      id,
      cameraKind === 'perspective' || cameraKind === 'orthographic',
      `${name}.cameraKind must be 'perspective' or 'orthographic'`
    );
  } else {
    validateRequirement(
      id,
      depthRaster === undefined,
      `${name}.depthRaster requires surfaceKind 'depth'`
    );
  }
  if (props.surfaceKind === 'depth' || splatDepth !== undefined || varianceRaster) {
    validateRequirement(
      id,
      splatDepth === 'center' || splatDepth === 'ray-maximum',
      `${name}.splatDepth must be 'center' or 'ray-maximum'`
    );
  }
  for (const [path, raster] of [
    ['depthRaster', depthRaster],
    ['varianceRaster', varianceRaster]
  ] as const) {
    if (!raster) continue;
    validateRequirement(
      id,
      raster.width === props.width && raster.height === props.height,
      `${name}.${path} must match width and height`
    );
    const label = `${name}.${path}.cameraParameters`;
    validateSinglePackedView(raster.cameraParameters, ['float32'], `${id} ${label}`);
    validateViewLength(id, label, raster.cameraParameters, GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
    metadataViews.push([label, raster.cameraParameters]);
  }
  if (varianceRaster) {
    validateRequirement(
      id,
      epoch.variance === undefined &&
        epoch.varianceValidity === undefined &&
        epoch.varianceStatus === undefined,
      `${name}.varianceRaster supplies its own variance, varianceValidity and varianceStatus`
    );
    validateRequirement(
      id,
      varianceRaster.depthKind === 'z' &&
        varianceRaster.cameraKind === (cameraKind ?? 'orthographic') &&
        varianceRaster.splatDepth === splatDepth,
      `${name}.varianceRaster must match the surface camera kind, z units and splatDepth`
    );
    validateRequirement(
      id,
      varianceRaster.validity != null,
      `${name}.varianceRaster.validity must be given`
    );
    validateRequirement(id, varianceStatus != null, `${name}.varianceRaster.status must be given`);
  }
  if (depthRaster) {
    validateRequirement(
      id,
      epoch.surface === undefined &&
        epoch.validity === undefined &&
        epoch.surfaceStatus === undefined,
      `${name}.depthRaster supplies its own surface, validity and surfaceStatus`
    );
    validateRequirement(
      id,
      statistic === 'first-surface' ||
        statistic === 'expected' ||
        statistic === 'median' ||
        statistic === 'maximum-weight',
      `${name}.depthRaster.statistic must be expected, median, first-surface or maximum-weight`
    );
    validateRequirement(id, depthStatus != null, `${name}.depthRaster.status must be given`);
  }

  const surface = depthRaster?.depth ?? epoch.surface;
  const validity = depthRaster?.validity ?? epoch.validity;
  validateRequirement(id, surface != null, `${name}.surface must be given`);
  validateRequirement(id, validity != null, `${name}.validity must be given`);
  const input = {
    surface,
    validity,
    perspective: cameraKind === 'perspective',
    variance: variance ?? epoch.variance,
    varianceValidity: varianceRaster?.validity ?? epoch.varianceValidity,
    opacity: epoch.opacity,
    opacityValidity: epoch.opacityValidity,
    colors: epoch.colors,
    colorValidity: epoch.colorValidity
  };
  for (const [band, mask, view, validity] of [
    ['variance', 'varianceValidity', input.variance, input.varianceValidity],
    ['opacity', 'opacityValidity', input.opacity, input.opacityValidity],
    ['colors', 'colorValidity', input.colors, input.colorValidity]
  ] as const) {
    validateRequirement(
      id,
      validity === undefined || view !== undefined,
      `${name}.${mask} requires ${name}.${band}`
    );
  }
  const statusInputs: [string, GPUSplatChangeDetectionInputStatus | undefined][] = [
    ['status', epoch.status],
    [depthRaster ? 'depthRaster.status' : 'surfaceStatus', depthStatus ?? epoch.surfaceStatus],
    [
      varianceRaster ? 'varianceRaster.status' : 'varianceStatus',
      varianceStatus ?? epoch.varianceStatus
    ],
    ['opacityStatus', epoch.opacityStatus],
    ['colorStatus', epoch.colorStatus]
  ];
  for (const [field, status] of statusInputs) {
    const path = `${name}.${field}`;
    const captured = readStatus(path, status, LOSS_FIELDS);
    if (field === 'depthRaster.status') validateSplatDepthStatus(id, path, captured);
    for (const [diagnostic, view] of Object.entries(captured)) {
      if (view !== undefined && !LOSS_FIELDS.some(indicator => indicator === diagnostic)) {
        metadataViews.push([`${path}.${diagnostic}`, view]);
      }
    }
    for (const indicator of LOSS_FIELDS) {
      const view = captured[indicator];
      if (view !== undefined) {
        lossPorts.push({
          path: `${path}.${indicator}`,
          view,
          completeValue: indicator === 'complete' ? 1 : 0
        });
      }
    }
  }
  return {
    input: Object.freeze(input),
    lossPorts,
    metadataViews,
    splatDepth,
    cameraKind,
    statistic
  };
}

function getPhysicalBuffer(view: GraphDataView) {
  return getGraphViewBufferIdentity(view);
}

/**
 * Compares two aligned, row-major surface rasters from a common camera or nadir grid in a local
 * Cartesian scene frame. Use the same length unit for both surveys. The signed difference is
 * `after - before`; the detection level is
 * `max(minimumLevelOfDetection, confidenceMultiplier * sqrt(beforeVariance + afterVariance + registrationError²))`.
 * Strict exceedances yield class 1 (gain) and class 2 (loss). For depth these mean farther from
 * and closer to the common camera, respectively. The signed z score is
 * `difference / (levelOfDetection / confidenceMultiplier)`, clamped to ±1,000,000. At zero
 * detection level it is zero for equality and reaches the signed clamp for nonzero change.
 *
 * Surface validity governs appearance and disappearance. A nonpositive perspective z is absent.
 * Orthographic z may be signed. A zero auxiliary validity skips only that band. With both surfaces
 * present and a supplied variance band masked, the measured difference is preserved and class 5
 * and validity zero withhold detection and significance. A masked color skips RGB comparison.
 * A masked opacity skips opacity validation. An omitted variance band contributes zero variance.
 * A nonfinite unmasked value, negative unmasked variance or out-of-range unmasked opacity yields
 * class 5. Invalid settings or unrepresentable surface arithmetic also give class 5.
 * RGB distance uses stored RGB without alpha, saturating to the largest finite float32. It is zero
 * when either color or surface is unavailable. The color change bit requires class 0.
 *
 * For depth use a typed GPUSplatDepth raster, or supply raw camera z with depthKind, cameraKind
 * and splatDepth. Perspective range is rejected. A typed variance raster must match the surface's
 * shape, camera kind, units and Gaussian depth sampling. Two typed depth rasters must use the
 * same statistic. Match a default DSM to DepthVariance
 * configured with splatDepth 'ray-maximum' and the same scene, frame and walk settings. A centre
 * DSM uses centre-z variance. Under nadir projection Var(topElevation - z) = Var(z).
 *
 * Compile-time: id, width, height, surfaceKind, view shapes and optional input/output presence.
 * Per-frame: before and after raster contents, all five packed settings, and the output contents.
 * Each axis is capped by GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) for image addressing. The
 * pixel cap GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS (4,194,304) bounds scratch and RGBA
 * binding sizes and reserves at most 23 bits for the integer sum's term count. Actual storage
 * bindings must also fit the device's limits. Every raster uses a single packed view. The
 * confidence multiplier must be at least 2^-126, so its float32 encoding is positive and normal.
 *
 * On each submission, changedCount totals classes 1–4, gainCount and lossCount total classes
 * 1 and 2, and nonfinitePixelCount counts class-5 pixels with nonfinite values in unmasked rasters.
 * The optional candidateOverflow output is required when either epoch supplies loss evidence.
 * It is one for a nonzero candidateOverflow, overflow or precisionCullCount, or a complete word other than one, in any
 * supplied per-band status or epoch status. The class and volume outputs describe available inputs.
 * Optional
 * elevation gainVolume and signed lossVolume sum the matching float32 `difference * cellArea`
 * terms with separate deterministic 96-bit fixed-point sums, decoded to float32. If the largest
 * term has binary exponent E and the pixel count has bit length h, the quantization error per
 * term is at most half a unit of size `2^(E + 1 + h - 95)` (E floored at -126), before float32
 * output rounding. Out-of-range volume is signed infinity. Zero area writes zero volume.
 *
 * Supply captures already rendered, registered and resampled onto the same grid or camera.
 * This comparison uses marginal variance, a uniform area for volume, and opacity for validation.
 * Normal float32 results are supported throughout. GPUs may flush subnormal values to zero.
 */
export class GPUSplatChangeDetection implements GPUCommandNodeProducer {
  /** Graph node ID prefix. */
  readonly id: string;
  /** Upper bound on the number of emitted command nodes for the validated shape. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: SplatChangeNodeProps;
  private readonly pixelCount: number;
  private readonly bindingViews: Record<string, GraphDataView>;
  private readonly metadataViews: readonly GraphDataView[];

  /** Snapshots port maps and validates the shape without reading any per-frame values. */
  constructor(props: GPUSplatChangeDetectionProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'width',
      'height',
      'surfaceKind',
      'before',
      'after',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? IDENTIFIER;
    this.id = id;
    const {width, height, surfaceKind, parameters} = fields;
    validateSplatImageSize(id, width, height);
    const pixelCount = width * height;
    this.pixelCount = pixelCount;
    validateCapacity(
      id,
      'width * height',
      pixelCount,
      1,
      GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS,
      'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS'
    );
    validateRequirement(
      id,
      surfaceKind === 'elevation' || surfaceKind === 'depth',
      "surfaceKind must be 'elevation' or 'depth'"
    );
    validateRequirement(id, fields.before != null, 'before must be given');
    validateRequirement(id, fields.after != null, 'after must be given');
    validateRequirement(id, fields.output != null, 'output must be given');
    const originalStatus = fields.output.status;
    validateSplatWritableStatus(id, originalStatus, STATUS_FIELDS);
    const status = captureConstructionFields(originalStatus, STATUS_FIELDS);
    const outputs = captureConstructionFields(fields.output, RASTER_FIELDS);
    const output = Object.freeze({...outputs, status});
    const hasColor = output.colorDifference !== undefined || output.colorChanged !== undefined;
    const volumeCount =
      Number(status.gainVolume !== undefined) + Number(status.lossVolume !== undefined);
    validateRequirement(
      id,
      volumeCount === 0 || surfaceKind === 'elevation',
      "output.status.gainVolume and output.status.lossVolume require surfaceKind 'elevation'"
    );
    const readStatus = createSplatInputStatusReader(id);
    const earlier = resolveEpoch(id, 'before', fields, readStatus);
    const later = resolveEpoch(id, 'after', fields, readStatus);
    const before = earlier.input;
    const after = later.input;
    validateRequirement(
      id,
      !hasColor || (before.colors !== undefined && after.colors !== undefined),
      'output.colorDifference and output.colorChanged require before.colors and after.colors'
    );
    validateRequirement(
      id,
      earlier.cameraKind === later.cameraKind &&
        (earlier.splatDepth === undefined ||
          later.splatDepth === undefined ||
          earlier.splatDepth === later.splatDepth),
      'before and after must use the same camera kind and splatDepth'
    );
    validateRequirement(
      id,
      earlier.statistic === undefined ||
        later.statistic === undefined ||
        earlier.statistic === later.statistic,
      'before.depthRaster.statistic and after.depthRaster.statistic must match when both are supplied'
    );
    const lossPorts = [...earlier.lossPorts, ...later.lossPorts];
    validateRequirement(
      id,
      lossPorts.length === 0 || status.candidateOverflow !== undefined,
      'output.status.candidateOverflow is required when before or after supplies loss evidence'
    );

    const inputs = [
      ...getRasterPorts(before, 'before').map(
        ([name, view, format]) => [name, view, format, pixelCount] as const
      ),
      ...getRasterPorts(after, 'after').map(
        ([name, view, format]) => [name, view, format, pixelCount] as const
      ),
      ...lossPorts.map(({path, view}) => [path, view, 'uint32', 1] as const),
      ['parameters', parameters, 'float32', GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH] as const
    ];
    const writable = [
      ['output.difference', output.difference, 'float32', pixelCount],
      ['output.levelOfDetection', output.levelOfDetection, 'float32', pixelCount],
      ['output.significance', output.significance, 'float32', pixelCount],
      ['output.changeClass', output.changeClass, 'uint32', pixelCount],
      ['output.validity', output.validity, 'uint32', pixelCount],
      ...(output.colorDifference !== undefined
        ? [['output.colorDifference', output.colorDifference, 'float32', pixelCount] as const]
        : []),
      ...(output.colorChanged !== undefined
        ? [['output.colorChanged', output.colorChanged, 'uint32', pixelCount] as const]
        : []),
      ['output.status.changedCount', status.changedCount, 'uint32', 1],
      ['output.status.gainCount', status.gainCount, 'uint32', 1],
      ['output.status.lossCount', status.lossCount, 'uint32', 1],
      ['output.status.nonfinitePixelCount', status.nonfinitePixelCount, 'uint32', 1],
      ...(status.candidateOverflow !== undefined
        ? [['output.status.candidateOverflow', status.candidateOverflow, 'uint32', 1] as const]
        : []),
      ...(status.gainVolume !== undefined
        ? [['output.status.gainVolume', status.gainVolume, 'float32', 1] as const]
        : []),
      ...(status.lossVolume !== undefined
        ? [['output.status.lossVolume', status.lossVolume, 'float32', 1] as const]
        : [])
    ] as const;
    const ports = [...inputs, ...writable];
    for (const [name, view, format, length] of ports) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    const metadataViews = [...earlier.metadataViews, ...later.metadataViews];
    const occupied = new Map<ReturnType<typeof getPhysicalBuffer>, string>(
      [...inputs, ...metadataViews].map(([name, view]) => [getPhysicalBuffer(view), name])
    );
    for (const [name, view] of writable) {
      const buffer = getPhysicalBuffer(view);
      const alias = occupied.get(buffer);
      validateRequirement(
        id,
        alias === undefined,
        `${name} and ${alias} must use distinct buffers`
      );
      occupied.set(buffer, name);
    }
    this.bindingViews = Object.fromEntries(ports.map(([name, view]) => [name, view]));
    this.metadataViews = metadataViews.map(([, view]) => view);
    this.props = Object.freeze({parameters, output, before, after, lossPorts});

    // Each packed GPUReduction emits a 256-way hierarchy and a publication pass.
    const reductionNodeCount = 1 + Math.max(1, Math.ceil(Math.log2(pixelCount) / 8));
    this.estimatedCommandNodeCount =
      4 +
      4 * reductionNodeCount +
      Number(hasColor) +
      Number(before.colors !== undefined) +
      Number(after.colors !== undefined) +
      (status.candidateOverflow ? getSplatChangeLossNodeCount(lossPorts.length) : 0) +
      6 * volumeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the comparison and reductions on the target graph without submitting work. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.metadataViews);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'epoch validation scratch',
      this.pixelCount * 12,
      'reduce width * height'
    );
    return createSplatChangeDetectionNodes(graph, this.id, this.props, this.pixelCount);
  }
}
