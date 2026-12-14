// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA
} from './splat-limits';
import {GPU_SPLAT_MAXIMUM_RAY_COUNT, SPLAT_RAY_MAXIMUM_DISTANCE} from './splat-ray-walk-nodes';

/** Default contributor and validation prefix. @internal */
export const SPLAT_LIDAR_IDENTIFIER = 'gpu-splat-simulate-lidar';
/** Accepted rotation dot-product error for float32 pose encodings. @internal */
export const SPLAT_LIDAR_RIGID_TOLERANCE = 1e-4;

const RADIANS_PER_DEGREE = Math.PI / 180;
const DEGREES_PER_QUARTER_TURN = 90;
const CARDINAL_COSINE_SINE = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1]
] as const;
const MAXIMUM_SEED = 0xffffffff;
const MINIMUM_NORMAL_FLOAT = 2 ** -126;

/** Compile-time scanner shape. The directions view contributes one beam per row. */
export type GPUSplatLiDARPatternProps =
  | {
      /** Rotating scanner, indexed by azimuth step then channel. */
      pattern: 'spinning';
      /** Number of elevation channels. */
      channelCount: number;
      /** Number of azimuth steps. */
      azimuthStepCount: number;
    }
  | {
      /** Pinhole scanner, indexed by row then column. */
      pattern: 'raster';
      /** Number of columns. */
      width: number;
      /** Number of rows. */
      height: number;
    }
  | {
      /** One sensor-frame direction vector per beam. */
      pattern: 'directions';
      /** Packed sensor directions. Their contents are per-frame. */
      directions: GraphDataView<'float32x3'>;
    };

/** Per-frame controls for the pose, response selection, intensity and optional noise. */
export type GPUSplatLiDARSettings = {
  /** Column-major rigid 4x4 transform from sensor (x forward, y left, z up) to scene. */
  sensorToSceneMatrix: readonly number[];
  /** Inclusive lower geometric and reported range, in scene units. Defaults to zero. */
  minimumRange?: number;
  /** Inclusive upper geometric and reported range. Defaults to the largest finite float32. */
  maximumRange?: number;
  /** Minimum contributing response alpha in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** First return's accumulated opacity threshold in [0, 1]. Defaults to 0.5. */
  firstSurfaceOpacity?: number;
  /** Minimum blending weight for the last return in [0, 1]. Defaults to 1 / 255. */
  lastReturnMinimumWeight?: number;
  /** A strictly larger gap between consecutive eligible peaks starts a layer. Defaults to 0.25. */
  layerGap?: number;
  /** Minimum blending weight for counting layers in [0, 1]. Defaults to 1 / 255. */
  layerMinimumWeight?: number;
  /** Enables squared inverse-distance scaling of intensity. Defaults to false. */
  rangeFalloff?: boolean;
  /** Positive normal float32 distance where falloff is one. Defaults to one scene unit. */
  referenceRange?: number;
  /** Nonnegative Gaussian range noise standard deviation. Defaults to zero. */
  rangeNoiseStandardDeviation?: number;
  /** Independent per-beam dropout probability in [0, 1]. Defaults to zero. */
  dropoutProbability?: number;
  /** Unsigned 32-bit Philox seed. Defaults to zero. */
  seed?: number;
} & (
  | {
      /** Rotating scanner. */
      pattern: 'spinning';
      /** Elevation in [-90, 90] of channel zero, including a one-channel scan. */
      minimumElevationDegrees: number;
      /** Elevation in [-90, 90] of the last channel for scans with at least two channels. */
      maximumElevationDegrees: number;
      /** Azimuth at step zero, in degrees from +x toward +y. */
      azimuthStartDegrees: number;
      /** Exclusive azimuth endpoint. The interval must span more than zero and at most 360 degrees. */
      azimuthEndDegrees: number;
    }
  | {
      /** Pinhole scanner. */
      pattern: 'raster';
      /** Full horizontal field of view in degrees, in (0, 180). */
      horizontalFieldOfViewDegrees: number;
      /** Full vertical field of view in degrees, in (0, 180). */
      verticalFieldOfViewDegrees: number;
    }
  | {
      /** Caller-supplied directions; no numeric pattern controls. */
      pattern: 'directions';
    }
);

type LidarPatternShape =
  | Extract<GPUSplatLiDARPatternProps, {pattern: 'spinning' | 'raster'}>
  | {pattern: 'directions'; directions: {length: number}};

/** Per-frame settings and beam layout for float64 host ray generation. */
export type SplatLiDARRaySettings = GPUSplatLiDARSettings &
  (
    | Extract<GPUSplatLiDARPatternProps, {pattern: 'spinning' | 'raster'}>
    | {
        /** Host sensor directions. Three consecutive numbers per beam. */
        pattern: 'directions';
        directions: ArrayLike<number>;
      }
  );

/** Unit ray in scene coordinates and its inclusive range gate. */
export type SplatLiDARRay = {
  /** Sensor origin in the scene frame. */
  origin: readonly [number, number, number];
  /** Normalized direction in the scene frame. */
  direction: readonly [number, number, number];
  /** Inclusive minimum range. */
  tMin: number;
  /** Inclusive maximum range. */
  tMax: number;
};

/** Float32 layout indices shared with the generated ray and product hooks. @internal */
export const SPLAT_LIDAR_PARAMETER_WORD = {
  patternFirst: 16,
  patternSecond: 17,
  azimuthStart: 18,
  azimuthSpan: 19,
  minimumRange: 20,
  maximumRange: 21,
  minimumAlpha: 22,
  firstSurfaceOpacity: 23,
  lastMinimumWeight: 24,
  layerGap: 25,
  layerMinimumWeight: 26,
  rangeFalloff: 27,
  referenceRange: 28,
  rangeNoise: 29,
  dropout: 30,
  seedLow: 31,
  seedHigh: 32
} as const;

/** Number of packed float32 words in a LiDAR parameter view. */
export const GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH = 33;

/** Gets the bounded ray count without reading direction data. */
export function getGPUSplatLiDARRayCount(patternProps: GPUSplatLiDARPatternProps): number {
  return getSplatLiDARRayCount(SPLAT_LIDAR_IDENTIFIER, patternProps);
}

/** Validates the scan shape with the contributor instance ID. @internal */
export function getSplatLiDARRayCount(id: string, shape: LidarPatternShape): number {
  validateRequirement(
    id,
    shape?.pattern === 'spinning' || shape?.pattern === 'raster' || shape?.pattern === 'directions',
    "pattern must be 'spinning', 'raster' or 'directions'"
  );
  let count: number;
  if (shape.pattern === 'directions') {
    validateRequirement(id, shape.directions != null, 'directions must be given');
    count = shape.directions.length;
  } else {
    const axes =
      shape.pattern === 'spinning'
        ? {channelCount: shape.channelCount, azimuthStepCount: shape.azimuthStepCount}
        : {width: shape.width, height: shape.height};
    for (const [name, value] of Object.entries(axes)) {
      validateCapacity(
        id,
        name,
        value,
        1,
        GPU_SPLAT_MAXIMUM_RAY_COUNT,
        'GPU_SPLAT_MAXIMUM_RAY_COUNT'
      );
    }
    count =
      shape.pattern === 'spinning'
        ? shape.channelCount * shape.azimuthStepCount
        : shape.width * shape.height;
  }
  validateCapacity(
    id,
    'ray count',
    count,
    0,
    GPU_SPLAT_MAXIMUM_RAY_COUNT,
    'GPU_SPLAT_MAXIMUM_RAY_COUNT'
  );
  return count;
}

/**
 * Packs a column-major pose (0–15), pattern words (16–19), inclusive gate (20–21),
 * alpha, opacity and weight thresholds (22–26), falloff flag and reference range (27–28),
 * standard deviation and dropout probability (29–30), and two 16-bit seed halves (31–32).
 * The spinning words are minimum elevation, maximum elevation, azimuth start and span in radians.
 * The raster words are the tangents of the horizontal and vertical half fields of view, then zeros.
 */
export function getGPUSplatSimulateLiDARParameterValues(
  settings: GPUSplatLiDARSettings
): Float32Array {
  return new Float32Array(getLidarParameterNumbers(settings));
}

/**
 * Generates the geometry of one beam with float64 arithmetic from host settings. A zero or
 * nonfinite supplied direction returns null. Spinning places channel zero at minimum elevation
 * and azimuth step zero at the interval start. Raster samples pixel centres, row zero at the
 * top and column zero at the left. This helper uses the supplied values before GPU encoding.
 * The returned unit vector can round the supplied beam ratios. For exact endpoint tests with
 * an identity rotation, pass the original direction vector to the ray oracle.
 */
export function getSplatLiDARRayOnCPU(
  settings: SplatLiDARRaySettings,
  rayIndex: number
): SplatLiDARRay | null {
  const id = SPLAT_LIDAR_IDENTIFIER;
  const parameters = getLidarParameterNumbers(settings);
  if (settings.pattern === 'directions') {
    validateRequirement(id, settings.directions != null, 'directions must be given');
  }
  const rayCount = getSplatLiDARRayCount(
    id,
    settings.pattern === 'directions'
      ? {pattern: 'directions', directions: {length: settings.directions.length / 3}}
      : settings
  );
  validateCapacity(id, 'rayIndex', rayIndex, 0, rayCount - 1);
  const {patternFirst, patternSecond, minimumRange, maximumRange} = SPLAT_LIDAR_PARAMETER_WORD;
  let forward: number;
  let left: number;
  let up: number;
  if (settings.pattern === 'spinning') {
    const channel = rayIndex % settings.channelCount;
    const elevationMinimum = settings.minimumElevationDegrees / DEGREES_PER_QUARTER_TURN;
    const elevationMaximum = settings.maximumElevationDegrees / DEGREES_PER_QUARTER_TURN;
    const elevation =
      channel === settings.channelCount - 1 && channel > 0
        ? elevationMaximum
        : elevationMinimum +
          (elevationMaximum - elevationMinimum) *
            (channel / Math.max(1, settings.channelCount - 1));
    const azimuth =
      (settings.azimuthStartDegrees % 360) / DEGREES_PER_QUARTER_TURN +
      ((settings.azimuthEndDegrees - settings.azimuthStartDegrees) / DEGREES_PER_QUARTER_TURN) *
        (Math.floor(rayIndex / settings.channelCount) / settings.azimuthStepCount);
    const [elevationCosine, elevationSine] = getLidarCosineSine(elevation);
    const [azimuthCosine, azimuthSine] = getLidarCosineSine(azimuth);
    forward = elevationCosine * azimuthCosine;
    left = elevationCosine * azimuthSine;
    up = elevationSine;
  } else if (settings.pattern === 'raster') {
    const column = rayIndex % settings.width;
    const row = Math.floor(rayIndex / settings.width);
    forward = 1;
    left = (1 - (2 * (column + 0.5)) / settings.width) * parameters[patternFirst];
    up = (1 - (2 * (row + 0.5)) / settings.height) * parameters[patternSecond];
  } else {
    forward = settings.directions[rayIndex * 3];
    left = settings.directions[rayIndex * 3 + 1];
    up = settings.directions[rayIndex * 3 + 2];
  }
  const scale = Math.max(Math.abs(forward), Math.abs(left), Math.abs(up));
  if (!(scale > 0) || !Number.isFinite(scale)) return null;
  forward /= scale;
  left /= scale;
  up /= scale;
  const sceneX = parameters[0] * forward + parameters[4] * left + parameters[8] * up;
  const sceneY = parameters[1] * forward + parameters[5] * left + parameters[9] * up;
  const sceneZ = parameters[2] * forward + parameters[6] * left + parameters[10] * up;
  const length = Math.hypot(sceneX, sceneY, sceneZ);
  return {
    origin: [parameters[12], parameters[13], parameters[14]],
    direction: [sceneX / length, sceneY / length, sceneZ / length],
    tMin: parameters[minimumRange],
    tMax: parameters[maximumRange]
  };
}

function getLidarCosineSine(quarterTurns: number): readonly [number, number] {
  if (Number.isInteger(quarterTurns)) {
    return CARDINAL_COSINE_SINE[(quarterTurns + 8) % 4];
  }
  const radians = quarterTurns * (Math.PI / 2);
  return [Math.cos(radians), Math.sin(radians)];
}

function getLidarParameterNumbers(settings: GPUSplatLiDARSettings): number[] {
  const id = SPLAT_LIDAR_IDENTIFIER;
  validateRequirement(id, settings != null, 'settings must be given');
  const pose = settings.sensorToSceneMatrix;
  validateRequirement(id, pose?.length === 16, 'sensorToSceneMatrix must contain 16 numbers');
  const numbers = Array.from(pose);
  for (const [index, value] of numbers.entries()) {
    validateFiniteNumber(id, `sensorToSceneMatrix[${index}]`, value);
  }
  const rotation = numbers.map(Math.fround);
  const isOrthonormal = [0, 4, 8].every((first, index, axes) =>
    axes.slice(index).every(second => {
      const dot =
        rotation[first] * rotation[second] +
        rotation[first + 1] * rotation[second + 1] +
        rotation[first + 2] * rotation[second + 2];
      return Math.abs(dot - Number(first === second)) <= SPLAT_LIDAR_RIGID_TOLERANCE;
    })
  );
  const determinant =
    rotation[0] * (rotation[5] * rotation[10] - rotation[6] * rotation[9]) +
    rotation[1] * (rotation[6] * rotation[8] - rotation[4] * rotation[10]) +
    rotation[2] * (rotation[4] * rotation[9] - rotation[5] * rotation[8]);
  validateRequirement(
    id,
    isOrthonormal &&
      determinant > 0 &&
      rotation[3] === 0 &&
      rotation[7] === 0 &&
      rotation[11] === 0 &&
      rotation[15] === 1,
    'sensorToSceneMatrix must be a rigid transform with a proper rotation and last row [0, 0, 0, 1]'
  );

  if (settings.pattern === 'spinning') {
    const {
      minimumElevationDegrees,
      maximumElevationDegrees,
      azimuthStartDegrees,
      azimuthEndDegrees
    } = settings;
    validateFiniteNumber(id, 'minimumElevationDegrees', minimumElevationDegrees, -90, 90);
    validateFiniteNumber(id, 'maximumElevationDegrees', maximumElevationDegrees, -90, 90);
    validateRequirement(
      id,
      minimumElevationDegrees <= maximumElevationDegrees,
      'minimumElevationDegrees must be at most maximumElevationDegrees'
    );
    validateFiniteNumber(id, 'azimuthStartDegrees', azimuthStartDegrees);
    validateFiniteNumber(id, 'azimuthEndDegrees', azimuthEndDegrees);
    const span = azimuthEndDegrees - azimuthStartDegrees;
    validateRequirement(
      id,
      span <= 360 && Math.fround(span * RADIANS_PER_DEGREE) >= MINIMUM_NORMAL_FLOAT,
      'azimuthEndDegrees minus azimuthStartDegrees must span (0, 360] degrees with a normal float32 radian encoding'
    );
    numbers.push(
      minimumElevationDegrees * RADIANS_PER_DEGREE,
      maximumElevationDegrees * RADIANS_PER_DEGREE,
      (azimuthStartDegrees % 360) * RADIANS_PER_DEGREE,
      span * RADIANS_PER_DEGREE
    );
  } else if (settings.pattern === 'raster') {
    for (const name of ['horizontalFieldOfViewDegrees', 'verticalFieldOfViewDegrees'] as const) {
      const degrees = settings[name];
      validateFiniteNumber(id, name, degrees, 0, 180);
      const tangent = Math.tan((degrees / 2) * RADIANS_PER_DEGREE);
      validateRequirement(
        id,
        degrees > 0 && degrees < 180 && Math.fround(tangent) >= MINIMUM_NORMAL_FLOAT,
        `${name} must be in (0, 180) with a normal float32 half-angle tangent`
      );
      numbers.push(tangent);
    }
    numbers.push(0, 0);
  } else {
    validateRequirement(
      id,
      settings.pattern === 'directions',
      "pattern must be 'spinning', 'raster' or 'directions'"
    );
    numbers.push(0, 0, 0, 0);
  }

  const minimumRange = settings.minimumRange ?? 0;
  const maximumRange = settings.maximumRange ?? SPLAT_RAY_MAXIMUM_DISTANCE;
  validateFiniteNumber(id, 'minimumRange', minimumRange, 0);
  validateFiniteNumber(id, 'maximumRange', maximumRange, 0);
  validateRequirement(
    id,
    minimumRange <= maximumRange,
    'minimumRange must be at most maximumRange'
  );
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const firstSurfaceOpacity =
    settings.firstSurfaceOpacity ?? GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY;
  const lastReturnMinimumWeight =
    settings.lastReturnMinimumWeight ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const layerGap = settings.layerGap ?? 0.25;
  const layerMinimumWeight = settings.layerMinimumWeight ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const referenceRange = settings.referenceRange ?? 1;
  const rangeNoiseStandardDeviation = settings.rangeNoiseStandardDeviation ?? 0;
  const dropoutProbability = settings.dropoutProbability ?? 0;
  for (const [name, value] of Object.entries({
    minimumAlpha,
    firstSurfaceOpacity,
    lastReturnMinimumWeight,
    layerMinimumWeight,
    dropoutProbability
  })) {
    validateFiniteNumber(id, name, value, 0, 1);
  }
  validateFiniteNumber(id, 'layerGap', layerGap, 0);
  validateFiniteNumber(id, 'referenceRange', referenceRange, MINIMUM_NORMAL_FLOAT);
  validateFiniteNumber(id, 'rangeNoiseStandardDeviation', rangeNoiseStandardDeviation, 0);
  validateRequirement(
    id,
    settings.rangeFalloff === undefined || typeof settings.rangeFalloff === 'boolean',
    'rangeFalloff must be a boolean'
  );
  const seed = settings.seed ?? 0;
  validateCapacity(id, 'seed', seed, 0, MAXIMUM_SEED);
  numbers.push(
    minimumRange,
    maximumRange,
    minimumAlpha,
    firstSurfaceOpacity,
    lastReturnMinimumWeight,
    layerGap,
    layerMinimumWeight,
    Number(settings.rangeFalloff ?? false),
    referenceRange,
    rangeNoiseStandardDeviation,
    dropoutProbability,
    seed & 0xffff,
    seed >>> 16
  );
  return numbers;
}
