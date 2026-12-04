// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import {
  createGPUSpatialFrameFromCRS,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {getWKTLinearUnitFactors} from '../../analysis-core/representation-contract/wkt-linear-units';
import {validateParameterTarget, validateRasterGridOrthogonal} from '../raster-band-utils';
import {getDeepWaterWavelength, WAVE_MINIMUM_DISPERSION_DEPTH} from './wave-dispersion';

export const WAVE_REFRACTION_ID = 'wave-refraction';

/**
 * Most direction bins one contributor traces. Each bin has three parameter words, and sixteen bins
 * resolve a cos^2s spread to well under the error of the ray deposit.
 */
export const GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS = 16;

/**
 * Most period bins one contributor traces. Eight resolve the peak and its shoulders while
 * bounding the multiplier on both medium scratch and ray invocations.
 */
export const GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS = 8;

/** Float32 words per direction bin. */
export const WAVE_REFRACTION_BIN_STRIDE = 3;

/** Float32 words per period bin. */
export const WAVE_REFRACTION_PERIOD_BIN_STRIDE = 2;

const DIRECTION_BIN_START = 8;

/** Original parameter length, still accepted for the single-period uniform boundary. */
export const WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH =
  DIRECTION_BIN_START + WAVE_REFRACTION_BIN_STRIDE * GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS;

const PERIOD_BIN_END =
  WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH +
  WAVE_REFRACTION_PERIOD_BIN_STRIDE * GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS;

/** Parameter slots read by the kernels. */
export const WAVE_REFRACTION_SLOTS = {
  cellSize: 0,
  angularFrequency: 1,
  waterLevel: 2,
  minimumDepth: 3,
  stepSize: 4,
  deepWaterDepth: 5,
  arrivalBin: 6,
  /** First of `[directionColumn, directionRow, weight]` per bin. */
  bins: DIRECTION_BIN_START,
  /** First of `[angularFrequency, weight]` per period bin. */
  periodBins: WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH,
  arrivalPeriodBin: PERIOD_BIN_END,
  rowNorthSign: PERIOD_BIN_END + 1,
  /** First of the direction offsets, in radians, for the varying boundary. */
  directionOffsets: PERIOD_BIN_END + 2,
  directionBinCount: PERIOD_BIN_END + 2 + GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS,
  periodBinCount: PERIOD_BIN_END + 3 + GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS
} as const;

/** Number of float32 values in the wave-refraction parameter block. */
export const GPU_WAVE_REFRACTION_PARAMETER_LENGTH = WAVE_REFRACTION_SLOTS.periodBinCount + 1;

// The default spans about 78% of Pierson–Moskowitz energy and 85% of standard JONSWAP energy.
const DEFAULT_FREQUENCY_RANGE = [0.7, 1.5] as const;
const DEFAULT_PEAK_ENHANCEMENT = 3.3;

/** Practical spectrum limits keep eight bins concentrated around the peak. */
const MINIMUM_FREQUENCY_RATIO = 0.5;
const MAXIMUM_FREQUENCY_RATIO = 2;
const MAXIMUM_PEAK_ENHANCEMENT = 10;

/**
 * Physical energy-to-density cap for the extended accumulators. At the maximum launch
 * capacity of 2^19 cell spacings and 2^16 steps, density is bounded by 2^35 and
 * energy by 2^45, before allowing for float32 weight and fixed-point rounding.
 *
 * @internal
 */
export const WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY = 1024;

/** Covers roundoff in the launch/destination group speed ratio at the clipping limit. @internal */
export const WAVE_REFRACTION_ENERGY_LIMIT_ROUNDOFF = 8 * 2 ** -23;

/** Ray capacity of one period and direction pair. @internal */
export function getWaveRefractionRaysPerBin(
  width: number,
  height: number,
  raysPerCell: number,
  hasBoundary: boolean
): number {
  return hasBoundary
    ? 2 * (width + height) * raysPerCell
    : Math.ceil(Math.hypot(width, height) * raysPerCell);
}

/**
 * Smallest step, as a divisor of the longer grid side: 2^17. A float32 coordinate at the far edge
 * of the grid then resolves a step into at least 64 parts.
 */
export const WAVE_REFRACTION_STEPS_PER_COORDINATE = 131072;

// Float32 endpoints of the supported wind-wave and swell band (about 0.628 ms to
// 17.45 h for one bin). A spectrum has to keep every sampled frequency within it.
const MINIMUM_ANGULAR_FREQUENCY = Math.fround(1e-4);
const MAXIMUM_ANGULAR_FREQUENCY = Math.fround(1e4);

function validatePeriodFrequency(angularFrequency: number): void {
  validateFiniteNumber(
    WAVE_REFRACTION_ID,
    'period angular frequency (radians per second)',
    angularFrequency,
    MINIMUM_ANGULAR_FREQUENCY,
    MAXIMUM_ANGULAR_FREQUENCY
  );
}

/** Default depth, in metres, at which a ray stops. */
export const GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH = 0.25;

/** Default ray step in cells. */
export const GPU_WAVE_REFRACTION_DEFAULT_STEP_SIZE = 0.5;

/**
 * Default `deepWaterDepth` as a fraction of the deep-water wavelength. At a relative depth of 0.2
 * the phase speed is within about 11% of its deep-water value, so a wave that reached the open
 * boundary there has refracted little.
 */
export const GPU_WAVE_REFRACTION_DEEP_WATER_DEPTH_FRACTION = 0.2;

/** Settings packed by {@link getGPUWaveRefractionParameterValues}. All are per-frame. */
export type GPUWaveRefractionSettings = {
  /** Wave period in seconds. With multiple period bins this is the spectral peak period. */
  period: number;
  /**
   * Direction the waves come from on a uniform open boundary, in degrees clockwise from grid
   * north (the convention of wave forecasts and buoys). Grid north is the direction of decreasing
   * rows when the grid's rows advance south, and of increasing rows otherwise.
   */
  directionFromDegrees: number;
  /**
   * Exponent `s` of a `cos^2s` directional distribution about the mean direction. Omit it for a
   * single direction. Long swell is narrow (25 to 75) and wind sea is broad (about 5).
   */
  spreadingExponent?: number;
  /** Must equal the contributor's compiled `directionBinCount`. Defaults to 1. */
  directionBinCount?: number;
  /** Weights from the bin centre or its integrated energy. Defaults to `'centre'`. */
  directionWeighting?: 'centre' | 'integrated';
  /** Must equal the contributor's compiled `periodBinCount`. Defaults to 1. */
  periodBinCount?: number;
  /** JONSWAP peak enhancement from 1 (Pierson–Moskowitz) to 10. Defaults to 3.3. */
  peakEnhancement?: number;
  /**
   * Lower and upper frequency bounds as multiples of the peak frequency. Bounds must be
   * distinct, straddle or touch the peak, and lie in [0.5, 2]. Defaults to [0.7, 1.5].
   */
  frequencyRange?: readonly [number, number];
  /** Still-water level in the units and datum of the elevation band. Defaults to 0. */
  waterLevel?: number;
  /**
   * Water depth at which a ray stops and below which a cell is dry, at least 0.05 m: the
   * dispersion solver does not go shallower. Defaults to 0.25.
   */
  minimumDepth?: number;
  /**
   * Ray step in cells, at most 1 and at least the longer grid side over 131072, so a step still
   * moves a float32 grid coordinate. Defaults to 0.5.
   */
  stepSize?: number;
  /**
   * Depth below which an open-boundary cell counts as shallow for `boundaryShare`. Defaults to
   * 0.2 of the deep-water wavelength.
   */
  deepWaterDepth?: number;
};

/** One direction bin: an angle from the mean direction, clockwise in radians, and its weight. */
export type WaveDirectionBin = {offset: number; weight: number};

/** One period bin: angular frequency in radians per second and its share of train energy. */
export type WavePeriodBin = {angularFrequency: number; weight: number};

/**
 * Samples the JONSWAP spectrum at the midpoints of equal-width frequency bins and normalises the
 * weights over the selected band. A single bin carries the exact supplied period.
 */
export function getWavePeriodBins(
  period: number,
  binCount: number,
  peakEnhancement = DEFAULT_PEAK_ENHANCEMENT,
  frequencyRange: readonly [number, number] = DEFAULT_FREQUENCY_RANGE
): WavePeriodBin[] {
  const id = WAVE_REFRACTION_ID;
  validateFiniteNumber(id, 'period', period, Number.MIN_VALUE);
  validateCapacity(id, 'periodBinCount', binCount, 1, GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS);
  // A peak enhancement above 10 makes narrow peaks poorly resolved at the supported bin counts.
  validateFiniteNumber(id, 'peakEnhancement', peakEnhancement, 1, MAXIMUM_PEAK_ENHANCEMENT);
  const [minimum, maximum] = frequencyRange;
  validateFiniteNumber(id, 'frequencyRange[0]', minimum, MINIMUM_FREQUENCY_RATIO, 1);
  validateFiniteNumber(id, 'frequencyRange[1]', maximum, 1, MAXIMUM_FREQUENCY_RATIO);
  validateRequirement(id, minimum < maximum, 'frequencyRange must have distinct bounds');
  const peak = (2 * Math.PI) / period;
  validatePeriodFrequency(peak);
  if (binCount === 1) return [{angularFrequency: peak, weight: 1}];

  const bins: WavePeriodBin[] = [];
  let total = 0;
  for (let bin = 0; bin < binCount; bin++) {
    const frequencyRatio = minimum + ((bin + 0.5) * (maximum - minimum)) / binCount;
    const peakWidth = frequencyRatio < 1 ? 0.07 : 0.09;
    const peakShape = Math.exp(-0.5 * ((frequencyRatio - 1) / peakWidth) ** 2);
    const weight =
      frequencyRatio ** -5 * Math.exp(-1.25 / frequencyRatio ** 4) * peakEnhancement ** peakShape;
    const angularFrequency = peak * frequencyRatio;
    validatePeriodFrequency(angularFrequency);
    bins.push({angularFrequency, weight});
    total += weight;
  }
  for (const bin of bins) bin.weight /= total;
  return bins;
}

// Positive nodes and corresponding weights of the eight-point Gauss–Legendre rule on [-1, 1].
// The symmetric nodes also cover the negative half. Eight points resolve the smooth density
// across the widest supported bin, even when one bin spans the whole truncated distribution.
const DIRECTION_QUADRATURE = [
  [0.1834346424956498, 0.362683783378362],
  [0.525532409916329, 0.3137066458778873],
  [0.7966664774136267, 0.2223810344533745],
  [0.9602898564975363, 0.1012285362903763]
] as const;

function integrateWaveDirectionBin(
  centre: number,
  halfBinWidth: number,
  spreadingExponent: number
): number {
  const getDensity = (offset: number) => {
    // log(cos(offset / 2)) in a form that retains small offsets for very narrow spreads.
    const logCosine = Math.log1p(-2 * Math.sin(offset / 4) ** 2);
    return Math.exp(2 * (spreadingExponent * logCosine));
  };
  let integral = 0;
  for (const [node, weight] of DIRECTION_QUADRATURE) {
    const distance = node * halfBinWidth;
    integral += weight * (getDensity(centre - distance) + getDensity(centre + distance));
  }
  return halfBinWidth * integral;
}

/**
 * Samples a `cos^2s` directional distribution in `binCount` equal-width bins across 2.5 standard
 * deviations either side of the mean (at most a quarter turn). Offsets are bin centres. Weights
 * sum to one and use centre samples by default or eight-point Gauss–Legendre integration.
 * Without an exponent every bin has zero offset and carries an equal weight.
 */
export function getWaveDirectionBins(
  spreadingExponent: number | undefined,
  binCount: number,
  directionWeighting: GPUWaveRefractionSettings['directionWeighting'] = 'centre'
): WaveDirectionBin[] {
  validateRequirement(
    WAVE_REFRACTION_ID,
    directionWeighting === 'centre' || directionWeighting === 'integrated',
    "directionWeighting must be 'centre' or 'integrated'"
  );
  if (spreadingExponent === undefined) {
    return Array.from({length: binCount}, () => ({offset: 0, weight: 1 / binCount}));
  }
  // The circular standard deviation of cos^2s is close to sqrt(2 / (s + 1)) radians.
  const standardDeviation = Math.sqrt(2 / (spreadingExponent + 1));
  const halfWidth = Math.min(2.5 * standardDeviation, Math.PI / 2);
  const bins: WaveDirectionBin[] = [];
  let total = 0;
  for (let bin = 0; bin < binCount; bin++) {
    const offset = -halfWidth + ((bin + 0.5) * 2 * halfWidth) / binCount;
    const weight =
      directionWeighting === 'integrated'
        ? integrateWaveDirectionBin(offset, halfWidth / binCount, spreadingExponent)
        : Math.cos(offset / 2) ** (2 * spreadingExponent);
    bins.push({offset, weight});
    total += weight;
  }
  for (const bin of bins) bin.weight /= total;
  return bins;
}

/**
 * Returns the unit vector of travel in grid axes `[column, row]` for a compass bearing of travel
 * in degrees clockwise from grid north.
 */
export function getWaveTravelVector(
  bearingDegrees: number,
  grid: GPURasterMetadata
): [number, number] {
  const bearing = (bearingDegrees * Math.PI) / 180;
  // Rows advance south when the affine row term is negative, so north is toward decreasing rows.
  return [Math.sin(bearing), Math.cos(bearing) * Math.sign(grid.affine[4])];
}

/**
 * Checks the grid a wave contributor accepts and returns its cell size: axis-aligned, square
 * cells in metres with columns advancing east.
 *
 * @internal
 */
export function validateWaveRefractionGrid(id: string, grid: GPURasterMetadata): number {
  validateRasterGridOrthogonal(id, grid);
  validateWaveGridMetres(id, grid);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  validateRequirement(
    id,
    rowX === 0 && columnY === 0 && columnX > 0,
    'grid must be axis aligned with columns advancing east'
  );
  const cellSize = columnX;
  validateRequirement(
    id,
    Math.abs(Math.abs(rowY) - cellSize) <= 1e-6 * cellSize,
    'grid cells must be square: the ray step is isotropic in cell units'
  );
  validateFiniteNumber(id, 'grid cell size', cellSize, Number.MIN_VALUE);
  return cellSize;
}

/** Requires the two cell centres per axis needed by the medium gradients. @internal */
export function validateWaveRefractionGridDimensions(id: string, grid: GPURasterMetadata): void {
  validateRequirement(
    id,
    grid.width >= 2 && grid.height >= 2,
    'grid must have at least two cells on each axis for bilinear sampling'
  );
}

const HORIZONTAL_WKT_CRS =
  /^(BOUNDCRS|COMPOUNDCRS|COMPD_CS|GEOGCS|GEOGCRS|GEOGRAPHICCRS|GEODCRS|GEODETICCRS|PROJCS|PROJCRS|PROJECTEDCRS|GEOCCS|ENGCRS|ENGINEERINGCRS|LOCAL_CS|DERIVEDPROJCRS)$/i;

/** Null denotes a known CRS without a horizontal component, while undefined denotes opaque metadata. */
function getHorizontalWKT(root: WKTCRSNode): WKTCRSNode | null | undefined {
  if (/^(VERTCRS|VERT_CS|VERTICALCRS|TIMECRS|TEMPORALCRS|PARAMETRICCRS)$/i.test(root.keyword)) {
    return null;
  }
  if (/^BOUNDCRS$/i.test(root.keyword)) {
    for (const source of root.values) {
      if (source.type !== 'node' || !/^SOURCECRS$/i.test(source.keyword)) continue;
      const definition = source.values.find(value => value.type === 'node');
      return definition && getHorizontalWKT(definition);
    }
    return undefined;
  }
  if (/^(COMPOUNDCRS|COMPD_CS)$/i.test(root.keyword)) {
    for (const component of root.values) {
      if (component.type !== 'node' || !HORIZONTAL_WKT_CRS.test(component.keyword)) continue;
      const horizontal = getHorizontalWKT(component);
      if (horizontal) return horizontal;
    }
    return null;
  }
  return root;
}

function getHorizontalProjectionJSON(
  projection: unknown
): Record<string, unknown> | null | undefined {
  if (!projection || typeof projection !== 'object' || Array.isArray(projection)) return undefined;
  const definition = projection as Record<string, unknown>;
  switch (definition['type']) {
    case 'BoundCRS':
      return getHorizontalProjectionJSON(definition['source_crs']);
    case 'CompoundCRS': {
      const components = definition['components'];
      if (!Array.isArray(components)) return undefined;
      for (const component of components) {
        const horizontal = getHorizontalProjectionJSON(component);
        if (horizontal) return horizontal;
      }
      return null;
    }
    case 'VerticalCRS':
    case 'DerivedVerticalCRS':
    case 'TemporalCRS':
    case 'DerivedTemporalCRS':
    case 'ParametricCRS':
    case 'DerivedParametricCRS':
      return null;
    default:
      return definition;
  }
}

/** Opaque or absent definitions leave the documented metre contract with the caller. */
function validateWaveGridMetres(id: string, grid: GPURasterMetadata): void {
  const crs = grid.coordinateReferenceSystem;
  if (!crs) return;
  const message = 'grid.coordinateReferenceSystem must use Cartesian metre units';
  if (crs.authority) {
    const {id: authority, unit} = createGPUSpatialFrameFromCRS(crs.authority);
    validateRequirement(
      id,
      !/^EPSG:(4258|4267|4269|4979|9707)$/.test(authority) &&
        (unit === undefined || unit.metersPerUnit === 1),
      message
    );
  }
  if (crs.wellKnownText) {
    const horizontal = getHorizontalWKT(parseWKTCRS(crs.wellKnownText).root);
    validateRequirement(id, horizontal !== null, message);
    if (horizontal) {
      const ellipsoidal = horizontal.values.some(value => {
        if (value.type !== 'node' || !/^CS$/i.test(value.keyword)) return false;
        const [subtype] = value.values;
        return subtype?.type === 'enumeration' && /^ellipsoidal$/i.test(subtype.value);
      });
      validateRequirement(
        id,
        !ellipsoidal && !/^(GEOGCS|GEOGCRS|GEOGRAPHICCRS)$/i.test(horizontal.keyword),
        message
      );
      const horizontalAxes = horizontal.values.filter(value => {
        if (value.type !== 'node' || !/^AXIS$/i.test(value.keyword)) return true;
        const direction = value.values[1];
        return direction?.type !== 'enumeration' || !/^(up|down)$/i.test(direction.value);
      });
      const horizontalUnits = getWKTLinearUnitFactors(
        id,
        {...horizontal, values: horizontalAxes},
        message
      );
      validateRequirement(
        id,
        horizontalUnits.every(factor => factor === 1),
        message
      );
    }
  }
  const projection = getHorizontalProjectionJSON(crs.projectionJson);
  validateRequirement(id, projection !== null, message);
  if (projection) {
    validateRequirement(id, projection['type'] !== 'GeographicCRS', message);
    const system = projection['coordinate_system'] as
      | {subtype?: string; axis?: {direction?: string; unit?: unknown}[]}
      | undefined;
    validateRequirement(id, system?.subtype !== 'ellipsoidal', message);
    for (const {unit, direction} of system?.axis ?? []) {
      if (unit === undefined || /^(up|down)$/i.test(direction ?? '')) continue;
      const isMetre =
        typeof unit === 'string'
          ? /^(metre|meter|m)$/i.test(unit)
          : unit !== null &&
            typeof unit === 'object' &&
            'type' in unit &&
            unit.type === 'LinearUnit' &&
            'conversion_factor' in unit &&
            unit.conversion_factor === 1;
      validateRequirement(id, isMetre, message);
    }
  }
}

/**
 * Packs the per-frame parameters of `GPUWaveRefraction`:
 * `[cellSize, angularFrequency, waterLevel, minimumDepth, stepSize, deepWaterDepth, arrivalBin, 0]`
 * followed by `[directionColumn, directionRow, weight]` for each of sixteen direction bins. Bins
 * past `directionBinCount` have zero weight. The extended block adds eight
 * `[angularFrequency, weight]` pairs, the arrival period bin, the grid north sign, and sixteen
 * direction offsets, then the direction and period bin counts. A legacy-length target is
 * accepted for single-period uniform launches.
 */
export function getGPUWaveRefractionParameterValues(
  settings: GPUWaveRefractionSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_WAVE_REFRACTION_PARAMETER_LENGTH)
): Float32Array {
  const id = WAVE_REFRACTION_ID;
  const periodBinCount = settings.periodBinCount ?? 1;
  const periodBins = getWavePeriodBins(
    settings.period,
    periodBinCount,
    settings.peakEnhancement,
    settings.frequencyRange
  );
  validateParameterTarget(
    id,
    target,
    periodBinCount === 1
      ? WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH
      : GPU_WAVE_REFRACTION_PARAMETER_LENGTH
  );
  const cellSize = validateWaveRefractionGrid(id, grid);
  validateFiniteNumber(id, 'directionFromDegrees', settings.directionFromDegrees);
  const directionBinCount = settings.directionBinCount ?? 1;
  validateCapacity(
    id,
    'directionBinCount',
    directionBinCount,
    1,
    GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS
  );
  if (settings.spreadingExponent !== undefined) {
    validateFiniteNumber(id, 'spreadingExponent', settings.spreadingExponent, Number.MIN_VALUE);
  }
  const bins = getWaveDirectionBins(
    settings.spreadingExponent,
    directionBinCount,
    settings.directionWeighting
  );
  const waterLevel = settings.waterLevel ?? 0;
  const minimumDepth = settings.minimumDepth ?? GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH;
  const stepSize = settings.stepSize ?? GPU_WAVE_REFRACTION_DEFAULT_STEP_SIZE;
  const deepWaterDepth =
    settings.deepWaterDepth ??
    GPU_WAVE_REFRACTION_DEEP_WATER_DEPTH_FRACTION * getDeepWaterWavelength(settings.period);
  validateFiniteNumber(id, 'waterLevel', waterLevel);
  validateFiniteNumber(id, 'minimumDepth', minimumDepth, WAVE_MINIMUM_DISPERSION_DEPTH);
  // A grid coordinate near the far edge has a float32 spacing of about the side over 2^23. A
  // shorter step than 64 of those would be rounded away or badly quantized.
  validateFiniteNumber(
    id,
    'stepSize',
    stepSize,
    Math.max(grid.width, grid.height) / WAVE_REFRACTION_STEPS_PER_COORDINATE,
    1
  );
  validateFiniteNumber(id, 'deepWaterDepth', deepWaterDepth, 0);

  const hasExtendedBlock = target.length >= GPU_WAVE_REFRACTION_PARAMETER_LENGTH;
  target.fill(
    0,
    0,
    hasExtendedBlock
      ? GPU_WAVE_REFRACTION_PARAMETER_LENGTH
      : WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH
  );
  target[WAVE_REFRACTION_SLOTS.cellSize] = cellSize;
  target[WAVE_REFRACTION_SLOTS.angularFrequency] = (2 * Math.PI) / settings.period;
  target[WAVE_REFRACTION_SLOTS.waterLevel] = waterLevel;
  target[WAVE_REFRACTION_SLOTS.minimumDepth] = minimumDepth;
  target[WAVE_REFRACTION_SLOTS.stepSize] = stepSize;
  target[WAVE_REFRACTION_SLOTS.deepWaterDepth] = deepWaterDepth;
  let arrivalBin = 0;
  bins.forEach((bin, index) => {
    if (Math.abs(bin.offset) < Math.abs(bins[arrivalBin].offset)) arrivalBin = index;
    const travelBearing = settings.directionFromDegrees + 180 + (bin.offset * 180) / Math.PI;
    const [directionColumn, directionRow] = getWaveTravelVector(travelBearing, grid);
    const slot = WAVE_REFRACTION_SLOTS.bins + WAVE_REFRACTION_BIN_STRIDE * index;
    target[slot] = directionColumn;
    target[slot + 1] = directionRow;
    target[slot + 2] = bin.weight;
    if (hasExtendedBlock) target[WAVE_REFRACTION_SLOTS.directionOffsets + index] = bin.offset;
  });
  target[WAVE_REFRACTION_SLOTS.arrivalBin] = arrivalBin;
  if (hasExtendedBlock) {
    const [minimumFrequency, maximumFrequency] = settings.frequencyRange ?? DEFAULT_FREQUENCY_RANGE;
    const peakCoordinate =
      ((1 - minimumFrequency) / (maximumFrequency - minimumFrequency)) * periodBinCount - 0.5;
    // Ties go to the lower-frequency bin. The tolerance covers subtraction and division
    // roundoff in dimensionless bin coordinates and is independent of the period in seconds.
    const arrivalPeriodBin = Math.min(
      periodBinCount - 1,
      Math.max(0, Math.ceil(peakCoordinate - 0.5 - 8 * Number.EPSILON * periodBinCount))
    );
    periodBins.forEach((bin, index) => {
      const slot = WAVE_REFRACTION_SLOTS.periodBins + WAVE_REFRACTION_PERIOD_BIN_STRIDE * index;
      target[slot] = bin.angularFrequency;
      target[slot + 1] = bin.weight;
    });
    target[WAVE_REFRACTION_SLOTS.arrivalPeriodBin] = arrivalPeriodBin;
    target[WAVE_REFRACTION_SLOTS.rowNorthSign] = Math.sign(grid.affine[4]);
    target[WAVE_REFRACTION_SLOTS.directionBinCount] = directionBinCount;
    target[WAVE_REFRACTION_SLOTS.periodBinCount] = periodBinCount;
  }
  return target;
}
