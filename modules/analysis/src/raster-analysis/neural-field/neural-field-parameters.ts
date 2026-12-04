// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUDenseNetworkControlValues,
  initializeGPUDenseNetworkParameters,
  type GPUDenseNetworkLayer
} from '../../analysis-core/dense-network/index';
import {
  DENSE_NETWORK_MAXIMUM_FREQUENCY,
  DENSE_NETWORK_MINIMUM_FREQUENCY,
  planDenseNetworkLayout
} from '../../analysis-core/dense-network/dense-network-parameters';
import {GPU_FITTING_MAXIMUM_PARAMETER_COUNT} from '../../analysis-core/kernels/fitting-utils';
import {getGPUFittingMinibatchOrderParameterValues} from '../../analysis-core/kernels/gpu-fitting-minibatch-order';
import {GPU_FITTING_MAXIMUM_FREQUENCY_COUNT} from '../../analysis-core/kernels/gpu-fitting-coordinate-encoder';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  PHILOX_PURPOSES
} from '../../analysis-core/kernels/philox-random';
import {validateRasterGrid, validateRasterReprojectionCRS} from '../raster-band-utils';

export const RASTER_NEURAL_FIELD_ID = 'raster-neural-field';
/** Joint validity and target gathering each declare one pass per band. */
const MAXIMUM_BAND_COUNT = 16;
/** Bounds graph depth and the number of pipeline variants per step. */
const MAXIMUM_HIDDEN_LAYERS = 4;
/** Keeps training matrix tiles and fixed-order gradient partials within portable limits. */
const MAXIMUM_HIDDEN_WIDTH = 512;
/** Normalized coordinates are order one. Bounds typical Fourier phases well below the encoder's 8192 radian limit. */
const MAXIMUM_FOURIER_SCALE = 32;
/** Decode and training share one packed cell-center affine. */
export const NEURAL_FIELD_GRID_PARAMETER_LENGTH = 6;
/** Bounds float32 longitude evaluation after placing the first center within one half-turn. */
export const NEURAL_FIELD_MAXIMUM_LONGITUDE = 720;
/** Covers float32 coefficient, multiply and add rounding at the longitude bound. */
export const NEURAL_FIELD_LONGITUDE_ROUNDING_TOLERANCE = 2 ** -11;
/** Covers float32 affine rounding at the poles (at most 180 degrees of center-to-center span). */
export const NEURAL_FIELD_LATITUDE_ROUNDING_TOLERANCE = 2 ** -14;
/** Keeps whole-grid views within a 4 MiB scalar binding. */
export const NEURAL_FIELD_MAXIMUM_CELL_COUNT = 2 ** 20;
/** Retains the single-frame compaction, sorting and scratch envelope across all frames. */
export const NEURAL_FIELD_MAXIMUM_OBSERVATION_COUNT = NEURAL_FIELD_MAXIMUM_CELL_COUNT;
/** Keeps each batch at most sixteen dense gradient tiles. */
export const NEURAL_FIELD_MAXIMUM_BATCH_SIZE = 4096;
/** Bounds graph compilation and command encoding costs for unrolled training. */
export const NEURAL_FIELD_MAXIMUM_ITERATIONS = 512;

/** The input coordinate frame recorded alongside fitted weights. */
export type GPURasterNeuralFieldCoordinateFrame = 'planar' | 'unit-sphere';

export type GPURasterNeuralFieldModel = Readonly<{
  bandCount: number;
  /** Fourier uses tanh hidden layers and optionally a direct linear readout. SIREN uses sine hidden layers. */
  encoding: Readonly<{kind: 'fourier'; frequencyCount: number} | {kind: 'siren'}>;
  hiddenWidths: readonly number[];
  /** Defaults to planar. Unit-sphere SIREN takes WGS84 longitude/latitude in degrees. */
  coordinateFrame?: GPURasterNeuralFieldCoordinateFrame;
  /** Appends a continuous time coordinate to the spatial coordinates. Omit for spatial fields. */
  temporalLayout?: 'aligned-frames';
}>;

export type GPURasterNeuralFieldLayout = Readonly<{
  /** Width consumed by the dense network. */
  featureCount: number;
  /** Number of trainable float32 weights and biases. */
  parameterCount: number;
  /** Number of fixed float32 Fourier coefficients, if any. */
  frequencyValueCount: number;
  /** Weights, biases and fixed Fourier coefficients, subject to the 100,000-scalar planning limit. */
  storedParameterCount: number;
  /** Number of packed dense control scalars. */
  controlCount: number;
}>;

export function getGPURasterNeuralFieldLayout(
  model: GPURasterNeuralFieldModel
): GPURasterNeuralFieldLayout {
  return planRasterNeuralField(RASTER_NEURAL_FIELD_ID, model, true).layout;
}

export function planRasterNeuralField(
  id: string,
  model: GPURasterNeuralFieldModel,
  supportsExtendedCoordinates = false
) {
  const bandCount = model?.bandCount;
  const encoding = model?.encoding;
  const hiddenWidths = model?.hiddenWidths;
  const declaredFrame = model?.coordinateFrame;
  const temporalLayout = model?.temporalLayout;
  const temporal = temporalLayout === 'aligned-frames';
  const coordinateFrame = declaredFrame === undefined ? 'planar' : declaredFrame;
  validateCapacity(id, 'model.bandCount', bandCount, 1, MAXIMUM_BAND_COUNT);
  const kind = encoding?.kind;
  validateRequirement(
    id,
    kind === 'fourier' || kind === 'siren',
    'model.encoding.kind must be fourier or siren'
  );
  validateRequirement(
    id,
    coordinateFrame === 'planar' ||
      (supportsExtendedCoordinates && coordinateFrame === 'unit-sphere'),
    supportsExtendedCoordinates
      ? 'model.coordinateFrame must be planar or unit-sphere'
      : 'model.coordinateFrame must be planar'
  );
  validateRequirement(
    id,
    coordinateFrame !== 'unit-sphere' || kind === 'siren',
    'model.encoding.kind must be siren for a unit-sphere coordinateFrame'
  );
  validateRequirement(
    id,
    temporalLayout === undefined || (supportsExtendedCoordinates && temporal),
    supportsExtendedCoordinates
      ? 'model.temporalLayout must be aligned-frames or omitted'
      : 'model.temporalLayout must be omitted'
  );
  validateRequirement(id, Array.isArray(hiddenWidths), 'model.hiddenWidths must be an array');
  validateCapacity(
    id,
    'model.hiddenWidths.length',
    hiddenWidths.length,
    kind === 'siren' ? 1 : 0,
    MAXIMUM_HIDDEN_LAYERS
  );
  const frequencyCount = kind === 'fourier' ? encoding.frequencyCount : 0;
  if (kind === 'fourier')
    validateCapacity(
      id,
      'model.encoding.frequencyCount',
      frequencyCount,
      1,
      GPU_FITTING_MAXIMUM_FREQUENCY_COUNT
    );
  const layers: readonly GPUDenseNetworkLayer[] = Object.freeze([
    ...Array.from(hiddenWidths, (width, index) => {
      validateCapacity(id, `model.hiddenWidths[${index}]`, width, 1, MAXIMUM_HIDDEN_WIDTH);
      return Object.freeze({
        width,
        activation: kind === 'siren' ? ('sine' as const) : ('tanh' as const)
      });
    }),
    Object.freeze({width: bandCount, activation: 'identity' as const})
  ]);
  const coordinateWidth = (coordinateFrame === 'unit-sphere' ? 3 : 2) + Number(temporal);
  const featureCount = frequencyCount ? 2 * frequencyCount : coordinateWidth;
  const denseLayout = planDenseNetworkLayout(id, featureCount, layers);
  const frequencyValueCount = coordinateWidth * frequencyCount;
  const storedParameterCount = denseLayout.parameterCount + frequencyValueCount;
  validateMaximumCount(
    id,
    'storedParameterCount (including Fourier coefficients)',
    storedParameterCount,
    GPU_FITTING_MAXIMUM_PARAMETER_COUNT
  );
  const layout = Object.freeze({
    featureCount,
    parameterCount: denseLayout.parameterCount,
    frequencyValueCount,
    storedParameterCount,
    controlCount: 2 * layers.length + 1
  });
  const snapshot: GPURasterNeuralFieldModel = Object.freeze({
    bandCount,
    hiddenWidths: Object.freeze(layers.slice(0, -1).map(layer => layer.width)),
    encoding: Object.freeze(kind === 'fourier' ? {kind, frequencyCount} : {kind: 'siren'}),
    ...(declaredFrame === undefined ? {} : {coordinateFrame}),
    ...(temporal ? {temporalLayout} : {})
  });
  return Object.freeze({
    layout,
    denseLayout,
    layers,
    bandCount,
    frequencyCount,
    coordinateFrame,
    coordinateWidth,
    temporal,
    model: snapshot
  });
}

export type GPURasterNeuralFieldInitialization = Readonly<{
  seed?: readonly [number, number];
  /** Standard deviation in cycles per normalized coordinate unit. Fourier only, default 0.5. */
  frequencyScale?: number;
  /** Sine frequency for every hidden layer. SIREN only, default 12. */
  sineFrequency?: number;
}>;

/** Prepare caller-owned model inputs. Gaussian frequencies use a disjoint fitting Philox counter domain. */
export function initializeGPURasterNeuralField(
  model: GPURasterNeuralFieldModel,
  settings: GPURasterNeuralFieldInitialization = {}
): {
  initialWeights: Float32Array;
  denseControls: Float32Array;
  frequencies?: Float32Array;
  minibatchParameters: Uint32Array;
} {
  const id = RASTER_NEURAL_FIELD_ID;
  const {denseLayout, frequencyCount, coordinateWidth, temporal} = planRasterNeuralField(
    id,
    model,
    true
  );
  const {seed = [0, 0], frequencyScale, sineFrequency} = settings;
  validateCapacity(id, 'seed[0]', seed[0], 0, 0xffffffff);
  validateCapacity(id, 'seed[1]', seed[1], 0, 0xffffffff);
  validateRequirement(
    id,
    frequencyCount > 0 || frequencyScale === undefined,
    'frequencyScale is only supported for fourier'
  );
  validateRequirement(
    id,
    frequencyCount === 0 || sineFrequency === undefined,
    'sineFrequency is only supported for siren'
  );
  const scale = Math.fround(frequencyScale ?? 0.5);
  validateRequirement(
    id,
    scale > 0 && scale <= MAXIMUM_FOURIER_SCALE,
    `frequencyScale must be in (0, ${MAXIMUM_FOURIER_SCALE}] in float32`
  );
  const frequency = Math.fround(sineFrequency ?? 12);
  validateRequirement(
    id,
    frequency >= DENSE_NETWORK_MINIMUM_FREQUENCY && frequency <= DENSE_NETWORK_MAXIMUM_FREQUENCY,
    'sineFrequency must be in [1e-6, 1e6] in float32'
  );
  const sineFrequencies = denseLayout.layers.map(() => frequency);
  const initialWeights = initializeGPUDenseNetworkParameters(denseLayout, seed, {
    scheme: frequencyCount ? 'glorot' : 'siren',
    sineFrequencies
  });
  const denseControls = getGPUDenseNetworkControlValues(denseLayout, {sineFrequencies});
  const minibatchParameters = getGPUFittingMinibatchOrderParameterValues(seed, 0);
  if (!frequencyCount) return {initialWeights, denseControls, minibatchParameters};
  const frequencies = new Float32Array(coordinateWidth * frequencyCount);
  for (let index = 0; index < frequencyCount; index++) {
    // Counter word 2 is 0 for fitting row order, 1 for dense initialization and 2 for this basis.
    const [radiusWord, angleWord, temporalRadiusWord, temporalAngleWord] = getPhilox4x32(
      [index, 0, 2, PHILOX_PURPOSES.fittingMinibatchOrder.id],
      seed
    );
    const radius = scale * Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(radiusWord)));
    const angle = 2 * Math.PI * getPhiloxOpenUnitFloat(angleWord);
    const offset = coordinateWidth * index;
    frequencies[offset] = radius * Math.cos(angle);
    frequencies[offset + 1] = radius * Math.sin(angle);
    if (temporal) {
      const temporalRadius =
        scale * Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(temporalRadiusWord)));
      const temporalAngle = 2 * Math.PI * getPhiloxOpenUnitFloat(temporalAngleWord);
      frequencies[offset + 2] = temporalRadius * Math.cos(temporalAngle);
    }
  }
  return {initialWeights, denseControls, minibatchParameters, frequencies};
}

/** Matches the float32 reuse path in getRasterBufferBandNodes. */
export function needsNeuralFieldBandConversion(band: GPURasterBufferBand<'float32'>): boolean {
  return (
    !band.validity ||
    band.scale !== undefined ||
    band.offset !== undefined ||
    band.noDataValue !== undefined
  );
}

/** Express each affine coefficient as an exact integer in units of 2^-1074. */
function getAffineIntegers(affine: GPURasterMetadata['affine']): bigint[] {
  const word = new DataView(new ArrayBuffer(8));
  return affine.map(coefficient => {
    word.setFloat64(0, coefficient);
    const bits = word.getBigUint64(0);
    const exponent = (bits >> 52n) & 0x7ffn;
    const fraction = bits & 0xfffffffffffffn;
    const magnitude = exponent === 0n ? fraction : (fraction | (1n << 52n)) << (exponent - 1n);
    return bits >> 63n === 0n ? magnitude : -magnitude;
  });
}

function getAffineDeterminant([columnX, rowX, , columnY, rowY]: readonly bigint[]): bigint {
  return columnX * rowY - columnY * rowX;
}

/** Round a ratio of exact dyadic quantities, including subnormals. */
function divideAffineIntegers(
  numerator: bigint,
  denominator: bigint,
  precision: number,
  minimumExponent: number
): number {
  if (numerator === 0n) return 0;
  const numeratorNegative = numerator < 0n;
  const denominatorNegative = denominator < 0n;
  const magnitude = numeratorNegative ? -numerator : numerator;
  const divisor = denominatorNegative ? -denominator : denominator;
  const exponent = magnitude.toString(2).length - divisor.toString(2).length;
  const belowPower =
    exponent >= 0
      ? magnitude < divisor << BigInt(exponent)
      : magnitude << BigInt(-exponent) < divisor;
  const shift = Math.max(minimumExponent, exponent - Number(belowPower) - (precision - 1));
  const scaledMagnitude = shift < 0 ? magnitude << BigInt(-shift) : magnitude;
  const scaledDivisor = shift > 0 ? divisor << BigInt(shift) : divisor;
  const quotient = scaledMagnitude / scaledDivisor;
  const twiceRemainder = 2n * (scaledMagnitude % scaledDivisor);
  const roundUp =
    twiceRemainder > scaledDivisor || (twiceRemainder === scaledDivisor && (quotient & 1n) !== 0n);
  const sign = numeratorNegative === denominatorNegative ? 1 : -1;
  return sign * Number(quotient + BigInt(roundUp)) * 2 ** shift;
}

export function validateNeuralFieldGrid(
  id: string,
  grid: GPURasterMetadata,
  name = 'grid'
): number {
  const cellCount = validateRasterGrid(id, grid);
  validateMaximumCount(id, `${name} cell count`, cellCount, NEURAL_FIELD_MAXIMUM_CELL_COUNT);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    `${name}.pixelInterpretation must be area or point`
  );
  const determinant = divideAffineIntegers(
    getAffineDeterminant(getAffineIntegers(grid.affine)),
    1n << (2n * 1074n),
    53,
    -1074
  );
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    `${name}.affine must have a finite nonzero determinant`
  );
  return cellCount;
}

/**
 * Packs column, row and translation coefficients for each normalized axis, using cell centers.
 * Both routes must use the original training grid as their reference. The inverse reference
 * affine is composed on the host with exact integer products before rounding the six coefficients.
 */
export function getGPURasterNeuralFieldGridParameterValues(
  grid: GPURasterMetadata,
  referenceGrid: GPURasterMetadata = grid
): Float32Array {
  const id = RASTER_NEURAL_FIELD_ID;
  validateNeuralFieldGrid(id, grid);
  validateNeuralFieldGrid(id, referenceGrid, 'referenceGrid');
  validateRasterReprojectionCRS(id, referenceGrid, grid, false);
  const [columnX, rowX, originX, columnY, rowY, originY] = getAffineIntegers(grid.affine);
  const referenceAffine = getAffineIntegers(referenceGrid.affine);
  const [
    referenceColumnX,
    referenceRowX,
    referenceOriginX,
    referenceColumnY,
    referenceRowY,
    referenceOriginY
  ] = referenceAffine;
  const determinant = getAffineDeterminant(referenceAffine);
  const columnDivisor = determinant * BigInt(referenceGrid.width);
  const rowDivisor = determinant * BigInt(referenceGrid.height);
  const getColumnNumerator = (worldX: bigint, worldY: bigint) =>
    referenceRowY * worldX - referenceRowX * worldY;
  const getRowNumerator = (worldX: bigint, worldY: bigint) =>
    referenceColumnX * worldY - referenceColumnY * worldX;
  const mappedColumnX = getColumnNumerator(columnX, columnY);
  const mappedRowX = getColumnNumerator(rowX, rowY);
  const mappedColumnY = getRowNumerator(columnX, columnY);
  const mappedRowY = getRowNumerator(rowX, rowY);
  const offsetX = originX - referenceOriginX;
  const offsetY = originY - referenceOriginY;
  // Work with twice the mapped cell center to keep the half-cell shifts in integer arithmetic.
  const center = grid.pixelInterpretation === 'area' ? 1n : 0n;
  const shift = referenceGrid.pixelInterpretation === 'point' ? determinant : 0n;
  const centerX =
    2n * getColumnNumerator(offsetX, offsetY) + center * (mappedColumnX + mappedRowX) + shift;
  const centerY =
    2n * getRowNumerator(offsetX, offsetY) + center * (mappedColumnY + mappedRowY) + shift;
  const packCoefficient = (numerator: bigint, denominator: bigint) =>
    divideAffineIntegers(numerator, denominator, 24, -149);
  const values = new Float32Array([
    packCoefficient(2n * mappedColumnX, columnDivisor),
    packCoefficient(2n * mappedRowX, columnDivisor),
    packCoefficient(centerX - columnDivisor, columnDivisor),
    packCoefficient(2n * mappedColumnY, rowDivisor),
    packCoefficient(2n * mappedRowY, rowDivisor),
    packCoefficient(centerY - rowDivisor, rowDivisor)
  ]);
  validateRequirement(
    id,
    values.every(Number.isFinite),
    'grid parameters must be finite in float32'
  );
  return values.map(value => value + 0);
}

/**
 * Packs the six affine coefficients for WGS84 longitude and latitude in degrees at cell centers.
 * Use the grid being evaluated in either mode. Weights in this frame share fixed global axes.
 */
export function getGPURasterNeuralFieldSphereGridParameterValues(
  grid: GPURasterMetadata
): Float32Array {
  const id = RASTER_NEURAL_FIELD_ID;
  validateRequirement(
    id,
    Array.isArray(grid?.affine),
    'grid.affine must contain six finite values'
  );
  validateNeuralFieldGrid(id, grid);
  return packNeuralFieldSphereGrid(id, grid);
}

/** Validate the declared spherical grid and pack its affine with one float32 rounding per word. */
export function packNeuralFieldSphereGrid(id: string, grid: GPURasterMetadata): Float32Array {
  const reference = grid.coordinateReferenceSystem;
  const declaredAuthority = reference?.authority;
  const authority =
    typeof declaredAuthority === 'string' ? declaredAuthority.trim().toUpperCase() : undefined;
  validateRequirement(
    id,
    reference === undefined || authority === 'EPSG:4326' || authority === 'OGC:CRS84',
    'grid.coordinateReferenceSystem.authority must be EPSG:4326 or OGC:CRS84 when supplied'
  );
  const [
    columnLongitude,
    rowLongitude,
    originLongitude,
    columnLatitude,
    rowLatitude,
    originLatitude
  ] = getAffineIntegers(grid.affine);
  const center = grid.pixelInterpretation === 'area' ? 1n : 0n;
  // Keep twice each offset in the same dyadic units as the input to preserve half pixels.
  const degree = 1n << 1075n;
  const halfTurn = 180n * degree;
  const fullTurn = 2n * halfTurn;
  const firstLongitude = 2n * originLongitude + center * (columnLongitude + rowLongitude);
  const wrappedLongitude =
    ((((firstLongitude + halfTurn) % fullTurn) + fullTurn) % fullTurn) - halfTurn;
  const firstLatitude = 2n * originLatitude + center * (columnLatitude + rowLatitude);
  const lastColumn = 2n * BigInt(grid.width - 1);
  const lastRow = 2n * BigInt(grid.height - 1);
  // Coefficients supplied as float64 may put an intended endpoint a few ulps past the bound.
  const endpointRoundingTolerance = degree >> 40n;
  for (const [name, first, column, row, bound] of [
    ['longitude', wrappedLongitude, columnLongitude, rowLongitude, NEURAL_FIELD_MAXIMUM_LONGITUDE],
    ['latitude', firstLatitude, columnLatitude, rowLatitude, 90]
  ] as const) {
    // An affine attains its extrema over the center rectangle at the four corners.
    const columnDelta = lastColumn * column;
    const rowDelta = lastRow * row;
    const limit = BigInt(bound) * degree + endpointRoundingTolerance;
    const wrapping = name === 'longitude' ? ' after wrapping the first center' : '';
    validateRequirement(
      id,
      [first, first + columnDelta, first + rowDelta, first + columnDelta + rowDelta].every(
        value => value >= -limit && value <= limit
      ),
      `grid.affine cell-center ${name} must be in [-${bound}, ${bound}] degrees${wrapping}`
    );
  }
  const values = Float32Array.from(
    [
      2n * columnLongitude,
      2n * rowLongitude,
      wrappedLongitude,
      2n * columnLatitude,
      2n * rowLatitude,
      firstLatitude
    ],
    value => divideAffineIntegers(value, degree, 24, -149) + 0
  );
  validateRequirement(
    id,
    values.every(Number.isFinite),
    'grid.affine spherical parameters must be finite in float32'
  );
  return values;
}
