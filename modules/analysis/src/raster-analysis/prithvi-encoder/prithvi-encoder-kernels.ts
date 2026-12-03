// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_BICUBIC_WGSL, DEPTH_GELU_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  PRITHVI_BAND_DEVIATIONS,
  PRITHVI_BAND_MEANS,
  PRITHVI_EMBEDDING_WIDTH,
  PRITHVI_PATCH_AREA,
  PRITHVI_PATCH_ELEMENTS,
  PRITHVI_PATCH_SIZE,
  PRITHVI_POSITION_GRID_SIZE,
  type PrithviEncoderShape
} from './prithvi-encoder-parameters';

export const PRITHVI_COMPLETE_WGSL =
  'invalid[invalidOffset] == 0u && normalizedComplete[normalizedCompleteOffset] == 1u';

export function getPrithviGatherBody(
  shape: PrithviEncoderShape,
  frameIndex: number,
  bandIndex: number,
  hasValidity: boolean,
  standardize: boolean
): string {
  return /* wgsl */ `
let column = index % ${shape.width}u;
let row = index / ${shape.width}u;
let patchIndex = (row / ${PRITHVI_PATCH_SIZE}u) * ${shape.patchColumns}u + column / ${PRITHVI_PATCH_SIZE}u;
let cell = (row % ${PRITHVI_PATCH_SIZE}u) * ${PRITHVI_PATCH_SIZE}u + column % ${PRITHVI_PATCH_SIZE}u;
let raw = band[bandOffset + index];
let valid = finite(raw)${hasValidity ? ' && bandValidity[bandValidityOffset + index] != 0u' : ''};
if (!valid) { atomicOr(&invalid[invalidOffset], 1u); }
let value = ${standardize ? `(raw - ${PRITHVI_BAND_MEANS[bandIndex]}.0) / ${PRITHVI_BAND_DEVIATIONS[bandIndex]}.0` : 'raw'};
let destinationIndex = (${frameIndex * shape.patchCount}u + patchIndex) * ${PRITHVI_PATCH_ELEMENTS}u
  + ${bandIndex * PRITHVI_PATCH_AREA}u + cell;
destination[destinationOffset + destinationIndex] = select(0.0, value, valid);
`;
}

// Absolute acquisition metadata uses two 96-wide sin/cos vectors. These are distinct from
// the frozen 72/72/48-wide column/row/frame position table in the checkpoint.
const PRITHVI_COORDINATE_WIDTH = PRITHVI_EMBEDDING_WIDTH / 2;
const PRITHVI_COORDINATE_FREQUENCIES = PRITHVI_COORDINATE_WIDTH / 2;
// Fixed-point turns keep the reduced phase accurate even for four-digit calendar years.
// Split the Q48 frequency into its high 32 and low 16 bits. The low product cannot overflow
// i32 for |coordinate| <= 9999. The high product wraps modulo one turn by design.
const PRITHVI_TURN_FREQUENCIES = Array.from(
  {length: PRITHVI_COORDINATE_FREQUENCIES},
  (_, index) => {
    const turns = Math.round(
      2 ** 48 / (2 * Math.PI * 10000 ** (index / PRITHVI_COORDINATE_FREQUENCIES))
    );
    return `vec2u(${Math.floor(turns / 2 ** 16)}u, ${turns % 2 ** 16}u)`;
  }
).join(',\n  ');

const PRITHVI_COORDINATE_ENCODING_WGSL = /* wgsl */ `
const COORDINATE_TURNS = array<vec2u, ${PRITHVI_COORDINATE_FREQUENCIES}>(
  ${PRITHVI_TURN_FREQUENCIES}
);

fn getPrithviMetadataPhase(coordinate: f32, frequencyIndex: u32) -> f32 {
  let frequency = COORDINATE_TURNS[frequencyIndex];
  let integerPart = i32(coordinate);
  let fractionalPart = coordinate - f32(integerPart);
  let lowCarry = (integerPart * i32(frequency.y)) >> 16u;
  let fractionalTurns = i32(round(fractionalPart * f32(frequency.x)));
  let wrapped = bitcast<u32>(integerPart) * frequency.x + bitcast<u32>(lowCarry) + bitcast<u32>(fractionalTurns);
  let radians = f32(bitcast<i32>(wrapped)) * (6.283185307179586 / 4294967296.0);
  // Largest representable f32 strictly inside pi, including after the f32 conversion above.
  let insidePi = 0x1.921fb4p+1f;
  return clamp(radians, -insidePi, insidePi);
}

fn encodeMetadata(first: f32, second: f32, channel: u32) -> f32 {
  let axisChannel = channel % ${PRITHVI_COORDINATE_WIDTH}u;
  let frequencyIndex = axisChannel % ${PRITHVI_COORDINATE_FREQUENCIES}u;
  let coordinate = select(first, second, channel >= ${PRITHVI_COORDINATE_WIDTH}u);
  let angle = getPrithviMetadataPhase(coordinate, frequencyIndex);
  return select(sin(angle), cos(angle), axisChannel >= ${PRITHVI_COORDINATE_FREQUENCIES}u);
}
`;

const PRITHVI_DATE_WGSL = /* wgsl */ `
fn validPrithviDate(year: f32, day: f32) -> bool {
  if (!finite(year) || !finite(day) || year < 1.0 || year > 9999.0 || year != floor(year)
      || day < 1.0 || day != floor(day)) { return false; }
  let calendarYear = u32(year);
  let leap = calendarYear % 4u == 0u && (calendarYear % 100u != 0u || calendarYear % 400u == 0u);
  return day <= select(365.0, 366.0, leap);
}
`;

export function getPrithviMetadataKernel(withTime: boolean, withLocation: boolean) {
  return {
    declarations:
      RASTER_FINITE_WGSL + PRITHVI_COORDINATE_ENCODING_WGSL + (withTime ? PRITHVI_DATE_WGSL : ''),
    body: /* wgsl */ `
let frame = index / ${PRITHVI_EMBEDDING_WIDTH}u;
let channel = index % ${PRITHVI_EMBEDDING_WIDTH}u;
var timeValue = 0.0;
var locationValue = 0.0;
${
  withTime
    ? /* wgsl */ `
let year = temporalCoordinates[temporalCoordinatesOffset + 2u * frame];
let day = temporalCoordinates[temporalCoordinatesOffset + 2u * frame + 1u];
if (validPrithviDate(year, day)) {
  timeValue = timeScale[timeScaleOffset] * encodeMetadata(year, day, channel);
} else {
  atomicOr(&invalid[invalidOffset], 1u);
}
`
    : ''
}
${
  withLocation
    ? /* wgsl */ `
let latitude = locationCoordinates[locationCoordinatesOffset];
let longitude = locationCoordinates[locationCoordinatesOffset + 1u];
let locationValid = finite(latitude) && finite(longitude) && abs(latitude) <= 90.0 && abs(longitude) <= 180.0;
if (locationValid) {
  locationValue = locationScale[locationScaleOffset] * encodeMetadata(latitude, longitude, channel);
} else {
  atomicOr(&invalid[invalidOffset], 1u);
}
`
    : ''
}
destination[destinationOffset + 2u * index] = timeValue;
destination[destinationOffset + 2u * index + 1u] = locationValue;
`
  };
}

export function getPrithviTokenKernel(shape: PrithviEncoderShape, withMetadata: boolean) {
  const nativePatchCount = PRITHVI_POSITION_GRID_SIZE ** 2;
  const interpolate =
    shape.patchColumns !== PRITHVI_POSITION_GRID_SIZE ||
    shape.patchRows !== PRITHVI_POSITION_GRID_SIZE;
  const position = interpolate
    ? /* wgsl */ `
let column = patchIndex % ${shape.patchColumns}u;
let row = patchIndex / ${shape.patchColumns}u;
let coordinate = vec2f(
  f32(column * ${PRITHVI_POSITION_GRID_SIZE - 1}u) / ${Math.max(shape.patchColumns - 1, 1)}.0,
  f32(row * ${PRITHVI_POSITION_GRID_SIZE - 1}u) / ${Math.max(shape.patchRows - 1, 1)}.0);
let position = sampleBicubic(coordinate, vec2u(${PRITHVI_POSITION_GRID_SIZE}u),
  ${PRITHVI_EMBEDDING_WIDTH}u, channel, positionStart);
`
    : 'let position = source[positionStart + patchIndex * WIDTH + channel];';
  return {
    declarations:
      RASTER_FINITE_WGSL +
      `const WIDTH = ${PRITHVI_EMBEDDING_WIDTH}u;\n` +
      (interpolate ? DEPTH_BICUBIC_WGSL : ''),
    body: /* wgsl */ `
let token = index / WIDTH;
let channel = index % WIDTH;
var value = 0.0;
if (token == 0u) {
  value = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
} else {
  let frame = (token - 1u) / ${shape.patchCount}u;
  let patchIndex = (token - 1u) % ${shape.patchCount}u;
  let positionStart = sourceOffset + (1u + frame * ${nativePatchCount}u) * WIDTH;
  ${position}
  value = projected[projectedOffset + (token - 1u) * WIDTH + channel] + bias[biasOffset + channel] + position;
  ${
    withMetadata
      ? /* wgsl */ `
  let metadataIndex = encodedMetadataOffset + 2u * (frame * WIDTH + channel);
  value += encodedMetadata[metadataIndex];
  value += encodedMetadata[metadataIndex + 1u];
  `
      : ''
  }
}
if (!finite(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = value;
`
  };
}

export function getPrithviProjectionKernel(
  width: number,
  residual: boolean,
  activate: boolean,
  maximumMagnitude?: number
) {
  return {
    declarations: RASTER_FINITE_WGSL + (activate ? DEPTH_GELU_WGSL : ''),
    body: /* wgsl */ `
let biased = destination[destinationOffset + index] + bias[biasOffset + index % ${width}u];
let value = ${activate ? 'gelu(biased)' : 'biased'}${residual ? ' + residual[residualOffset + index]' : ''};
let usable = finite(biased) && finite(value)${maximumMagnitude === undefined ? '' : ` && abs(value) <= ${maximumMagnitude}`};
if (!usable) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = ${maximumMagnitude === undefined ? 'value' : 'select(0.0, value, usable)'};
`
  };
}

export function getPrithviPublishBody(shape: PrithviEncoderShape): string {
  return /* wgsl */ `
let patchIndex = index / ${shape.dimensions}u;
let frame = (index % ${shape.dimensions}u) / ${PRITHVI_EMBEDDING_WIDTH}u;
let channel = index % ${PRITHVI_EMBEDDING_WIDTH}u;
let sourceIndex = (1u + frame * ${shape.patchCount}u + patchIndex) * ${PRITHVI_EMBEDDING_WIDTH}u + channel;
let usable = ${PRITHVI_COMPLETE_WGSL};
vectors[vectorsOffset + index] = select(missing(), normalized[normalizedOffset + sourceIndex], usable);
if (index % ${shape.dimensions}u == 0u) { validity[validityOffset + patchIndex] = u32(usable); }
`;
}
