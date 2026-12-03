// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EMPTY_MODEL_HEADER, FAILED_MODEL_HEADER} from './neural-tile-codec-parameters';

export const MODEL_HEADER_WGSL = /* wgsl */ `
const EMPTY_HEADER = ${EMPTY_MODEL_HEADER}u;
const FAILED_HEADER = ${FAILED_MODEL_HEADER}u;
fn usableModel(header: u32) -> bool {
  return header == 0u || (header >= 0x00800000u && header < 0x7f800000u);
}
`;

export const READ_WEIGHT_WGSL =
  MODEL_HEADER_WGSL +
  /* wgsl */ `
fn readSignedWeight(modelStart: u32, parameterIndex: u32) -> i32 {
  let word = models[modelsOffset + modelStart + 1u + parameterIndex / 4u];
  let octet = i32((word >> (8u * (parameterIndex % 4u))) & 255u);
  return octet - select(0, 256, octet >= 128);
}
fn restoreWeight(signedWeight: i32, magnitude: f32) -> f32 {
  // Divide the integer first: an encoded magnitude near float32 max cannot overflow this product.
  return (f32(signedWeight) / 127.0) * magnitude;
}
`;

export const PACK_WEIGHTS_WGSL = /* wgsl */ `
  let header = models[modelsOffset + MODEL_START];
  var word = 0u;
  if (header != 0u && usableModel(header)) {
    let magnitude = bitcast<f32>(header);
    for (var lane = 0u; lane < 4u; lane++) {
      let parameterIndex = index * 4u + lane;
      if (parameterIndex < PARAMETER_COUNT) {
        let weightBits = bitcast<u32>(weights[weightsOffset + parameterIndex]);
        let magnitudeBits = weightBits & 0x7fffffffu;
        // Give subnormal weights the same zero code on devices with and without flush to zero.
        if (magnitudeBits >= 0x00800000u) {
          let scaled = min(127.0, (bitcast<f32>(magnitudeBits) / magnitude) * 127.0);
          let absoluteCode = i32(floor(scaled + 0.5));
          let signedCode = select(absoluteCode, -absoluteCode, (weightBits >> 31u) != 0u);
          word |= (bitcast<u32>(signedCode) & 255u) << (8u * lane);
        }
      }
    }
  }
  models[modelsOffset + MODEL_START + 1u + index] = word;
`;

// The fade spans both fitted halos. Since 2 * HALO_SIZE <= TILE_SIZE, an axis has at
// most two nonzero weights and those weights sum to one. Taking products extends this to corners.
export const TILE_TOPOLOGY_WGSL = /* wgsl */ `
override WINDOW_COLUMN: u32;
override WINDOW_ROW: u32;
override WINDOW_WIDTH: u32;
override DESTINATION_WIDTH: u32;

fn tileCell(index: u32) -> vec2<u32> {
  return vec2<u32>(WINDOW_COLUMN + index % WINDOW_WIDTH, WINDOW_ROW + index / WINDOW_WIDTH);
}
`;

export const SOURCE_MASK_WGSL = /* wgsl */ `
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;
override DESTINATION_HEIGHT: u32;

fn sourceCenterNumerator(indexOnAxis: u32, sourceLength: u32) -> u32 {
  return (2u * indexOnAxis + 1u) * sourceLength;
}

fn sourceCellIsValid(cell: vec2<u32>) -> bool {
  let column = sourceCenterNumerator(cell.x, SOURCE_WIDTH) / (2u * DESTINATION_WIDTH);
  let row = sourceCenterNumerator(cell.y, SOURCE_HEIGHT) / (2u * DESTINATION_HEIGHT);
  let sourceCell = row * SOURCE_WIDTH + column;
  return ((maskWords[maskWordsOffset + sourceCell / 32u] >> (sourceCell % 32u)) & 1u) != 0u;
}
`;

export const TILE_WEIGHT_WGSL = /* wgsl */ `
override HALO_SIZE: u32;
override CORE_COLUMN: u32;
override CORE_ROW: u32;
override CORE_END_COLUMN: u32;
override CORE_END_ROW: u32;

fn tileWeight(cell: u32, start: u32, end: u32, extent: u32, outputLength: u32) -> f32 {
  // Subtract exactly before converting to float, so even the smallest positive weight is counted.
  let denominator = i32(2u * outputLength);
  let position = i32(sourceCenterNumerator(cell, extent));
  let fadeSpan = i32(2u * HALO_SIZE) * denominator;
  var numerator = fadeSpan;
  if (start > 0u) {
    numerator = min(numerator, position - i32(start - HALO_SIZE) * denominator);
  }
  if (end < extent) {
    numerator = min(numerator, i32(end + HALO_SIZE) * denominator - position);
  }
  return f32(max(0, numerator)) / f32(fadeSpan);
}
`;

export const VALIDATE_TIME_WGSL = /* wgsl */ `
fn timeIntervalIsUsable() -> bool {
  let lowerTime = parameters[parametersOffset];
  let upperTime = parameters[parametersOffset + 1u];
  let queryTime = parameters[parametersOffset + 2u];
  let span = upperTime - lowerTime;
  return isFiniteValue(lowerTime) && isFiniteValue(upperTime) && isFiniteValue(queryTime)
    && isFiniteValue(span) && span >= bitcast<f32>(0x00800000u)
    && queryTime >= lowerTime && queryTime <= upperTime;
}
`;
