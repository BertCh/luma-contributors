// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64arithmetic} from '@luma.gl/shaders';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  getRasterResamplingFilter,
  RASTER_REPROJECTION_SAFE_COORDINATE
} from '../raster-reprojection/raster-reprojection-filters';
import {RPC00B_LOCAL_WGSL} from '../rpc-model/index';
import {ORTHORECTIFICATION_PARAMETER_OFFSET as WORD} from './orthorectification-parameters';

export type OrthorectificationMethod = 'nearest' | 'bilinear' | 'cubic';

// Match the signed reprojection stencil's cap on participating sample magnitudes.
const MAXIMUM_CUBIC_SAMPLE_MAGNITUDE = 2 ** 122;

const READ_PARAMETERS_WGSL = /* wgsl */ `
fn readParameter(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}
fn mapCell(word: u32, cell: vec2f) -> f32 {
  return fma(readParameter(word + 1u), cell.y,
    fma(readParameter(word), cell.x, readParameter(word + 2u)));
}
`;

export function getGeoidGroundKernel(width: number) {
  return {
    modules: [fp64arithmetic],
    declarations: /* wgsl */ `${READ_PARAMETERS_WGSL}
fn mapGeoidAxis(axis: u32, column: vec2f, row: vec2f) -> vec2f {
  let origin = vec2f(readParameter(${WORD.groundOrigin}u + axis),
    readParameter(${WORD.groundOriginLow}u + axis));
  let columnStep = vec2f(readParameter(${WORD.groundColumnStep}u + axis),
    readParameter(${WORD.groundColumnStepLow}u + axis));
  let rowStep = vec2f(readParameter(${WORD.groundRowStep}u + axis),
    readParameter(${WORD.groundRowStepLow}u + axis));
  let delta = sum_fp64(mul_fp64(column, columnStep), mul_fp64(row, rowStep));
  return sum_fp64(origin, delta);
}`,
    body: /* wgsl */ `
let column = vec2f(f32(index % ${width}u), 0.0);
let row = vec2f(f32(index / ${width}u), 0.0);
let longitude = mapGeoidAxis(0u, column, row);
let latitude = mapGeoidAxis(1u, column, row);
let groundStart = groundHighOffset + 3u * index;
let lowStart = groundLowOffset + 3u * index;
groundHigh[groundStart] = longitude.x;
groundHigh[groundStart + 1u] = latitude.x;
groundHigh[groundStart + 2u] = 0.0;
groundLow[lowStart] = longitude.y;
groundLow[lowStart + 1u] = latitude.y;
groundLow[lowStart + 2u] = 0.0;`
  };
}

function getRasterOutsideExpression(width: number, height: number, column: string, row: string) {
  return `${column} < 0 || ${row} < 0 || ${column} >= ${width} || ${row} >= ${height}`;
}

// Nearest and bilinear use reprojection's positive-tap/strict-validity rule.
function getBilinearSample(name: string, values: string, width: number, height: number): string {
  return /* wgsl */ `
fn ${name}(position: vec2f) -> f32 {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      any(position < vec2f(0.0)) || any(position > vec2f(${width - 1}.0, ${height - 1}.0))) {
    return getNaN();
  }
  let base = floor(position);
  let phase = position - base;
  var total = 0.0;
  var weightSum = 0.0;
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    let rowWeight = select(1.0 - phase.y, phase.y, rowOffset == 1);
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      let weight = rowWeight * select(1.0 - phase.x, phase.x, columnOffset == 1);
      if (weight == 0.0) { continue; }
      let sampleColumn = i32(base.x) + columnOffset;
      let sampleRow = i32(base.y) + rowOffset;
      if (${getRasterOutsideExpression(width, height, 'sampleColumn', 'sampleRow')}) {
        return getNaN();
      }
      let sampleIndex = u32(sampleRow) * ${width}u + u32(sampleColumn);
      if (${values}Validity[${values}ValidityOffset + sampleIndex] == 0u) { return getNaN(); }
      let sampleValue = ${values}[${values}Offset + sampleIndex];
      if (!isFiniteValue(sampleValue)) { return getNaN(); }
      total += weight * sampleValue;
      weightSum += weight;
    }
  }
  return total / weightSum;
}`;
}

/** @internal Emit the image sampler independently of the camera and DEM mapping. */
export function getImageSampler(
  method: OrthorectificationMethod,
  width: number,
  height: number
): string {
  if (method === 'bilinear') return getBilinearSample('sampleImage', 'source', width, height);
  const guard = /* wgsl */ `
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      any(abs(position) > vec2f(${RASTER_REPROJECTION_SAFE_COORDINATE}.0))) { return getNaN(); }
  let base = floor(position);`;
  if (method === 'nearest') {
    return /* wgsl */ `
fn sampleImage(position: vec2f) -> f32 {
  ${guard}
  let fraction = position - base;
  let nearestStep = vec2i(select(0i, 1i, fraction.x >= 0.5), select(0i, 1i, fraction.y >= 0.5));
  let sampleCell = vec2i(base) + nearestStep;
  if (${getRasterOutsideExpression(width, height, 'sampleCell.x', 'sampleCell.y')}) {
    return getNaN();
  }
  let sampleIndex = u32(sampleCell.y) * ${width}u + u32(sampleCell.x);
  if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { return getNaN(); }
  return source[sourceOffset + sampleIndex];
}`;
  }
  const signedFilter = getRasterResamplingFilter('cubic')!;
  return /* wgsl */ `
${signedFilter.source}
fn sampleImage(position: vec2f) -> f32 {
  ${guard}
  let fraction = position - base;
  let toCeiling = ceil(position) - position;
  let complement = vec2f(select(toCeiling.x, 1.0, fraction.x == 0.0),
    select(toCeiling.y, 1.0, fraction.y == 0.0));
  var total = 0.0;
  var weightSum = 0.0;
  var absoluteWeightSum = 0.0;
  for (var rowOffset = ${signedFilter.firstOffset}; rowOffset <= ${signedFilter.lastOffset}; rowOffset++) {
    let rowWeight = reprojectionWeight(rowOffset, fraction.y, complement.y);
    for (var columnOffset = ${signedFilter.firstOffset}; columnOffset <= ${signedFilter.lastOffset}; columnOffset++) {
      let weight = rowWeight * reprojectionWeight(columnOffset, fraction.x, complement.x);
      if (weight == 0.0) { continue; }
      let sampleColumn = i32(base.x) + columnOffset;
      let sampleRow = i32(base.y) + rowOffset;
      if (${getRasterOutsideExpression(width, height, 'sampleColumn', 'sampleRow')}) {
        return getNaN();
      }
      let sampleIndex = u32(sampleRow) * ${width}u + u32(sampleColumn);
      if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { return getNaN(); }
      let sampleValue = source[sourceOffset + sampleIndex];
      if (!isFiniteValue(sampleValue)) { return getNaN(); }
      if (abs(sampleValue) > ${MAXIMUM_CUBIC_SAMPLE_MAGNITUDE}) { return getNaN(); }
      total += weight * sampleValue;
      weightSum += weight;
      absoluteWeightSum += abs(weight);
    }
  }
  if (absoluteWeightSum == 0.0 || abs(weightSum) <= 1e-6 * absoluteWeightSum) { return getNaN(); }
  return total / weightSum;
}`;
}

export function getOrthorectificationKernel(
  destinationWidth: number,
  elevationWidth: number,
  elevationHeight: number,
  imageWidth: number,
  imageHeight: number,
  method: OrthorectificationMethod,
  hasGeoid: boolean
) {
  return {
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${READ_PARAMETERS_WGSL}
fn readRPC00BParameter(word: u32) -> f32 {
  return readParameter(word);
}
${RPC00B_LOCAL_WGSL}
${getBilinearSample('sampleElevation', 'elevation', elevationWidth, elevationHeight)}
${getImageSampler(method, imageWidth, imageHeight)}

fn orthorectify(cell: vec2f, undulation: f32) -> f32 {
  let longitudeDelta = mapCell(${WORD.longitudeDelta}u, cell);
  let latitude = mapCell(${WORD.latitudeNormalized}u, cell);
  let elevationPosition = vec2f(mapCell(${WORD.elevationColumn}u, cell), mapCell(${WORD.elevationRow}u, cell));
  let height = sampleElevation(elevationPosition);
  if (!isFiniteValue(height) || !isFiniteValue(undulation)) { return getNaN(); }
  // Subtract the RPC height offset before applying the vertical shift to retain local precision.
  let heightDelta = (height - readParameter(${WORD.heightOffset}u))
    + (undulation - readParameter(${WORD.heightOffsetLow}u));
  let ground = vec3f(longitudeDelta * readParameter(${WORD.inverseLongitudeScale}u),
    latitude, heightDelta * readParameter(${WORD.inverseHeightScale}u));
  let imagePoint = evaluateRPC00BLocal(ground);
  if (imagePoint.validity == 0u) { return getNaN(); }
  return sampleImage(imagePoint.lineSample.yx);
}`,
    body: /* wgsl */ `
let cell = vec2f(f32(index % ${destinationWidth}u), f32(index / ${destinationWidth}u));
let undulation = ${hasGeoid ? 'geoidLow[geoidLowOffset + 3u * index + 2u]' : '0.0'};
let value = orthorectify(cell, undulation);
let valid = isFiniteValue(value);
valuesOut[valuesOutOffset + index] = select(getNaN(), value, valid);
validityOut[validityOutOffset + index] = u32(valid);`
  };
}
