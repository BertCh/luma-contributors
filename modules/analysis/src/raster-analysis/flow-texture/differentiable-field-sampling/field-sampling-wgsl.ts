// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getFieldSamplingWGSL} from '../../vector-field-common/vector-field-sampling';
import {MAXIMUM_FIELD_CORNER_MAGNITUDE, MINIMUM_FIELD_CELL_SIZE} from './field-sampling-parameters';

export const FINITE_PAIR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isFinitePair(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
`;

export const FIELD_EXTENT_WGSL = /* wgsl */ `
${FINITE_PAIR_WGSL}
fn getFieldExtent() -> vec4f {
  return vec4f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isValidFieldExtent(extent: vec4f) -> bool {
  return isFinitePair(extent.xy) && isFinitePair(extent.zw) &&
    all(abs(extent.zw) >= vec2f(${getWGSLFloatLiteral(MINIMUM_FIELD_CELL_SIZE)}));
}
`;

export function getDifferentiableFieldSamplingWGSL(
  fieldWidth: number,
  fieldHeight: number,
  hasFieldValidity: boolean
): string {
  return /* wgsl */ `
${GET_NAN_WGSL}
${FIELD_EXTENT_WGSL}
${getFieldSamplingWGSL('velocities', fieldWidth, fieldHeight)}

struct FieldFootprint {
  lowerFirst: vec2f,
  lowerSecond: vec2f,
  upperFirst: vec2f,
  upperSecond: vec2f,
  fraction: vec2f,
  interpolates: vec2<bool>,
  validity: bool,
}

fn isUsableFieldCorner(velocity: vec2f) -> bool {
  return isFinitePair(velocity) &&
    all(abs(velocity) <= vec2f(${getWGSLFloatLiteral(MAXIMUM_FIELD_CORNER_MAGNITUDE)}));
}

fn getFieldFootprint(centre: vec2f, indexDirection: vec2f) -> FieldFootprint {
  let lastCentre = vec2u(FIELD_WIDTH - 1u, FIELD_HEIGHT - 1u);
  let cell = clamp(centre, vec2f(0.0), vec2f(lastCentre));
  let ordinaryFirst = vec2u(cell);
  // On an exact knot, a negative index move enters the preceding patch. Subtract
  // only where a preceding patch exists; the first centre leads into the clamped strip.
  let preceding = vec2<bool>(
    indexDirection.x < 0.0 && ordinaryFirst.x > 0u && centre.x == f32(ordinaryFirst.x),
    indexDirection.y < 0.0 && ordinaryFirst.y > 0u && centre.y == f32(ordinaryFirst.y)
  );
  let first = ordinaryFirst - select(vec2u(0u), vec2u(1u), preceding);
  let second = min(first + vec2u(1u), lastCentre);
  let fraction = cell - vec2f(first);
  let interpolates = vec2<bool>(
    first.x < second.x && (centre.x > 0.0 || (centre.x == 0.0 && indexDirection.x >= 0.0)),
    first.y < second.y && (centre.y > 0.0 || (centre.y == 0.0 && indexDirection.y >= 0.0))
  );
  let lowerFirst = readFieldVelocity(first.x, first.y);
  let lowerSecond = readFieldVelocity(second.x, first.y);
  let upperFirst = readFieldVelocity(first.x, second.y);
  let upperSecond = readFieldVelocity(second.x, second.y);
  var valid = isUsableFieldCorner(lowerFirst) && isUsableFieldCorner(lowerSecond) &&
    isUsableFieldCorner(upperFirst) && isUsableFieldCorner(upperSecond);
  ${
    hasFieldValidity
      ? `
  let firstRow = fieldValidityOffset + first.y * FIELD_WIDTH;
  let secondRow = fieldValidityOffset + second.y * FIELD_WIDTH;
  valid = valid && fieldValidity[firstRow + first.x] != 0u &&
    fieldValidity[firstRow + second.x] != 0u && fieldValidity[secondRow + first.x] != 0u &&
    fieldValidity[secondRow + second.x] != 0u;`
      : ''
  }
  return FieldFootprint(lowerFirst, lowerSecond, upperFirst, upperSecond, fraction, interpolates, valid);
}

fn getPositionDerivativeX(footprint: FieldFootprint, cellWidth: f32) -> vec2f {
  return ((footprint.lowerSecond - footprint.lowerFirst) * (1.0 - footprint.fraction.y) +
    (footprint.upperSecond - footprint.upperFirst) * footprint.fraction.y) / cellWidth;
}

fn getPositionDerivativeY(footprint: FieldFootprint, cellHeight: f32) -> vec2f {
  return ((footprint.upperFirst - footprint.lowerFirst) * (1.0 - footprint.fraction.x) +
    (footprint.upperSecond - footprint.lowerSecond) * footprint.fraction.x) / cellHeight;
}
`;
}

export const FIELD_POSITION_JACOBIAN_WGSL = /* wgsl */ `
struct FieldSampleJacobian {
  velocity: vec2f,
  derivativeX: vec2f,
  derivativeY: vec2f,
  validity: u32,
}

fn invalidFieldSample() -> FieldSampleJacobian {
  let missing = vec2f(getNaN());
  return FieldSampleJacobian(missing, missing, missing, 0u);
}

fn sampleFieldWithJacobian(position: vec2f, extent: vec4f) -> FieldSampleJacobian {
  // Keep the value and interpolation order of the ordinary flow sampler.
  let forward = sampleField(position, extent);
  if (forward.z == 0.0 || !isFinitePair(forward.xy)) {
    return invalidFieldSample();
  }

  let centre = (position - extent.xy) / extent.zw - vec2f(0.5);
  // Zero selects the increasing-index patch at a knot, including the first centre.
  let footprint = getFieldFootprint(centre, vec2f(0.0));
  if (!footprint.validity) {
    return invalidFieldSample();
  }
  var derivativeX = vec2f(0.0);
  var derivativeY = vec2f(0.0);
  if (footprint.interpolates.x) {
    derivativeX = getPositionDerivativeX(footprint, extent.z);
  }
  if (footprint.interpolates.y) {
    derivativeY = getPositionDerivativeY(footprint, extent.w);
  }
  if (!isFinitePair(derivativeX) || !isFinitePair(derivativeY)) {
    return invalidFieldSample();
  }
  return FieldSampleJacobian(forward.xy, derivativeX, derivativeY, 1u);
}
`;
