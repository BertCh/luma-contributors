// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import {RECTANGULAR_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/rectangular-grid-coordinate';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {SPLAT_AXIS_DOMINANT_COMPONENT_WGSL} from './gpu-splat-principal-axes-dominant-component-wgsl';

/** Bounded-grid voxel lookup using the original float32 words to check both candidate faces. @internal */
export const SPLAT_SIMPLIFY_CELL_WGSL = /* wgsl */ `
${ANALYSIS_GRID_COORDINATE_WGSL}
${RECTANGULAR_GRID_COORDINATE_WGSL}
${SCALED_QUOTIENT_WGSL}

fn getSimplifyCellCoordinate(value: f32, origin: f32, cellSize: f32, extent: u32) -> u32 {
  let words = vec3u(bitcast<u32>(value), bitcast<u32>(origin) ^ 0x80000000u,
    bitcast<u32>(cellSize) ^ 0x80000000u);
  // The exact predicate evaluates value - origin - edge * cellSize without rounding the face.
  var difference = value - origin;
  var power = 0;
  if (!isSplatFinite(difference)) {
    difference = value * 0.5 - origin * 0.5;
    power = 1;
  }
  var candidate = 0u;
  if (difference > 0.0) {
    let limit = f32(extent);
    let exponent = frexp(difference).exp - frexp(cellSize).exp + power;
    candidate = extent;
    if (exponent <= frexp(limit).exp) {
      candidate = u32(clamp(getScaledQuotient(difference, cellSize, 1.0, power), 0.0, limit));
    }
  }
  if (isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate))) {
    if (candidate == extent || !isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate + 1u))) {
      return candidate;
    }
  } else {
    if (candidate > 0u && isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate - 1u))) {
      return candidate - 1u;
    }
    if (!isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, 0u))) { return extent; }
  }
  // At most 14 steps with GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192), including the upper face.
  var lower = 0u;
  var upper = extent + 1u;
  for (var step = 0u; step < 14u && upper - lower > 1u; step++) {
    let edge = lower + (upper - lower) / 2u;
    if (isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, edge))) {
      lower = edge;
    } else {
      upper = edge;
    }
  }
  return lower;
}
`;

/** Cube-face bins from the shared rotation and original-word dominant component. @internal */
export function getSplatSimplifyNormalKeyWGSL(levels: number, axisBits: number): string {
  return /* wgsl */ `
  ${SPLAT_AXIS_DOMINANT_COMPONENT_WGSL}
  ${
    levels % 2 === 0
      ? `
  fn isSimplifyAxisNumeratorNegative(rotation: vec4u, localAxis: u32, component: u32, negate: bool) -> bool {
    var numerator: array<u32, SPLAT_AXIS_NUMERATOR_WORDS>;
    addSplatAxisNumerator(&numerator, rotation, localAxis, component, negate);
    return (numerator[SPLAT_AXIS_NUMERATOR_WORDS - 1u] >> 31u) != 0u;
  }`
      : ''
  }
  fn getSimplifyNormalKey(scale: vec3f, rotation: vec4f) -> u32 {
    let scaleWords = bitcast<vec3u>(scale);
    let shortest = select(select(2u, 1u, scaleWords.y <= scaleWords.z), 0u,
      scaleWords.x <= scaleWords.y && scaleWords.x <= scaleWords.z);
    let axis = getSplatRotationMatrix(rotation)[shortest];
    let rotationWords = bitcast<vec4u>(rotation);
    let face = getSplatAxisDominantComponent(axis, rotationWords, shortest);
    let dominant = axis[face];
    var plane = axis.yz;
    if (face == 1u) {
      plane = axis.xz;
    } else if (face == 2u) {
      plane = axis.xy;
    }
    // The normal is unit length to float32 roundoff, so its dominant magnitude exceeds 0.5.
    let coordinates = 0.5 * (plane * select(1.0, -1.0, dominant < 0.0) /
      max(abs(dominant), 0.5) + vec2f(1.0));
    var bins = vec2u(clamp(floor(coordinates * ${levels}.0), vec2f(0.0), vec2f(${levels - 1}.0)));
    ${
      levels % 2 === 0
        ? `
    // Use the exact oriented sign on both sides of the rounded central boundary.
    if (abs(coordinates.x - 0.5) <= 0x1p-21f) {
      bins.x = ${levels / 2}u - u32(isSimplifyAxisNumeratorNegative(
        rotationWords, shortest, select(0u, 1u, face == 0u), dominant < 0.0));
    }
    if (abs(coordinates.y - 0.5) <= 0x1p-21f) {
      bins.y = ${levels / 2}u - u32(isSimplifyAxisNumeratorNegative(
        rotationWords, shortest, select(2u, 1u, face == 2u), dominant < 0.0));
    }`
        : ''
    }
    return (face << ${2 * axisBits}u) | (bins.x << ${axisBits}u) | bins.y;
  }`;
}

/** Exact equal-width bin numbers for the stored channel words. @internal */
export function getSplatSimplifyColorBinsWGSL(levels: number, packed: boolean): string {
  return /* wgsl */ `
  const COLOR_LEVELS: u32 = ${levels}u;
  ${
    packed
      ? `fn getSimplifyColorBins(row: u32) -> vec4u {
        let word = vec4u(colors[colorsOffset + row]);
        let bytes = (word >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u);
        return min(bytes * vec4u(COLOR_LEVELS) / vec4u(255u), vec4u(COLOR_LEVELS - 1u));
      }`
      : `fn getSimplifyColorBin(channel: f32) -> u32 {
        let word = bitcast<u32>(channel);
        if ((word & 0x80000000u) != 0u) { return 0u; }
        if (word >= 0x3f800000u) { return COLOR_LEVELS - 1u; }
        let shift = 150u - (word >> 23u);
        // The product uses at most 32 bits, so a larger shift contributes bin zero.
        if (shift >= 32u) { return 0u; }
        let significand = (word & 0x7fffffu) | 0x800000u;
        return (significand * COLOR_LEVELS) >> shift;
      }
      fn getSimplifyColorBins(color: vec4f) -> vec4u {
        return vec4u(getSimplifyColorBin(color.x), getSimplifyColorBin(color.y),
          getSimplifyColorBin(color.z), getSimplifyColorBin(color.w));
      }`
  }`;
}
