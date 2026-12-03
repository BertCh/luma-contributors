// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {RasterMaskWarpPlan} from './gpu-raster-mask-warp';
import {RASTER_MASK_WARP_COVERAGE} from './raster-mask-warp-parameters';

const COVERAGE_WGSL = /* wgsl */ `
const UNCOVERED: u32 = ${RASTER_MASK_WARP_COVERAGE.uncovered}u;
const COVERED: u32 = ${RASTER_MASK_WARP_COVERAGE.covered}u;
const OCCLUDED: u32 = ${RASTER_MASK_WARP_COVERAGE.occluded}u;
`;

export function getMaskWarpEligibilityWGSL(plan: RasterMaskWarpPlan) {
  const usable = [
    plan.flowValidity && 'flowUsable[flowUsableOffset + index] != 0u',
    plan.inputComplete && 'inputCertificate[inputCertificateOffset] == 1u',
    plan.flowComplete && 'flowCertificate[flowCertificateOffset] == 1u'
  ].filter(Boolean);
  return {
    declarations: COVERAGE_WGSL,
    body: /* wgsl */ `
let address = coverageOffset + index;
if (visibility[visibilityOffset + index] == 0u) {
  coverage[address] = OCCLUDED;
  return;
}
// COVERED is provisional until the sampling pass resolves this pixel.
coverage[address] = select(UNCOVERED, COVERED, ${usable.join(' && ') || 'true'});
`
  };
}

export function getMaskWarpSamplingWGSL(plan: RasterMaskWarpPlan) {
  const categorical = plan.format === 'uint32';
  const valueType = categorical ? 'u32' : 'f32';
  const missing = categorical ? '0xffffffffu' : 'getNaN()';
  const readValue = categorical
    ? 'return inputValues[inputValuesOffset + sourceIndex];'
    : /* wgsl */ `
  let value = inputValues[inputValuesOffset + sourceIndex];
  if (!isFiniteValue(value) || value < 0.0 || value > 1.0) { return ${missing}; }
  return value;`;

  return {
    declarations: /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
${COVERAGE_WGSL}
${IS_FINITE_VALUE_WGSL}
${categorical ? '' : GET_NAN_WGSL}

fn readPreviousPixel(pixel: vec2u) -> ${valueType} {
  let sourceIndex = pixel.y * WIDTH + pixel.x;
  ${plan.inputValidity ? `if (sourceUsable[sourceUsableOffset + sourceIndex] == 0u) { return ${missing}; }` : ''}
  ${readValue}
}

fn gatherPreviousPixel(destinationPixel: vec2i, displacement: vec2f) -> ${valueType} {
  // Express the source domain relative to the destination center. Its integer origin never
  // enters a float32 sum with a subpixel displacement.
  let firstCenterOffset = vec2f(-destinationPixel);
  let lastCenter = vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1);
  let lastCenterOffset = vec2f(lastCenter - destinationPixel);
  ${plan.sampling === 'nearest' ? getNearestWGSL(missing) : BILINEAR_WGSL}
}
`,
    body: /* wgsl */ `
let coverageAddress = coverageOffset + index;
let valueAddress = warpedValuesOffset + index;
let validityAddress = destinationUsableOffset + index;
warpedValues[valueAddress] = ${missing};
destinationUsable[validityAddress] = 0u;
if (coverage[coverageAddress] != COVERED) { return; }
coverage[coverageAddress] = UNCOVERED;

let displacement = vec2f(
  horizontalFlow[horizontalFlowOffset + index], verticalFlow[verticalFlowOffset + index]);
if (!isFiniteValue(displacement.x) || !isFiniteValue(displacement.y)) { return; }
let destinationPixel = vec2i(i32(index % WIDTH), i32(index / WIDTH));
let value = gatherPreviousPixel(destinationPixel, displacement);
if (${categorical ? 'value == 0xffffffffu' : '!isFiniteValue(value)'}) { return; }
warpedValues[valueAddress] = value;
destinationUsable[validityAddress] = 1u;
coverage[coverageAddress] = COVERED;
`
  };
}

function getNearestWGSL(missing: string): string {
  return /* wgsl */ `
  // The source domain extends half a pixel beyond the outer centers. The upper edge is open.
  if (any(displacement < firstCenterOffset - vec2f(0.5)) ||
      any(displacement >= lastCenterOffset + vec2f(0.5))) {
    return ${missing};
  }
  let lowerOffset = floor(displacement);
  let stepUp = displacement >= lowerOffset + vec2f(0.5);
  let nearestOffset = vec2i(lowerOffset) + select(vec2i(0), vec2i(1), stepUp);
  return readPreviousPixel(vec2u(destinationPixel + nearestOffset));
`;
}

const BILINEAR_WGSL = /* wgsl */ `
  // A position outside the closed center domain needs an off-grid tap with positive weight.
  if (any(displacement < firstCenterOffset) || any(displacement > lastCenterOffset)) {
    return getNaN();
  }
  let lowerOffset = floor(displacement);
  let upperOffset = ceil(displacement);
  let lower = vec2u(destinationPixel + vec2i(lowerOffset));
  let upper = vec2u(destinationPixel + vec2i(upperOffset));
  // Compute both weights from the displacement so a small tap survives a rounded complement.
  // At exact centers the upper and lower taps coincide.
  let lowerWeight = select(upperOffset - displacement, vec2f(1.0), lowerOffset == upperOffset);
  let upperWeight = displacement - lowerOffset;
  let upperLeft = readPreviousPixel(lower);
  let upperRight = readPreviousPixel(vec2u(upper.x, lower.y));
  let lowerLeft = readPreviousPixel(vec2u(lower.x, upper.y));
  let lowerRight = readPreviousPixel(upper);
  if (!isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return getNaN();
  }
  let upperRow = upperLeft * lowerWeight.x + upperRight * upperWeight.x;
  let lowerRow = lowerLeft * lowerWeight.x + lowerRight * upperWeight.x;
  return clamp(upperRow * lowerWeight.y + lowerRow * upperWeight.y, 0.0, 1.0);
`;
