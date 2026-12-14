// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getPansharpenSpectrumRead,
  PANSHARPEN_SPECTRUM_WGSL,
  type PansharpenSpectra
} from './pansharpen-kernels';
import {createPansharpenMomentNodes, PANSHARPEN_QUALITY_STATE_WORDS} from './pansharpen-reductions';

/** Wang–Bovik's example uses an 8 × 8 window, sliding one cell at a time. */
const UIQI_WINDOW_SIDE = 8;
/** Alparone et al. use 32 × 32 blocks for their image-wide comparisons. */
const Q4_BLOCK_SIDE = 32;

export function getPansharpenQualityWindowCount(width: number, height: number): number {
  return (
    (width - Math.min(width, UIQI_WINDOW_SIDE) + 1) *
    (height - Math.min(height, UIQI_WINDOW_SIDE) + 1)
  );
}

export const MAXIMUM_COMPONENT_WGSL = `
fn maximumAbsoluteComponent(values: vec4f) -> f32 {
  let magnitudes = abs(values);
  return max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
}
`;

/**
 * Local moments are computed on a bounded, normalized window. Each nonempty window has equal
 * weight in the fixed-order image mean, including a clipped Q4 edge block.
 */
export function createPansharpenQualityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  width: number,
  height: number,
  includeQ4: boolean,
  fusedSpectra: PansharpenSpectra,
  validity: GraphDataView<'uint32'>,
  referenceSpectra: PansharpenSpectra,
  result: GraphDataView<'uint32'>
) {
  const windowWidth = Math.min(width, UIQI_WINDOW_SIDE);
  const windowHeight = Math.min(height, UIQI_WINDOW_SIDE);
  const windowColumns = width - windowWidth + 1;
  const windowCount = getPansharpenQualityWindowCount(width, height);
  const blockColumns = Math.ceil(width / Q4_BLOCK_SIDE);
  const blockCount = blockColumns * Math.ceil(height / Q4_BLOCK_SIDE);
  return createPansharpenMomentNodes(graph, id, windowCount, {
    stage: 'quality',
    wordCount: PANSHARPEN_QUALITY_STATE_WORDS,
    result,
    sampleBindings: [
      getWGSLKernelBinding('fusedSpectra', fusedSpectra),
      getWGSLKernelBinding('referenceSpectra', referenceSpectra),
      getWGSLKernelBinding('validity', validity)
    ],
    declarations: `
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  return Moments(first.uiqiWindowCount + second.uiqiWindowCount,
    first.q4BlockCount + second.q4BlockCount, first.q4Sum + second.q4Sum,
    first.uiqiSum + second.uiqiSum);
}
`,
    sampleDeclarations: `
${PANSHARPEN_SPECTRUM_WGSL}
${MAXIMUM_COMPONENT_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}

struct WindowMoments {
  count: u32,
  fusedMean: vec4f,
  referenceMean: vec4f,
  fusedSquares: vec4f,
  referenceSquares: vec4f,
  bandCovariance: vec4f,
  quaternionCovariance: vec4f
}

struct WindowSpectrumSum { value: vec4f, correction: vec4f }

fn addWindowSpectrum(accumulator: WindowSpectrumSum, spectrum: vec4f) -> WindowSpectrumSum {
  let total = accumulator.value + spectrum;
  let correction = vec4f(
${['x', 'y', 'z', 'w'].map(component => `    getAdditionRoundingError(accumulator.value.${component}, spectrum.${component}, total.${component})`).join(',\n')}
  );
  return WindowSpectrumSum(total, accumulator.correction + correction);
}

fn multiplyByConjugate(first: vec4f, second: vec4f) -> vec4f {
  return vec4f(dot(first, second),
    second.x * first.yzw - first.x * second.yzw - cross(first.yzw, second.yzw));
}

fn calculateWindowMoments(origin: vec2u, size: vec2u, joint: bool) -> WindowMoments {
  var scale = vec4f(0.0);
  // A UIQI window is at most 8 x 8 and a Q4 block at most 32 x 32.
  for (var row = 0u; row < size.y; row++) {
    for (var column = 0u; column < size.x; column++) {
      let cell = (origin.y + row) * ${width}u + origin.x + column;
      if (validity[validityOffset + cell] == 0u) { continue; }
      let reference = ${getPansharpenSpectrumRead('referenceSpectra', 'cell')};
      if (!finiteSpectrum(reference)) { continue; }
      let fused = ${getPansharpenSpectrumRead('fusedSpectra', 'cell')};
      scale = max(scale, max(abs(fused), abs(reference)));
    }
  }
  if (joint) { scale = vec4f(maximumAbsoluteComponent(scale)); }
  // A power-of-two scale preserves adjacent normal samples that arbitrary division can collapse.
  let scalePower = clamp(frexp(scale).exp, vec4i(-126), vec4i(126));
  var moments: WindowMoments;
  var fusedAnchor = vec4f(0.0);
  var referenceAnchor = vec4f(0.0);
  var fusedSum: WindowSpectrumSum;
  var referenceSum: WindowSpectrumSum;
  for (var row = 0u; row < size.y; row++) {
    for (var column = 0u; column < size.x; column++) {
      let cell = (origin.y + row) * ${width}u + origin.x + column;
      if (validity[validityOffset + cell] == 0u) { continue; }
      let reference = ${getPansharpenSpectrumRead('referenceSpectra', 'cell')};
      if (!finiteSpectrum(reference)) { continue; }
      let fused = ${getPansharpenSpectrumRead('fusedSpectra', 'cell')};
      let fusedValue = ldexp(fused, -scalePower);
      let referenceValue = ldexp(reference, -scalePower);
      fusedSum = addWindowSpectrum(fusedSum, fusedValue);
      referenceSum = addWindowSpectrum(referenceSum, referenceValue);
      if (moments.count == 0u) {
        fusedAnchor = fusedValue;
        referenceAnchor = referenceValue;
      }
      let fusedDifference = (fusedValue - fusedAnchor) - moments.fusedMean;
      let referenceDifference = (referenceValue - referenceAnchor) - moments.referenceMean;
      moments.count++;
      let inverseCount = 1.0 / f32(moments.count);
      let weight = f32(moments.count - 1u) * inverseCount;
      moments.fusedMean += fusedDifference * inverseCount;
      moments.referenceMean += referenceDifference * inverseCount;
      moments.fusedSquares += (fusedDifference * fusedDifference) * weight;
      moments.referenceSquares += (referenceDifference * referenceDifference) * weight;
      if (joint) {
        moments.quaternionCovariance += multiplyByConjugate(fusedDifference, referenceDifference) * weight;
      } else {
        moments.bandCovariance += (fusedDifference * referenceDifference) * weight;
      }
    }
  }
  // Use direct corrected sums for luminance. Adding the anchor back to a rounded mean offset
  // can erase the entire mean of a window with strong positive/negative cancellation.
  if (moments.count > 0u) {
    moments.fusedMean = (fusedSum.value + fusedSum.correction) / f32(moments.count);
    moments.referenceMean = (referenceSum.value + referenceSum.correction) / f32(moments.count);
  }
  return moments;
}

fn qualityRatio(numeratorHalf: vec4f, denominator: vec4f) -> vec4f {
  let usable = denominator != vec4f(0.0);
  let divisor = select(vec4f(1.0), denominator, usable);
  return select(vec4f(1.0), 2.0 * (numeratorHalf / divisor), usable);
}

fn perBandQuality(moments: WindowMoments) -> vec4f {
  let scale = max(abs(moments.fusedMean), abs(moments.referenceMean));
  let divisor = select(vec4f(1.0), scale, scale > vec4f(0.0));
  let fusedMean = moments.fusedMean / divisor;
  let referenceMean = moments.referenceMean / divisor;
  let luminance = qualityRatio(fusedMean * referenceMean, fusedMean * fusedMean + referenceMean * referenceMean);
  let contrast = qualityRatio(moments.bandCovariance, moments.fusedSquares + moments.referenceSquares);
  return clamp(luminance * contrast, vec4f(-1.0), vec4f(1.0));
}

fn quaternionQuality(moments: WindowMoments) -> f32 {
  let meanScale = max(maximumAbsoluteComponent(moments.fusedMean), maximumAbsoluteComponent(moments.referenceMean));
  var luminance = 1.0;
  if (meanScale > 0.0) {
    let fusedMagnitude = length(moments.fusedMean / meanScale);
    let referenceMagnitude = length(moments.referenceMean / meanScale);
    let meanEnergy = fusedMagnitude * fusedMagnitude + referenceMagnitude * referenceMagnitude;
    luminance = 2.0 * (fusedMagnitude * referenceMagnitude / meanEnergy);
  }
  let varianceSum = dot(moments.fusedSquares + moments.referenceSquares, vec4f(1.0));
  if (varianceSum == 0.0) { return luminance; }
  // Scale the norm so its squares do not underflow when the centered moments are small.
  let covariance = moments.quaternionCovariance / varianceSum;
  return clamp(2.0 * luminance * length(covariance), 0.0, 1.0);
}

fn readPixel(index: u32) -> Moments {
  var result: Moments;
  let windowOrigin = vec2u(index % ${windowColumns}u, index / ${windowColumns}u);
  let windowMoments = calculateWindowMoments(windowOrigin, vec2u(${windowWidth}u, ${windowHeight}u), false);
  if (windowMoments.count > 0u) {
    result.uiqiWindowCount = 1u;
    result.uiqiSum = perBandQuality(windowMoments);
  }
${
  includeQ4
    ? `
  if (index < ${blockCount}u) {
    let blockOrigin = vec2u(index % ${blockColumns}u, index / ${blockColumns}u) * ${Q4_BLOCK_SIDE}u;
    let blockSize = min(vec2u(${Q4_BLOCK_SIDE}u), vec2u(${width}u, ${height}u) - blockOrigin);
    let blockMoments = calculateWindowMoments(blockOrigin, blockSize, true);
    if (blockMoments.count > 0u) {
      result.q4BlockCount = 1u;
      result.q4Sum = quaternionQuality(blockMoments);
    }
  }`
    : ''
}
  return result;
}
`
  }).nodes;
}
