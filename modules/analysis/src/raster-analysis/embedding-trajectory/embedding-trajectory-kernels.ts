// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GUARDED_ATAN2_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {
  PackedEmbeddingProps,
  RasterEmbeddingKernel
} from '../raster-embeddings/raster-embedding-chunks';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterEmbeddingTrajectoryProps} from './gpu-raster-embedding-trajectory';

const OPERATION = 'GPURasterEmbeddingTrajectory';

type PackedTrajectoryProps = PackedEmbeddingProps<
  Pick<
    GPURasterEmbeddingTrajectoryProps,
    'pixelCount' | 'yearCount' | 'dimensions' | 'parameters' | 'output'
  >
> & {
  vectors: GraphDataView<'float32'>;
  mask?: GraphDataView<'uint32'>;
};

/** @internal Interleaves one year's raw float32 words and optional mask into trajectory scratch. */
export function getAnnualEmbeddingPackKernel(
  id: string,
  {
    pixelCount,
    yearCount,
    dimensions,
    vectors,
    mask
  }: Omit<PackedTrajectoryProps, 'output' | 'parameters'>,
  yearIndex: number,
  annualVectors: GraphDataView,
  annualMask: GraphDataView | undefined
): RasterEmbeddingKernel {
  return {
    id: `${id}-pack-year-${yearIndex}`,
    operation: OPERATION,
    variant: 'pack-year',
    pixelCount,
    invocationCount: pixelCount,
    tileBase: yearIndex,
    bindings: [
      {...rasterBinding('annualVectors', annualVectors), type: 'u32'},
      {...rasterBinding('vectors', vectors, true), type: 'u32'},
      ...(annualMask ? [rasterBinding('annualMask', annualMask)] : []),
      ...(mask ? [rasterBinding('mask', mask, true)] : [])
    ],
    body: /* wgsl */ `
let yearIndex = embeddingDispatch.words[0u][2u];
let pixelYear = index * ${yearCount}u + yearIndex;
for (var band = 0u; band < ${dimensions}u; band++) {
  vectors[vectorsOffset + pixelYear * ${dimensions}u + band] =
    annualVectors[annualVectorsOffset + index * ${dimensions}u + band];
}
${mask ? `mask[maskOffset + pixelYear] = ${annualMask ? 'annualMask[annualMaskOffset + index]' : '1u'};` : ''}`
  };
}

/** @internal Builds two bounded pixel passes; both use the raster embedding chunk dispatcher. */
export function getRasterEmbeddingTrajectoryKernels(
  id: string,
  props: PackedTrajectoryProps
): RasterEmbeddingKernel[] {
  const {pixelCount, yearCount, dimensions, vectors, mask, parameters, output} = props;
  const inputBindings = [
    // Load the float32 storage as raw words so subnormal inputs reach normalization intact.
    {...rasterBinding('vectors', vectors), type: 'u32' as const},
    ...(mask ? [rasterBinding('mask', mask)] : [])
  ];
  const declarations = /* wgsl */ `
${RASTER_FINITE_WGSL}
${GUARDED_ATAN2_WGSL}
const YEAR_COUNT = ${yearCount}u;
const DIMENSIONS = ${dimensions}u;
const NO_STEP_YEAR_INDEX = 0xffffffffu;

struct UsableEmbedding {
  componentOffset: u32,
  scaleExponent: i32,
  scaledMaximum: f32,
  scaledNorm: f32,
}

// One partial for each power of two through the largest complete group of bands or steps.
alias ReductionPartials = array<f32, ${1 + Math.floor(Math.log2(Math.max(dimensions, yearCount - 1)))}>;

fn addTerm(partials: ptr<function, ReductionPartials>, index: u32, term: f32) {
  var merged = term;
  var previousCount = index;
  var level = 0u;
  while ((previousCount & 1u) != 0u) {
    merged = (*partials)[level] + merged;
    previousCount >>= 1u;
    level += 1u;
  }
  (*partials)[level] = merged;
}

fn sumTerms(partials: ptr<function, ReductionPartials>, count: u32) -> f32 {
  var total = 0.0;
  var blockCount = count;
  var level = 0u;
  while (blockCount != 0u) {
    if ((blockCount & 1u) != 0u) { total = (*partials)[level] + total; }
    blockCount >>= 1u;
    level += 1u;
  }
  return total;
}

// Decode the integer significand and apply the common scale before floating-point arithmetic
// on the original magnitude. The largest component of a usable vector scales into [1, 2).
fn getScaledComponent(encoding: u32, scaleExponent: i32) -> f32 {
  let magnitude = encoding & 0x7fffffffu;
  if (magnitude == 0u) { return 0.0; }
  let exponentField = magnitude >> 23u;
  let significand = (magnitude & 0x007fffffu) | select(0u, 0x00800000u, exponentField != 0u);
  let fraction = f32(significand) * 0x1p-23;
  let exponent = max(i32(exponentField), 1) - 127 - scaleExponent;
  let scaled = ldexp(fraction, exponent);
  return select(scaled, -scaled, (encoding & 0x80000000u) != 0u);
}

fn getRelativeComponent(encoding: u32, scaleExponent: i32, scaledMaximum: f32) -> f32 {
  let scaled = getScaledComponent(encoding, scaleExponent);
  // Keep dominant components exactly at +/-1 even on backends with approximate division.
  return select(scaled / scaledMaximum, sign(scaled), abs(scaled) == scaledMaximum);
}

fn getUsableEmbedding(pixelYear: u32) -> UsableEmbedding {
  let componentOffset = vectorsOffset + pixelYear * DIMENSIONS;
  ${mask ? 'if (mask[maskOffset + pixelYear] == 0u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }' : ''}
  var largestMagnitude = 0u;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let magnitude = vectors[componentOffset + band] & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }
    largestMagnitude = max(largestMagnitude, magnitude);
  }
  if (largestMagnitude == 0u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }

  let exponentField = largestMagnitude >> 23u;
  let scaleExponent = select(
    i32(firstLeadingBit(largestMagnitude)) - 149, i32(exponentField) - 127, exponentField != 0u);
  let scaledMaximum = getScaledComponent(largestMagnitude, scaleExponent);
  var squaredBands: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    // Use ratios to the largest band so a common positive multiplier cancels before the norm.
    let relative = getRelativeComponent(vectors[componentOffset + band], scaleExponent, scaledMaximum);
    addTerm(&squaredBands, band, relative * relative);
  }
  return UsableEmbedding(componentOffset, scaleExponent, scaledMaximum, sqrt(sumTerms(&squaredBands, DIMENSIONS)));
}

fn getUnitComponent(embedding: UsableEmbedding, encoding: u32) -> f32 {
  let relative = getRelativeComponent(
    encoding, embedding.scaleExponent, embedding.scaledMaximum);
  return relative / embedding.scaledNorm;
}

fn getChordComponents(
  left: UsableEmbedding, right: UsableEmbedding, leftEncoding: u32, rightEncoding: u32
) -> vec2<f32> {
  let leftValue = getUnitComponent(left, leftEncoding);
  let rightValue = getUnitComponent(right, rightEncoding);
  return vec2<f32>(leftValue - rightValue, leftValue + rightValue);
}

// Scale each chord before squaring, then pairwise-reduce so small bands are retained.
fn getEmbeddingChords(left: UsableEmbedding, right: UsableEmbedding) -> vec2<f32> {
  var scales = vec2<f32>(0.0);
  var identical = true;
  var opposite = true;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let leftEncoding = vectors[left.componentOffset + band];
    let rightEncoding = vectors[right.componentOffset + band];
    let differentBits = leftEncoding ^ rightEncoding;
    let bothZero = ((leftEncoding | rightEncoding) & 0x7fffffffu) == 0u;
    identical = identical && (bothZero || differentBits == 0u);
    opposite = opposite && (bothZero || differentBits == 0x80000000u);
    scales = max(scales, abs(getChordComponents(left, right, leftEncoding, rightEncoding)));
  }
  // Independent normalizations can introduce a small residual in an exact zero-length chord.
  if (identical) { return vec2<f32>(0.0, 2.0); }
  if (opposite) { return vec2<f32>(2.0, 0.0); }

  let divisors = select(scales, vec2<f32>(1.0), scales == vec2<f32>(0.0));
  var differenceSquares: ReductionPartials;
  var sumSquares: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let relative = getChordComponents(
      left, right, vectors[left.componentOffset + band], vectors[right.componentOffset + band]
    ) / divisors;
    addTerm(&differenceSquares, band, relative.x * relative.x);
    addTerm(&sumSquares, band, relative.y * relative.y);
  }
  return scales * sqrt(vec2<f32>(
    sumTerms(&differenceSquares, DIMENSIONS), sumTerms(&sumSquares, DIMENSIONS)));
}

fn getEmbeddingAngle(chords: vec2<f32>) -> f32 {
  if (chords.x < chords.y * 0x1p-12) {
    // The difference chord agrees with the angle to float32 precision at this scale.
    return chords.x;
  }
  return 2.0 * guardedAtan2(chords.x, chords.y);
}
`;
  return [
    {
      id: `${id}-compare-base`,
      operation: OPERATION,
      variant: 'compare-base',
      pixelCount,
      invocationCount: pixelCount,
      bindings: [
        ...inputBindings,
        rasterBinding('parameters', parameters),
        rasterBinding('similarity', output.similarity, true),
        rasterBinding('similarityValidity', output.similarityValidity, true),
        rasterBinding('netAngle', output.netAngle, true)
      ],
      declarations: `${declarations}
fn getEmbeddingCosine(left: UsableEmbedding, right: UsableEmbedding) -> f32 {
  var products: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let leftValue = getUnitComponent(left, vectors[left.componentOffset + band]);
    let rightValue = getUnitComponent(right, vectors[right.componentOffset + band]);
    addTerm(&products, band, leftValue * rightValue);
  }
  return clamp(sumTerms(&products, DIMENSIONS), -1.0, 1.0);
}`,
      body: /* wgsl */ `
let firstPixelYear = index * YEAR_COUNT;
let baseYearIndex = parameters[parametersOffset];
var baseEmbedding = UsableEmbedding(0u, 0, 0.0, 0.0);
if (baseYearIndex < YEAR_COUNT) {
  baseEmbedding = getUsableEmbedding(firstPixelYear + baseYearIndex);
}
var net = missing();
for (var yearIndex = 0u; yearIndex < YEAR_COUNT; yearIndex++) {
  let pixelYear = firstPixelYear + yearIndex;
  var cosine = missing();
  var isValid = false;
  if (baseEmbedding.scaledNorm > 0.0) {
    if (yearIndex == baseYearIndex) {
      cosine = 1.0;
      isValid = true;
      if (yearIndex == YEAR_COUNT - 1u) { net = 0.0; }
    } else {
      let currentEmbedding = getUsableEmbedding(pixelYear);
      if (currentEmbedding.scaledNorm > 0.0) {
        cosine = getEmbeddingCosine(baseEmbedding, currentEmbedding);
        isValid = true;
        if (yearIndex == YEAR_COUNT - 1u) {
          net = getEmbeddingAngle(getEmbeddingChords(baseEmbedding, currentEmbedding));
        }
      }
    }
  }
  similarity[similarityOffset + pixelYear] = cosine;
  similarityValidity[similarityValidityOffset + pixelYear] = select(0u, 1u, isValid);
}
netAngle[netAngleOffset + index] = net;`
    },
    {
      id: `${id}-summarize-steps`,
      operation: OPERATION,
      variant: 'summarize-steps',
      pixelCount,
      invocationCount: pixelCount,
      bindings: [
        ...inputBindings,
        rasterBinding('largestStepYearIndex', output.largestStepYearIndex, true),
        rasterBinding('largestStepAngle', output.largestStepAngle, true),
        rasterBinding('cumulativeAngle', output.cumulativeAngle, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: `${declarations}
// Within each half of the angular range, compare the tangent of half the distance to
// its endpoint (zero or pi). An exact half turn keeps its zero complementary chord.
fn isLargerStep(chords: vec2<f32>, largest: vec2<f32>) -> bool {
  let isObtuse = chords.x > chords.y;
  let wasObtuse = largest.x > largest.y;
  if (isObtuse != wasObtuse) { return isObtuse; }
  // Cross multiplication avoids halving a small normal chord in the comparison.
  if (isObtuse) { return chords.y * largest.x < largest.y * chords.x; }
  return chords.x * largest.y > largest.x * chords.y;
}`,
      body: /* wgsl */ `
let firstPixelYear = index * YEAR_COUNT;
var previousEmbedding = getUsableEmbedding(firstPixelYear);
var isValid = previousEmbedding.scaledNorm > 0.0;
var stepAngles: ReductionPartials;
var largestAngle = 0.0;
var largestChords = vec2<f32>(0.0, 1.0);
var largestYearIndex = NO_STEP_YEAR_INDEX;
for (var yearIndex = 1u; yearIndex < YEAR_COUNT && isValid; yearIndex++) {
  let currentEmbedding = getUsableEmbedding(firstPixelYear + yearIndex);
  isValid = currentEmbedding.scaledNorm > 0.0;
  if (isValid) {
    let chords = getEmbeddingChords(previousEmbedding, currentEmbedding);
    let stepAngle = getEmbeddingAngle(chords);
    addTerm(&stepAngles, yearIndex - 1u, stepAngle);
    if (largestYearIndex == NO_STEP_YEAR_INDEX || isLargerStep(chords, largestChords)) {
      largestAngle = stepAngle;
      largestChords = chords;
      largestYearIndex = yearIndex;
    }
    previousEmbedding = currentEmbedding;
  }
}
validity[validityOffset + index] = select(0u, 1u, isValid);
var cumulative = missing();
if (isValid) { cumulative = sumTerms(&stepAngles, YEAR_COUNT - 1u); }
cumulativeAngle[cumulativeAngleOffset + index] = cumulative;
largestStepAngle[largestStepAngleOffset + index] = select(missing(), largestAngle, isValid && YEAR_COUNT > 1u);
largestStepYearIndex[largestStepYearIndexOffset + index] = select(NO_STEP_YEAR_INDEX, largestYearIndex, isValid);`
    }
  ];
}
