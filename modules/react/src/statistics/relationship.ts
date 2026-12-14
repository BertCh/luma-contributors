// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {rankValues} from './descriptive';
import {createSum, getMoments} from './numeric';

function fitPairs(horizontal: ArrayLike<number>, vertical: ArrayLike<number>) {
  const predictor = getMoments(horizontal);
  const response = getMoments(vertical);
  const products = createSum();
  for (let index = 0; index < horizontal.length; index++) {
    products.add(predictor.center(horizontal[index]) * response.center(vertical[index]));
  }
  const twoPoints = horizontal.length === 2 && predictor.sumSquares > 0;
  const scaledSlope = twoPoints
    ? (response.center(vertical[1]) - response.center(vertical[0])) /
      (predictor.center(horizontal[1]) - predictor.center(horizontal[0]))
    : products.value() / predictor.sumSquares;
  const correlation =
    twoPoints && response.sumSquares > 0
      ? Math.sign(scaledSlope)
      : products.value() / Math.sqrt(predictor.sumSquares * response.sumSquares);
  return {
    predictor,
    response,
    pearson: Math.max(-1, Math.min(1, correlation)),
    scaledSlope
  };
}

const FLOAT64_SPLITTER = 2 ** 27 + 1;

function getHighPart(value: number) {
  const split = value * FLOAT64_SPLITTER;
  return split - (split - value);
}

function getScaledIntercept(
  horizontal: number[],
  vertical: number[],
  predictorScale: number,
  responseScale: number,
  scaledSlope: number
) {
  if (!Number.isFinite(scaledSlope)) return NaN;
  let start = 0;
  let end = horizontal.length;
  if (horizontal.length === 2) {
    start = Math.abs(horizontal[0]) <= Math.abs(horizontal[1]) ? 0 : 1;
    end = start + 1;
  }
  const slopeHigh = getHighPart(scaledSlope);
  const slopeLow = scaledSlope - slopeHigh;
  const residuals = createSum();
  for (let index = start; index < end; index++) {
    const predictor = horizontal[index] / predictorScale;
    const predictorHigh = getHighPart(predictor);
    const predictorLow = predictor - predictorHigh;
    const product = scaledSlope * predictor;
    // Dekker's product split recovers the bits rounded out of the fitted value.
    const remainder = product - slopeHigh * predictorHigh;
    const productError =
      slopeLow * predictorLow - (remainder - slopeLow * predictorHigh - slopeHigh * predictorLow);
    residuals.add(vertical[index] / responseScale);
    residuals.add(-product);
    residuals.add(-productError);
  }
  return residuals.value() / (end - start);
}

/** Convert a slope between power-of-two scales without overflowing the scale ratio. */
function rescaleSlope(slope: number, predictorScale: number, responseScale: number) {
  if (slope === 0) return 0;
  const exponent = Math.log2(responseScale) - Math.log2(predictorScale);
  const first = Math.max(-1022, Math.min(1023, exponent));
  return slope * 2 ** first * 2 ** (exponent - first);
}

/** The chart consumes the same fit in axis coordinates, even for overflowing raw spans. */
export function analyzePairs(
  xValues: ArrayLike<number>,
  yValues: ArrayLike<number>,
  includeRanks: boolean
) {
  const indices: number[] = [];
  const horizontal: number[] = [];
  const vertical: number[] = [];
  const length = Math.min(xValues.length, yValues.length);
  for (let index = 0; index < length; index++) {
    if (!Number.isFinite(xValues[index]) || !Number.isFinite(yValues[index])) continue;
    indices.push(index);
    horizontal.push(xValues[index]);
    vertical.push(yValues[index]);
  }
  const {predictor, response, pearson, scaledSlope} = fitPairs(horizontal, vertical);
  const slope = rescaleSlope(scaledSlope, predictor.scale, response.scale);
  const intercept =
    scaledSlope === 0
      ? response.mean
      : getScaledIntercept(horizontal, vertical, predictor.scale, response.scale, scaledSlope) *
        response.scale;
  const spearman =
    includeRanks && Number.isFinite(pearson)
      ? fitPairs(rankValues(horizontal), rankValues(vertical)).pearson
      : NaN;
  const summary = {
    count: indices.length,
    missingCount: Math.max(xValues.length, yValues.length) - indices.length,
    pearson,
    spearman,
    slope: Number.isFinite(slope) ? slope : NaN,
    intercept: Number.isFinite(intercept) ? intercept : NaN,
    rSquared: pearson ** 2
  };
  const bottom = response.center(response.min);
  const span = response.center(response.max) - bottom;
  const position = (value: number) => (scaledSlope * predictor.center(value) - bottom) / span;
  return {
    indices,
    summary,
    predictor,
    response,
    fit: Number.isFinite(pearson)
      ? {correlation: pearson, start: position(predictor.min), end: position(predictor.max)}
      : null
  };
}

/** Complete pairs only. The regression predicts y from x in the original units. */
export function summarizeRelationship(xValues: ArrayLike<number>, yValues: ArrayLike<number>) {
  return analyzePairs(xValues, yValues, true).summary;
}

export type RelationshipSummary = ReturnType<typeof summarizeRelationship>;
