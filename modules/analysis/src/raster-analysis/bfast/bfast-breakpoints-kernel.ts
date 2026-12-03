// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Missing original slice index in breakpoint and monitoring results. */
export const BFAST_MISSING_SLICE = 0xffffffff;
/** Bounds serial interval QR and keeps the declared private state within 8 KiB. */
export const MAXIMUM_BFAST_BREAKPOINT_HISTORY_SLICE_COUNT = 32;
/** Caps the number of per-cell dynamic-programming rows. */
export const MAXIMUM_BFAST_BREAKPOINT_COUNT = 4;
/** Caps each interval's harmonic design at eight columns with the intercept and trend. */
export const MAXIMUM_BFAST_BREAKPOINT_HARMONIC_COUNT = 3;

export function getRasterBFASTBreakpointsWGSL(
  sliceCount: number,
  historySliceCount: number,
  columnCount: number,
  minimumSegmentLength: number,
  maximumBreakCount: number,
  hasMask: boolean,
  includeTrend: boolean,
  outputKind: 'breakpoints' | 'historyStart' = 'breakpoints'
): {declarations: string; body: string} {
  const stride = historySliceCount + 1;
  const maximumSegmentCount = maximumBreakCount + 1;
  const stateLength = stride * maximumSegmentCount;
  const eligibleEndCount = historySliceCount - minimumSegmentLength + 1;
  const segmentCostLength = (eligibleEndCount * (eligibleEndCount + 1)) / 2;
  const selectsHistory = outputKind === 'historyStart';
  const hasHarmonics = columnCount > (includeTrend ? 2 : 1);
  return {
    declarations: `
// Half-open intervals have at least the minimum segment length, even in the cost table.
fn segmentCostIndex(first: u32, end: u32) -> u32 {
  let row = end - ${minimumSegmentLength}u;
  return row * (row + 1u) / 2u + first;
}`,
    body: `
${
  selectsHistory
    ? `let historyStartIndex = historyStartOffset + index;
let summaryIndex = cellSummaryOffset + index * 3u;
historyStart[historyStartIndex] = ${BFAST_MISSING_SLICE}u;
// The monitor consumes this word and then overwrites it with the first monitoring event.
cellSummary[summaryIndex] = ${BFAST_MISSING_SLICE}u;`
    : `let breakOffset = breakSlicesOffset + index * ${maximumBreakCount}u;
validity[validityOffset + index] = 0u;
breakCount[breakCountOffset + index] = 0u;
for (var slot = 0u; slot < ${maximumBreakCount}u; slot++) {
  breakSlices[breakOffset + slot] = ${BFAST_MISSING_SLICE}u;
}`
}
let period = parameters[parametersOffset];
if (!(finite(period) && period > 0.0)) { return; }

var slicesUsed: array<u32, ${historySliceCount}>;
var series: array<f32, ${historySliceCount}>;
var observationCount = 0u;
var responseScale = 0.0;
for (var slice = 0u; slice < ${historySliceCount}u; slice++) {
  let source = index * ${sliceCount}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${hasMask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
  slicesUsed[observationCount] = slice;
  series[observationCount] = value;
  observationCount++;
  responseScale = max(responseScale, abs(value));
}
if (observationCount < ${minimumSegmentLength}u) { return; }

${selectsHistory ? '' : 'fillRasterSliceYears();'}
var seriesDesign: array<f32, ${historySliceCount * columnCount}>;
// The intercept absorbs per-interval centring. A common response scale preserves BIC differences.
let divisor = select(1.0, responseScale, responseScale > 0.0);
for (var position = 0u; position < observationCount; position++) {
  ${selectsHistory && hasHarmonics ? 'let turns = bfastSeasonalTurns(rasterAxisWords(slicesUsed[position]), rasterAxisWords(slicesUsed[0]), period);' : ''}
  for (var column = 0u; column < ${columnCount}u; column++) {
    seriesDesign[column * ${historySliceCount}u + position] = ${
      selectsHistory
        ? `bfastStableDesignColumn(column, 0.0, ${hasHarmonics ? 'turns' : '0.0'})`
        : 'getHarmonicTrendColumn(slicesUsed[position], column, period)'
    };
  }
}

var segmentCosts: array<f32, ${segmentCostLength}>;
for (var end = ${minimumSegmentLength}u; end <= observationCount; end++) {
  for (var first = 0u; first <= end - ${minimumSegmentLength}u; first++) {
    var design: array<f32, ${historySliceCount * columnCount}>;
    var response: array<f32, ${historySliceCount}>;
    let origin = series[first];
    ${
      includeTrend
        ? `let firstSlice = slicesUsed[first];
    let span = ${selectsHistory ? 'bfastElapsedTicks' : 'rasterYearsBetween'}(slicesUsed[end - 1u], firstSlice);
    if (!(span > 0.0)) {
      segmentCosts[segmentCostIndex(first, end)] = -1.0;
      continue;
    }`
        : ''
    }
    // Empty rows contribute zero to QR and RSS. Rows remain in chronological order.
    for (var position = first; position < end; position++) {
      let difference = series[position] - origin;
      // Subtract before scaling to keep small residuals around a nonzero level.
      response[position] = select(series[position] / divisor - origin / divisor,
        difference / divisor, finite(difference));
      for (var column = 0u; column < ${columnCount}u; column++) {
        let designIndex = column * ${historySliceCount}u + position;
        design[designIndex] = seriesDesign[designIndex];
      }
      ${
        includeTrend
          ? `design[${historySliceCount}u + position] =
        ${selectsHistory ? 'bfastElapsedTicks' : 'rasterYearsBetween'}(slicesUsed[position], firstSlice) / span${selectsHistory ? '' : ' - 0.5'};`
          : ''
      }
    }
    let fit = leastSquares(design, response);
    segmentCosts[segmentCostIndex(first, end)] = select(-1.0, fit.residual, fit.valid);
  }
}

var partitionCosts: array<f32, ${stateLength}>;
var previousEnds: array<u32, ${stateLength}>;
for (var end = ${minimumSegmentLength}u; end <= observationCount; end++) {
  partitionCosts[end] = segmentCosts[segmentCostIndex(0u, end)];
}
var bestSegmentCount = 0u;
var bestScore = 0.0;
let sampleSize = f32(observationCount);
let penaltyUnit = log(sampleSize);
for (var segmentCount = 1u; segmentCount <= ${maximumSegmentCount}u; segmentCount++) {
  let minimumEnd = segmentCount * ${minimumSegmentLength}u;
  if (minimumEnd > observationCount) { break; }
  let row = (segmentCount - 1u) * ${stride}u;
  if (segmentCount > 1u) {
    for (var end = minimumEnd; end <= observationCount; end++) {
      var lowestCost = -1.0;
      var bestSplit = 0u;
      for (var split = minimumEnd - ${minimumSegmentLength}u; split <= end - ${minimumSegmentLength}u; split++) {
        let prefix = partitionCosts[row - ${stride}u + split];
        let suffix = segmentCosts[segmentCostIndex(split, end)];
        if (prefix < 0.0 || suffix < 0.0) { continue; }
        let cost = prefix + suffix;
        if (lowestCost < 0.0 || cost < lowestCost) { lowestCost = cost; bestSplit = split; }
      }
      partitionCosts[row + end] = lowestCost;
      previousEnds[row + end] = bestSplit;
    }
  }
  let residual = partitionCosts[row + observationCount];
  if (residual < 0.0) { continue; }
  // An exact fit is the zero-variance limit; ascending order prefers the fewest such segments.
  if (residual == 0.0) { bestSegmentCount = segmentCount; break; }
  // Segment coefficients, one parameter per break, and one shared residual variance.
  let score = sampleSize * (log(residual) - penaltyUnit) +
    f32(segmentCount * ${columnCount + 1}u) * penaltyUnit;
  if (bestSegmentCount == 0u || score < bestScore) {
    bestSegmentCount = segmentCount;
    bestScore = score;
  }
}
if (bestSegmentCount == 0u) { return; }

${
  selectsHistory
    ? `var first = 0u;
if (bestSegmentCount > 1u) {
  first = previousEnds[(bestSegmentCount - 1u) * ${stride}u + observationCount];
}
let selectedStart = slicesUsed[first];
historyStart[historyStartIndex] = selectedStart;
cellSummary[summaryIndex] = selectedStart;`
    : `var end = observationCount;
for (var segmentCount = bestSegmentCount; segmentCount > 1u; segmentCount--) {
  let split = previousEnds[(segmentCount - 1u) * ${stride}u + end];
  breakSlices[breakOffset + segmentCount - 2u] = slicesUsed[split];
  end = split;
}
breakCount[breakCountOffset + index] = bestSegmentCount - 1u;
validity[validityOffset + index] = 1u;`
}`
  };
}
