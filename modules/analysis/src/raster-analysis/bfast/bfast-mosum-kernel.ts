// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {BFAST_MOSUM_CALIBRATION_HEADER_LENGTH} from './bfast-mosum-parameters';

export function getRasterBFASTMOSUMPValueWGSL(
  sliceCount: number,
  historySliceCount: number,
  quantileCount: number,
  hasMask: boolean
): string {
  const monitoringSliceCount = sliceCount - historySliceCount;
  return `
pValue[pValueOffset + index] = missing();
if (cellSummary[cellSummaryOffset + index * 3u + 1u] != 0u) { return; }
let historyCount = cellSummary[cellSummaryOffset + index * 3u + 2u];
let bandwidth = parameters[parametersOffset + 1u];
let calibrationBandwidth = mosumCalibration[mosumCalibrationOffset];
let horizon = mosumCalibration[mosumCalibrationOffset + 1u];
if (!(bandwidth > 0.0 && bandwidth <= 1.0 && bandwidth == calibrationBandwidth &&
      finite(horizon) && horizon > 1.0 && floor(bandwidth * f32(historyCount)) >= 1.0)) { return; }

var observationCount = historyCount;
var maximumStatistic = 0.0;
for (var monitoringSlice = 0u; monitoringSlice < ${monitoringSliceCount}u; monitoringSlice++) {
  let source = index * ${sliceCount}u + ${historySliceCount}u + monitoringSlice;
  if (!finite(values[valuesOffset + source]) ${hasMask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
  let processValue = process[processOffset + index * ${monitoringSliceCount}u + monitoringSlice];
  if (!finite(processValue)) { return; }
  observationCount++;
  let relativeTime = f32(observationCount) / f32(historyCount);
  maximumStatistic = max(maximumStatistic, abs(processValue) / sqrt(2.0 * max(1.0, log(relativeTime))));
}
if (observationCount == historyCount || f32(observationCount) / f32(historyCount) > horizon) { return; }

// Validate the whole GPU-resident row even when the statistic falls in an early interval.
var previousCriticalValue = 0.0;
var previousPValue = 1.0;
var probability = 1.0;
for (var quantile = 0u; quantile < ${quantileCount}u; quantile++) {
  let entry = mosumCalibrationOffset + ${BFAST_MOSUM_CALIBRATION_HEADER_LENGTH}u + 2u * quantile;
  let criticalValue = mosumCalibration[entry];
  let tailProbability = mosumCalibration[entry + 1u];
  if (!(finite(criticalValue) && criticalValue > previousCriticalValue &&
        tailProbability > 0.0 && tailProbability < previousPValue)) { return; }
  if (maximumStatistic >= criticalValue) {
    probability = tailProbability;
  } else if (quantile > 0u && maximumStatistic > previousCriticalValue) {
    let fraction = (maximumStatistic - previousCriticalValue) / (criticalValue - previousCriticalValue);
    probability = mix(previousPValue, tailProbability, fraction);
  }
  previousCriticalValue = criticalValue;
  previousPValue = tailProbability;
}
pValue[pValueOffset + index] = probability;`;
}
