// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  createSensorExposureFixture,
  SensorExposureCell
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sensor-exposure-journey/sensor-exposure-data';

function sphericalCorrelation(lag: number, range: number): number {
  if (lag >= range) return 0;
  const fraction = lag / range;
  return 1 - fraction * (1.5 - 0.5 * fraction * fraction);
}

/**
 * Fixture-specific binary64 kriging. Between-station covariance is zero at the 400 m range.
 * Each retained station contributes an independent two-observation block. The inverse of a
 * unit-diagonal block with correlation rho has diagonal 1/(1-rho²) and off-diagonal -rho/(1-rho²).
 * The 4-unit joint sill cancels in the weights and scales the latent variance.
 */
export function predictSensorExposureOnCPU(
  fixture: ReturnType<typeof createSensorExposureFixture>
) {
  const {stationPositions, observations, periodAxis, predictionTime, cells} = fixture;
  const accepted = observations.filter(
    observation =>
      observation.mask &&
      observation.station >= 0 &&
      observation.station < stationPositions.length &&
      observation.time >= periodAxis.origin &&
      observation.time < periodAxis.origin + BigInt(periodAxis.count) * periodAxis.width &&
      Number.isFinite(observation.value)
  );
  const stationSeries = stationPositions.map((position, station) => ({
    position,
    rows: accepted.filter(observation => observation.station === station)
  }));

  return cells.map(({center}) => {
    let prediction = 10;
    let varianceReduction = 0;
    let neighborCount = 0;
    for (const {position, rows} of stationSeries) {
      const distance = Math.hypot(position[0] - center[0], position[1] - center[1]);
      if (distance > 250) continue;
      const [first, second] = rows;
      const spatial = sphericalCorrelation(distance, 400);
      const firstCross =
        spatial * sphericalCorrelation(Math.abs(Number(first.time - predictionTime)), 4);
      const secondCross =
        spatial * sphericalCorrelation(Math.abs(Number(second.time - predictionTime)), 4);
      const correlation = sphericalCorrelation(Math.abs(Number(first.time - second.time)), 4);
      const determinant = 1 - correlation ** 2;
      const firstWeight = (firstCross - correlation * secondCross) / determinant;
      const secondWeight = (secondCross - correlation * firstCross) / determinant;
      prediction += firstWeight * (first.value - 10) + secondWeight * (second.value - 10);
      varianceReduction += firstWeight * firstCross + secondWeight * secondCross;
      neighborCount += 2;
    }
    const validity = Number(neighborCount > 0);
    return {
      prediction: validity ? prediction : NaN,
      variance: validity ? 4 * (1 - varianceReduction) : NaN,
      validity,
      neighborCount
    };
  });
}

/** Unsordered binary64 cell accumulation and all-pairs weighted Gini of zone means. */
export function summarizeSensorExposureOnCPU(
  cells: readonly Pick<SensorExposureCell, 'zone' | 'population'>[],
  predictions: readonly {prediction: number; validity: number}[],
  zoneCount: number
) {
  const zones = Array.from({length: zoneCount}, () => ({
    totalPopulation: 0,
    coveredPopulation: 0,
    exposureSum: 0,
    validCount: 0
  }));
  for (const [index, {zone, population}] of cells.entries()) {
    const summary = zones[zone];
    summary.totalPopulation += population;
    const {prediction, validity} = predictions[index];
    if (validity && Number.isFinite(prediction)) {
      summary.coveredPopulation += population;
      summary.exposureSum += prediction * population;
      summary.validCount++;
    }
  }
  const means = zones.map(zone => ({
    ...zone,
    mean: zone.coveredPopulation > 0 ? zone.exposureSum / zone.coveredPopulation : NaN
  }));
  const included = means.filter(zone => zone.coveredPopulation > 0);
  const totalWeight = included.reduce((sum, zone) => sum + zone.coveredPopulation, 0);
  const totalExposure = included.reduce((sum, zone) => sum + zone.exposureSum, 0);
  let pairDifference = 0;
  for (const first of included) {
    for (const second of included) {
      pairDifference +=
        first.coveredPopulation * second.coveredPopulation * Math.abs(first.mean - second.mean);
    }
  }
  return {
    zones: means,
    count: included.length,
    gini: totalExposure > 0 ? pairDifference / (2 * totalWeight * totalExposure) : NaN
  };
}
