// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GlobalSpatialMeasure} from '../../../statistics/global';
import {createSum} from '../../../statistics/numeric';
import type {MapDataset} from '../../session';
import {getPreservedFieldSummary} from '../gpu/gv-7-precision';
import {asNumber, formatNumber} from '../statistics-input';
import type {ToolRun} from '../types';
import {getExactRandomizationVariances} from './cp-3-global-variance';
import {
  getTwoSidedProbability,
  prepareSpatialInput,
  reportSpatialProgress
} from './cp-3-spatial-input';

function getMeasure(
  statistic: number,
  expected: number,
  varianceNormality: number,
  varianceRandomization: number
): GlobalSpatialMeasure {
  const zNormality =
    varianceNormality > 0 ? (statistic - expected) / Math.sqrt(varianceNormality) : NaN;
  const zRandomization =
    varianceRandomization > 0 ? (statistic - expected) / Math.sqrt(varianceRandomization) : NaN;
  return {
    statistic,
    expected,
    varianceNormality,
    zNormality,
    pNormality: getTwoSidedProbability(zNormality),
    varianceRandomization,
    zRandomization,
    pRandomization: getTwoSidedProbability(zRandomization)
  };
}

function getMeasureRow(label: string, measure: GlobalSpatialMeasure) {
  return {
    Test: label,
    Statistic: measure.statistic,
    Expected: measure.expected,
    'Normal z': asNumber(measure.zNormality),
    'Normal p': asNumber(measure.pNormality),
    'Randomization z': asNumber(measure.zRandomization),
    'Randomization p': asNumber(measure.pRandomization)
  };
}

export function runGlobalSpatial(input: ToolRun): MapDataset {
  const spatial = prepareSpatialInput(input, 'global');
  const {
    features,
    field,
    criterion,
    population,
    activeNeighbors,
    positions,
    degrees,
    included,
    centered,
    moments,
    islandCount
  } = spatial;
  const count = population.length;
  if (count < 4 || !(moments.sumSquares > 0)) {
    throw new Error(
      'Include four or more connected observations with different values. Check shared boundaries.'
    );
  }
  reportSpatialProgress(input, 0.5, 'Computing Moran and Geary statistics');

  const incoming = new Float64Array(count);
  const weightSquares = createSum();
  const moranCrossProducts = createSum();
  const gearyDifferences = createSum();
  const fourthPowers = createSum();
  let complete = true;
  let equalDegreeAcrossEdges = true;
  let minimumCount = 0;
  let maximumCount = 0;
  let maximumDegree = 0;
  for (const [position, row] of population.entries()) {
    if ((position & 1023) === 0) input.signal.throwIfAborted();
    const value = centered[position];
    const weight = 1 / degrees[row];
    complete &&= degrees[row] === count - 1;
    maximumDegree = Math.max(maximumDegree, degrees[row]);
    minimumCount += Number(included[position] === moments.min);
    maximumCount += Number(included[position] === moments.max);
    fourthPowers.add(value ** 4);
    for (const neighbor of activeNeighbors[position]) {
      equalDegreeAcrossEdges &&= degrees[row] === degrees[neighbor];
      const neighborPosition = positions[neighbor];
      incoming[neighborPosition] += weight;
      // Each unordered pair accounts for the two equal summands in the definition of S1.
      if (row < neighbor) weightSquares.add((weight + 1 / degrees[neighbor]) ** 2);
      moranCrossProducts.add(weight * value * centered[neighborPosition]);
      gearyDifferences.add(
        weight * ((included[position] - included[neighborPosition]) / moments.scale) ** 2
      );
    }
  }
  // With row standardization, each outgoing weight sum is 1 and S0 is the population size.
  const degreeSquares = createSum();
  for (const columnSum of incoming) degreeSquares.add((1 + columnSum) ** 2);
  const countSquared = count ** 2;
  const neighborFactor = count - 1;
  const firstWeightRatio = weightSquares.value() / countSquared;
  const secondWeightRatio = degreeSquares.value() / countSquared;
  const kurtosis = (count * fourthPowers.value()) / moments.sumSquares ** 2;

  // PySAL/esda normality and randomization variances for the two statistics.
  const expectedMoran = -1 / neighborFactor;
  const normalMoranVariance =
    (countSquared * firstWeightRatio - count * secondWeightRatio + 3) / (countSquared - 1) -
    expectedMoran ** 2;
  const moranWeightTerm =
    count * ((countSquared - 3 * count + 3) * firstWeightRatio - count * secondWeightRatio + 3);
  const moranKurtosisTerm =
    kurtosis * (count * neighborFactor * firstWeightRatio - 2 * count * secondWeightRatio + 6);
  const randomMoranVariance =
    (moranWeightTerm - moranKurtosisTerm) / (neighborFactor * (count - 2) * (count - 3)) -
    expectedMoran ** 2;
  const normalGearyVariance =
    ((2 * firstWeightRatio + secondWeightRatio) * neighborFactor - 4) / (2 * (count + 1));
  const gearyPairTerm =
    neighborFactor * firstWeightRatio * (countSquared - 3 * count + 3 - neighborFactor * kurtosis);
  const gearyDegreeTerm =
    ((neighborFactor * secondWeightRatio) / 4) *
    (countSquared + 3 * count - 6 - (count * neighborFactor + 2) * kurtosis);
  const gearyPopulationTerm = countSquared - 3 - neighborFactor ** 2 * kurtosis;
  const randomGearyVariance =
    (gearyPairTerm - gearyDegreeTerm + gearyPopulationTerm) / (count * (count - 2) * (count - 3));

  // Row weights sum to one. If degrees match across each edge, column weights also sum
  // to one. With one exceptional value the statistics depend only on its row and column
  // sums, so permuting that value then leaves both statistics constant.
  const singleException = minimumCount === count - 1 || maximumCount === count - 1;
  const invariantRandomization = complete || (equalDegreeAcrossEdges && singleException);
  // Incoming sums may accumulate one rounding error per neighbor. Recompute when that
  // rounding or cancellation in the moment formulas could determine the sign of the variance.
  const roundingBound = 64 * Number.EPSILON * (maximumDegree + 1);
  const exact =
    !invariantRandomization && Math.min(randomMoranVariance, randomGearyVariance) <= roundingBound
      ? getExactRandomizationVariances(spatial, input.signal)
      : undefined;
  const moran = getMeasure(
    moranCrossProducts.value() / moments.sumSquares,
    expectedMoran,
    complete ? 0 : normalMoranVariance,
    invariantRandomization ? 0 : (exact?.moran ?? randomMoranVariance)
  );
  const geary = getMeasure(
    (neighborFactor * gearyDifferences.value()) / (2 * count * moments.sumSquares),
    1,
    complete ? 0 : normalGearyVariance,
    invariantRandomization ? 0 : (exact?.geary ?? randomGearyVariance)
  );
  const mapped = features.map((feature, index) => {
    if ((index & 1023) === 0) input.signal.throwIfAborted();
    return {
      ...feature,
      properties: {
        ...feature.properties,
        'Global Moran’s I': moran.statistic,
        'Global Geary’s C': geary.statistic,
        'Global Moran p (randomization)': asNumber(moran.pRandomization),
        'Global Geary p (randomization)': asNumber(geary.pRandomization)
      }
    };
  });
  reportSpatialProgress(input, 1, 'Global statistics ready');
  return {
    name: 'Global association · ' + field,
    source:
      input.layer.name +
      ' · ' +
      criterion +
      ' adjacency. Row-standardized weights. Two-sided analytic tests exclude islands and missing values. Global Moran’s I ' +
      formatNumber(moran.statistic) +
      ', Geary’s C ' +
      formatNumber(geary.statistic) +
      '. The map shows ' +
      field +
      '.',
    style: {field},
    summary: [
      {label: 'Moran’s I', value: formatNumber(moran.statistic)},
      {label: 'Geary’s C', value: formatNumber(geary.statistic)},
      {label: 'Included', value: count},
      {label: 'Islands', value: islandCount},
      ...(getPreservedFieldSummary(input.layer) ?? [])
    ],
    table: [getMeasureRow('Moran’s I', moran), getMeasureRow('Geary’s C', geary)],
    features: mapped
  };
}
