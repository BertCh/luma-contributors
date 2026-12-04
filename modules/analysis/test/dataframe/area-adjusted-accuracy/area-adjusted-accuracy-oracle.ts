// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type SamplePair = readonly [referenceClass: number, mappedClass: number];
export type SampleStratum = {area: number; observations: readonly SamplePair[]};
type Estimate = readonly [estimate: number, standardError: number, lower: number, upper: number];

/** Class indices refer to the declared order, which the specs supply as [17, 4]. */
export const UNEQUAL_AREA_STRATA: readonly SampleStratum[] = [
  {
    area: 75,
    observations: [
      [0, 0],
      [0, 1],
      [1, 1],
      [1, 1]
    ]
  },
  {
    area: 25,
    observations: [
      [0, 0],
      [0, 1],
      [1, 0]
    ]
  }
];

// Olofsson et al. (2014), section 5 and Table 8. Source reports map × reference
// rows. Areas below are hectares (0.09 hectares per pixel).
// https://doi.org/10.1016/j.rse.2014.02.015
const OLOFSSON_MAPPED_ROWS = [
  [66, 0, 5, 4],
  [0, 55, 8, 12],
  [1, 0, 153, 11],
  [2, 1, 9, 313]
];
export const OLOFSSON_STRATA: readonly SampleStratum[] = OLOFSSON_MAPPED_ROWS.map(
  (row, mappedClass) => ({
    area: [18_000, 13_500, 288_000, 580_500][mappedClass],
    observations: row.flatMap((count, referenceClass) =>
      Array.from({length: count}, (): SamplePair => [referenceClass, mappedClass])
    )
  })
);

export function countSamplePairs(classCount: number, samples: readonly SamplePair[]): Uint32Array {
  const counts = new Uint32Array(classCount ** 2);
  for (const [referenceClass, mappedClass] of samples) {
    counts[referenceClass * classCount + mappedClass]++;
  }
  return counts;
}

/** Expands the sample units and computes sample residual variances in float64. */
export function computeAreaAccuracyOracle(classCount: number, strata: readonly SampleStratum[]) {
  const totalArea = strata.reduce((sum, stratum) => sum + stratum.area, 0);
  const areaProportions = Array<number>(classCount ** 2).fill(0);
  for (const {area, observations} of strata) {
    for (const [referenceClass, mappedClass] of observations) {
      areaProportions[referenceClass * classCount + mappedClass] +=
        area / observations.length / totalArea;
    }
  }
  const classEstimates = Array.from({length: classCount}, (_, classIndex) =>
    estimateIndicator(([referenceClass]) => referenceClass === classIndex)
  );
  const accuracy = estimateIndicator(
    ([referenceClass, mappedClass]) => referenceClass === mappedClass
  );
  return {
    areaProportions,
    classProportions: classEstimates.flatMap(estimate => normalize(estimate)),
    classAreas: classEstimates.flat(),
    overallAccuracy: normalize(accuracy)
  };

  function normalize(estimate: Estimate): number[] {
    return estimate.map(component => component / totalArea);
  }

  function estimateIndicator(matches: (pair: SamplePair) => boolean): Estimate {
    let estimate = 0;
    let variance = 0;
    for (const {area, observations} of strata) {
      if (area === 0) continue;
      const indicators = observations.map(pair => Number(matches(pair)));
      const mean = indicators.reduce((sum, value) => sum + value / indicators.length, 0);
      estimate += area * mean;
      const residualSquares = indicators.reduce((sum, value) => sum + (value - mean) ** 2, 0);
      variance += (area ** 2 * residualSquares) / (indicators.length * (indicators.length - 1));
    }
    const standardError = Math.sqrt(variance);
    return [
      estimate,
      standardError,
      estimate - 1.96 * standardError,
      estimate + 1.96 * standardError
    ];
  }
}
