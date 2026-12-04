// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function createMGWRReselectionScene() {
  // Two locations with four observations apiece and an excluded ninth row. The nonzero
  // mean predictor couples the intercept and slope backfits. Within each location the
  // noise is orthogonal to both components, with positive RSS for AICc.
  const positions = Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0, 0, 0);
  const predictors = Float32Array.of(
    1.125,
    1.125,
    -0.875,
    -0.875,
    1.125,
    1.125,
    -0.875,
    -0.875,
    1.125
  );
  const mask = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0);
  const responses = [
    [
      [8, 3],
      [-8, 3]
    ],
    [
      [-2, 8],
      [-2, -8]
    ],
    [
      [0, -1],
      [-8, -1]
    ]
  ].map(groups =>
    Float32Array.from(predictors, (predictor, row) => {
      if (!mask[row]) return 999;
      const [intercept, slope] = groups[Math.floor(row / 4)];
      return intercept + slope * predictor + (row % 2 === 0 ? 0.5 : -0.5);
    })
  );
  return {
    positions,
    predictors,
    mask,
    responses,
    parameters: Float32Array.of(1e-5, 4, 4),
    bandwidthCandidates: Float32Array.of(1, 4, 1, 4)
  };
}

/** The slope signal initially masks the smaller intercept signal in the AICc comparison. */
export function createMGWRBetweenSweepResponse(
  scene: ReturnType<typeof createMGWRReselectionScene>
) {
  return Float32Array.from(scene.predictors, (predictor, row) => {
    const locationSign = row < 4 ? 1 : -1;
    return locationSign * (2 + 8 * predictor) + (row % 2 === 0 ? 0.5 : -0.5);
  });
}

/** Unequal bounds whose two inner probes are within-site smoothers and whose upper end mixes sites. */
export function createMGWRGoldenReselectionScene() {
  const scene = createMGWRReselectionScene();
  const lower = 0.125;
  const upper = Math.fround(2.6);
  const responses = [1, 0.75, -0.5].map((amplitude, draw) =>
    Float32Array.from(scene.predictors, (predictor, row) => {
      const locationSign = row < 4 ? 1 : -1;
      return (
        2 * (draw - 1) +
        amplitude * locationSign +
        (3 - draw) * predictor +
        (row % 2 === 0 ? 1 : -1)
      );
    })
  );
  return {
    ...scene,
    responses,
    parameters: Float32Array.of(scene.parameters[0], lower, lower),
    bandwidthCandidates: Float32Array.of(lower, upper, lower, upper),
    lower,
    upper
  };
}

export function createMGWRMissingResponseScene() {
  const scene = createMGWRReselectionScene();
  const rowCount = scene.mask.length;
  const response = new Float32Array(rowCount);
  // The unmasked first row is excluded only because the original response is missing.
  response[0] = NaN;
  const first = new Float32Array(rowCount).fill(2);
  const second = new Float32Array(rowCount).fill(4);
  // The excluded row would move its neighbors' fitted coefficients if either draw admitted it.
  first[0] = 16;
  second[0] = 20;
  const incomplete = second.slice();
  incomplete[1] = NaN;
  return {...scene, response, first, second, incomplete};
}

/** Float64 matrix oracle for the test's one-predictor, planar bisquare AICc fit. */
export function refitMGWRReselectionOnCPU(
  scene: ReturnType<typeof createMGWRReselectionScene>,
  response: Float32Array,
  {
    maximumIterations = 8,
    fixedBandwidths,
    initializeFromZero = false
  }: {
    maximumIterations?: number;
    fixedBandwidths?: readonly number[];
    initializeFromZero?: boolean;
  } = {}
) {
  const rows = Array.from(scene.mask.keys()).filter(
    row => scene.mask[row] && Number.isFinite(response[row])
  );
  const predictor = rows.map(row => scene.predictors[row]);
  const outcomes = rows.map(row => response[row]);
  const count = rows.length;
  const mean = (values: number[]) => values.reduce((total, value) => total + value, 0) / count;
  const predictorMean = mean(predictor);
  const responseMean = mean(outcomes);
  const globalSlope =
    mean(predictor.map((value, row) => (value - predictorMean) * (outcomes[row] - responseMean))) /
    mean(predictor.map(value => (value - predictorMean) ** 2));
  const globalIntercept = responseMean - predictorMean * globalSlope;
  const design = [new Array<number>(count).fill(1), predictor];
  let surfaces = [
    new Array<number>(count).fill(initializeFromZero ? 0 : globalIntercept),
    new Array<number>(count).fill(initializeFromZero ? 0 : globalSlope)
  ];
  // Precompute the matrices mapping a partial response to local univariate coefficients.
  // Fitted-response leverage is the corresponding diagonal times the focal design value.
  const smoothers = design.map((component, column) => {
    const bandwidths = fixedBandwidths
      ? [fixedBandwidths[column]]
      : Array.from(scene.bandwidthCandidates.subarray(2 * column, 2 * column + 2));
    return bandwidths.map(bandwidth => {
      const matrix = rows.map(focus => {
        const entries = rows.map((source, index) => {
          const distance = Math.hypot(
            scene.positions[2 * focus] - scene.positions[2 * source],
            scene.positions[2 * focus + 1] - scene.positions[2 * source + 1]
          );
          const weight = distance < bandwidth ? (1 - (distance / bandwidth) ** 2) ** 2 : 0;
          return weight * component[index];
        });
        const denominator = entries.reduce(
          (sum, entry, index) => sum + entry * component[index],
          0
        );
        return entries.map(entry => entry / denominator);
      });
      const trace = matrix.reduce(
        (sum, weights, index) => sum + weights[index] * component[index],
        0
      );
      return {bandwidth, matrix, trace};
    });
  });

  let converged = false;
  let iterationCount = 0;
  const bandwidthHistory: number[][] = [];
  for (; iterationCount < maximumIterations; ) {
    const before = surfaces;
    surfaces = [...surfaces];
    const selectedBandwidths: number[] = [];
    for (const [column, component] of design.entries()) {
      const otherColumn = 1 - column;
      const partial = outcomes.map(
        (outcome, index) => outcome - design[otherColumn][index] * surfaces[otherColumn][index]
      );
      const evaluated = smoothers[column].map(({bandwidth, matrix, trace}) => {
        const coefficients = matrix.map(weights =>
          weights.reduce((sum, weight, index) => sum + weight * partial[index], 0)
        );
        const variance = mean(
          coefficients.map(
            (coefficient, index) => (partial[index] - component[index] * coefficient) ** 2
          )
        );
        const degrees = count - trace - 2;
        // The per-draw, per-component Gaussian additive constants cancel across candidates.
        const score =
          degrees > 0
            ? count * (Math.log(Math.max(1e-30, variance)) + (count + trace) / degrees)
            : Infinity;
        return {bandwidth, coefficients, score};
      });
      const best = evaluated.reduce((left, right) => (right.score < left.score ? right : left));
      selectedBandwidths.push(best.bandwidth);
      surfaces[column] = best.coefficients;
    }
    bandwidthHistory.push(selectedBandwidths);
    iterationCount++;
    const change = Math.max(
      ...design.flatMap((component, column) =>
        component.map((value, index) => {
          const previous = value * before[column][index];
          return (
            Math.abs(value * surfaces[column][index] - previous) / Math.max(1, Math.abs(previous))
          );
        })
      )
    );
    if (change <= scene.parameters[0]) {
      converged = true;
      break;
    }
  }
  const coefficients = new Float64Array(response.length * 2).fill(NaN);
  for (const [index, row] of rows.entries()) {
    coefficients[2 * row] = surfaces[0][index];
    coefficients[2 * row + 1] = surfaces[1][index];
  }
  return {
    coefficients,
    converged,
    iterationCount,
    selectedBandwidths: bandwidthHistory.at(-1) ?? [],
    bandwidthHistory
  };
}

/** Float64 order statistics and interpolation, independent of either production reduction. */
export function getMGWRReselectionReferenceBounds(draws: readonly Float64Array[], level: number) {
  return Array.from(draws[0]).flatMap((_, coefficient) => {
    const ordered = draws.map(draw => draw[coefficient]).sort((left, right) => left - right);
    if (!ordered.every(Number.isFinite)) return [NaN, NaN];
    return [-level, level].map(offset => {
      const position = ((ordered.length - 1) * (1 + offset)) / 2;
      const rank = Math.floor(position);
      if (rank === position) return ordered[rank];
      return ordered[rank] + (position - rank) * (ordered[rank + 1] - ordered[rank]);
    });
  });
}
