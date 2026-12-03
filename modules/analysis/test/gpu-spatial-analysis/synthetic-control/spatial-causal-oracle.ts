// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSpatialDifferenceInDifferencesProps,
  GPUSpatialSyntheticControlFitProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control';
import type {KernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';

export const SYNTHETIC_OPTIONS = {
  unitCount: 3,
  periodCount: 4,
  preTreatmentPeriodCount: 2,
  treatedUnitRow: 1
};
export const DIFFERENCE_OPTIONS = {unitCount: 8, periodCount: 4, preTreatmentPeriodCount: 2};

export function syntheticOutcomes(): Float32Array {
  return Float32Array.of(0, 0, 2, 4, 1, 2, 17, 20, 4, 0, 8, 12);
}

export const SLOW_SYNTHETIC_OPTIONS = {
  unitCount: 4,
  periodCount: 3,
  preTreatmentPeriodCount: 2,
  treatedUnitRow: 0
};

export function slowSyntheticOutcomes(): Float32Array {
  // Weights [1/2, 1/2, 0] are the unique exact fit, and imply a zero post-treatment prediction.
  return Float32Array.of(0, 0, 0, -512, 0, 0, 512, 0, 0, 0, 1, 90);
}

export const EXTREME_SYNTHETIC_OPTIONS = {
  unitCount: 3,
  periodCount: 3,
  preTreatmentPeriodCount: 2,
  treatedUnitRow: 0
};

export function extremeSyntheticOutcomes(): Float32Array {
  return Float32Array.of(1e26, 0, 0, 1e26, 1, 3, 1e26, 2, 6);
}

export const ADJACENT_PLACEBO_ERRORS = {
  placebo: [1 + 2 ** -23, 1 + 2 ** -22] as const,
  observed: [1, 1 + 2 ** -23] as const
};

/** Closed-form line-segment projection; each of the three assignments has exactly two donors. */
export function fitThreeUnitOracle(
  outcomes: Float32Array,
  treatedUnitRow: number,
  zeroBudget = false
) {
  const panel = [0, 1, 2].map(unit => Array.from(outcomes.slice(unit * 4, unit * 4 + 4)));
  const fits = panel.map((assignment, row) => {
    const donors = panel.filter((_, unit) => unit !== row);
    const direction = [donors[1][0] - donors[0][0], donors[1][1] - donors[0][1]];
    const square = direction[0] ** 2 + direction[1] ** 2;
    const numerator =
      (assignment[0] - donors[0][0]) * direction[0] + (assignment[1] - donors[0][1]) * direction[1];
    const fraction =
      zeroBudget || square === 0 ? 0.5 : Math.min(1, Math.max(0, numerator / square));
    const prediction = donors[0].map(
      (value, period) => value + fraction * (donors[1][period] - value)
    );
    const effects = assignment.map((value, period) => value - prediction[period]);
    const pre = Math.hypot(effects[0], effects[1]) / Math.SQRT2;
    const post = Math.hypot(effects[2], effects[3]) / Math.SQRT2;
    const weights = [1 - fraction, fraction];
    weights.splice(row, 0, 0);
    return {weights, prediction, effects, pre, post, ratio: post === 0 ? 0 : post / pre};
  });
  const observed = fits[treatedUnitRow];
  return {
    weights: observed.weights,
    counterfactual: observed.prediction,
    effects: observed.effects,
    fitErrors: fits.flatMap(({pre, post}) => [pre, post]),
    placeboStatistics: fits.map(({pre, post}) => (post === 0 ? 0 : post / (pre + post))),
    pValue: [fits.filter(({ratio}) => ratio >= observed.ratio).length / fits.length]
  };
}

export function differenceRows() {
  const changes = [3, 12, 1, 8, 5, 14, 12, 13];
  return {
    outcomes: Float32Array.from(
      changes.flatMap((change, unit) => {
        const baseline = 100 + unit * 11;
        return [baseline - 1, baseline + 1, baseline + change - 2, baseline + change + 2];
      })
    ),
    treatment: Uint32Array.of(0, 0, 0, 0, 1, 1, 1, 1),
    clusterIds: Uint32Array.of(0, 0, 1, 1, 2, 2, 3, 3),
    offsets: Uint32Array.of(0, 0, 2, 2, 4, 4, 5, 6, 7),
    neighbors: Uint32Array.of(0, 4, 5, 6, 4, 4, 5),
    // Row 1: 7*0 + 2*1 = 2. Row 3: 0.5*1 + 1.5*1 = 2.
    weights: Float32Array.of(7, 2, 0.5, 1.5, 2, 2, 2)
  };
}

export const GROUP_CONSTANT_OPTIONS = {
  unitCount: 256,
  periodCount: 2,
  preTreatmentPeriodCount: 1
};

export function groupConstantDifferenceRows() {
  const {unitCount} = GROUP_CONSTANT_OPTIONS;
  const half = unitCount / 2;
  return {
    outcomes: new Float32Array(unitCount * 2),
    treatment: Uint32Array.from({length: unitCount}, (_, unit) => Number(unit >= half)),
    clusterIds: Uint32Array.from({length: unitCount}, (_, unit) => Number(unit >= half)),
    offsets: Uint32Array.from({length: unitCount + 1}, (_, unit) => unit),
    neighbors: Uint32Array.from({length: unitCount}, (_, unit) =>
      unit === half ? half + 1 : half
    ),
    weights: Float32Array.from({length: unitCount}, (_, unit) => (unit < half ? 0.5 + 2 ** -20 : 1))
  };
}

export function differenceRowsWithCommonLargeOutcome(unequal: boolean) {
  const rows = differenceRows();
  const large = 2 ** 26;
  const outcomes = Float32Array.from(
    Array.from(rows.treatment).flatMap(treated =>
      unequal ? [large, 0, large, large / 2, treated] : [large, 0, large, treated]
    )
  );
  return {...rows, outcomes};
}

export const HETEROGENEOUS_OPTIONS = {unitCount: 4, periodCount: 2, preTreatmentPeriodCount: 1};

export function heterogeneousDifferenceRows() {
  return {
    outcomes: Float32Array.of(0, 0, 0, 0, 0, 0, 0, 2),
    treatment: Uint32Array.of(0, 0, 1, 1),
    clusterIds: Uint32Array.of(0, 0, 1, 1),
    offsets: Uint32Array.of(0, 0, 1, 2, 3),
    neighbors: Uint32Array.of(2, 3, 2),
    weights: Float32Array.of(1, 1, 2)
  };
}

export const DIFFERENCE_ORACLE = {
  exposure: [0, 2, 0, 2, 0, 2, 2, 2],
  coefficients: [2, 3, 4],
  // The four (X'X)^-1 X_g' e_g vectors are ±[17/28, -23/28, 1/7]
  // and ±[-1/14, 3/14, 1/14]. CR1 = (4/3)(7/5).
  standardErrors: [
    Math.sqrt((56 / 15) * ((17 / 28) ** 2 + (1 / 14) ** 2)),
    Math.sqrt((56 / 15) * ((23 / 28) ** 2 + (3 / 14) ** 2)),
    Math.sqrt((56 / 15) * ((1 / 7) ** 2 + (1 / 14) ** 2))
  ]
};

export function createSyntheticViews(
  context: KernelAuditContext
): GPUSpatialSyntheticControlFitProps {
  const {view} = context;
  return {
    ...SYNTHETIC_OPTIONS,
    maximumIterations: 4,
    outcomes: view('float32', 12),
    parameters: view('float32', 1),
    output: {
      weights: view('float32', 3),
      counterfactual: view('float32', 4),
      effects: view('float32', 4),
      fitErrors: view('float32x2', 3),
      placeboStatistics: view('float32', 3),
      pValue: view('float32', 1),
      validity: view('uint32', 3),
      status: {
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    }
  };
}

export function createDifferenceViews(
  context: KernelAuditContext
): GPUSpatialDifferenceInDifferencesProps {
  const {view} = context;
  return {
    ...DIFFERENCE_OPTIONS,
    method: 'difference-in-differences',
    outcomes: view('float32', 32),
    parameters: view('float32', 1),
    treatment: view('uint32', 8),
    clusterIds: view('uint32', 8),
    spatialWeights: {
      offsets: view('uint32', 9),
      neighbors: view('uint32', 7),
      weights: view('float32', 7),
      status: {complete: view('uint32', 1)}
    },
    output: {
      exposure: view('float32', 8),
      coefficients: view('float32', 3),
      standardErrors: view('float32', 3),
      validity: view('uint32', 1),
      clusterCount: view('uint32', 1),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
}
