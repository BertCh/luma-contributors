// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSeededRandom} from '../../utils/wgsl-module-harness';

type ReferenceRow = {
  model: number;
  metric: number;
  weight: number;
  sourceRow: number;
};
type WeightedValue = {value: number; weight: number};
export type DepthScaleReferenceFrame = {
  model: readonly number[];
  metric: readonly number[];
  modelValidity?: readonly number[];
  referenceValidity?: readonly number[];
  weights?: readonly number[];
  pixelRows?: readonly number[];
  packedLandmarks?: boolean;
  complete?: boolean | number;
  propagated?: boolean;
  estimateShift?: boolean;
  depthRepresentation?: 'axial-depth' | 'inverse-depth';
};
export type DepthScaleReferenceNoise = {
  processNoise: number;
  measurementNoise: number;
  inlierLogThreshold: number;
  minimumInlierCount: number;
  frameGap?: number;
};
type Posterior = {logScale: number; variance: number; shift: number};

export const SCALE_NOISE: DepthScaleReferenceNoise = {
  processNoise: 0.25,
  measurementNoise: 0.25,
  inlierLogThreshold: 0.05,
  minimumInlierCount: 2
};

export const ESTIMATED_POSE = [0, -1, 0, 2, 1, 0, 0, 0, 0, 0, 1, 0];
export const KNOWN_POSE = [1, 0, 0, -1, 0, 1, 0, 0, 0, 0, 1, 0];
// Its rotation's Gram error is about 0.0015, within the shared pose record's tolerance.
export const SCALED_ROTATION_POSE = [1.00075, 0, 0, 100, 0, 1, 0, 0, 0, 0, 1, 0];

export const UNBALANCED_AFFINE_FRAME: DepthScaleReferenceFrame = {
  model: [1, 1, 1, 2, 1, 1, 2, 2],
  metric: [5, 5, 5, 7, 5, 5, 9, 7],
  estimateShift: true
};

export const CONDITIONING_AFFINE_FRAME: DepthScaleReferenceFrame = {
  model: [2 ** 28, 2 ** 28 + 4096, 2 ** 28 + 8192],
  metric: [1, 4097, 8193],
  estimateShift: true
};

export const INVERSE_DEPTH_FRAMES: readonly DepthScaleReferenceFrame[] = [
  {
    model: [4, 2, 1],
    metric: [1, 2, 4],
    depthRepresentation: 'inverse-depth',
    estimateShift: true
  },
  {
    model: [1, 3, 7, -1, -2],
    metric: [4, 2, 1, 1, 1],
    referenceValidity: [1, 1, 1, 0, 0],
    depthRepresentation: 'inverse-depth',
    estimateShift: true
  }
];

export function makeScaleFrame(scale?: number): DepthScaleReferenceFrame {
  const model = [1, 2, 3, 4, 5, 6, 7, 8];
  return {
    model,
    metric:
      scale === undefined ? [0.5, 4, 6, 40, 50, 60, 70, 80] : model.map(value => scale * value),
    modelValidity: [1, 1, 1, 1, 1, 1, 1, 0],
    referenceValidity: [1, 1, 1, 1, 1, 1, 1, 1],
    weights: [1, 5, 5, 1, 1, 1, 1, 1]
  };
}

export function makeAffineFrame(updated = false): DepthScaleReferenceFrame {
  return {
    model: [1, 2, 3, 4, 5, -20],
    pixelRows: [0, 1, 2, 3, 4, 3, 3],
    metric: updated ? [14, 18, 22, 26, 30, 11, 13] : [11, 12, 13, 14, 15, 14, 14],
    weights: [1, 1, 1, 5, 1, 3, 3],
    packedLandmarks: true,
    estimateShift: true
  };
}

// An independent float64 oracle. Sorting with a direct comparator and walking cumulative weight
// serially avoids relying on the implementation's float keys, radix passes or binary search.
function lowerWeightedMedian(values: WeightedValue[]): number {
  if (!values.length) return NaN;
  values.sort((first, second) => first.value - second.value);
  let remaining = values.reduce((total, value) => total + value.weight, 0) / 2;
  for (const value of values) {
    remaining -= value.weight;
    if (remaining <= 0) return value.value;
  }
  throw new Error('Positive weights must reach the midpoint');
}

function modelUsable(value: number, affine: boolean): boolean {
  return Number.isFinite(value) && (affine || value >= 1e-12) && Math.abs(value) <= 1e12;
}

function makeRows(frame: DepthScaleReferenceFrame): (ReferenceRow | undefined)[] {
  const pixelRows = frame.pixelRows ?? frame.model.map((_, index) => index);
  return pixelRows.map((pixelRow, index) => {
    const referenceRow = frame.packedLandmarks ? index : pixelRow;
    const model = frame.model[pixelRow];
    const metric = frame.metric[referenceRow];
    const weight = frame.weights?.[index] ?? 1;
    if (
      !modelUsable(model, Boolean(frame.estimateShift)) ||
      !modelUsable(metric, false) ||
      frame.modelValidity?.[pixelRow] === 0 ||
      frame.referenceValidity?.[referenceRow] === 0 ||
      weight < 1 ||
      weight > 4095
    ) {
      return undefined;
    }
    return {
      model,
      metric: frame.depthRepresentation === 'inverse-depth' ? 1 / metric : metric,
      weight,
      sourceRow: referenceRow
    };
  });
}

function affineSlopes(rows: ReferenceRow[]) {
  const votes: (WeightedValue & {
    first: ReferenceRow;
    second: ReferenceRow;
  })[] = [];
  for (const [index, first] of rows.entries()) {
    for (const second of rows.slice(index + 1)) {
      const modelSpan = second.model - first.model;
      const metricSpan = second.metric - first.metric;
      if (
        Math.abs(modelSpan) <
          Math.max(1e-12, 1e-5 * Math.max(Math.abs(first.model), Math.abs(second.model))) ||
        Math.abs(metricSpan) < Math.max(1e-12, 1e-5 * Math.max(first.metric, second.metric))
      ) {
        continue;
      }
      const value = metricSpan / modelSpan;
      if (value >= 1e-6 && value <= 1e6) {
        votes.push({value, weight: Math.min(first.weight, second.weight), first, second});
      }
    }
  }
  return votes;
}

function findShift(rows: ReferenceRow[], scale: number): number {
  return lowerWeightedMedian(
    rows.map(row => ({value: row.metric - scale * row.model, weight: row.weight}))
  );
}

function usableFit(fitted: number, scaledModel: number, shift: number, affine: boolean): boolean {
  return (
    Number.isFinite(fitted) &&
    fitted >= 1e-12 &&
    (!affine || fitted >= Math.max(Math.abs(scaledModel), Math.abs(shift)) / 2 ** 20)
  );
}

export function referenceDepthScale(
  frame: DepthScaleReferenceFrame,
  noise: DepthScaleReferenceNoise,
  prior?: Posterior
) {
  const affine = Boolean(frame.estimateShift);
  const indexedRows = makeRows(frame);
  const rows = indexedRows.filter((row): row is ReferenceRow => row !== undefined);
  const {
    processNoise,
    measurementNoise,
    inlierLogThreshold,
    minimumInlierCount,
    frameGap = 1
  } = noise;
  const inputIncomplete = frame.complete !== undefined && Number(frame.complete) !== 1;
  const validParameters =
    processNoise >= 0 &&
    processNoise <= 1 &&
    measurementNoise >= Math.fround(1e-8) &&
    measurementNoise <= 1 &&
    inlierLogThreshold >= Math.fround(1e-6) &&
    inlierLogThreshold <= 4 &&
    Number.isInteger(minimumInlierCount) &&
    minimumInlierCount >= 1 &&
    minimumInlierCount <= 2 ** 20 &&
    Number.isInteger(frameGap) &&
    frameGap >= 1 &&
    frameGap <= 2 ** 24;
  const rawScale = lowerWeightedMedian(
    affine
      ? affineSlopes(rows)
      : rows
          .map(row => ({value: row.metric / row.model, weight: row.weight}))
          .filter(vote => vote.value >= 1e-6 && vote.value <= 1e6)
  );
  const rawShift = affine ? findShift(rows, rawScale) : 0;
  const inliers =
    inputIncomplete || !validParameters
      ? []
      : rows.filter(row => {
          const scaledModel = rawScale * row.model;
          const fitted = scaledModel + rawShift;
          return (
            (affine ? usableFit(fitted, scaledModel, rawShift, true) : fitted > 0) &&
            Math.abs(Math.log(fitted / row.metric)) <= inlierLogThreshold
          );
        });
  const slopes = affine
    ? affineSlopes(inliers).filter(
        vote =>
          vote.first.sourceRow !== vote.second.sourceRow &&
          Math.abs(Math.log(vote.value / rawScale)) <= 2 * inlierLogThreshold
      )
    : [];
  const inlierSources = new Set(inliers.map(row => row.sourceRow));
  const independentSupport =
    !affine ||
    (slopes.length > 0 &&
      Array.from(inlierSources).every(sourceRow =>
        slopes.some(
          pair => pair.first.sourceRow !== sourceRow && pair.second.sourceRow !== sourceRow
        )
      ));
  const measured =
    validParameters &&
    inlierSources.size >= minimumInlierCount &&
    independentSupport &&
    (!frame.propagated || prior !== undefined);
  let posterior = !validParameters
    ? prior
    : prior && {
        ...prior,
        variance: Math.min(prior.variance + frameGap * processNoise, 1e6)
      };
  if (measured) {
    const observation = Math.log(rawScale);
    // Combine the Gaussian prior and likelihood in precision form. Their product has a
    // precision-weighted mean and reciprocal summed precision.
    const priorPrecision = posterior ? 1 / posterior.variance : 0;
    const observationPrecision = 1 / measurementNoise;
    const variance = 1 / (priorPrecision + observationPrecision);
    const logScale =
      posterior?.variance === 0
        ? posterior.logScale
        : ((posterior?.logScale ?? 0) * priorPrecision + observation * observationPrecision) *
          variance;
    const refittedShift = affine ? findShift(inliers, Math.exp(logScale)) : 0;
    const shift =
      frame.propagated && posterior && affine
        ? (measurementNoise * posterior.shift + posterior.variance * refittedShift) /
          (measurementNoise + posterior.variance)
        : refittedShift;
    posterior = {
      logScale,
      variance: frame.propagated && posterior ? posterior.variance : variance,
      shift
    };
  }
  const correction = validParameters ? posterior : undefined;
  const scale = correction ? Math.exp(correction.logScale) : NaN;
  const shift = correction?.shift ?? NaN;
  const depth = frame.model.map((value, index) => {
    const scaledModel = scale * value;
    const fitted = scaledModel + shift;
    const corrected = frame.depthRepresentation === 'inverse-depth' ? 1 / fitted : fitted;
    return modelUsable(value, affine) &&
      frame.modelValidity?.[index] !== 0 &&
      usableFit(fitted, scaledModel, shift, affine) &&
      Number.isFinite(corrected) &&
      corrected >= 1e-12
      ? corrected
      : NaN;
  });
  return {
    posterior,
    scale,
    shift,
    variance: correction?.variance ?? NaN,
    depth,
    validity: depth.map(value => Number(Number.isFinite(value))),
    usable: Number(correction !== undefined),
    inlierCount: inlierSources.size,
    invalidCount: indexedRows.length - rows.length,
    inputIncomplete: Number(inputIncomplete),
    approximation: Number(affine && correction !== undefined),
    complete: Number(measured)
  };
}

/** Float64 angle from the Frobenius inner product of rotations, and translation via camera centers. */
export function referencePoseDrift(estimated: readonly number[], known: readonly number[]) {
  const center = (pose: readonly number[]) =>
    [0, 1, 2].map(
      column => -[0, 4, 8].reduce((sum, base) => sum + pose[base + column] * pose[base + 3], 0)
    );
  const knownCenter = center(known);
  const distance = Math.hypot(...center(estimated).map((value, axis) => value - knownCenter[axis]));
  const rotationTrace = [0, 1, 2, 4, 5, 6, 8, 9, 10].reduce(
    (sum, component) => sum + estimated[component] * known[component],
    0
  );
  return [distance, Math.acos(Math.max(-1, Math.min(1, (rotationTrace - 1) / 2)))];
}

export const SCALE_CASE_MODES = [
  {estimateShift: false, inverse: false, landmarks: false},
  {estimateShift: true, inverse: false, landmarks: true},
  {estimateShift: false, inverse: true, landmarks: true},
  {estimateShift: true, inverse: true, landmarks: false}
] as const;

export function seededScaleFrames(mode: (typeof SCALE_CASE_MODES)[number]) {
  const random = createSeededRandom(0xb190a616);
  const integer = (limit: number) => Math.floor(random() * limit);
  return Array.from({length: 24}, (_, index) => {
    const scales = [0.375, 0.625, 1.25, 1.75, 2.5, 3.5];
    const scale = scales[integer(scales.length)];
    const shift = mode.estimateShift ? (1 + integer(7)) / 4 : 0;
    const model = Array.from({length: 6}, (_, row) => 0.75 + row * 0.75 + integer(3) / 8);
    const corrected = model.map(value => {
      const fit = scale * value + shift;
      return mode.inverse ? 1 / fit : fit;
    });
    const modelValidity = [1, 1, 0, 1, 1, 1];
    model[2] = [NaN, Infinity, 0, -1][index % 4];
    const permutation = [4, 0, 3, 1, 5];
    const referenceValidity = mode.landmarks ? [1, 1, 1, 1, 1] : [1, 1, 1, 1, 1, 1];
    const weights = mode.landmarks ? [3, 2, 1, 7, 0] : [1, 1, 1, 3, 0, 5];
    const metric = mode.landmarks ? permutation.map(row => corrected[row]) : corrected.slice();
    if (mode.landmarks) metric[4] = Infinity;
    else metric[2] = index % 2 ? -1 : 0;
    corrected[2] = NaN;
    const frame: DepthScaleReferenceFrame = {
      model,
      modelValidity,
      metric,
      referenceValidity,
      weights,
      pixelRows: mode.landmarks ? permutation : undefined,
      packedLandmarks: mode.landmarks,
      estimateShift: mode.estimateShift,
      depthRepresentation: mode.inverse ? 'inverse-depth' : 'axial-depth'
    };
    const expected: ReturnType<typeof referenceDepthScale> = {
      posterior: {logScale: Math.log(scale), variance: 0.25, shift},
      scale,
      shift,
      variance: 0.25,
      depth: corrected,
      validity: modelValidity,
      usable: 1,
      inlierCount: 4,
      invalidCount: mode.landmarks ? 1 : 2,
      inputIncomplete: 0,
      approximation: Number(mode.estimateShift),
      complete: 1
    };
    return {frame, expected};
  });
}

export function seededDriftPoses() {
  const random = createSeededRandom(0x721daee);
  const integer = (limit: number) => Math.floor(random() * limit);
  const cosine = [1, 0, -1, 0];
  const sine = [0, 1, 0, -1];
  const makePose = (turn: number, center: number[]) => {
    const [x, y, z] = center;
    const c = cosine[turn];
    const s = sine[turn];
    return [c, -s, 0, s * y - c * x, s, c, 0, -s * x - c * y, 0, 0, 1, -z];
  };
  return Array.from({length: 24}, () => {
    const knownCenter = Array.from({length: 3}, () => (integer(33) - 16) / 8);
    const delta = Array.from({length: 3}, () => (integer(13) - 6) / 8);
    const estimatedCenter = knownCenter.map((value, axis) => value + delta[axis]);
    const knownTurn = integer(4);
    const turnDistance = integer(4);
    const estimatedTurn = (knownTurn + turnDistance) % 4;
    return {
      estimated: makePose(estimatedTurn, estimatedCenter),
      known: makePose(knownTurn, knownCenter),
      distance: Math.hypot(...delta),
      angle: (Math.min(turnDistance, 4 - turnDistance) * Math.PI) / 2
    };
  });
}
