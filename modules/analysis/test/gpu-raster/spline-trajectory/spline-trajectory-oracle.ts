// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const CORRIDOR_GRID: GPURasterMetadata = {
  width: 10,
  height: 7,
  affine: [1, 0, 100, 0, -1, 207],
  pixelInterpretation: 'area'
};
export const CORRIDOR_ORIGIN = [100, 200] as const;
export const CORRIDOR_CONTROLS = Float32Array.of(0.5, 2.5, 1.5, 0.5, 2.5, 0.5, 3.5, 2.5);
export const CORRIDOR_CLEARANCE = Float32Array.from(
  {length: CORRIDOR_GRID.width * CORRIDOR_GRID.height},
  (_, index) => {
    const row = Math.floor(index / CORRIDOR_GRID.width);
    return Math.min(row, CORRIDOR_GRID.height - row - 1);
  }
);

type PlanarPoint = readonly [number, number];
type DenseBasis = {position: number[]; derivative: number[]; secondDerivative: number[]};

export type DenseClearanceField = {
  width: number;
  height: number;
  firstCenter: PlanarPoint;
  step: PlanarPoint;
  values: Float32Array;
  validity?: Uint32Array;
};

export type DenseSplineSettings = {
  minimumClearance: number;
  smoothnessWeight: number;
  stepSize: number;
  tolerance: number;
};

export function getCorridorField(values = CORRIDOR_CLEARANCE): DenseClearanceField {
  return {
    width: CORRIDOR_GRID.width,
    height: CORRIDOR_GRID.height,
    firstCenter: [0.5, 6.5],
    step: [1, -1],
    values
  };
}

/** Dense, float64 Cox–de Boor table across all knots, with a left limit at the last knot. */
function getDenseWeights(knots: number[], degree: number, coordinate: number): number[] {
  const atEnd = coordinate === knots[knots.length - 1];
  let weights = knots.slice(1).map((last, index) => {
    const first = knots[index];
    return Number(
      atEnd ? first < coordinate && last === coordinate : first <= coordinate && coordinate < last
    );
  });
  for (let order = 1; order <= degree; order++) {
    const previous = weights;
    weights = previous.slice(1).map((next, index) => {
      const left = knots[index + order] - knots[index];
      const right = knots[index + order + 1] - knots[index + 1];
      return (
        (left === 0 ? 0 : ((coordinate - knots[index]) * previous[index]) / left) +
        (right === 0 ? 0 : ((knots[index + order + 1] - coordinate) * next) / right)
      );
    });
  }
  return weights;
}

function dot(weights: number[], controls: number[]): number {
  return weights.reduce((sum, weight, index) => sum + weight * controls[index], 0);
}

/** Forms the next derivative spline's control polygon, on the knot vector trimmed at both ends. */
function differentiate(knots: number[], degree: number, controls: number[]): number[] {
  return controls
    .slice(1)
    .map(
      (next, index) =>
        (degree * (next - controls[index])) / (knots[index + degree + 1] - knots[index + 1])
    );
}

function getDenseBasis(controlCount: number, parameter: number): DenseBasis {
  const spanCount = controlCount - 3;
  const knots = Array.from(
    {length: controlCount + 4},
    (_, index) => Math.max(0, Math.min(index - 3, spanCount)) / spanCount
  );
  const firstKnots = knots.slice(1, -1);
  const position = getDenseWeights(knots, 3, parameter);
  const firstWeights = getDenseWeights(firstKnots, 2, parameter);
  const secondWeights = getDenseWeights(firstKnots.slice(1, -1), 1, parameter);
  const derivative: number[] = [];
  const secondDerivative: number[] = [];
  for (let index = 0; index < controlCount; index++) {
    const unit = Array.from({length: controlCount}, (_, column) => Number(column === index));
    const firstControls = differentiate(knots, 3, unit);
    derivative.push(dot(firstWeights, firstControls));
    secondDerivative.push(dot(secondWeights, differentiate(firstKnots, 2, firstControls)));
  }
  return {position, derivative, secondDerivative};
}

function evaluate(weights: number[], controls: ArrayLike<number>): PlanarPoint {
  return weights.reduce<[number, number]>(
    (sum, weight, index) => {
      sum[0] += weight * controls[2 * index];
      sum[1] += weight * controls[2 * index + 1];
      return sum;
    },
    [0, 0]
  );
}

export function evaluateDenseSpline(controls: ArrayLike<number>, parameter: number) {
  const basis = getDenseBasis(controls.length / 2, parameter);
  return {
    position: evaluate(basis.position, controls),
    derivative: evaluate(basis.derivative, controls),
    secondDerivative: evaluate(basis.secondDerivative, controls)
  };
}

function isUsableCorner(field: DenseClearanceField, index: number): boolean {
  return (
    Number.isFinite(field.values[index]) &&
    Math.abs(field.values[index]) <= 65536 &&
    (field.validity === undefined || field.validity[index] !== 0)
  );
}

/** Interpolates a cell as the polynomial a + b*x + c*y + d*x*y. */
function evaluateClearance(field: DenseClearanceField, point: PlanarPoint) {
  const column = Math.max(
    0,
    Math.min(field.width - 1, (point[0] - field.firstCenter[0]) / field.step[0])
  );
  const row = Math.max(
    0,
    Math.min(field.height - 1, (point[1] - field.firstCenter[1]) / field.step[1])
  );
  const left = Math.min(Math.floor(column), field.width - 2);
  const top = Math.min(Math.floor(row), field.height - 2);
  const first = top * field.width + left;
  const offsets = [first, first + 1, first + field.width, first + field.width + 1];
  if (!offsets.every(index => isUsableCorner(field, index))) {
    return {distance: NaN, gradient: [0, 0] as const};
  }
  const [topLeft, topRight, bottomLeft, bottomRight] = offsets.map(index => field.values[index]);
  const x = column - left;
  const y = row - top;
  const columnSlope = topRight - topLeft;
  const rowSlope = bottomLeft - topLeft;
  const interaction = bottomRight - bottomLeft - columnSlope;
  return {
    distance: topLeft + columnSlope * x + rowSlope * y + interaction * x * y,
    gradient: [
      (columnSlope + interaction * y) / field.step[0],
      (rowSlope + interaction * x) / field.step[1]
    ] as const
  };
}

export function getDenseSplineResidual(
  controls: ArrayLike<number>,
  parameter: number,
  field: DenseClearanceField,
  minimumClearance: number
): number {
  return Math.max(
    0,
    minimumClearance -
      evaluateClearance(field, evaluateDenseSpline(controls, parameter).position).distance
  );
}

function getSampleBasis(controlCount: number, samplesPerSpan: number): DenseBasis[] {
  const intervalCount = (controlCount - 3) * samplesPerSpan;
  return Array.from({length: intervalCount + 1}, (_, index) =>
    getDenseBasis(controlCount, index / intervalCount)
  );
}

function evaluateObjective(
  controls: ArrayLike<number>,
  field: DenseClearanceField,
  settings: DenseSplineSettings,
  sampleBasis: DenseBasis[]
) {
  const gradient = new Float64Array(controls.length);
  const spanCount = controls.length / 2 - 3;
  let objective = 0;
  for (const basis of sampleBasis) {
    const position = evaluate(basis.position, controls);
    const acceleration = evaluate(basis.secondDerivative, controls).map(
      value => value / (spanCount * spanCount)
    );
    const clearance = evaluateClearance(field, position);
    const deficit = Number.isFinite(clearance.distance)
      ? Math.max(0, settings.minimumClearance - clearance.distance)
      : 0;
    objective +=
      (deficit ** 2 + settings.smoothnessWeight * (acceleration[0] ** 2 + acceleration[1] ** 2)) /
      2;
    for (let coordinate = 2; coordinate < controls.length - 2; coordinate++) {
      const control = Math.floor(coordinate / 2);
      const axis = coordinate % 2;
      gradient[coordinate] +=
        -deficit * clearance.gradient[axis] * basis.position[control] +
        (settings.smoothnessWeight * acceleration[axis] * basis.secondDerivative[control]) /
          (spanCount * spanCount);
    }
  }
  return {
    objective: objective / sampleBasis.length,
    gradient: gradient.map(value => value / sampleBasis.length)
  };
}

export function getDenseSplineObjective(
  controls: ArrayLike<number>,
  field: DenseClearanceField,
  settings: DenseSplineSettings,
  samplesPerSpan: number
): number {
  return evaluateObjective(
    controls,
    field,
    settings,
    getSampleBasis(controls.length / 2, samplesPerSpan)
  ).objective;
}

export function fitDenseSpline(
  initial: Float32Array,
  field: DenseClearanceField,
  settings: DenseSplineSettings,
  samplesPerSpan: number,
  maximumIterations: number
) {
  if (initial.length === 8 && samplesPerSpan === 1 && maximumIterations > 0) {
    throw new Error('samplesPerSpan must include an interior observation for a four-control fit');
  }
  const sampleBasis = getSampleBasis(initial.length / 2, samplesPerSpan);
  const project = (coordinate: number, axis: number) => {
    const first = field.firstCenter[axis];
    const last = first + field.step[axis] * ((axis === 0 ? field.width : field.height) - 1);
    return Math.max(Math.min(first, last), Math.min(Math.max(first, last), coordinate));
  };
  const controls = Float64Array.from(initial, (value, index) =>
    index < 2 || index >= initial.length - 2 ? value : project(value, index % 2)
  );
  let iterationCount = 0;
  let converged = false;
  while (iterationCount < maximumIterations && !converged) {
    const {gradient} = evaluateObjective(controls, field, settings, sampleBasis);
    let largestMove = 0;
    for (let word = 2; word < controls.length - 2; word += 2) {
      const nextX = project(controls[word] - settings.stepSize * gradient[word], 0);
      const nextY = project(controls[word + 1] - settings.stepSize * gradient[word + 1], 1);
      largestMove = Math.max(
        largestMove,
        Math.hypot(nextX - controls[word], nextY - controls[word + 1])
      );
      controls[word] = nextX;
      controls[word + 1] = nextY;
    }
    iterationCount++;
    converged = largestMove <= settings.tolerance;
  }
  const samples = sampleBasis.map((basis, index) => {
    const position = evaluate(basis.position, controls);
    return {
      position,
      derivative: evaluate(basis.derivative, controls),
      secondDerivative: evaluate(basis.secondDerivative, controls),
      residual: Math.max(
        0,
        settings.minimumClearance - evaluateClearance(field, position).distance
      ),
      parameter: index / (sampleBasis.length - 1)
    };
  });
  return {controls, samples, iterationCount, converged};
}
