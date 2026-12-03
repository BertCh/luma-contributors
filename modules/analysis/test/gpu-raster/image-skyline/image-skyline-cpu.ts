// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

// Rigi's classical detector and CPU Viterbi twin, independent of graph code and shader helpers.

type PhotoFeatures = {
  colour: Float32Array[];
  texture: Float32Array;
  edge: Float32Array;
  polarity: Float32Array;
};
type SkyModel = {coefficients: Float64Array[]; sigma: number};
type FitResult = {model?: SkyModel; iterations: number; converged: boolean; exhausted: boolean};

const LUMINANCE_WEIGHTS = [0.3, 0.59, 0.11];
const BASIS_LENGTH = 8;

function smoothstep(lower: number, upper: number, value: number): number {
  const fraction = Math.max(0, Math.min(1, (value - lower) / (upper - lower)));
  return fraction * fraction * (3 - 2 * fraction);
}

function boxMean(
  source: Float32Array,
  width: number,
  height: number,
  radius: number,
  vertical: boolean
): Float32Array {
  return source.map((_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    let sum = 0;
    for (let offset = -radius; offset <= radius; offset++) {
      const sampleColumn = vertical ? column : Math.max(0, Math.min(width - 1, column + offset));
      const sampleRow = vertical ? Math.max(0, Math.min(height - 1, row + offset)) : row;
      sum += source[sampleRow * width + sampleColumn];
    }
    return sum / (2 * radius + 1);
  });
}

export function computeSkylineFeatures(
  pixels: Uint32Array,
  width: number,
  height: number
): PhotoFeatures {
  const input = [0, 8, 16].map(shift =>
    Float32Array.from(pixels, pixel => ((pixel >>> shift) & 255) / 255)
  );
  const colour = input.map(plane =>
    boxMean(boxMean(plane, width, height, 1, false), width, height, 1, true)
  );
  const wideColour = input.map(plane => boxMean(plane, width, height, 2, false));
  const gradient = new Float32Array(pixels.length);
  const edge = new Float32Array(pixels.length);
  const polarity = new Float32Array(pixels.length);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const pixel = row * width + column;
      if (column > 0 && column + 1 < width && row > 0 && row + 1 < height) {
        const component = (stride: number) =>
          colour.reduce(
            (sum, plane, channel) =>
              sum + LUMINANCE_WEIGHTS[channel] * (plane[pixel + stride] - plane[pixel - stride]),
            0
          );
        gradient[pixel] = Math.hypot(component(1), component(width));
      }
      if (row >= 3 && row + 2 < height) {
        const difference = wideColour.map(plane => {
          let above = 0;
          let below = 0;
          for (let offset = 1; offset <= 3; offset++) {
            above += plane[pixel - offset * width];
            below += plane[pixel + (offset - 1) * width];
          }
          return (above - below) / 3;
        });
        const signedStep = difference.reduce(
          (sum, component, channel) => sum + LUMINANCE_WEIGHTS[channel] * component,
          0
        );
        polarity[pixel] = signedStep;
        edge[pixel] = Math.hypot(...difference) * (signedStep > 0 ? 1 : 0.4);
      }
    }
  }
  const texture = boxMean(boxMean(gradient, width, height, 3, false), width, height, 3, true);
  return {colour, texture, edge, polarity};
}

function heuristicSky({colour, texture}: PhotoFeatures): Float32Array {
  const [red, green, blue] = colour;
  return red.map((redValue, pixel) => {
    const greenValue = green[pixel];
    const blueValue = blue[pixel];
    const luminance = 0.3 * redValue + 0.59 * greenValue + 0.11 * blueValue;
    const brightest = Math.max(redValue, greenValue, blueValue);
    const saturation =
      brightest > 0 ? (brightest - Math.min(redValue, greenValue, blueValue)) / brightest : 0;
    const blueness =
      smoothstep(0.02, 0.12, blueValue - redValue) *
      smoothstep(-0.02, 0.04, blueValue - greenValue);
    const blueSky =
      blueness * smoothstep(0.15, 0.4, luminance) * (1 - smoothstep(0.015, 0.05, texture[pixel]));
    const cloud =
      smoothstep(0.5, 0.7, luminance) *
      (1 - smoothstep(0.15, 0.3, saturation)) *
      (1 - smoothstep(0.04, 0.12, texture[pixel]));
    return Math.max(blueSky, cloud) * (1 - smoothstep(0, 0.06, greenValue - blueValue));
  });
}

function basis(horizontal: number, vertical: number): number[] {
  return [
    1,
    horizontal,
    vertical,
    horizontal ** 2,
    horizontal * vertical,
    vertical ** 2,
    vertical ** 3,
    horizontal * vertical ** 2
  ];
}

// Rigi uses partial-pivot Gaussian elimination. The GPU factors the ridge system by Cholesky.
function solveNormalSystem(matrix: Float64Array, vector: Float64Array): Float64Array {
  const strided = matrix.slice();
  const result = vector.slice();
  for (let column = 0; column < BASIS_LENGTH; column++) {
    let pivot = column;
    for (let row = column + 1; row < BASIS_LENGTH; row++) {
      if (
        Math.abs(strided[row * BASIS_LENGTH + column]) >
        Math.abs(strided[pivot * BASIS_LENGTH + column])
      ) {
        pivot = row;
      }
    }
    for (let term = column; term < BASIS_LENGTH; term++) {
      const first = column * BASIS_LENGTH + term;
      const second = pivot * BASIS_LENGTH + term;
      [strided[first], strided[second]] = [strided[second], strided[first]];
    }
    [result[column], result[pivot]] = [result[pivot], result[column]];
    for (let row = column + 1; row < BASIS_LENGTH; row++) {
      const ratio = strided[row * BASIS_LENGTH + column] / strided[column * BASIS_LENGTH + column];
      for (let term = column; term < BASIS_LENGTH; term++) {
        strided[row * BASIS_LENGTH + term] -= ratio * strided[column * BASIS_LENGTH + term];
      }
      result[row] -= ratio * result[column];
    }
  }
  for (let row = BASIS_LENGTH - 1; row >= 0; row--) {
    for (let column = row + 1; column < BASIS_LENGTH; column++) {
      result[row] -= strided[row * BASIS_LENGTH + column] * result[column];
    }
    result[row] /= strided[row * BASIS_LENGTH + row];
  }
  return result;
}

function fitSky(
  {colour}: PhotoFeatures,
  prior: Float32Array,
  width: number,
  height: number,
  aboveBand: number,
  maximumIterations: number,
  tolerance: number,
  previousBoundary?: Int32Array
): FitResult {
  let model: SkyModel | undefined;
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const matrix = new Float64Array(BASIS_LENGTH ** 2);
    const vectors = colour.map(() => new Float64Array(BASIS_LENGTH));
    let weightSum = 0;
    let weightedResidual = 0;
    for (let row = 0; row < height; row += 4) {
      for (let column = 0; column < width; column += 4) {
        const pixel = row * width + column;
        const distance = previousBoundary ? previousBoundary[column] - row : 0;
        let weight = previousBoundary
          ? distance > 4
            ? (0.2 + prior[pixel]) * (distance < aboveBand ? 1 : 0.2)
            : 0
          : prior[pixel] * (1 - row / height) ** 6;
        if (weight <= 0) continue;
        const terms = basis(column / width - 0.5, row / height - 0.5);
        if (model) {
          const squaredResidual = colour.reduce((sum, plane, channel) => {
            const prediction = terms.reduce(
              (value, term, termIndex) => value + term * model!.coefficients[channel][termIndex],
              0
            );
            return sum + (plane[pixel] - prediction) ** 2;
          }, 0);
          weight /= 1 + squaredResidual / model.sigma ** 2;
          weightedResidual += weight * squaredResidual;
        }
        weightSum += weight;
        terms.forEach((term, rowTerm) => {
          terms.forEach((other, columnTerm) => {
            matrix[rowTerm * BASIS_LENGTH + columnTerm] += weight * term * other;
          });
          vectors.forEach((vector, channel) => {
            vector[rowTerm] += weight * term * colour[channel][pixel];
          });
        });
      }
    }
    if (weightSum < 20)
      return {model, iterations: iteration + 1, converged: false, exhausted: false};
    for (let term = 0; term < BASIS_LENGTH; term++) {
      matrix[term * (BASIS_LENGTH + 1)] += 1e-3 * weightSum;
    }
    const coefficients = vectors.map(vector => solveNormalSystem(matrix, vector));
    const sigma = model
      ? Math.max(0.015, Math.min(0.05, Math.sqrt(weightedResidual / weightSum)))
      : 0.1;
    if (model) {
      const changes = coefficients.flatMap((vector, channel) =>
        Array.from(vector, (term, index) => Math.abs(term - model!.coefficients[channel][index]))
      );
      const scale = Math.max(1, ...coefficients.flatMap(vector => Array.from(vector, Math.abs)));
      if (Math.max(Math.abs(sigma - model.sigma), ...changes) <= tolerance * scale) {
        return {
          model: {coefficients, sigma},
          iterations: iteration + 1,
          converged: true,
          exhausted: false
        };
      }
    }
    model = {coefficients, sigma};
  }
  return {model, iterations: maximumIterations, converged: false, exhausted: true};
}

function predictSky(
  {colour, texture}: PhotoFeatures,
  width: number,
  height: number,
  model: SkyModel
): Float32Array {
  return colour[0].map((_, pixel) => {
    const terms = basis((pixel % width) / width - 0.5, Math.floor(pixel / width) / height - 0.5);
    const predicted = model.coefficients.map(vector =>
      terms.reduce((sum, term, index) => sum + term * vector[index], 0)
    );
    const sample = colour.map(plane => plane[pixel]);
    const difference = sample.map((value, channel) => value - predicted[channel]);
    const brightnessChange = (difference[0] + difference[1] + difference[2]) / 3;
    const chroma = difference.reduce((sum, change) => sum + (change - brightnessChange) ** 2, 0);
    const brightest = Math.max(...sample);
    const saturation = brightest > 0 ? (brightest - Math.min(...sample)) / brightest : 0;
    const predictedBrightest = Math.max(0.001, ...predicted);
    const predictedSaturation = (predictedBrightest - Math.min(...predicted)) / predictedBrightest;
    const estimate = Math.exp(-(brightnessChange ** 2 + chroma) / (2 * model.sigma) ** 2);
    const cloud =
      smoothstep(0, 0.08, predictedSaturation - saturation) * smoothstep(0.45, 0.6, brightest);
    const probability =
      brightnessChange > 0
        ? Math.max(estimate, cloud, 0.2)
        : Math.max(estimate, cloud * (1 - smoothstep(0.08, 0.2, -brightnessChange)));
    return (
      probability *
      (1 - smoothstep(0.03, 0.1, texture[pixel])) *
      (1 - smoothstep(0, 0.06, sample[1] - sample[2]))
    );
  });
}

/** Float64 reference evaluates Rigi's unshifted objective, independent of GPU centering. */
export function computeSkylineUnaryFloat64(
  sky: Float32Array,
  edge: Float32Array,
  width: number,
  height: number,
  belowBand: number,
  aboveBand: number,
  edgeWeight: number
): Float64Array {
  const stateCount = height + 1;
  const unary = new Float64Array(width * stateCount);
  for (let column = 0; column < width; column++) {
    const skySum = new Float64Array(stateCount);
    const nonSkySum = new Float64Array(stateCount);
    for (let row = 0; row < height; row++) {
      const probability = sky[row * width + column];
      skySum[row + 1] = skySum[row] + probability;
      nonSkySum[row + 1] = nonSkySum[row] + (1 - probability);
    }
    for (let row = 0; row <= height; row++) {
      const far = nonSkySum[Math.max(0, row - aboveBand)];
      const below = skySum[Math.min(height, row + belowBand)] - skySum[row];
      const reward = row > 2 && row < height ? Math.min(0.35, edge[row * width + column]) : 0;
      unary[column * stateCount + row] = nonSkySum[row] - 0.8 * far + below - edgeWeight * reward;
    }
  }
  return unary;
}

/** Rigi's Viterbi twin stores the unary cost in float32. */
export function computeSkylineUnary(
  ...inputs: Parameters<typeof computeSkylineUnaryFloat64>
): Float32Array {
  return Float32Array.from(computeSkylineUnaryFloat64(...inputs));
}

/** Exhaustive bounded recurrence, with tie scoring independent of predecessor traversal order. */
export function solveSkylineViterbi(
  unary: Float32Array | Float64Array,
  width: number,
  stateCount: number,
  maximumRowStep: number,
  jumpCost: number,
  jumpCap: number
): Int32Array {
  let previous = Float64Array.from(unary.subarray(0, stateCount));
  const predecessors = new Int32Array(width * stateCount);
  for (let column = 1; column < width; column++) {
    const next = new Float64Array(stateCount);
    for (let row = 0; row < stateCount; row++) {
      let best = Infinity;
      let winner = row;
      let bestOrder = Infinity;
      for (
        let source = Math.max(0, row - maximumRowStep);
        source <= Math.min(stateCount - 1, row + maximumRowStep);
        source++
      ) {
        const distance = Math.abs(source - row);
        const cost = previous[source] + Math.min(jumpCap, jumpCost * distance);
        const order = 2 * distance + Number(source > row);
        if (cost < best || (cost === best && order < bestOrder)) {
          best = cost;
          winner = source;
          bestOrder = order;
        }
      }
      const state = column * stateCount + row;
      next[row] = best + unary[state];
      predecessors[state] = winner;
    }
    previous = next;
  }
  return backtrackSkyline(previous, predecessors, width, stateCount);
}

/** Rigi uses a two-pass L1 distance transform for the unbounded, truncated recurrence. */
export function solveRigiViterbi(
  unary: Float32Array,
  width: number,
  stateCount: number,
  jumpCost: number,
  jumpCap: number
): Int32Array {
  let previous = unary.slice(0, stateCount);
  const predecessors = new Int32Array(width * stateCount);
  for (let column = 1; column < width; column++) {
    const next = previous.slice();
    const choices = Int32Array.from({length: stateCount}, (_, row) => row);
    let globalWinner = 0;
    for (let row = 1; row < stateCount; row++) {
      if (previous[row] < previous[globalWinner]) globalWinner = row;
      const cost = next[row - 1] + jumpCost;
      if (cost < next[row]) {
        next[row] = cost;
        choices[row] = choices[row - 1];
      }
    }
    for (let row = stateCount - 2; row >= 0; row--) {
      const cost = next[row + 1] + jumpCost;
      if (cost < next[row]) {
        next[row] = cost;
        choices[row] = choices[row + 1];
      }
    }
    for (let row = 0; row < stateCount; row++) {
      const state = column * stateCount + row;
      const capped = previous[globalWinner] + jumpCap;
      predecessors[state] = capped < next[row] ? globalWinner : choices[row];
      next[row] = Math.min(next[row], capped) + unary[state];
    }
    previous = next;
  }
  return backtrackSkyline(previous, predecessors, width, stateCount);
}

function backtrackSkyline(
  costs: Float32Array | Float64Array,
  predecessors: Int32Array,
  width: number,
  stateCount: number
): Int32Array {
  const boundary = new Int32Array(width);
  let winner = 0;
  costs.forEach((cost, row) => {
    if (cost < costs[winner]) winner = row;
  });
  for (let column = width - 1; column >= 0; column--) {
    boundary[column] = winner;
    winner = predecessors[column * stateCount + winner];
  }
  return boundary;
}

function observeColumns(
  {edge, polarity}: PhotoFeatures,
  sky: Float32Array,
  boundary: Int32Array,
  width: number,
  height: number
) {
  const rows = new Float32Array(width).fill(NaN);
  const confidence = new Float32Array(width);
  boundary.forEach((row, column) => {
    const window = 12;
    if (row < window + 2 || row > height - window) return;
    const pixel = row * width + column;
    const edgeAbove = edge[pixel - width];
    const edgeAtBoundary = edge[pixel];
    const edgeBelow = edge[pixel + width];
    const curvature = edgeAbove - 2 * edgeAtBoundary + edgeBelow;
    // Match the detector's float32 resolution policy using an independent float64 fit.
    const curvatureFloor = Math.max(edgeAbove, edgeAtBoundary, edgeBelow) * 2 ** -20;
    rows[column] =
      row +
      (curvature < -curvatureFloor
        ? Math.max(-0.5, Math.min(0.5, (0.5 * (edgeAbove - edgeBelow)) / curvature))
        : 0);
    let above = 0;
    let below = 0;
    for (let distance = 3; distance < window + 3; distance++) {
      above += sky[(row - distance) * width + column];
      below += sky[Math.min(height - 1, row + distance - 2) * width + column];
    }
    confidence[column] =
      smoothstep(0.03, 0.15, edge[pixel]) *
      (0.2 + 0.8 * smoothstep(-0.02, 0.03, polarity[pixel])) *
      smoothstep(0.3, 0.8, above / window) *
      (1 - below / window);
  });
  return {rows, confidence};
}

/** Rigi's final run and trend weighting, operating on a snapshot at each stage. */
export function finishSkylineColumns(
  rows: Float32Array,
  confidence: Float32Array,
  height: number,
  minimumConfidence: number
): void {
  const width = rows.length;
  const jumpTolerance = Math.max(3, 0.012 * height);
  let start = 0;
  for (let column = 1; column <= width; column++) {
    const breaks =
      column === width ||
      Number.isNaN(rows[column]) !== Number.isNaN(rows[column - 1]) ||
      Math.abs(rows[column] - rows[column - 1]) > jumpTolerance;
    if (!breaks) continue;
    if (Number.isFinite(rows[start])) {
      const length = column - start;
      let factor = smoothstep(0.01 * width, 0.06 * width, length);
      const left = rows[start - 1] ?? NaN;
      const right = rows[column] ?? NaN;
      let top = Infinity;
      for (let neighbour = start; neighbour < column; neighbour++) {
        top = Math.min(top, rows[neighbour]);
      }
      const tallerThan = (neighbour: number) =>
        Number.isNaN(neighbour) || neighbour - top > 0.03 * height;
      if (length < 0.12 * width && tallerThan(left) && tallerThan(right)) factor = 0;
      for (let neighbour = start; neighbour < column; neighbour++) {
        confidence[neighbour] *= factor;
      }
    }
    start = column;
  }

  const confidentRows = (first: number, end: number) => {
    const values: number[] = [];
    for (let column = first; column < end; column++) {
      if (
        Number.isFinite(rows[column]) &&
        confidence[column] > 0 &&
        confidence[column] >= minimumConfidence
      ) {
        values.push(rows[column]);
      }
    }
    return values.sort((left, right) => left - right);
  };
  const global = confidentRows(0, width);
  const globalMedian = global[Math.floor(global.length / 2)];
  const radius = Math.min(64, Math.round(0.1 * width));
  const trend = rows.map((_, column) => {
    const local = confidentRows(Math.max(0, column - radius), Math.min(width, column + radius + 1));
    return local.length > radius / 2 ? local[Math.floor(local.length / 2)] : globalMedian;
  });
  for (let column = 0; column < width; column++) {
    const rise = (trend[column] - rows[column]) / height;
    if (rise > 0) confidence[column] *= 1 - smoothstep(0.05, 0.12, rise);
    if (confidence[column] <= 0 || confidence[column] < minimumConfidence) rows[column] = NaN;
    if (Number.isNaN(rows[column])) confidence[column] = 0;
  }
}

/** CPU port of Rigi's refine/skyline-clean narrow-excursion rule. */
export function rejectSkylineSpikes(rows: Float32Array, confidence: Float32Array, height: number) {
  const width = rows.length;
  const maximumWidth = Math.min(32, Math.max(2, Math.round(0.02 * width)));
  const radius = Math.min(64, Math.max(maximumWidth * 2, Math.round(0.04 * width)));
  const rise = Math.max(3, 0.01 * height);
  const flags = Uint8Array.from(rows, (row, column) => {
    if (!Number.isFinite(row) || confidence[column] <= 0.05) return 0;
    const neighbours: number[] = [];
    for (
      let neighbour = Math.max(0, column - radius);
      neighbour <= Math.min(width - 1, column + radius);
      neighbour++
    ) {
      if (Number.isFinite(rows[neighbour]) && confidence[neighbour] > 0.05) {
        neighbours.push(rows[neighbour]);
      }
    }
    neighbours.sort((first, second) => first - second);
    return Number(neighbours[Math.floor(neighbours.length / 2)] - row > rise);
  });
  const cleaned = confidence.slice();
  let start = 0;
  while (start < width) {
    if (flags[start] === 0) {
      start++;
      continue;
    }
    let end = start + 1;
    while (end < width && flags[end] !== 0) end++;
    if (end - start <= maximumWidth) cleaned.fill(0, start, end);
    start = end;
  }
  return cleaned;
}

/** Ported detector twin. Colour/model fitting is float64 over float32 planes; GPU uses float32. */
export function computeImageSkylineOnCPU(
  pixels: Uint32Array,
  width: number,
  height: number,
  parameters: Float32Array,
  maximumRowStep = Math.min(40, height),
  maximumIterations = 4
) {
  const [belowBand, aboveBand, edgeWeight, jumpCost, jumpCap, minimumConfidence, tolerance] =
    parameters;
  const features = computeSkylineFeatures(pixels, width, height);
  const prior = heuristicSky(features);
  const seed = fitSky(features, prior, width, height, aboveBand, maximumIterations, tolerance);
  let sky = seed.model ? predictSky(features, width, height, seed.model) : prior;
  const trace = () =>
    solveSkylineViterbi(
      computeSkylineUnaryFloat64(
        sky,
        features.edge,
        width,
        height,
        belowBand,
        aboveBand,
        edgeWeight
      ),
      width,
      height + 1,
      maximumRowStep,
      jumpCost,
      jumpCap
    );
  let boundary = trace();
  const refit = fitSky(
    features,
    prior,
    width,
    height,
    aboveBand,
    maximumIterations,
    tolerance,
    boundary
  );
  if (refit.model) {
    sky = predictSky(features, width, height, refit.model);
    boundary = trace();
  }
  const observed = observeColumns(features, sky, boundary, width, height);
  finishSkylineColumns(observed.rows, observed.confidence, height, minimumConfidence);
  const confidence = rejectSkylineSpikes(observed.rows, observed.confidence, height);
  const validity = Uint32Array.from(confidence, weight =>
    Number(weight > 0 && weight >= minimumConfidence)
  );
  const rows = observed.rows.map((row, column) => (validity[column] ? row : NaN));
  const skyMask = Uint32Array.from(pixels, (_, pixel) =>
    Number(Math.floor(pixel / width) < boundary[pixel % width])
  );
  return {
    rows,
    confidence: confidence.map((weight, column) => (validity[column] ? weight : 0)),
    validity,
    sky,
    skyMask,
    boundary,
    iterationCount: seed.iterations + refit.iterations,
    converged: Number(seed.converged && refit.converged),
    iterationLimitReached: Number(seed.exhausted || refit.exhausted)
  };
}
