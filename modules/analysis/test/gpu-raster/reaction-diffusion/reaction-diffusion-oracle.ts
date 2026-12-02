// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Independent finite-volume reference: scatter symmetric face fluxes once per face. */
export function stepReactionDiffusionReference(options: {
  width: number;
  height: number;
  columnSpacing?: number;
  rowSpacing?: number;
  minimumColumnSpacing?: number;
  minimumRowSpacing?: number;
  maximumTimeStep?: number;
  maximumDiffusivity?: number;
  boundary?: 'no-flux' | 'periodic';
  initial: Float32Array;
  mask?: Uint32Array;
  timeStep: number;
  diffusionU: number;
  diffusionV: number;
  feed: number | Float32Array;
  kill: number | Float32Array;
  feedValidity?: Uint32Array;
  killValidity?: Uint32Array;
  stepCount: number;
}) {
  const {
    width,
    height,
    columnSpacing = 1,
    rowSpacing = 1,
    minimumColumnSpacing = columnSpacing,
    minimumRowSpacing = rowSpacing,
    maximumTimeStep = 1,
    maximumDiffusivity = Infinity,
    boundary = 'no-flux',
    initial,
    mask,
    timeStep: rawTimeStep,
    diffusionU: rawDiffusionU,
    diffusionV: rawDiffusionV,
    feed,
    kill,
    feedValidity,
    killValidity,
    stepCount
  } = options;
  const timeStep = Math.fround(rawTimeStep);
  const diffusionU = Math.fround(rawDiffusionU);
  const diffusionV = Math.fround(rawDiffusionV);
  const columnMetric = Math.fround(1 / columnSpacing ** 2);
  const rowMetric = Math.fround(1 / rowSpacing ** 2);
  const minimumNormal = 2 ** -126;
  const acceptedMetric = (metric: number, minimumSpacing: number) =>
    Number.isFinite(metric) &&
    metric >= minimumNormal &&
    metric <= Math.fround(1 / minimumSpacing ** 2);
  const acceptedDiffusivity = (value: number) =>
    Number.isFinite(value) && value >= 0 && value <= Math.fround(maximumDiffusivity);
  const count = width * height;
  const periodic = boundary === 'periodic';
  const included = (cell: number) => mask === undefined || mask[cell] !== 0;
  const feedAt = (cell: number) => (typeof feed === 'number' ? Math.fround(feed) : feed[cell]);
  const killAt = (cell: number) => (typeof kill === 'number' ? Math.fround(kill) : kill[cell]);
  const acceptedRate = (rate: number) => Number.isFinite(rate) && rate >= 0 && rate <= 1;
  const acceptedValue = (value: number) =>
    Number.isFinite(value) && value >= 0 && value <= 2 ** 120;
  const validSettings =
    Number.isFinite(timeStep) &&
    timeStep >= minimumNormal &&
    timeStep <= Math.fround(maximumTimeStep) &&
    acceptedDiffusivity(diffusionU) &&
    acceptedDiffusivity(diffusionV) &&
    acceptedMetric(columnMetric, minimumColumnSpacing) &&
    acceptedMetric(rowMetric, minimumRowSpacing) &&
    timeStep * Math.max(diffusionU, diffusionV) * (columnMetric + rowMetric) <= 0.5 &&
    (typeof feed !== 'number' || acceptedRate(feedAt(0))) &&
    (typeof kill !== 'number' || acceptedRate(killAt(0)));
  const faces: [number, number, number][] = [];
  let invalidCount = 0;
  for (let cell = 0; cell < count; cell++) {
    if (!included(cell)) continue;
    if (
      !acceptedValue(initial[2 * cell]) ||
      !acceptedValue(initial[2 * cell + 1]) ||
      (typeof feed !== 'number' && (!acceptedRate(feedAt(cell)) || feedValidity?.[cell] === 0)) ||
      (typeof kill !== 'number' && (!acceptedRate(killAt(cell)) || killValidity?.[cell] === 0))
    )
      invalidCount++;
    const column = cell % width;
    const row = Math.floor(cell / width);
    const right = column + 1 < width ? cell + 1 : cell - (width - 1);
    const below = row + 1 < height ? cell + width : column;
    if ((periodic || column + 1 < width) && right !== cell && included(right)) {
      faces.push([cell, right, 1 / columnSpacing ** 2]);
    }
    if ((periodic || row + 1 < height) && below !== cell && included(below)) {
      faces.push([cell, below, 1 / rowSpacing ** 2]);
    }
  }

  let state = initial.slice();
  let iterationCount = 0;
  if (!validSettings || invalidCount !== 0)
    return {state, iterationCount, invalidCount, complete: 0};
  const transfer = new Float64Array(initial.length);
  let candidate = new Float32Array(initial.length);
  for (; iterationCount < stepCount; iterationCount++) {
    transfer.fill(0);
    for (const [first, second, inverseSpacingSquared] of faces) {
      const fluxU = (state[2 * second] - state[2 * first]) * inverseSpacingSquared * diffusionU;
      const fluxV =
        (state[2 * second + 1] - state[2 * first + 1]) * inverseSpacingSquared * diffusionV;
      transfer[2 * first] += fluxU;
      transfer[2 * second] -= fluxU;
      transfer[2 * first + 1] += fluxV;
      transfer[2 * second + 1] -= fluxV;
    }
    candidate.set(state);
    for (let cell = 0; cell < count; cell++) {
      if (!included(cell)) continue;
      const component = 2 * cell;
      const speciesU = state[component];
      const speciesV = state[component + 1];
      const feedRate = feedAt(cell);
      const reaction = speciesU * speciesV ** 2;
      candidate[component] =
        speciesU * (1 - timeStep * feedRate) +
        timeStep * (transfer[component] - reaction + feedRate);
      candidate[component + 1] =
        speciesV * (1 - timeStep * (feedRate + killAt(cell))) +
        timeStep * (transfer[component + 1] + reaction);
      if (!acceptedValue(candidate[component]) || !acceptedValue(candidate[component + 1])) {
        return {state, iterationCount, invalidCount, complete: 0};
      }
    }
    [state, candidate] = [candidate, state];
  }
  return {state, iterationCount, invalidCount, complete: 1};
}

/** Sizes of four-connected high-V components on the periodic raster. */
export function measureSpots(state: Float32Array, width: number, height: number): number[] {
  const visited = new Uint8Array(width * height);
  const sizes: number[] = [];
  const aboveThreshold = (cell: number) => state[2 * cell + 1] >= 0.23;
  for (let first = 0; first < visited.length; first++) {
    if (visited[first] || !aboveThreshold(first)) continue;
    const queue = [first];
    visited[first] = 1;
    for (const cell of queue) {
      const column = cell % width;
      const row = Math.floor(cell / width);
      const neighbors = [
        row * width + ((column + width - 1) % width),
        row * width + ((column + 1) % width),
        ((row + height - 1) % height) * width + column,
        ((row + 1) % height) * width + column
      ];
      for (const neighbor of neighbors) {
        if (visited[neighbor] || !aboveThreshold(neighbor)) continue;
        visited[neighbor] = 1;
        queue.push(neighbor);
      }
    }
    sizes.push(queue.length);
  }
  return sizes.sort((first, second) => first - second);
}
