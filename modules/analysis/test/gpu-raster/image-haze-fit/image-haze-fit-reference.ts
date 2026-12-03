// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

// Port of the free-extinction route in Rigi src/lib/look/haze-fit.ts.
// CPU sorting and float64 arithmetic replace GPU radix selection and fixed-point sums.

export type HazeReferenceInput = {
  width: number;
  height: number;
  image: readonly [Float32Array, Float32Array, Float32Array];
  range: Float32Array;
  validity?: Uint32Array;
  mask?: Uint32Array;
  skyMask?: Uint32Array;
  cameraRangeComplete?: number;
  parameters: Float32Array;
  depthEdgeRadius: number;
  maximumIterations: number;
};

const BAND_COUNT = 24;
const GOLDEN_FRACTION = (Math.sqrt(5) - 1) / 2;

function order(values: readonly number[]): number[] {
  return [...values].sort((left, right) => left - right);
}

function percentile(sorted: readonly number[], probability: number): number {
  const rank = (sorted.length - 1) * probability;
  const lower = Math.floor(rank);
  return (
    sorted[lower] +
    (sorted[Math.min(sorted.length - 1, lower + 1)] - sorted[lower]) * (rank - lower)
  );
}

function luminance(red: number, green: number, blue: number): bigint {
  const asInteger = (word: number) => {
    const exponent = (word >>> 23) & 0xff;
    const fraction = word & 0x7fffff;
    return exponent === 0 ? BigInt(fraction) : BigInt(fraction + 2 ** 23) << BigInt(exponent - 1);
  };
  return asInteger(red) * 2126n + asInteger(green) * 7152n + asInteger(blue) * 722n;
}

function getDepthEdges(input: HazeReferenceInput, valid: readonly boolean[], threshold: number) {
  const {width, height, range, depthEdgeRadius} = input;
  const edges = valid.map((isValid, index) => {
    if (threshold === 0) return false;
    if (!isValid || range[index] <= 0) return true;
    const column = index % width;
    const row = Math.floor(index / width);
    const neighbours = [
      column > 0 ? index - 1 : index,
      column + 1 < width ? index + 1 : index,
      row > 0 ? index - width : index,
      row + 1 < height ? index + width : index
    ];
    return neighbours.some(
      neighbour =>
        !valid[neighbour] ||
        range[neighbour] <= 0 ||
        Math.abs(Math.log(range[neighbour]) - Math.log(range[index])) > threshold
    );
  });
  return edges.map((_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    for (
      let neighbourRow = Math.max(0, row - depthEdgeRadius);
      neighbourRow <= Math.min(height - 1, row + depthEdgeRadius);
      neighbourRow++
    ) {
      for (
        let neighbourColumn = Math.max(0, column - depthEdgeRadius);
        neighbourColumn <= Math.min(width - 1, column + depthEdgeRadius);
        neighbourColumn++
      ) {
        if (edges[neighbourRow * width + neighbourColumn]) return true;
      }
    }
    return false;
  });
}

function chooseAirlight(
  input: HazeReferenceInput,
  usable: readonly boolean[],
  minimumSkyCount: number
) {
  const allSky = usable.flatMap((valid, index) =>
    valid && input.range[index] === 0 ? [index] : []
  );
  const preferred = allSky.filter(index => input.skyMask?.[index]);
  const sky = preferred.length >= minimumSkyCount ? preferred : allSky;
  if (sky.length < minimumSkyCount) return {airlight: [0.62, 0.7, 0.8], skySampleCount: 0};
  const [red, green, blue] = input.image.map(
    channel => new Uint32Array(channel.buffer, channel.byteOffset, channel.length)
  );
  const ranked = sky
    .map(index => ({index, key: luminance(red[index], green[index], blue[index])}))
    .sort((left, right) => (left.key < right.key ? -1 : Number(left.key > right.key)));
  const cutoff = ranked[Math.floor(sky.length * 0.4)].key;
  const bright = ranked.filter(entry => entry.key >= cutoff).map(entry => entry.index);
  const airlight = input.image.map(
    channel => order(bright.map(index => channel[index]))[Math.floor(bright.length / 2)]
  );
  return {airlight, skySampleCount: bright.length};
}

type Band = {ranges: number[]; values: number[]; weight: number};

function summarizeBands(
  input: HazeReferenceInput,
  included: readonly boolean[],
  minimumRange: number,
  maximumRange: number,
  minimumBandCount: number,
  minimumTailCount: number
): Band[] {
  const groups: number[][] = Array.from({length: BAND_COUNT}, () => []);
  const lowerRange = Math.log2(minimumRange);
  const logSpan = Math.log2(maximumRange) - lowerRange;
  const cutoffs = Array.from(
    {length: BAND_COUNT - 1},
    (_, index) => 2 ** (lowerRange + ((index + 1) * logSpan) / BAND_COUNT)
  );
  for (const [index, isIncluded] of included.entries()) {
    const distance = input.range[index];
    if (isIncluded && distance >= minimumRange && distance < maximumRange) {
      const firstHigher = cutoffs.findIndex(cutoff => distance < cutoff);
      const band = firstHigher === -1 ? BAND_COUNT - 1 : firstHigher;
      groups[band].push(index);
    }
  }
  const minimum = Math.max(
    minimumBandCount,
    Math.round(0.002 * groups.reduce((total, group) => total + group.length, 0))
  );
  const bands: Band[] = [];
  for (const group of groups) {
    if (group.length < minimum) continue;
    const tails = input.image.map(channel => {
      const sorted = order(group.map(index => channel[index]));
      const lower = percentile(sorted, 0.01);
      const upper = percentile(sorted, 0.09);
      return group.filter(index => channel[index] >= lower && channel[index] <= upper);
    });
    if (tails.some(tail => tail.length < minimumTailCount)) continue;
    const values = tails.map(
      (tail, channel) =>
        tail.reduce((sum, index) => sum + input.image[channel][index], 0) / tail.length
    );
    const ranges = tails.map(tail =>
      Math.exp(tail.reduce((sum, index) => sum + Math.log(input.range[index]), 0) / tail.length)
    );
    bands.push({ranges, values, weight: Math.sqrt(group.length)});
  }
  return bands;
}

type ChannelFit = {extinction: number; dark: number; objective: number};

export function evaluateHazeChannelReference(
  bands: readonly Band[],
  channel: number,
  weights: readonly number[],
  airlight: number,
  prior: number,
  extinction: number
): ChannelFit {
  const transmission = bands.map(band => Math.exp(-extinction * band.ranges[channel]));
  const lost = bands.map(band => -Math.expm1(-extinction * band.ranges[channel]));
  const penalty = prior < 0 ? 0 : 0.5 * weights.reduce((total, weight) => total + weight, 0);
  const numerator = bands.reduce(
    (total, band, index) =>
      total +
      weights[index] * transmission[index] * (band.values[channel] - airlight * lost[index]),
    penalty * prior
  );
  const denominator = transmission.reduce(
    (total, value, index) => total + weights[index] * value ** 2,
    penalty
  );
  const dark = denominator > 1e-12 ? Math.min(airlight, Math.max(0, numerator / denominator)) : 0;
  const objective = bands.reduce((total, band, index) => {
    const prediction = dark * transmission[index] + airlight * lost[index];
    return total + weights[index] * (band.values[channel] - prediction) ** 2;
  }, 0);
  return {extinction, dark, objective};
}

export function solveHazeChannelReference(
  bands: readonly Band[],
  channel: number,
  weights: readonly number[],
  airlight: number,
  prior: number,
  minimumExtinction: number,
  maximumExtinction: number
): ChannelFit {
  function evaluate(logExtinction: number): ChannelFit {
    const extinction = Math.min(
      maximumExtinction,
      Math.max(minimumExtinction, Math.exp(logExtinction))
    );
    return evaluateHazeChannelReference(bands, channel, weights, airlight, prior, extinction);
  }

  const minimumLog = Math.log(minimumExtinction);
  const maximumLog = Math.log(maximumExtinction);
  const candidate = (index: number) => minimumLog + (index * (maximumLog - minimumLog)) / 64;
  const grid = Array.from({length: 65}, (_, index) => evaluate(candidate(index)));
  const best = grid.reduce(
    (winner, value, index) => (value.objective < grid[winner].objective ? index : winner),
    0
  );
  let lower = candidate(Math.max(0, best - 1));
  let upper = candidate(Math.min(64, best + 1));
  // Rigi's golden-section search, with a finer termination than the GPU's float32 search.
  for (let refinement = 0; refinement < 44; refinement++) {
    const first = upper - GOLDEN_FRACTION * (upper - lower);
    const second = lower + GOLDEN_FRACTION * (upper - lower);
    if (evaluate(first).objective <= evaluate(second).objective) upper = second;
    else lower = first;
  }
  const refined = evaluate((lower + upper) * 0.5);
  return refined.objective < grid[best].objective ? refined : grid[best];
}

function hasValidParameterWords(parameters: Float32Array): boolean {
  if (parameters.length !== 10 + BAND_COUNT - 1 || !parameters.every(Number.isFinite)) return false;
  const [
    minimumRange,
    maximumRange,
    minimumTransmission,
    minimumExtinction,
    maximumExtinction,
    minimumSkyCount,
    minimumBandCount,
    minimumTailCount,
    maximumLogRangeJump,
    fitTolerance
  ] = parameters;
  const distinctLogs = (lower: number, upper: number) =>
    Math.fround(Math.log(lower)) < Math.fround(Math.log(upper));
  return (
    minimumRange >= 2 ** -126 &&
    distinctLogs(minimumRange, maximumRange) &&
    parameters
      .slice(10)
      .every(
        (cutoff, index) =>
          cutoff > minimumRange &&
          cutoff >= (index === 0 ? minimumRange : parameters[9 + index]) &&
          cutoff <= maximumRange
      ) &&
    minimumTransmission >= Math.fround(1e-6) &&
    minimumTransmission <= 1 &&
    minimumExtinction >= Math.fround(1e-12) &&
    maximumExtinction <= 1000 &&
    distinctLogs(minimumExtinction, maximumExtinction) &&
    [minimumSkyCount, minimumBandCount, minimumTailCount].every(
      value => Number.isInteger(value) && value >= 1 && value <= 2 ** 24
    ) &&
    maximumLogRangeJump >= 0 &&
    fitTolerance >= 0 &&
    fitTolerance <= 1
  );
}

function hasExtinctionSignal(range: number, lower: number, upper: number): boolean {
  if (range * lower > 80) return false;
  if (range * lower < Math.LN2) {
    return Math.fround(-Math.expm1(-range * lower)) < Math.fround(-Math.expm1(-range * upper));
  }
  return (
    Math.fround(Math.exp(-range * lower)) >
    (range * upper > 80 ? 0 : Math.fround(Math.exp(-range * upper)))
  );
}

export function computeImageHazeFitReference(input: HazeReferenceInput) {
  if (input.cameraRangeComplete !== undefined) {
    const {cameraRangeComplete, skyMask} = input;
    input = {
      ...input,
      range: input.range.map((distance, index) => {
        if (cameraRangeComplete !== 1) return NaN;
        return distance === Infinity && skyMask?.[index] ? 0 : distance;
      })
    };
  }
  const [
    minimumRange,
    maximumRange,
    minimumTransmission,
    minimumExtinction,
    maximumExtinction,
    minimumSkyCount,
    minimumBandCount,
    minimumTailCount,
    maximumLogRangeJump,
    fitTolerance
  ] = input.parameters;
  const sourceValidity = Array.from(
    input.range,
    (distance, index) =>
      (input.validity?.[index] ?? 1) !== 0 &&
      Number.isFinite(distance) &&
      distance >= 0 &&
      input.image.every(
        channel => Number.isFinite(channel[index]) && channel[index] >= 0 && channel[index] <= 1
      )
  );
  if (!hasValidParameterWords(input.parameters)) {
    return {
      airlight: [NaN, NaN, NaN],
      skySampleCount: 0,
      bandCount: 0,
      extinction: [NaN, NaN, NaN],
      darkRadiance: [NaN, NaN, NaN],
      dehazed: new Array<number>(input.range.length * 3).fill(NaN),
      validity: new Array<number>(input.range.length).fill(0),
      status: {
        complete: 0,
        approximation: 1,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        invalidCount: sourceValidity.filter(valid => !valid).length
      }
    };
  }
  const fitSelection = sourceValidity.map(
    (valid, index) => valid && (input.mask?.[index] ?? 1) !== 0
  );
  const {airlight, skySampleCount} = chooseAirlight(input, fitSelection, minimumSkyCount);
  const edges = getDepthEdges(
    input,
    Array.from(
      input.range,
      (distance, index) =>
        (input.validity?.[index] ?? 1) !== 0 && Number.isFinite(distance) && distance >= 0
    ),
    maximumLogRangeJump
  );
  const bands = summarizeBands(
    input,
    fitSelection.map((included, index) => included && !edges[index]),
    minimumRange,
    maximumRange,
    minimumBandCount,
    minimumTailCount
  );
  let fit: ChannelFit[] = [];
  let iterationCount = 0;
  let converged = false;
  if (
    bands.length >= 3 &&
    airlight.every(
      (value, channel) =>
        value - Math.min(...bands.map(band => band.values[channel])) > value * 4 * 2 ** -23 &&
        bands.some(band =>
          hasExtinctionSignal(band.ranges[channel], minimumExtinction, maximumExtinction)
        )
    )
  ) {
    let prior = -1;
    let weights = input.image.map(() => bands.map(band => band.weight));
    for (let iteration = 0; iteration < input.maximumIterations; iteration++) {
      const previous = fit;
      fit = airlight.map((value, channel) =>
        solveHazeChannelReference(
          bands,
          channel,
          weights[channel],
          value,
          prior,
          minimumExtinction,
          maximumExtinction
        )
      );
      iterationCount++;
      if (fit.some(({dark}, channel) => dark >= airlight[channel])) {
        fit = [];
        break;
      }
      converged =
        previous.length > 0 &&
        fit.every(
          (value, channel) =>
            Math.abs(value.extinction - previous[channel].extinction) / value.extinction <=
              fitTolerance && Math.abs(value.dark - previous[channel].dark) <= fitTolerance
        );
      if (converged) break;
      prior = fit.reduce((total, value) => total + value.dark, 0) / 3;
      const residuals = fit.map(({extinction, dark}, channel) =>
        bands.map(band => {
          const depth = extinction * band.ranges[channel];
          return Math.abs(
            band.values[channel] -
              (dark * Math.exp(-depth) - airlight[channel] * Math.expm1(-depth))
          );
        })
      );
      const ordered = order(residuals.flat());
      const scale = 2.5 * Math.max(0.01, 1.4826 * ordered[Math.floor(ordered.length / 2)]);
      weights = residuals.map(channel =>
        channel.map((residual, index) => bands[index].weight / (1 + (residual / scale) ** 2))
      );
    }
  }
  const validity = sourceValidity.map((valid, index) =>
    Number(valid && (input.range[index] === 0 || fit.length === 3))
  );
  const dehazed = validity.flatMap((valid, index) =>
    airlight.map((value, channel) => {
      if (!valid) return NaN;
      if (input.range[index] === 0) return input.image[channel][index];
      const depth = fit[channel].extinction * input.range[index];
      const transmission = Math.max(minimumTransmission, Math.exp(-depth));
      const lost = Math.min(1 - minimumTransmission, -Math.expm1(-depth));
      const observed = input.image[channel][index];
      return observed + (observed - value) * (lost / transmission);
    })
  );
  return {
    airlight,
    skySampleCount,
    bandCount: bands.length,
    extinction: airlight.map((_, index) => fit[index]?.extinction ?? NaN),
    darkRadiance: airlight.map((_, index) => fit[index]?.dark ?? NaN),
    dehazed,
    validity,
    status: {
      complete: Number(converged && skySampleCount > 0),
      approximation: 1,
      iterationCount,
      converged: Number(converged),
      iterationLimitReached: Number(fit.length > 0 && !converged),
      invalidCount: sourceValidity.filter(valid => !valid).length
    }
  };
}
