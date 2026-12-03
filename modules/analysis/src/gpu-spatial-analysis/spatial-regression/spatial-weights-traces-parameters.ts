// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPU_SPATIAL_WEIGHTS_TRACES_AUTO_EXACT_MAXIMUM_ROWS} from './spatial-weights-traces-routes';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {getPhilox4x32} from '../../analysis-core/kernels/philox-random';
import {getSpatialSeriesLogDeterminantTail} from './spatial-series-tail';

/** Largest `maximumPower` of `GPUSpatialWeightsTraces`: traces `tr(W^q)` for `q = 1..256`. */
export const GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER = 256;

/** Default number of Rademacher probes of the stochastic mode. */
export const GPU_SPATIAL_WEIGHTS_TRACES_DEFAULT_PROBE_COUNT = 64;

/** Largest row count an explicit `mode: 'exact'` accepts. */
export const GPU_SPATIAL_WEIGHTS_TRACES_EXACT_MAXIMUM_ROWS = 16384;

/**
 * Probe-scratch budget in float32 elements per ping-pong buffer: two buffers of 8M elements are
 * 64 MiB. A probe batch holds `max(1, floor(8M / rows))` probes.
 */
export const GPU_SPATIAL_WEIGHTS_TRACES_SCRATCH_ELEMENT_LIMIT = 8 * 1024 * 1024;

/** Number of `gramTraces` values: `[tr(W'W), tr(W'W W), tr((W'W)^2), sum_i c_i^2]`. */
export const GPU_SPATIAL_WEIGHTS_TRACES_GRAM_TRACE_LENGTH = 4;
/** `gramTraces` slot: `tr(W'W) = sum w_ij^2` (exact). */
export const GPU_SPATIAL_WEIGHTS_TRACES_GRAM_TRACE_WTW = 0;
/** `gramTraces` slot: `tr(W'W W)` (exact or Hutchinson estimate, per mode). */
export const GPU_SPATIAL_WEIGHTS_TRACES_GRAM_TRACE_WTWW = 1;
/** `gramTraces` slot: `tr((W'W)^2)` (exact or Hutchinson estimate, per mode). */
export const GPU_SPATIAL_WEIGHTS_TRACES_GRAM_TRACE_WTW_SQUARED = 2;
/** `gramTraces` slot: `sum_i c_i^2` with `c_i = sum_l w_li^2` (exact). */
export const GPU_SPATIAL_WEIGHTS_TRACES_GRAM_TRACE_COLUMN_SQUARES = 3;

/** Philox counter word 3 of the probe stream (`'PROB'`). */
export const GPU_SPATIAL_WEIGHTS_TRACES_PROBE_STREAM =
  PHILOX_PURPOSES.spatialWeightsTracesProbeCounter.id;
/** Philox key word 1 of the probe stream (`'TRAC'`). */
export const GPU_SPATIAL_WEIGHTS_TRACES_PROBE_KEY = PHILOX_PURPOSES.spatialWeightsTracesProbeKey.id;

/** Number of uint32 words of the per-frame trace parameters (`[seed]`). */
export const GPU_SPATIAL_WEIGHTS_TRACES_PARAMETER_LENGTH = 1;

/**
 * Per-frame settings of `GPUSpatialWeightsTraces` (and of the `traceParameters` of the spatial
 * maximum-likelihood and GM estimators), packed by {@link getGPUSpatialWeightsTracesParameterValues}.
 */
export type GPUSpatialWeightsTracesSettings = {
  /** Philox seed of the stochastic probes, an integer in `[0, 2^32)`. Defaults to 0. */
  seed?: number;
};

/**
 * Packs {@link GPUSpatialWeightsTracesSettings} into `GPU_SPATIAL_WEIGHTS_TRACES_PARAMETER_LENGTH`
 * uint32 words. Write them to the `parameters` view each frame; the seed is read on the GPU, so
 * changing it never rebuilds or recompiles the graph.
 */
export function getGPUSpatialWeightsTracesParameterValues(
  settings: GPUSpatialWeightsTracesSettings = {}
): Uint32Array {
  const seed = settings.seed ?? 0;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new Error('getGPUSpatialWeightsTracesParameterValues seed must be a uint32');
  }
  return Uint32Array.of(seed);
}

/** Trace estimation mode of `GPUSpatialWeightsTraces`. */
export type GPUSpatialWeightsTracesMode = 'exact' | 'stochastic';

/** CSR weights arrays as read back on the CPU. */
export type SpatialWeightsCSR = {
  offsets: ArrayLike<number>;
  neighbors: ArrayLike<number>;
  weights: ArrayLike<number>;
};

/**
 * Rademacher probe value (`+1` or `-1`) of probe `probe` at row `row`: the CPU mirror of the
 * WGSL probe stream, so a seeded stochastic run replays exactly. Bit `row & 3` selects word
 * `row & 3` of the Philox block with counter `(probe, row >> 2, 0, 'PROB')` and key `(seed, 'TRAC')`.
 */
export function getSpatialWeightsTracesProbeValue(
  seed: number,
  probe: number,
  row: number
): 1 | -1 {
  const block = getPhilox4x32(
    [probe, row >>> 2, 0, GPU_SPATIAL_WEIGHTS_TRACES_PROBE_STREAM],
    [seed, GPU_SPATIAL_WEIGHTS_TRACES_PROBE_KEY]
  );
  return (block[row & 3] & 1) === 1 ? -1 : 1;
}

/**
 * Truncated spatial log-determinant `ln|I - rho W| = -sum_{q=1}^{Q} t^q tr((W/s)^q) / q` with
 * `t = rho * s`. `powerTraces` are the traces of `W / s` and `infinityNorm` is `s` (default 1,
 * for traces of an unscaled `W`).
 *
 * The series converges only for `|t| < 1`; the omitted tail is bounded by
 * {@link getSpatialLogDeterminantTruncationBound}.
 */
export function getSpatialLogDeterminantFromTraces(
  rho: number,
  powerTraces: ArrayLike<number>,
  infinityNorm = 1,
  tailExtrapolation = false
): number {
  const t = rho * infinityNorm;
  let sum = 0;
  for (let q = powerTraces.length; q >= 1; q--) {
    sum = sum * t + powerTraces[q - 1] / q;
  }
  const truncated = -t * sum;
  return tailExtrapolation
    ? truncated + getSpatialSeriesLogDeterminantTail(t, powerTraces)
    : truncated;
}

/**
 * Conservative bound on the sampling error of {@link getSpatialLogDeterminantFromTraces} from the
 * per-trace standard errors of stochastic (Hutchinson) traces (`output.powerTraceStandardErrors`
 * of `GPUSpatialWeightsTraces`): `sum_q |t|^q standardError_q / q`, `t = rho * s`. The probes are
 * shared by all powers, so the traces' errors are correlated and the sum of absolute errors is the
 * right bound; it is not a confidence interval. Zero for exact traces.
 */
export function getSpatialLogDeterminantErrorBound(
  rho: number,
  standardErrors: ArrayLike<number>,
  infinityNorm = 1
): number {
  const t = Math.abs(rho * infinityNorm);
  let sum = 0;
  for (let q = standardErrors.length; q >= 1; q--) {
    sum = sum * t + standardErrors[q - 1] / q;
  }
  return t * sum;
}

/**
 * Truncated `tr((I - rho W)^-1) = n + sum_{q=1}^{Q} t^q tr((W/s)^q)` with `t = rho * s`, the
 * numerator of the average direct impact multiplier. `infinityNorm` is `s` (default 1).
 * Requires `|t| < 1`.
 */
export function getSpatialMultiplierTraceFromTraces(
  rho: number,
  powerTraces: ArrayLike<number>,
  rowCount: number,
  infinityNorm = 1
): number {
  const t = rho * infinityNorm;
  let sum = 0;
  for (let q = powerTraces.length; q >= 1; q--) {
    sum = sum * t + powerTraces[q - 1];
  }
  return rowCount + t * sum;
}

/**
 * Truncated `1'(I - rho W)^-1 1 = n + sum_{q=1}^{Q} t^q 1'(W/s)^q 1` with `t = rho * s`, the
 * numerator of the average total impact multiplier. `infinityNorm` is `s` (default 1).
 * Requires `|t| < 1`.
 */
export function getSpatialMultiplierTotalFromPowerSums(
  rho: number,
  powerSums: ArrayLike<number>,
  rowCount: number,
  infinityNorm = 1
): number {
  return getSpatialMultiplierTraceFromTraces(rho, powerSums, rowCount, infinityNorm);
}

/**
 * Upper bound of the absolute log-determinant truncation error after `maximumPower` terms,
 * `n |t|^(Q+1) / ((Q+1) (1 - |t|))` with `t = |rho| * scale`. Since `|tr((W/s)^q)| <= n`
 * (spectral radius of `W / s` at most 1), this is the geometric tail of the series. Pass
 * `spectralRadius = ||W||_inf` (the `infinityNorm` of the traces); it is 1 for a row-standardized
 * `W`. Returns `Infinity` when `t >= 1`.
 */
export function getSpatialLogDeterminantTruncationBound(
  rho: number,
  maximumPower: number,
  rowCount: number,
  spectralRadius = 1
): number {
  const scaled = Math.abs(rho) * spectralRadius;
  if (!(scaled < 1)) {
    return Infinity;
  }
  return (rowCount * scaled ** (maximumPower + 1)) / ((maximumPower + 1) * (1 - scaled));
}

/**
 * Upper bound of the absolute truncation error of {@link getSpatialMultiplierTraceFromTraces}
 * and of the total multiplier numerator, `n |t|^(Q+1) / (1 - |t|)`, `t = rho * infinityNorm`.
 * Pass the maximum absolute row sum `||W||_inf` (1 for row-standardized weights), or a larger
 * bound on that norm. Spectral radius alone does not bound total multipliers on directed weights:
 * their powers can have nonzero row sums even when every eigenvalue is zero.
 * Returns `Infinity` when `|t| >= 1`.
 */
export function getSpatialMultiplierTruncationBound(
  rho: number,
  maximumPower: number,
  rowCount: number,
  infinityNorm = 1
): number {
  const scaled = Math.abs(rho) * infinityNorm;
  if (!(scaled < 1)) {
    return Infinity;
  }
  return (rowCount * scaled ** (maximumPower + 1)) / (1 - scaled);
}

/** Average impacts of one predictor of a spatial lag model. */
export type SpatialLagImpacts = {direct: number; indirect: number; total: number};

/** @internal Relative tolerance for the indirect impact. */
export const SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE = 3e-6;

function averageSpatialLagImpact(beta: number, multiplier: number, rowCount: number): number {
  const product = beta * multiplier;
  if (!Number.isFinite(product) && Number.isFinite(beta) && Number.isFinite(multiplier)) {
    return beta * (multiplier / rowCount);
  }
  return product / rowCount;
}

/**
 * Float64 mirror of `GPUSpatialLagImpacts` for one coefficient: `direct = beta tr((I - rho W)^-1) / n`,
 * `total = beta 1'(I - rho W)^-1 1 / n`, `indirect = total - direct`, with the series truncated at
 * the supplied power terms. Near cancellation or overflow, use the independent series if its
 * float64 rounding bound certifies a more accurate result.
 */
export function getSpatialLagImpactsFromTraces(
  rho: number,
  beta: number,
  powerTraces: ArrayLike<number>,
  powerSums: ArrayLike<number>,
  rowCount: number,
  infinityNorm = 1
): SpatialLagImpacts {
  const direct = averageSpatialLagImpact(
    beta,
    getSpatialMultiplierTraceFromTraces(rho, powerTraces, rowCount, infinityNorm),
    rowCount
  );
  const total = averageSpatialLagImpact(
    beta,
    getSpatialMultiplierTotalFromPowerSums(rho, powerSums, rowCount, infinityNorm),
    rowCount
  );
  let indirect = total - direct;
  const scaledRho = rho * infinityNorm;
  if (
    scaledRho !== 0 &&
    beta !== 0 &&
    Number.isFinite(beta) &&
    (!Number.isFinite(indirect) ||
      Math.abs(indirect) * SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE <=
        2 * Number.EPSILON * Math.max(Math.abs(total), Math.abs(direct)))
  ) {
    let accumulator = 0;
    let magnitude = 0;
    let roundingMagnitude = 0;
    const ratio = Math.abs(scaledRho);
    // Each input contributes its own truncation length, as in the direct and total series.
    for (let power = Math.max(powerTraces.length, powerSums.length) - 1; power >= 0; power--) {
      const trace = power < powerTraces.length ? powerTraces[power] : 0;
      const sum = power < powerSums.length ? powerSums[power] : 0;
      const difference = sum - trace;
      accumulator = accumulator * scaledRho + difference;
      magnitude = magnitude * ratio + Math.abs(difference);
      roundingMagnitude = roundingMagnitude * ratio + magnitude;
    }
    // Each Horner step contributes the rounding of the product and sum, and the coefficient
    // difference. Its error is weighted by the remaining powers of |scaledRho|.
    const errorBound = Number.EPSILON * (4 * roundingMagnitude + 4 * magnitude);
    const recovered = averageSpatialLagImpact(beta, scaledRho * accumulator, rowCount);
    const relativeError = errorBound / Math.abs(accumulator) + 8 * Number.EPSILON;
    const relativeBudget = SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE /
      (1 + SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE);
    if (
      Number.isFinite(recovered) &&
      recovered !== 0 &&
      relativeError <= relativeBudget &&
      (!Number.isFinite(indirect) ||
        Math.abs(indirect - recovered) > (relativeBudget - relativeError) * Math.abs(recovered))
    ) {
      indirect = recovered;
    }
  }
  return {direct, indirect, total};
}

function getSeriesWGSL(
  functionName: string,
  maximumPower: number,
  bindingName: string,
  divideByPower: boolean,
  constantTerm: string,
  prefix: string,
  normExpression: string
): string {
  if (
    !Number.isInteger(maximumPower) ||
    maximumPower < 1 ||
    maximumPower > GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER
  ) {
    throw new Error(
      `${functionName} maximumPower must be an integer in [1, ${GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER}]`
    );
  }
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(bindingName)) {
    throw new Error(`${functionName} bindingName must be a WGSL identifier`);
  }
  const term = `${bindingName}[${bindingName}Offset + q - 1u]${divideByPower ? ' / f32(q)' : ''}`;
  return /* wgsl */ `
fn ${functionName}(rho: f32) -> f32 {
  // The stored powers are those of W / s, so the series runs in t = rho * s.
  let t = rho * (${normExpression});
  var accumulator = 0.0;
  for (var step = 0u; step < ${maximumPower}u; step++) {
    let q = ${maximumPower}u - step;
    accumulator = accumulator * t + ${term};
  }
  return ${prefix}t * accumulator${constantTerm};
}
`;
}

/**
 * WGSL defining `fn getSpatialLogDeterminant(rho: f32) -> f32`, the truncated series
 * `ln|I - rho W| = -sum_{q=1}^{Q} t^q c_q / q` with `t = rho * s`, `c_q = tr((W/s)^q)` read from the f32 storage
 * binding `bindingName` (its element offset is the `${bindingName}Offset` constant that
 * `createWGSLKernelNode` declares). `normExpression` is a WGSL expression for `s = ||W||_inf`
 * (the `infinityNorm` output of `GPUSpatialWeightsTraces`), default `'1.0'` for unscaled traces.
 * Evaluated by Horner's rule from the highest power down.
 *
 * Truncation error is below {@link getSpatialLogDeterminantTruncationBound} (about
 * `n |t|^(Q+1) / (Q+1)`); the series requires `|rho| * s < 1`, so callers must keep `rho` inside
 * that range. With `tailExtrapolation` the omitted tail is estimated by a geometric model
 * (`spatial-series-tail.ts`) and the module must include `getSpatialSeriesTailWGSL` once.
 */
export function getSpatialLogDeterminantWGSL(
  maximumPower: number,
  bindingName: string,
  normExpression = '1.0',
  tailExtrapolation = false
): string {
  const series = getSeriesWGSL(
    tailExtrapolation ? 'getSpatialLogDeterminantTruncated' : 'getSpatialLogDeterminant',
    maximumPower,
    bindingName,
    true,
    '',
    '-',
    normExpression
  );
  if (!tailExtrapolation) {
    return series;
  }
  // The module must also include getSpatialSeriesTailWGSL(maximumPower, bindingName) once.
  return `${series}
fn getSpatialLogDeterminant(rho: f32) -> f32 {
  return getSpatialLogDeterminantTruncated(rho) + getSeriesTailLogDeterminant(rho * (${normExpression}));
}
`;
}

/**
 * WGSL defining `fn getSpatialMultiplierTrace(rho: f32) -> f32`, the truncated
 * `tr((I - rho W)^-1) = n + sum_{q=1}^{Q} t^q c_q` with `t = rho * s`, `c_q = tr((W/s)^q)` read from
 * the f32 storage binding `bindingName` (offset constant `${bindingName}Offset`), by Horner's rule;
 * `normExpression` is a WGSL expression for `s` (default `'1.0'`).
 * `rowCount` is `n`. Truncation error is below {@link getSpatialMultiplierTruncationBound}; the
 * series requires `|rho| * s < 1`.
 */
export function getSpatialMultiplierTraceWGSL(
  maximumPower: number,
  bindingName: string,
  rowCount: number,
  normExpression = '1.0'
): string {
  return getSeriesWGSL(
    'getSpatialMultiplierTrace',
    maximumPower,
    bindingName,
    false,
    ` + f32(${rowCount}u)`,
    '',
    normExpression
  );
}

/**
 * WGSL defining `fn getSpatialMultiplierTotal(rho: f32) -> f32`, the truncated
 * `1'(I - rho W)^-1 1 = n + sum_{q=1}^{Q} t^q c_q` with `c_q = 1'(W/s)^q 1`, `t = rho * s` read from the f32 storage
 * binding `bindingName` (the `powerSums` output of `GPUSpatialWeightsTraces`).
 */
export function getSpatialMultiplierTotalWGSL(
  maximumPower: number,
  bindingName: string,
  rowCount: number,
  normExpression = '1.0'
): string {
  return getSeriesWGSL(
    'getSpatialMultiplierTotal',
    maximumPower,
    bindingName,
    false,
    ` + f32(${rowCount}u)`,
    '',
    normExpression
  );
}

/**
 * WGSL defining `fn getProbeValue(seed: u32, probe: u32, row: u32) -> f32`, the probe vectors of
 * `GPUSpatialWeightsTraces`: unit vectors `e_probe` in exact mode, Rademacher `+-1` entries from
 * Philox (counter `(probe, row >> 2, 0, PROBE_STREAM)`, key `(seed, PROBE_KEY)`, lane `row & 3`, low
 * bit) in stochastic mode. Shared by every probe pass that must draw the same probes (the
 * maximum-likelihood `tr(WA'WA)` pass); the CPU mirror is {@link getSpatialWeightsTracesProbeValue}.
 */
export function getSpatialWeightsTracesProbeWGSL(stochastic: boolean): string {
  if (!stochastic) {
    return /* wgsl */ `fn getProbeValue(seed: u32, probe: u32, row: u32) -> f32 {
  _ = seed;
  return select(0.0, 1.0, row == probe);
}`;
  }
  // The seed is a runtime argument (word 2 of the probe batch table), never WGSL text (rule 12).
  return /* wgsl */ `${PHILOX_WGSL}
fn getProbeValue(seed: u32, probe: u32, row: u32) -> f32 {
  let randomBlock = philox4x32(
    vec4<u32>(probe, row >> 2u, 0u, ${GPU_SPATIAL_WEIGHTS_TRACES_PROBE_STREAM}u),
    vec2<u32>(seed, ${GPU_SPATIAL_WEIGHTS_TRACES_PROBE_KEY}u)
  );
  let word = randomBlock[row & 3u];
  return select(1.0, -1.0, (word & 1u) == 1u);
}`;
}
