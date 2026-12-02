// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RepresentationErrorOracleSamples = Float32Array | Uint32Array | Int32Array;

export type RepresentationErrorOracleCalibration = {
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

export type RepresentationErrorOracleInput = {
  width: number;
  height: number;
  tileSize: number;
  reference: RepresentationErrorOracleSamples;
  reconstructed: RepresentationErrorOracleSamples;
  referenceCalibration?: RepresentationErrorOracleCalibration;
  reconstructedCalibration?: RepresentationErrorOracleCalibration;
  referenceValidity?: Uint32Array;
  reconstructedValidity?: Uint32Array;
  tolerance: number;
  dataRange: number;
};

type Samples = {
  errors: bigint[];
  bothNoData: number;
  referenceOnly: number;
  reconstructedOnly: number;
};

export type RepresentationErrorOracleRow = ReturnType<typeof summarizeSamples>;

// A float32 or native 32-bit integer multiplied by 2^149 is an exact JS binary64 integer.
const FLOAT32_UNITS = 2 ** 149;
const EXACT_UNIT = 2 ** -298;
const NORMAL_MINIMUM = 1n << 172n;
// Midpoint between float32 max and 2^128. An exact tie rounds to infinity.
const OVERFLOW_THRESHOLD = (1n << 426n) - (1n << 401n);

function decodeSample(
  value: number,
  source: RepresentationErrorOracleSamples,
  calibration: RepresentationErrorOracleCalibration | undefined
): bigint | undefined {
  const {scale = 1, offset = 0, noDataValue} = calibration ?? {};
  const sentinel = source instanceof Float32Array ? Math.fround(noDataValue ?? NaN) : noDataValue;
  if (!Number.isFinite(value) || value === sentinel) return undefined;
  const calibrated =
    BigInt(value * FLOAT32_UNITS) * BigInt(Math.fround(scale) * FLOAT32_UNITS) +
    BigInt(Math.fround(offset) * FLOAT32_UNITS) * BigInt(FLOAT32_UNITS);
  return absolute(calibrated) < OVERFLOW_THRESHOLD ? calibrated : undefined;
}

function absolute(value: bigint): bigint {
  return value < 0n ? -value : value;
}

/** Float64 error metrics, with exact comparison and correctly rounded float32 mean bias. */
export function computeRepresentationErrorOracle(input: RepresentationErrorOracleInput) {
  const {
    width,
    height,
    tileSize,
    reference,
    reconstructed,
    referenceValidity,
    reconstructedValidity
  } = input;
  const tileColumns = Math.ceil(width / tileSize);
  const tileRows = Math.ceil(height / tileSize);
  const tiles = Array.from({length: tileColumns * tileRows}, createSamples);
  const allSamples = createSamples();
  const tolerance = Math.fround(input.tolerance);
  const dataRange = Math.fround(input.dataRange);
  for (let cell = 0; cell < width * height; cell++) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    const tile = Math.floor(row / tileSize) * tileColumns + Math.floor(column / tileSize);
    const referenceValue =
      (referenceValidity?.[cell] ?? 1) === 0
        ? undefined
        : decodeSample(reference[cell], reference, input.referenceCalibration);
    const reconstructedValue =
      (reconstructedValidity?.[cell] ?? 1) === 0
        ? undefined
        : decodeSample(reconstructed[cell], reconstructed, input.reconstructedCalibration);
    for (const samples of [tiles[tile], allSamples]) {
      if (referenceValue !== undefined && reconstructedValue !== undefined) {
        samples.errors.push(reconstructedValue - referenceValue);
      } else if (referenceValue !== undefined) {
        samples.referenceOnly++;
      } else if (reconstructedValue !== undefined) {
        samples.reconstructedOnly++;
      } else {
        samples.bothNoData++;
      }
    }
  }
  const global = summarizeSamples(allSamples, tolerance, dataRange);
  return {
    tiles: tiles.map(tile => summarizeSamples(tile, tolerance, dataRange)),
    global,
    status: {
      validity: global.diagnostics[2],
      complete: global.complete,
      invalidCount: width * height - global.counts[0] + global.diagnostics[3]
    }
  };
}

function createSamples(): Samples {
  return {errors: [], bothNoData: 0, referenceOnly: 0, reconstructedOnly: 0};
}

function encodeMeanBias(sum: bigint, count: number): number {
  const magnitude = absolute(sum);
  const divisor = BigInt(count);
  const highestBit = (magnitude / divisor).toString(2).length - 1;
  // Exact sums count units of 2^-298. Choose the float32 unit for this exponent,
  // or the minimum subnormal unit (2^-149), before rounding the rational mean.
  const normal = highestBit >= 172;
  const roundingDivisor = divisor << BigInt(normal ? highestBit - 23 : 149);
  let significand = magnitude / roundingDivisor;
  const twiceRemainder = 2n * (magnitude % roundingDivisor);
  if (
    twiceRemainder > roundingDivisor ||
    (twiceRemainder === roundingDivisor && significand % 2n !== 0n)
  ) {
    significand++;
  }
  const exponentWord = normal ? (highestBit - 172) * 2 ** 23 : 0;
  return (sum < 0n ? 0x80000000 : 0) + exponentWord + Number(significand);
}

function summarizeSamples(samples: Samples, tolerance: number, dataRange: number) {
  const {errors, bothNoData, referenceOnly, reconstructedOnly} = samples;
  const toleranceValid = Number.isFinite(tolerance) && (tolerance === 0 || tolerance >= 2 ** -126);
  const exactTolerance = toleranceValid
    ? BigInt(tolerance * FLOAT32_UNITS) * BigInt(FLOAT32_UNITS)
    : 0n;
  const aboveTolerance = toleranceValid
    ? errors.filter(error => absolute(error) > exactTolerance).length
    : 0;
  const numericFailureCount = errors.filter(error => {
    const magnitude = absolute(error);
    return magnitude >= OVERFLOW_THRESHOLD || (magnitude !== 0n && magnitude < NORMAL_MINIMUM);
  }).length;
  const complete =
    toleranceValid &&
    Number.isFinite(dataRange) &&
    dataRange >= 2 ** -126 &&
    numericFailureCount === 0;
  const valid = complete && errors.length > 0;
  const counts = [errors.length, bothNoData, referenceOnly, reconstructedOnly];
  const metrics = [NaN, NaN, NaN, NaN];
  let meanBiasWord = 0x7fc00000;
  let infinite = false;
  if (valid) {
    const floatingErrors = errors.map(error => Number(error) * EXACT_UNIT);
    metrics[0] = floatingErrors.reduce((largest, error) => Math.max(largest, Math.abs(error)), 0);
    metrics[1] = Math.sqrt(
      floatingErrors.reduce((sum, error) => sum + error ** 2, 0) / errors.length
    );
    metrics[2] = 20 * Math.log10(dataRange / metrics[1]);
    meanBiasWord = encodeMeanBias(
      errors.reduce((sum, error) => sum + error, 0n),
      errors.length
    );
    metrics[3] = new Float32Array(Uint32Array.of(meanBiasWord).buffer)[0];
    infinite = metrics[0] === 0;
  }
  return {
    metrics,
    meanBiasWord,
    counts,
    diagnostics: [aboveTolerance, Number(infinite), Number(valid), numericFailureCount],
    complete: Number(complete)
  };
}

export function createMaskedErrorFixture(): RepresentationErrorOracleInput {
  return {
    width: 5,
    height: 3,
    tileSize: 2,
    tolerance: 2,
    dataRange: 20,
    reference: new Float32Array([10, 10, 10, 10, NaN, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]),
    reconstructed: new Float32Array([
      10,
      12,
      7,
      10,
      88,
      10,
      8,
      10,
      14,
      Infinity,
      11,
      11,
      10,
      10,
      10
    ]),
    referenceValidity: new Uint32Array([7, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]),
    reconstructedValidity: new Uint32Array([1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])
  };
}
