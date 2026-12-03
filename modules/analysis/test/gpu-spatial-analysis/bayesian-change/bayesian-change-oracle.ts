// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const FLOAT32_FRACTION_SCALE = 2 ** 149;

function isProbability(value: number): boolean {
  return Number.isFinite(value) && value >= 0 && value <= 1;
}

/** Round a ratio in [0, 1] directly to binary32, with ties to even. */
function roundPosterior(numerator: bigint, denominator: bigint): number {
  if (numerator === 0n) return 0;
  if (numerator === denominator) return 1;
  // Subnormal float32 values are spaced 2^-149 apart. A normal ratio with exponent
  // floor(log2(ratio)) has spacing 2^(exponent - 23).
  let fractionBits = 149;
  if (numerator << 126n >= denominator) {
    const exponentEstimate = numerator.toString(2).length - denominator.toString(2).length;
    const exponent =
      numerator << BigInt(-exponentEstimate) < denominator
        ? exponentEstimate - 1
        : exponentEstimate;
    fractionBits = 23 - exponent;
  }
  const scaledNumerator = numerator << BigInt(fractionBits);
  const significand = scaledNumerator / denominator;
  const twiceRemainder = 2n * (scaledNumerator % denominator);
  const roundUp =
    twiceRemainder > denominator || (twiceRemainder === denominator && (significand & 1n) !== 0n);
  return Number(significand + (roundUp ? 1n : 0n)) * 2 ** -fractionBits;
}

/**
 * Independent product-form Bayes reference. Every nonnegative float32 up to one is an integer
 * times 2^-149. Multiply the integer numerators without underflow and cancel the common
 * denominator when normalizing each prefix.
 */
export function computeBayesianChangeOracle(
  priors: Float32Array,
  likelihoods: Float32Array,
  epochCount: number,
  mask?: Uint32Array
) {
  const objectCount = priors.length / 3;
  const rowCount = objectCount * epochCount;
  const posterior = new Float32Array(4 * rowCount).fill(NaN);
  const validity = new Uint32Array(rowCount);
  let invalidCount = 0;
  for (let object = 0; object < objectCount; object++) {
    const prior = priors.subarray(3 * object, 3 * object + 3);
    if (!prior.every(isProbability)) {
      invalidCount += epochCount;
      continue;
    }
    const masses = Array.from(prior, value => BigInt(value * FLOAT32_FRACTION_SCALE));
    for (let epoch = 0; epoch < epochCount; epoch++) {
      const row = object * epochCount + epoch;
      if (mask?.[row] !== 0) {
        const observation = likelihoods.subarray(3 * row, 3 * row + 3);
        if (!observation.every(isProbability)) {
          invalidCount++;
          continue;
        }
        for (let category = 0; category < 3; category++) {
          masses[category] *= BigInt(observation[category] * FLOAT32_FRACTION_SCALE);
        }
      }
      const changeMass = masses[1] + masses[2];
      const total = masses[0] + changeMass;
      if (total === 0n) {
        invalidCount++;
        continue;
      }
      posterior.set(
        [...masses, changeMass].map(mass => roundPosterior(mass, total)),
        4 * row
      );
      validity[row] = 1;
    }
  }
  return {
    posterior,
    validity,
    invalidCount,
    complete: Number(invalidCount === 0),
    approximation: Number(rowCount > 0)
  };
}
