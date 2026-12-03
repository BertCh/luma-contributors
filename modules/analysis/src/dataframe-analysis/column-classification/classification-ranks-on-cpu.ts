// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const probabilityValue = new Float32Array(1);
const probabilityWord = new Uint32Array(probabilityValue.buffer);

/** Form the product as an integer fraction before choosing either adjacent row. */
function multiplyPackedProbability(count: number, probability: number) {
  probabilityValue[0] = probability;
  const magnitude = probabilityWord[0] & 0x7fffffff;
  const exponent = magnitude >>> 23;
  const significand = (magnitude & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  return {
    dividend: BigInt(count) * BigInt(significand),
    divisor: 1n << BigInt(150 - Math.max(exponent, 1))
  };
}

/** Exact rank for one clamped, packed endpoint of a nonempty rational-route filter. @internal */
export function getExactPercentileFilterRankOnCPU(
  count: number,
  probability: number,
  upper: boolean
) {
  const {dividend, divisor} = multiplyPackedProbability(count, probability);
  const rank = upper ? (dividend + divisor - 1n) / divisor - 1n : dividend / divisor;
  return Math.min(count - 1, Math.max(0, Number(rank)));
}

/** Select the GPU route's exact neighboring ranks and interpolate the edge in float64. @internal */
export function getExactQuantileClassEdgeOnCPU(
  sorted: ArrayLike<number>,
  edge: number,
  classCount: number,
  probability: number
): number {
  if (!(probability >= 0 && probability <= 1)) return NaN;
  const last = sorted.length - 1;
  const {dividend, divisor} =
    probability === Math.fround(edge / classCount)
      ? {dividend: BigInt(last) * BigInt(edge), divisor: BigInt(classCount)}
      : multiplyPackedProbability(last, probability);
  const lower = Number(dividend / divisor);
  const fraction = Number(dividend % divisor) / Number(divisor);
  const first = sorted[lower];
  return first + (sorted[Math.min(lower + 1, last)] - first) * fraction;
}
