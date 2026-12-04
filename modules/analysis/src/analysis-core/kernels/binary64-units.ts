// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const BINARY64_BITS = new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT));

/** Returns the exact signed coefficient of 2^-1074 for a finite binary64 value. @internal */
export function getBinary64Units(value: number): bigint {
  BINARY64_BITS.setFloat64(0, value);
  const bits = BINARY64_BITS.getBigUint64(0);
  const exponent = (bits >> 52n) & 0x7ffn;
  const fraction = bits & 0xfffffffffffffn;
  const magnitude = exponent === 0n ? fraction : (fraction | (1n << 52n)) << (exponent - 1n);
  return bits >> 63n ? -magnitude : magnitude;
}
