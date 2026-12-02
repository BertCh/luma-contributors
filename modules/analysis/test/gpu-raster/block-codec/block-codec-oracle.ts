// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const NODATA = 0x7fc00000;

function toBits(value: number): number {
  return new Uint32Array(new Float32Array([value]).buffer)[0];
}

function fromBits(word: number): number {
  return new Float32Array(new Uint32Array([word]).buffer)[0];
}

// Exact signed integer units of 2^-149, including normals and subnormals. The oracle keeps the
// whole range in BigInt and never approximates an aligned term with a sticky bit.
function exactUnits(bits: number): bigint {
  const exponent = (bits >>> 23) & 255;
  const fraction = BigInt(bits & 0x7fffff);
  const magnitude = exponent === 0 ? fraction : (0x800000n + fraction) << BigInt(exponent - 1);
  return bits >>> 31 === 0 ? magnitude : -magnitude;
}

/** Exact absolute distance of two encoded binary32 values in units of 2^-149. */
export function getBlockCodecOracleDistance(first: number, second: number): bigint {
  const difference = exactUnits(first) - exactUnits(second);
  return difference < 0n ? -difference : difference;
}

/** Independently rounds an exact weighted sum to a binary32 word. */
export function roundCodecOracle(
  first: number,
  second: number,
  firstWeight: number,
  secondWeight: number,
  divisor: number,
  roundOutward = false
): number {
  const exact = BigInt(firstWeight) * exactUnits(first) + BigInt(secondWeight) * exactUnits(second);
  return roundExactCodecUnits(exact, BigInt(divisor), roundOutward);
}

function roundExactCodecUnits(exact: bigint, denominator: bigint, roundOutward: boolean): number {
  const magnitude = exact < 0n ? -exact : exact;
  if (magnitude === 0n) return 0;
  const integer = magnitude / denominator;
  let shift = Math.max(0, integer.toString(2).length - 24);
  const scaledDenominator = denominator << BigInt(shift);
  let significand = magnitude / scaledDenominator;
  const remainder = magnitude % scaledDenominator;
  const twiceRemainder = 2n * remainder;
  const roundNearest =
    twiceRemainder > scaledDenominator ||
    (twiceRemainder === scaledDenominator && significand % 2n === 1n);
  if (roundOutward ? remainder !== 0n : roundNearest) significand++;
  if (significand === 0n) return 0;
  if (significand === 0x1000000n) {
    shift++;
    significand >>= 1n;
  }
  const sign = exact < 0n ? 0x80000000 : 0;
  if (shift > 253) return sign + 0x7f7fffff;
  const exponent = significand >= 0x800000n ? shift + 1 : 0;
  return sign + exponent * 0x800000 + Number(significand % 0x800000n);
}

function makePalette(minimum: number, maximum: number, sixLevels: boolean, refinement: number) {
  const lower =
    refinement === 1
      ? roundCodecOracle(minimum, roundCodecOracle(minimum, maximum, 7, 1, 8), 3, 1, 4)
      : minimum;
  const upper =
    refinement === 2
      ? roundCodecOracle(roundCodecOracle(minimum, maximum, 1, 7, 8), maximum, 1, 3, 4)
      : maximum;
  const steps = sixLevels ? 5 : 7;
  const palette = [lower, upper];
  for (let step = 1; step < steps; step++) {
    palette.push(roundCodecOracle(lower, upper, steps - step, step, steps));
  }
  if (sixLevels) palette.push(refinement === 2 ? maximum : minimum, NODATA);
  return palette;
}

export type BlockCodecOracleInput = {
  width: number;
  height: number;
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
};

export function encodeBlockCodecOracle(input: BlockCodecOracleInput, useRefinement = true) {
  const {width, height, values, validity, noDataValue} = input;
  const wordView = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const words: number[] = [];
  const maximumErrors: number[] = [];
  for (let tileTop = 0; tileTop < height; tileTop += 4) {
    for (let tileLeft = 0; tileLeft < width; tileLeft += 4) {
      const tile: (number | null | undefined)[] = [];
      for (let tileRow = 0; tileRow < 4; tileRow++) {
        for (let tileColumn = 0; tileColumn < 4; tileColumn++) {
          const row = tileTop + tileRow;
          const column = tileLeft + tileColumn;
          const cell = row * width + column;
          const value = values[cell];
          if (row >= height || column >= width) tile.push(undefined);
          else if (
            validity?.[cell] === 0 ||
            !Number.isFinite(value) ||
            value === Math.fround(noDataValue ?? NaN)
          ) {
            tile.push(null);
          } else {
            tile.push(value === 0 ? 0 : wordView[cell]);
          }
        }
      }
      const present = tile.filter(word => typeof word === 'number').map(fromBits);
      const minimum = toBits(present.length ? Math.min(...present) : 0);
      const maximum = toBits(present.length ? Math.max(...present) : 0);
      const sixLevels = tile.includes(null);
      const candidates = (useRefinement ? [0, 1, 2] : [0]).map(refinement => {
        const palette = makePalette(minimum, maximum, sixLevels, refinement);
        let maximumError = 0n;
        let packed = 0n;
        for (const [slot, word] of tile.entries()) {
          let code = sixLevels ? 7 : 0;
          if (typeof word === 'number') {
            const errors = palette
              .slice(0, sixLevels ? 7 : 8)
              .map(level => getBlockCodecOracleDistance(word, level));
            const error = errors.reduce((first, second) => (first <= second ? first : second));
            code = errors.indexOf(error);
            if (error > maximumError) maximumError = error;
          }
          packed += BigInt(code) << BigInt(slot * 3);
        }
        return {packed, maximumError, refinement};
      });
      const best = candidates.reduce((first, second) =>
        first.maximumError <= second.maximumError ? first : second
      );
      const header = (sixLevels ? 1 << 16 : 0) | (best.refinement << 17);
      words.push(
        minimum,
        maximum,
        Number(best.packed & 0xffffffffn),
        Number(best.packed >> 32n) | header
      );
      maximumErrors.push(roundExactCodecUnits(best.maximumError, 1n, true));
    }
  }
  return {words, maximumErrors};
}

export function decodeBlockCodecOracle(words: readonly number[], width: number, height: number) {
  const rasterBits: number[] = [];
  const validity: number[] = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const blockBase = 4 * (Math.floor(row / 4) * Math.ceil(width / 4) + Math.floor(column / 4));
      const [minimum, maximum, low, high] = words.slice(blockBase, blockBase + 4);
      const sixLevels = Boolean(high & (1 << 16));
      const packed = (BigInt(high & 0xffff) << 32n) + BigInt(low);
      const slot = (row % 4) * 4 + (column % 4);
      const code = Number((packed >> BigInt(3 * slot)) & 7n);
      rasterBits.push(makePalette(minimum, maximum, sixLevels, (high >>> 17) & 3)[code]);
      validity.push(sixLevels && code === 7 ? 0 : 1);
    }
  }
  return {rasterBits, validity, values: rasterBits.map(fromBits)};
}

/** Distinct neighboring blocks, a partial width/height, and signed/very small/very large values. */
export function makeBlockCodecFixture(): BlockCodecOracleInput {
  const width = 13;
  const height = 5;
  const values = new Float32Array(width * height);
  const validity = new Uint32Array(values.length).fill(9);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const slot = (row % 4) * 4 + (column % 4);
      const blockColumn = Math.floor(column / 4);
      values[row * width + column] =
        row === 4 ? column / 3 - 2 : [2 * ((slot + 5) % 8), slot - 12, NaN, 13][blockColumn];
    }
  }
  validity[4] = 0;
  values[5] = -9999;
  values[6] = Infinity;
  values[7] = -Infinity;
  values[12] = fromBits(0xff7fffff);
  values[25] = fromBits(0x7f7fffff);
  values[38] = fromBits(0x00000001);
  values[51] = fromBits(0x80000001);
  values[52] = -0;
  return {width, height, values, validity, noDataValue: -9999};
}
