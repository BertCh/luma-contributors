// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Independent bit-by-bit integer oracle. Raw nodata is compared before signed normalization. */
export function decodeQualityMaskOnCPU(
  values: ArrayLike<number>,
  sourceValidity: ArrayLike<number> | undefined,
  noDataValue: number | undefined,
  requiredBits: number,
  rejectedBits: number
): {mask: number[]; validity: number[]; invalidInput: number} {
  const requiredPlaces: number[] = [];
  const rejectedPlaces: number[] = [];
  function hasBit(word: number, place: number): boolean {
    return Math.floor(word / place) % 2 === 1;
  }

  for (let bit = 0; bit < 32; bit++) {
    const place = 2 ** bit;
    if (hasBit(requiredBits, place)) requiredPlaces.push(place);
    if (hasBit(rejectedBits, place)) rejectedPlaces.push(place);
  }
  const validity = Array.from(values, (value, index) =>
    Number(value !== noDataValue && (sourceValidity?.[index] ?? 1) !== 0)
  );
  const mask = Array.from(values, (value, index) => {
    const word = value < 0 ? value + 2 ** 32 : value;
    return Number(
      validity[index] !== 0 &&
        requiredPlaces.every(place => hasBit(word, place)) &&
        rejectedPlaces.every(place => !hasBit(word, place))
    );
  });
  const invalidInput = Number(requiredPlaces.some(place => rejectedPlaces.includes(place)));
  return {mask, validity, invalidInput};
}

/** Every four-bit word, first present and then missing, followed by exact 32-bit probes. */
export function makeQualityMaskScene() {
  const smallWords = Array.from({length: 16}, (_, index) => index);
  const values = Uint32Array.of(
    ...smallWords,
    ...smallWords,
    0x80000000,
    0x80000001,
    0x80000005,
    0x80000007,
    0x8000000d,
    0xffffffff,
    0x01000001,
    0x01000000
  );
  const validity = new Uint32Array(values.length).fill(17);
  validity.fill(0, 16, 32);
  return {width: 5, height: 8, values, validity, noDataWord: 0x80000000};
}
