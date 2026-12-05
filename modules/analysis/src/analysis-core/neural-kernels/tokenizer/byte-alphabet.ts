// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

function createByteAlphabet(): readonly string[] {
  let nextCodePoint = 0x100;
  return Object.freeze(
    Array.from({length: 256}, (_, byte) => {
      const preservesByte =
        (byte >= 0x21 && byte <= 0x7e) || (byte >= 0xa1 && byte <= 0xac) || byte >= 0xae;
      return String.fromCharCode(preservesByte ? byte : nextCodePoint++);
    })
  );
}

/**
 * Reversible GPT-2 and CLIP byte alphabet. Bytes outside the preserved ranges, including 0xAD,
 * receive consecutive code points starting at U+0100.
 */
export const BYTE_ALPHABET = createByteAlphabet();
