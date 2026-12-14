// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type InstrumentModalSystemOptions,
  type InstrumentParameters,
  resolveInstrumentModalOptions,
  resolveInstrumentParameters
} from './instrument-geometry-types';

const FORMAT_VERSION = 1;

/** Hashes resolved instrument dimensions and materials in SI units, plus the modal basis
 * sizes and frequency cutoff in Hz. The returned versioned key is suitable for local caches. */
export function computeInstrumentCacheKey(
  parameters: InstrumentParameters,
  options?: InstrumentModalSystemOptions
): string {
  const canonical = JSON.stringify(
    {
      geometry: resolveInstrumentParameters(parameters),
      modes: resolveInstrumentModalOptions(parameters.kind, options)
    },
    (_name, value: unknown) => {
      if (typeof value === 'number' && !Number.isFinite(value)) {
        throw new RangeError('Instrument cache parameters must be finite.');
      }
      if (value && typeof value === 'object') {
        return Object.fromEntries(
          Object.entries(value).sort(([first], [second]) =>
            first < second ? -1 : Number(first > second)
          )
        );
      }
      return value;
    }
  );
  // FNV-1a plus MurmurHash3 (x86/32) on UTF-16 little-endian code units. Using the
  // code units directly preserves even unpaired surrogate values in material names.
  let fnv = 0x811c9dc5;
  let murmur = 0;
  for (let index = 0; index < canonical.length; index += 2) {
    const low = canonical.charCodeAt(index);
    fnv = Math.imul(fnv ^ (low & 0xff), 0x01000193);
    fnv = Math.imul(fnv ^ (low >>> 8), 0x01000193);
    const hasHigh = index + 1 < canonical.length;
    const high = hasHigh ? canonical.charCodeAt(index + 1) : 0;
    if (hasHigh) {
      fnv = Math.imul(fnv ^ (high & 0xff), 0x01000193);
      fnv = Math.imul(fnv ^ (high >>> 8), 0x01000193);
    }

    let block = Math.imul(low | (high << 16), 0xcc9e2d51);
    block = Math.imul((block << 15) | (block >>> 17), 0x1b873593);
    murmur ^= block;
    if (hasHigh) {
      murmur = (Math.imul((murmur << 13) | (murmur >>> 19), 5) + 0xe6546b64) | 0;
    }
  }
  murmur ^= 2 * canonical.length;
  murmur = Math.imul(murmur ^ (murmur >>> 16), 0x85ebca6b);
  murmur = Math.imul(murmur ^ (murmur >>> 13), 0xc2b2ae35);
  murmur ^= murmur >>> 16;
  const digest = [fnv, murmur].map(value => (value >>> 0).toString(16).padStart(8, '0')).join('');
  return `${parameters.kind}-v${FORMAT_VERSION}-${digest}`;
}
