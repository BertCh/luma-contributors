// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {describe, expect, it} from 'vitest';
import {preflightPerceptionWeights, type PerceptionModelWeightPlan} from './index';

const LIMITS = {maxBufferSize: 64, maxStorageBufferBindingSize: 32};
const MODELS: readonly PerceptionModelWeightPlan[] = [
  {id: 'depth', buffers: [{byteLength: 64, maximumBindingBytes: 32}, {byteLength: 24}]},
  {id: 'mask', buffers: [{byteLength: 16}]}
];

describe('preflightPerceptionWeights', () => {
  it('counts the whole chain, including a shared backing buffer with smaller bindings', () => {
    // The depth model owns 64 + 24 bytes and the mask model owns 16. None exceed 64 alone.
    expect(preflightPerceptionWeights(MODELS, LIMITS, 104)).toEqual({
      residentWeightBytes: 104,
      bufferCount: 3,
      largestBufferBytes: 64,
      largestStorageBindingBytes: 32
    });
    expect(preflightPerceptionWeights([], LIMITS, 0)).toEqual({
      residentWeightBytes: 0,
      bufferCount: 0,
      largestBufferBytes: 0,
      largestStorageBindingBytes: 0
    });
  });

  it('checks allocation, binding and aggregate residency independently', () => {
    expect(() => preflightPerceptionWeights(MODELS, {...LIMITS, maxBufferSize: 63})).toThrow(
      /perception-weight-preflight depth\.buffers\[0\]\.byteLength must be at most maxBufferSize \(63\)/
    );
    expect(() =>
      preflightPerceptionWeights(MODELS, {...LIMITS, maxStorageBufferBindingSize: 31})
    ).toThrow(/maximumBindingBytes must be at most maxStorageBufferBindingSize \(31\)/);
    expect(() => preflightPerceptionWeights(MODELS, LIMITS, 103)).toThrow(
      /residentWeightBytes must be at most maximumResidentBytes \(103\)/
    );
    expect(() =>
      preflightPerceptionWeights([{id: 'full', buffers: [{byteLength: 36}]}], LIMITS)
    ).toThrow(/maximumBindingBytes must be at most maxStorageBufferBindingSize \(32\)/);
  });

  it('requires aligned physical allocations and storage bindings', () => {
    expect(() =>
      preflightPerceptionWeights(
        [{id: 'depth', buffers: [{byteLength: 8, maximumBindingBytes: 6}]}],
        LIMITS
      )
    ).toThrow(
      /perception-weight-preflight depth\.buffers\[0\]\.maximumBindingBytes must be a multiple of 4 bytes/
    );
    expect(() =>
      preflightPerceptionWeights(
        [{id: 'depth', buffers: [{byteLength: 5, maximumBindingBytes: 4}]}],
        LIMITS,
        5
      )
    ).toThrow(
      /perception-weight-preflight depth\.buffers\[0\]\.byteLength must be a multiple of 4 bytes/
    );
  });

  it('refuses impossible bindings, invalid sizes and duplicate models', () => {
    expect(() =>
      preflightPerceptionWeights(
        [{id: 'depth', buffers: [{byteLength: 8, maximumBindingBytes: 12}]}],
        LIMITS
      )
    ).toThrow(/maximumBindingBytes must be an integer in \[1, 8\]/);
    expect(() =>
      preflightPerceptionWeights([{id: 'depth', buffers: [{byteLength: 2.5}]}], LIMITS)
    ).toThrow(/depth\.buffers\[0\]\.byteLength must be an integer/);
    expect(() => preflightPerceptionWeights([{id: 'depth', buffers: []}], LIMITS)).toThrow(
      /depth\.buffers must contain at least one buffer/
    );
    expect(() => preflightPerceptionWeights([...MODELS, MODELS[0]], LIMITS)).toThrow(
      /models\[2\]\.id must be nonempty and unique/
    );
    expect(() => preflightPerceptionWeights(MODELS, {...LIMITS, maxBufferSize: NaN})).toThrow(
      /maxBufferSize must be an integer/
    );
    expect(() =>
      preflightPerceptionWeights(MODELS, {...LIMITS, maxStorageBufferBindingSize: 0})
    ).toThrow(/maxStorageBufferBindingSize must be an integer/);
    expect(() => preflightPerceptionWeights(MODELS, LIMITS, Infinity)).toThrow(
      /maximumResidentBytes must be an integer/
    );
  });

  it('refuses an aggregate that no longer has a safe integral byte count', () => {
    const limits = {maxBufferSize: Number.MAX_SAFE_INTEGER, maxStorageBufferBindingSize: 32};
    // This aligned allocation fits on its own. The second allocation makes the total 2 ** 53.
    const largestAlignedByteLength = Number.MAX_SAFE_INTEGER - 3;
    expect(() =>
      preflightPerceptionWeights(
        [
          {
            id: 'large',
            buffers: [{byteLength: largestAlignedByteLength, maximumBindingBytes: 4}]
          },
          {id: 'small', buffers: [{byteLength: 4}]}
        ],
        limits
      )
    ).toThrow(/residentWeightBytes must be an integer in \[0, 9007199254740991\]/);
  });
});
