// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {decodeWave, encodeWave} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

function expectChunkName(view: DataView, offset: number, name: string): void {
  for (let index = 0; index < name.length; index++) {
    expect(view.getUint8(offset + index)).toBe(name.charCodeAt(index));
  }
}

function writeChunkName(view: DataView, offset: number, name: string): void {
  for (let index = 0; index < name.length; index++) {
    view.setUint8(offset + index, name.charCodeAt(index));
  }
}

function createWaveFixture(
  formatTag: number,
  bitsPerSample: number,
  sampleBytes: number[],
  extensibleSubtype?: number,
  validBits = bitsPerSample
): Uint8Array {
  // Include an odd-sized unknown chunk and expose the file through a nonzero byteOffset.
  const formatSize = extensibleSubtype === undefined ? 16 : 40;
  const formatOffset = 30;
  const dataOffset = formatOffset + formatSize + 8;
  const byteLength = dataOffset + sampleBytes.length + (sampleBytes.length % 2);
  const bytes = new Uint8Array(byteLength + 13).subarray(7, byteLength + 7);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  writeChunkName(view, 0, 'RIFF');
  view.setUint32(4, byteLength - 8, true);
  writeChunkName(view, 8, 'WAVE');
  writeChunkName(view, 12, 'JUNK');
  view.setUint32(16, 1, true);
  view.setUint8(20, 0xd7);
  writeChunkName(view, 22, 'fmt ');
  view.setUint32(26, formatSize, true);
  view.setUint16(formatOffset, formatTag, true);
  view.setUint16(formatOffset + 2, 1, true);
  view.setUint32(formatOffset + 4, 32000, true);
  view.setUint32(formatOffset + 8, (32000 * bitsPerSample) / 8, true);
  view.setUint16(formatOffset + 12, bitsPerSample / 8, true);
  view.setUint16(formatOffset + 14, bitsPerSample, true);
  if (extensibleSubtype !== undefined) {
    view.setUint16(formatOffset + 16, 22, true);
    view.setUint16(formatOffset + 18, validBits, true);
    view.setUint32(formatOffset + 20, 4, true);
    view.setUint32(formatOffset + 24, extensibleSubtype, true);
    bytes.set([0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71], formatOffset + 28);
  }
  writeChunkName(view, dataOffset - 8, 'data');
  view.setUint32(dataOffset - 4, sampleBytes.length, true);
  bytes.set(sampleBytes, dataOffset);
  return bytes;
}

describe('WAVE encoding', () => {
  test('writes a stereo PCM16 RIFF header and signed little-endian interleaved audio', () => {
    const channels = [Float32Array.of(0, -1, 0.1274), Float32Array.of(1, 0.5, -0.81)];
    const bytes = encodeWave(channels, 48000);
    const view = new DataView(bytes.buffer);
    expectChunkName(view, 0, 'RIFF');
    expect(view.getUint32(4, true)).toBe(bytes.length - 8);
    expectChunkName(view, 8, 'WAVE');
    expectChunkName(view, 12, 'fmt ');
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(2);
    expect(view.getUint32(24, true)).toBe(48000);
    expect(view.getUint32(28, true)).toBe(192000);
    expect(view.getUint16(32, true)).toBe(4);
    expect(view.getUint16(34, true)).toBe(16);
    expectChunkName(view, 36, 'data');
    expect(view.getUint32(40, true)).toBe(12);
    expect(Array.from(bytes.subarray(44, 52))).toEqual([0, 0, 255, 127, 1, 128, 0, 64]);

    const decoded = decodeWave(bytes);
    expect(decoded.sampleRate).toBe(48000);
    expect(decoded.channels).toHaveLength(2);
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex++) {
      for (let frameIndex = 0; frameIndex < channels[channelIndex].length; frameIndex++) {
        expect(
          Math.abs(decoded.channels[channelIndex][frameIndex] - channels[channelIndex][frameIndex])
        ).toBeLessThanOrEqual(1 / 32767);
      }
    }
  });

  test('writes the float32 format extension and fact frame count, preserving samples exactly', () => {
    const channels = [Float32Array.of(0.13, -0, 1.7), Float32Array.of(-1.9, 0.25, 0.001)];
    const bytes = encodeWave(channels, 44100, 'float32');
    const view = new DataView(bytes.buffer);
    expect(view.getUint32(4, true)).toBe(bytes.length - 8);
    expectChunkName(view, 12, 'fmt ');
    expect(view.getUint32(16, true)).toBe(18);
    expect(view.getUint16(20, true)).toBe(3);
    expect(view.getUint16(34, true)).toBe(32);
    expect(view.getUint16(36, true)).toBe(0);
    expectChunkName(view, 38, 'fact');
    expect(view.getUint32(42, true)).toBe(4);
    expect(view.getUint32(46, true)).toBe(3);
    expectChunkName(view, 50, 'data');
    expect(view.getUint32(54, true)).toBe(24);
    expect(view.getFloat32(62, true)).toBe(channels[1][0]);
    expect(decodeWave(bytes)).toEqual({sampleRate: 44100, channels});
  });

  test('clips PCM16 input and validates channel lengths and sample rates', () => {
    const bytes = encodeWave([Float32Array.of(-3, 2.5)], 48000);
    const view = new DataView(bytes.buffer);
    expect(view.getInt16(44, true)).toBe(-32767);
    expect(view.getInt16(46, true)).toBe(32767);
    expect(Array.from(decodeWave(bytes).channels[0])).toEqual([-1, 1]);
    expect(() => encodeWave([], 48000)).toThrow(RangeError);
    expect(() => encodeWave([new Float32Array(2), new Float32Array(1)], 48000)).toThrow(RangeError);
    expect(() => encodeWave([new Float32Array(1)], 0)).toThrow(RangeError);
    expect(() => encodeWave([new Float32Array(1)], 44100.5)).toThrow(RangeError);
  });
});

describe('WAVE decoding', () => {
  test.each([
    {bits: 8, bytes: [0, 96, 128, 192, 255], expected: [-1, -0.25, 0, 0.5, 127 / 128]},
    {bits: 24, bytes: [0, 0, 0x80, 0, 0, 0xe0, 0, 0, 0x40], expected: [-1, -0.25, 0.5]},
    {bits: 32, bytes: [0, 0, 0, 0x80, 0, 0, 0, 0xe0, 0, 0, 0, 0x40], expected: [-1, -0.25, 0.5]}
  ])('reads $bits-bit integer PCM and honors RIFF alignment padding', ({bits, bytes, expected}) => {
    const decoded = decodeWave(createWaveFixture(1, bits, bytes));
    expect(decoded.sampleRate).toBe(32000);
    expect(Array.from(decoded.channels[0])).toEqual(expected);
  });

  test('reads PCM and float extensible subtypes and left-aligned valid PCM bits', () => {
    const pcm = createWaveFixture(0xfffe, 32, [0, 0, 0, 0xe0, 0, 0, 0, 0x40], 1, 24);
    expect(Array.from(decodeWave(pcm).channels[0])).toEqual([-0.25, 0.5]);
    const float = createWaveFixture(0xfffe, 32, [0, 0, 0, 0xbf, 0, 0, 0xc0, 0x3f], 3);
    expect(Array.from(decodeWave(float).channels[0])).toEqual([-0.5, 1.5]);
    expect(() => decodeWave(float.subarray(0, float.length - 1))).toThrow(RangeError);
    float[30 + 36] = 0xff;
    expect(() => decodeWave(float)).toThrow(/subformat GUID/);
  });
});
