// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {AudioBufferData, WaveSampleFormat} from './audio-buffer-types';

const PCM_FORMAT = 1;
const FLOAT_FORMAT = 3;
const EXTENSIBLE_FORMAT = 0xfffe;
const MAXIMUM_RIFF_SIZE = 0xffffffff;

function writeChunkName(view: DataView, offset: number, name: string): void {
  for (let byteIndex = 0; byteIndex < 4; byteIndex++) {
    view.setUint8(offset + byteIndex, name.charCodeAt(byteIndex));
  }
}

function readChunkName(view: DataView, offset: number): string {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3)
  );
}

/**
 * Encodes planar PCM amplitudes as interleaved, little-endian RIFF/WAVE bytes at a rate in Hz.
 * PCM16 clips to ±1 and scales by 32767. Float32 preserves samples and includes a fact chunk.
 */
export function encodeWave(
  channels: readonly Float32Array[],
  sampleRate: number,
  format: WaveSampleFormat = 'pcm16'
): Uint8Array {
  if (channels.length === 0) {
    throw new RangeError('WAVE requires at least one audio channel.');
  }
  const frameCount = channels[0].length;
  for (const channel of channels) {
    if (channel.length !== frameCount) {
      throw new RangeError('WAVE channels must have the same number of sample frames.');
    }
  }
  const isFloat = format === 'float32';
  const bytesPerSample = isFloat ? 4 : 2;
  const blockAlign = bytesPerSample * channels.length;
  const byteRate = sampleRate * blockAlign;
  if (!Number.isInteger(sampleRate) || sampleRate <= 0 || byteRate > MAXIMUM_RIFF_SIZE) {
    throw new RangeError('WAVE sample rate must be a positive integer with a 32-bit byte rate.');
  }
  if (blockAlign > 0xffff) {
    throw new RangeError('WAVE channel count exceeds the 16-bit block alignment field.');
  }
  const dataOffset = isFloat ? 58 : 44;
  const dataSize = frameCount * blockAlign;
  const riffSize = dataOffset + dataSize - 8;
  if (riffSize > MAXIMUM_RIFF_SIZE) {
    throw new RangeError('WAVE data exceeds the 32-bit RIFF size field.');
  }
  const bytes = new Uint8Array(dataOffset + dataSize);
  const view = new DataView(bytes.buffer);
  writeChunkName(view, 0, 'RIFF');
  view.setUint32(4, riffSize, true);
  writeChunkName(view, 8, 'WAVE');
  writeChunkName(view, 12, 'fmt ');
  view.setUint32(16, isFloat ? 18 : 16, true);
  view.setUint16(20, isFloat ? FLOAT_FORMAT : PCM_FORMAT, true);
  view.setUint16(22, channels.length, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bytesPerSample * 8, true);
  if (isFloat) {
    view.setUint16(36, 0, true);
    writeChunkName(view, 38, 'fact');
    view.setUint32(42, 4, true);
    view.setUint32(46, frameCount, true);
  }
  writeChunkName(view, dataOffset - 8, 'data');
  view.setUint32(dataOffset - 4, dataSize, true);
  let offset = dataOffset;
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex++) {
      const sample = channels[channelIndex][frameIndex];
      if (isFloat) {
        view.setFloat32(offset, sample, true);
      } else {
        view.setInt16(offset, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true);
      }
      offset += bytesPerSample;
    }
  }
  return bytes;
}

function readExtensibleFormat(view: DataView, offset: number, size: number): number {
  if (
    size < 40 ||
    view.getUint16(offset + 16, true) < 22 ||
    view.getUint16(offset + 16, true) + 18 > size
  ) {
    throw new RangeError('WAVE extensible format chunk is incomplete.');
  }
  // The base GUID is xxxxxxxx-0000-0010-8000-00aa00389b71, where xxxxxxxx is the subtype.
  if (
    view.getUint32(offset + 28, true) !== 0x00100000 ||
    view.getUint32(offset + 32, true) !== 0xaa000080 ||
    view.getUint32(offset + 36, true) !== 0x719b3800
  ) {
    throw new RangeError('Unsupported WAVE extensible subformat GUID.');
  }
  return view.getUint32(offset + 24, true);
}

function readIntegerSample(view: DataView, offset: number, bytesPerSample: number): number {
  switch (bytesPerSample) {
    case 1:
      return view.getUint8(offset) - 128;
    case 2:
      return view.getInt16(offset, true);
    case 3:
      return view.getUint16(offset, true) + view.getInt8(offset + 2) * 65536;
    default:
      return view.getInt32(offset, true);
  }
}

/**
 * Decodes RIFF/WAVE PCM8/16/24/32 and IEEE float32 to planar PCM amplitudes and a sample rate in Hz.
 * PCM8 is unsigned, wider PCM is signed, and PCM16 maps both −32768 and −32767 to −1.
 */
export function decodeWave(bytes: Uint8Array): AudioBufferData {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    view.byteLength < 12 ||
    readChunkName(view, 0) !== 'RIFF' ||
    readChunkName(view, 8) !== 'WAVE'
  ) {
    throw new RangeError('Expected a little-endian RIFF/WAVE header.');
  }
  const riffEnd = view.getUint32(4, true) + 8;
  if (riffEnd < 12 || riffEnd > view.byteLength) {
    throw new RangeError('WAVE RIFF size lies outside the supplied bytes.');
  }
  let formatOffset = 0;
  let formatSize = 0;
  let dataOffset = 0;
  let dataSize = 0;
  for (let offset = 12; offset < riffEnd; ) {
    if (offset + 8 > riffEnd) {
      throw new RangeError('WAVE chunk header is truncated.');
    }
    const name = readChunkName(view, offset);
    const size = view.getUint32(offset + 4, true);
    const bodyOffset = offset + 8;
    offset = bodyOffset + size + (size % 2);
    if (offset > riffEnd) {
      throw new RangeError('WAVE chunk body or alignment byte is truncated.');
    }
    if (name === 'fmt ' && !formatOffset) {
      formatOffset = bodyOffset;
      formatSize = size;
    } else if (name === 'data' && !dataOffset) {
      dataOffset = bodyOffset;
      dataSize = size;
    }
  }
  if (formatSize < 16 || !dataOffset) {
    throw new RangeError('WAVE requires a complete fmt chunk and a data chunk.');
  }
  const formatTag = view.getUint16(formatOffset, true);
  const format =
    formatTag === EXTENSIBLE_FORMAT
      ? readExtensibleFormat(view, formatOffset, formatSize)
      : formatTag;
  const channelCount = view.getUint16(formatOffset + 2, true);
  const sampleRate = view.getUint32(formatOffset + 4, true);
  const blockAlign = view.getUint16(formatOffset + 12, true);
  const bitsPerSample = view.getUint16(formatOffset + 14, true);
  const validBits =
    formatTag === EXTENSIBLE_FORMAT ? view.getUint16(formatOffset + 18, true) : bitsPerSample;
  const bytesPerSample = bitsPerSample / 8;
  const isFloat = format === FLOAT_FORMAT;
  const isInteger = format === PCM_FORMAT;
  if (
    !(isFloat && bitsPerSample === 32 && validBits === 32) &&
    !(
      isInteger &&
      [8, 16, 24, 32].includes(bitsPerSample) &&
      validBits >= 1 &&
      validBits <= bitsPerSample
    )
  ) {
    throw new RangeError('Unsupported WAVE sample format or bit depth.');
  }
  if (
    channelCount === 0 ||
    sampleRate === 0 ||
    blockAlign !== channelCount * bytesPerSample ||
    dataSize % blockAlign !== 0
  ) {
    throw new RangeError('Invalid WAVE channel count, sample rate, or frame alignment.');
  }
  const frameCount = dataSize / blockAlign;
  const channels = Array.from({length: channelCount}, () => new Float32Array(frameCount));
  const integerScale = bitsPerSample === 16 && validBits === 16 ? 32767 : 2 ** (bitsPerSample - 1);
  let offset = dataOffset;
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    for (let channelIndex = 0; channelIndex < channelCount; channelIndex++) {
      channels[channelIndex][frameIndex] = isFloat
        ? view.getFloat32(offset, true)
        : Math.max(-1, readIntegerSample(view, offset, bytesPerSample) / integerScale);
      offset += bytesPerSample;
    }
  }
  return {sampleRate, channels};
}
