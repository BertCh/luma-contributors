// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {readFile} from 'node:fs/promises';
import {expect, it} from 'vitest';
import {
  getNeuralSafetensorsFloat32,
  getNeuralSafetensorsQuantizedWeight,
  packNeuralQuantizedWeights,
  parseNeuralSafetensors
} from '../../../src/analysis-core/neural-kernels/index';

function writeSafetensors(header: string, data: Uint8Array) {
  const encoded = new TextEncoder().encode(header);
  const paddedLength = Math.ceil(encoded.length / 8) * 8;
  const bytes = new Uint8Array(8 + paddedLength + data.length);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(paddedLength), true);
  bytes.fill(32, 8, 8 + paddedLength);
  bytes.set(encoded, 8);
  bytes.set(data, 8 + paddedLength);
  return bytes;
}

function makeFile(header: Record<string, unknown>, data: number[] = []) {
  return writeSafetensors(JSON.stringify(header), Uint8Array.from(data));
}

it('round trips scalar, empty, half, bf16, and packed tensors with borrowed unaligned bytes', () => {
  const header = {
    __metadata__: {producer: 'fixture 🛰'},
    é: {dtype: 'F16', shape: [3], data_offsets: [1, 7]},
    packed: {dtype: 'U8', shape: [1], data_offsets: [0, 1]},
    empty: {dtype: 'I8', shape: [0, 3], data_offsets: [7, 7]},
    scalar: {dtype: 'F32', shape: [], data_offsets: [7, 11]},
    bfloat: {dtype: 'BF16', shape: [1], data_offsets: [11, 13]}
  };
  const bytes = makeFile(header, [27, 0, 60, 0, 192, 1, 0, 0, 0, 192, 63, 128, 63]);
  const owner = new Uint8Array(bytes.length + 3);
  owner.set(bytes, 1);
  const parsed = parseNeuralSafetensors(owner.subarray(1, 1 + bytes.length));
  expect(parsed.metadata).toEqual(header.__metadata__);
  expect(Array.from(parsed.tensors.keys())).toEqual(['é', 'packed', 'empty', 'scalar', 'bfloat']);
  expect(parsed.tensors.get('empty')!.data.byteLength).toBe(0);
  expect(parsed.tensors.get('scalar')!.shape).toEqual([]);
  expect(getNeuralSafetensorsFloat32(parsed.tensors.get('é')!)).toEqual(
    Float32Array.of(1, -2, 2 ** -24)
  );
  expect(getNeuralSafetensorsFloat32(parsed.tensors.get('scalar')!)).toEqual(Float32Array.of(1.5));
  expect(getNeuralSafetensorsFloat32(parsed.tensors.get('bfloat')!)).toEqual(Float32Array.of(1));
  const packed = parsed.tensors.get('packed')!;
  expect(packed.data.buffer).toBe(owner.buffer);
  owner[packed.data.byteOffset] = 41;
  expect(packed.data.getUint8(0)).toBe(41);
  expect(() => getNeuralSafetensorsFloat32(packed)).toThrow(
    /^neural-safetensors tensor.dtype must be F32, F16 or BF16/
  );
});

it('validates truncation, text, shape, dtype, and full payload coverage', () => {
  expect(() => parseNeuralSafetensors(new Uint8Array(7))).toThrow(
    /^neural-safetensors source byteLength.*10/
  );
  expect(() => parseNeuralSafetensors(new Uint8Array(10).fill(255))).toThrow(
    /^neural-safetensors header byteLength.*2/
  );
  expect(() => parseNeuralSafetensors(writeSafetensors('[]', new Uint8Array()))).toThrow(
    /^neural-safetensors header must start with a JSON object/
  );
  const badUtf8 = makeFile({});
  badUtf8[9] = 255;
  expect(() => parseNeuralSafetensors(badUtf8)).toThrow(
    /^neural-safetensors header must be valid UTF-8/
  );
  expect(() => parseNeuralSafetensors(writeSafetensors('{!', new Uint8Array()))).toThrow(
    /^neural-safetensors header must be valid JSON/
  );
  const entry = {dtype: 'U8', shape: [1], data_offsets: [0, 1]};
  const reject = (header: Record<string, unknown>, message: RegExp) =>
    expect(() => parseNeuralSafetensors(makeFile(header, [1, 2]))).toThrow(message);
  reject(
    {__metadata__: ['x']},
    /^neural-safetensors __metadata__ must be a string-to-string object/
  );
  reject(
    {__metadata__: {version: 1}},
    /^neural-safetensors __metadata__\[version\] must be a string/
  );
  reject({tensor: null}, /^neural-safetensors tensor "tensor" must supply dtype/);
  reject(
    {tensor: {...entry, dtype: 'constructor'}},
    /^neural-safetensors tensor "tensor".dtype must be one of/
  );
  reject(
    {tensor: {...entry, shape: '1'}},
    /^neural-safetensors tensor "tensor".shape must be an array/
  );
  reject({tensor: {...entry, shape: [-1]}}, /^neural-safetensors tensor "tensor".shape\[0\].*0/);
  reject({tensor: {...entry, shape: [1.5]}}, /^neural-safetensors tensor "tensor".shape\[0\].*0/);
  reject(
    {tensor: {...entry, shape: [2 ** 40, 2 ** 40]}},
    /^neural-safetensors tensor "tensor".shape element count/
  );
  reject(
    {tensor: {...entry, data_offsets: [0]}},
    /^neural-safetensors tensor "tensor".data_offsets must contain/
  );
  reject(
    {tensor: {...entry, data_offsets: [-1, 0]}},
    /^neural-safetensors tensor "tensor".data_offsets\[0\]/
  );
  reject(
    {tensor: {...entry, data_offsets: [0, 3]}},
    /^neural-safetensors tensor "tensor".data_offsets\[1\]/
  );
  reject(
    {tensor: {...entry, data_offsets: [1, 0]}},
    /^neural-safetensors tensor "tensor".data_offsets\[1\]/
  );
  reject(
    {tensor: {...entry, data_offsets: [0, 2]}},
    /^neural-safetensors tensor "tensor".data_offsets must span 1 bytes/
  );
  reject(
    {first: entry, second: entry},
    /^neural-safetensors tensor "second".data_offsets.*without overlap or gaps/
  );
  reject(
    {tensor: {...entry, data_offsets: [1, 2]}},
    /^neural-safetensors tensor "tensor".data_offsets.*without overlap or gaps/
  );
  reject({tensor: entry}, /^neural-safetensors payload must be fully covered/);
});

it('packs int4 nibbles and FP16 scales independently at odd word and row boundaries', () => {
  const entry = {bits: 4, group: 2, shape: [2, 3]};
  const file = (descriptor: unknown, dtype = 'F16', scaleShape = [2, 2]) =>
    parseNeuralSafetensors(
      makeFile(
        {
          __metadata__: {quant: JSON.stringify({layer: descriptor})},
          'layer.qweight': {dtype: 'U8', shape: [3], data_offsets: [0, 3]},
          'layer.qscale': {dtype, shape: scaleShape, data_offsets: [3, 11]}
        },
        [0x19, 0xf2, 0xa3, 0, 60, 0, 64, 0, 56, 0, 52]
      )
    );
  const parsed = file(entry);
  const loaded = getNeuralSafetensorsQuantizedWeight(parsed, 'layer');
  expect(loaded).toMatchObject({bits: 4, groupSize: 2, format: 'int4', shape: [2, 3]});
  expect(loaded.words).toEqual(Uint32Array.of(0x00a3f219, 0x40003c00, 0x34003800));
  expect(
    packNeuralQuantizedWeights(
      Uint8Array.of(255, 33, 128),
      Uint16Array.of(0x3000, 0x3800),
      {bits: 8, groupSize: 2},
      1,
      3
    )
  ).toEqual(Uint32Array.of(0x008021ff, 0x38003000));
  expect(() => getNeuralSafetensorsQuantizedWeight(parsed, 'missing')).toThrow(
    /^neural-safetensors __metadata__.quant\["missing"\] must supply/
  );
  expect(() => getNeuralSafetensorsQuantizedWeight(file({...entry, bits: 16}), 'layer')).toThrow(
    /^neural-safetensors __metadata__.quant\["layer"\].bits must be 4 or 8/
  );
  expect(() => getNeuralSafetensorsQuantizedWeight(file({...entry, group: 0}), 'layer')).toThrow(
    /^neural-safetensors __metadata__.quant\["layer"\].group.*1/
  );
  expect(() => getNeuralSafetensorsQuantizedWeight(file(entry, 'I16'), 'layer')).toThrow(
    /^neural-safetensors layer.qscale must be an F16 tensor/
  );
  expect(() => getNeuralSafetensorsQuantizedWeight(file(entry, 'F16', [1, 4]), 'layer')).toThrow(
    /^neural-safetensors layer.qscale.*\[2, 2\]/
  );
  expect(() =>
    packNeuralQuantizedWeights(
      Uint8Array.of(1),
      Uint16Array.of(0x3c00),
      {bits: 8, groupSize: 2},
      1,
      3
    )
  ).toThrow(/^neural-quantized-weights packedValues must have 3 rows/);
  expect(() =>
    packNeuralQuantizedWeights(
      Uint8Array.of(1, 2, 3),
      Uint16Array.of(0x3c00),
      {bits: 8, groupSize: 2},
      1,
      3
    )
  ).toThrow(/^neural-quantized-weights scales bytes must have 4 rows/);
});

it('packs a rank-one Rigi int8 tensor as one column per row', () => {
  const parsed = parseNeuralSafetensors(
    makeFile(
      {
        __metadata__: {quant: JSON.stringify({layer: {bits: 8, group: 1, shape: [2]}})},
        'layer.qweight': {dtype: 'U8', shape: [2], data_offsets: [0, 2]},
        'layer.qscale': {dtype: 'F16', shape: [2, 1], data_offsets: [2, 6]}
      },
      [0x81, 0x02, 0x00, 0x3c, 0x00, 0x40]
    )
  );
  expect(getNeuralSafetensorsQuantizedWeight(parsed, 'layer')).toEqual({
    bits: 8,
    groupSize: 1,
    format: 'int8',
    shape: [2],
    words: Uint32Array.of(0x00000281, 0x40003c00)
  });
});

const realWeights = process.env['LUMA_NEURAL_SAFETENSORS'];
it.runIf(Boolean(realWeights))(
  'loads one real caller-supplied Rigi weight without expanding it',
  async () => {
    const parsed = parseNeuralSafetensors(await readFile(realWeights!));
    const name =
      process.env['LUMA_NEURAL_SAFETENSORS_TENSOR'] ?? 'encoder.backbone.blocks.0.attn.proj.weight';
    const packed = getNeuralSafetensorsQuantizedWeight(parsed, name);
    const values = parsed.tensors.get(`${name}.qweight`)!.data;
    const scales = parsed.tensors.get(`${name}.qscale`)!.data;
    expect(packed.shape.length).toBeGreaterThanOrEqual(1);
    let firstWord = 0;
    for (let byte = 0; byte < Math.min(values.byteLength, 4); byte++) {
      firstWord |= values.getUint8(byte) << (byte * 8);
    }
    expect(packed.words[0]).toBe(firstWord >>> 0);
    expect(packed.words[Math.ceil(values.byteLength / 4)] & 0xffff).toBe(scales.getUint16(0, true));
    expect(packed.words.byteLength).toBe(
      4 * Math.ceil(values.byteLength / 4) + 4 * Math.ceil(scales.byteLength / 4)
    );
  }
);

it('rejects raw and escaped duplicate JSON keys while allowing names to recur in different objects', () => {
  const tensor = '{"dtype":"U8","shape":[1],"data_offsets":[0,1]}';
  for (const key of ['"w"', String.raw`"\u0077"`]) {
    const bytes = writeSafetensors(`{"w":${tensor},${key}:${tensor}}`, Uint8Array.of(1));
    expect(() => parseNeuralSafetensors(bytes)).toThrow(
      /^neural-safetensors header must contain unique object keys; duplicate "w"/
    );
  }
  const nested = writeSafetensors(
    '{"w":{"dtype":"I8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}',
    Uint8Array.of(1)
  );
  expect(() => parseNeuralSafetensors(nested)).toThrow(/duplicate "dtype"/);
  const independent = writeSafetensors(
    `{"w":${tensor},"__metadata__":{"w":"label"}}`,
    Uint8Array.of(1)
  );
  expect(parseNeuralSafetensors(independent).metadata['w']).toBe('label');
});
