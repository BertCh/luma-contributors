// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterQualityMask,
  getGPURasterQualityMaskParameterValues,
  GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH
} from '../../../src/raster-analysis/quality-mask/index';
import {GPURasterNDWI} from '../../../src/raster-analysis/spectral-indices/gpu-raster-ndwi';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {decodeQualityMaskOnCPU, makeQualityMaskScene} from './raster-quality-mask-oracle';

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  function allocate<Format extends 'float32' | 'uint32' | 'sint32'>(
    id: string,
    format: Format,
    words: Float32Array | Int32Array | Uint32Array
  ) {
    const buffer = createOutputBuffer(device, words.length);
    buffers.push(buffer);
    buffer.write(words);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, words.length)};
  }
  function importTexture<Format extends 'r32uint' | 'rgba32sint'>(
    format: Format,
    width: number,
    height: number,
    words: Int32Array | Uint32Array
  ) {
    const descriptor = {
      id: 'quality-texture',
      format,
      width,
      height,
      usage: Texture.SAMPLE | Texture.COPY_DST
    };
    const texture = device.createTexture(descriptor);
    textures.push(texture);
    texture.writeData(words);
    return {texture, view: graph.createTextureView(graph.importTexture(descriptor, texture))};
  }
  function destroy(): void {
    for (const texture of textures) texture.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
  return {graph, allocate, importTexture, destroy};
}

function packSignedTextureWords(words: Int32Array): Int32Array {
  const texels = new Int32Array(words.length * 4);
  words.forEach((value, index) => {
    texels.set([4, 2, value, -1], index * 4);
  });
  return texels;
}

it.each(['uint32 buffer', 'sint32 buffer', 'uint32 texture', 'sint32 texture'] as const)(
  'checks every four-bit word and native high bits on the %s route',
  async route => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = createFixture(device);
    const {graph, allocate, importTexture} = fixture;
    const {width, height, values, validity, noDataWord} = makeQualityMaskScene();
    const count = values.length;
    const signedWords = new Int32Array(values.buffer);
    const signedNoData = new Int32Array(Uint32Array.of(noDataWord).buffer)[0];
    const sourceValidity = allocate('source-validity', 'uint32', Uint32Array.of(91, ...validity, 92));
    const maskOutput = allocate('keep-mask', 'uint32', new Uint32Array(count + 3).fill(41));
    const validityOutput = allocate('validity', 'uint32', new Uint32Array(count + 3).fill(73));
    const invalidOutput = allocate('invalid-input', 'uint32', Uint32Array.of(56, 56, 56));
    const parameters = new GPUParameterBuffer(device, {
      id: 'quality-policy',
      format: 'uint32',
      length: GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH,
      values: getGPURasterQualityMaskParameterValues()
    });
    let compiled: CompiledGPUCommandGraph | undefined;
    try {
      const validityView = graph.createDataView(sourceValidity.view.buffer, {
        format: 'uint32',
        byteOffset: 4,
        length: count
      });
      const unsignedMetadata = {
        id: 'flags',
        format: 'uint32',
        validity: validityView,
        noDataValue: noDataWord
      } as const;
      const signedMetadata = {
        id: 'flags',
        format: 'sint32',
        validity: validityView,
        noDataValue: signedNoData
      } as const;
      let sourceBuffer: Buffer | undefined;
      let uploadWords: (words: Uint32Array) => void;
      let input: GPURasterBand<'uint32' | 'sint32'>;
      if (route === 'uint32 buffer') {
        const source = allocate('flags', 'uint32', Uint32Array.of(19, ...values, 23));
        sourceBuffer = source.buffer;
        uploadWords = words => source.buffer.write(Uint32Array.of(19, ...words, 23));
        input = {
          ...unsignedMetadata,
          storage: {
            kind: 'buffer',
            values: graph.createDataView(source.view.buffer, {
              format: 'uint32',
              byteOffset: 4,
              length: count
            })
          }
        };
      } else if (route === 'sint32 buffer') {
        const source = allocate('flags', 'sint32', Int32Array.of(19, ...signedWords, 23));
        sourceBuffer = source.buffer;
        uploadWords = words =>
          source.buffer.write(Int32Array.of(19, ...new Int32Array(words.buffer), 23));
        input = {
          ...signedMetadata,
          storage: {
            kind: 'buffer',
            values: graph.createDataView(source.view.buffer, {
              format: 'sint32',
              byteOffset: 4,
              length: count
            })
          }
        };
      } else if (route === 'uint32 texture') {
        const {texture, view} = importTexture('r32uint', width, height, values);
        uploadWords = words => texture.writeData(words);
        input = {
          ...unsignedMetadata,
          storage: {kind: 'texture', view}
        };
      } else {
        const {texture, view} = importTexture(
          'rgba32sint',
          width,
          height,
          packSignedTextureWords(signedWords)
        );
        uploadWords = words =>
          texture.writeData(packSignedTextureWords(new Int32Array(words.buffer)));
        input = {
          ...signedMetadata,
          storage: {kind: 'texture', view, channel: 2}
        };
      }
      graph.add(
        new GPURasterQualityMask({
          grid: {width, height, affine: [2, 1, -15, 0.5, -3, 21], pixelInterpretation: 'area'},
          input,
          parameters: parameters.importToGraph(graph),
          output: {
            outputMask: graph.createDataView(maskOutput.view.buffer, {
              format: 'uint32',
              byteOffset: 4,
              length: count + 1
            }),
            validity: graph.createDataView(validityOutput.view.buffer, {
              format: 'uint32',
              byteOffset: 4,
              length: count + 1
            }),
            status: {
              invalidInput: graph.createDataView(invalidOutput.view.buffer, {
                format: 'uint32',
                byteOffset: 4,
                length: 1
              })
            }
          }
        })
      );
      const compiledGraph = graph.compile();
      compiled = compiledGraph;
      const frameValidity = validity.slice();
      const frameWords = values.slice();
      const frameSignedWords = new Int32Array(frameWords.buffer);
      const compareFrame = async (requiredBits: number, rejectedBits: number): Promise<number[]> => {
        submitGraph(device, compiledGraph);
        const expected = decodeQualityMaskOnCPU(
          input.format === 'sint32' ? frameSignedWords : frameWords,
          frameValidity,
          input.noDataValue,
          requiredBits,
          rejectedBits
        );
        const mask = await readUint32(maskOutput.buffer);
        expect(mask).toEqual([41, ...expected.mask, 41, 41]);
        expect(await readUint32(validityOutput.buffer)).toEqual([73, ...expected.validity, 73, 73]);
        expect(await readUint32(invalidOutput.buffer)).toEqual([56, expected.invalidInput, 56]);
        return mask.slice(1, count + 1);
      };
      parameters.write(getGPURasterQualityMaskParameterValues({requiredBits: 5, rejectedBits: 2}));
      expect((await compareFrame(5, 2))[5]).toBe(1);
      // Change a present word while retaining the same policy, texture or buffer, and validity.
      frameWords[5] = 7;
      uploadWords(frameWords);
      expect((await compareFrame(5, 2))[5]).toBe(0);
      frameWords[5] = 5;
      uploadWords(frameWords);

      parameters.write(getGPURasterQualityMaskParameterValues({rejectedBits: 6}));
      const multiBitMask = await compareFrame(0, 6);
      expect([0, 2, 4, 6].map(index => multiBitMask[index])).toEqual([1, 0, 0, 0]);
      for (const [requiredBits, rejectedBits, conflicting] of [
        [0x80000001, 2, false],
        [0x80000000, 0x80000000, true],
        [0, 0, false]
      ] as const) {
        if (requiredBits === 0 && rejectedBits === 0) {
          // An earlier accepted high word becomes missing and an earlier missing word returns.
          frameValidity[33] = 0;
          frameValidity[16] = 0x80000000;
          sourceValidity.buffer.write(Uint32Array.of(91, ...frameValidity, 92));
        }
        parameters.write(
          conflicting
            ? Uint32Array.of(requiredBits, rejectedBits)
            : getGPURasterQualityMaskParameterValues({requiredBits, rejectedBits})
        );
        await compareFrame(requiredBits, rejectedBits);
      }
      expect(await readUint32(sourceValidity.buffer)).toEqual([91, ...frameValidity, 92]);
      if (sourceBuffer) expect(await readUint32(sourceBuffer)).toEqual([19, ...values, 23]);
    } finally {
      compiled?.destroy();
      parameters.destroy();
      fixture.destroy();
    }
  }
);

it('composes the mask as NDWI band validity and preserves retained spectral words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const width = 5;
  const greenValues = Float32Array.of(3, 5, 7, 7, 1);
  const infraredValues = Float32Array.of(1, 3, 1, 1, 3);
  const flags = allocate('flags', 'uint32', Uint32Array.of(1, 0, 1, 0xffffffff, 1));
  const green = allocate('green', 'float32', greenValues);
  const infrared = allocate('infrared', 'float32', infraredValues);
  const greenValidity = allocate('green-validity', 'uint32', Uint32Array.of(1, 1, 0, 1, 1));
  const mask = allocate('mask', 'uint32', new Uint32Array(width));
  const qualityValidity = allocate('quality-validity', 'uint32', new Uint32Array(width));
  const policy = allocate(
    'quality-policy',
    'uint32',
    Uint32Array.of(0xffffffff, ...getGPURasterQualityMaskParameterValues({requiredBits: 1}))
  );
  const baseline = allocate('baseline', 'float32', new Float32Array(width));
  const baselineValidity = allocate('baseline-validity', 'uint32', new Uint32Array(width));
  const screened = allocate('screened', 'float32', new Float32Array(width));
  const screenedValidity = allocate('screened-validity', 'uint32', new Uint32Array(width));
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    graph.add(
      new GPURasterQualityMask({
        grid: {width, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
        input: {
          id: 'flags',
          format: 'uint32',
          storage: {kind: 'buffer', values: flags.view},
          noDataValue: 0xffffffff
        },
        parameters: graph.createDataView(policy.view.buffer, {
          format: 'uint32',
          byteOffset: 4,
          length: GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH
        }),
        output: {outputMask: mask.view, validity: qualityValidity.view}
      })
    );
    const indexInputs = {
      width,
      height: 1,
      method: 'mcfeeters',
      green: {
        id: 'green',
        format: 'float32',
        storage: {kind: 'buffer', values: green.view},
        validity: greenValidity.view
      },
      nearInfrared: {
        id: 'infrared',
        format: 'float32',
        storage: {kind: 'buffer', values: infrared.view}
      }
    } as const;
    graph.add(
      new GPURasterNDWI({
        ...indexInputs,
        id: 'baseline-ndwi',
        output: baseline.view,
        outputValidity: baselineValidity.view
      })
    );
    graph.add(
      new GPURasterNDWI({
        ...indexInputs,
        id: 'screened-ndwi',
        nearInfrared: {...indexInputs.nearInfrared, validity: mask.view},
        output: screened.view,
        outputValidity: screenedValidity.view
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(mask.buffer)).toEqual([1, 0, 1, 0, 1]);
    expect(await readUint32(qualityValidity.buffer)).toEqual([1, 1, 1, 0, 1]);
    expect(await readUint32(baselineValidity.buffer)).toEqual([1, 1, 0, 1, 1]);
    expect(await readUint32(screenedValidity.buffer)).toEqual([1, 0, 0, 0, 1]);
    expectNDWI(await readFloat32(baseline.buffer), [0.5, 0.25, null, 0.75, -0.5]);
    expectNDWI(await readFloat32(screened.buffer), [0.5, null, null, null, -0.5]);
    const baselineWords = await readUint32(baseline.buffer);
    const screenedWords = await readUint32(screened.buffer);
    expect([screenedWords[0], screenedWords[4]]).toEqual([baselineWords[0], baselineWords[4]]);
    expect(await readUint32(green.buffer)).toEqual(Array.from(new Uint32Array(greenValues.buffer)));
    expect(await readUint32(infrared.buffer)).toEqual(
      Array.from(new Uint32Array(infraredValues.buffer))
    );
    expect(await readUint32(greenValidity.buffer)).toEqual([1, 1, 0, 1, 1]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

function expectNDWI(values: number[], expected: readonly (number | null)[]): void {
  expect(values).toHaveLength(expected.length);
  const float32Tolerance = 2 ** -22;
  expected.forEach((value, index) => {
    const actual = values[index];
    if (value === null) {
      expect(Number.isNaN(actual), `cell ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual), `cell ${index}`).toBe(true);
      expect(Math.abs(actual - value), `cell ${index}`).toBeLessThanOrEqual(float32Tolerance);
    }
  });
}
