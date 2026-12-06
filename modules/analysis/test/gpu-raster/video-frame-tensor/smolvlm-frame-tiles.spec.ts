// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUSmolVLMFrameTiles} from '../../../src/raster-analysis/video-frame-tensor/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  referenceSmolVLMFrameTile,
  SMOLVLM_TEST_RGBA,
  SMOLVLM_TEST_SIZE
} from './smolvlm-frame-reference';

const PIXEL_COUNT = 512 ** 2;

function createDestinations(device: Device, count: number) {
  const buffers = Array.from({length: count}, () => ({
    tensor: createOutputBuffer(device, 3 * PIXEL_COUNT),
    validity: createOutputBuffer(device, PIXEL_COUNT),
    complete: createOutputBuffer(device, 1)
  }));
  return {
    buffers,
    views(graph: GPUCommandGraph) {
      return buffers.map(({tensor, validity, complete}, index) => ({
        tensor: importGraphBuffer(
          graph,
          `tile-${index}-tensor`,
          tensor,
          'float32',
          3 * PIXEL_COUNT
        ),
        validity: importGraphBuffer(
          graph,
          `tile-${index}-validity`,
          validity,
          'uint32',
          PIXEL_COUNT
        ),
        status: {
          complete: importGraphBuffer(graph, `tile-${index}-complete`, complete, 'uint32', 1)
        }
      }));
    },
    async probe(tile: number, column: number, row: number, channel: number) {
      const {tensor, validity} = buffers[tile];
      const pixel = row * 512 + column;
      const colorBytes = await tensor.readAsync((channel * PIXEL_COUNT + pixel) * 4, 4);
      const validityBytes = await validity.readAsync(pixel * 4, 4);
      return {
        color: new DataView(colorBytes.buffer, colorBytes.byteOffset, 4).getFloat32(0, true),
        valid: new DataView(validityBytes.buffer, validityBytes.byteOffset, 4).getUint32(0, true)
      };
    },
    destroy() {
      for (const {tensor, validity, complete} of buffers) {
        tensor.destroy();
        validity.destroy();
        complete.destroy();
      }
    }
  };
}

it('recomputes ordered RGBA tiles after an unavailable frame or a malformed availability word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const [width, height] = SMOLVLM_TEST_SIZE;
  const descriptor = {
    id: 'split-source',
    width,
    height,
    format: 'rgba8unorm' as const,
    usage: Texture.SAMPLE | Texture.COPY_DST
  };
  const texture = device.createTexture(descriptor);
  const availability = createOutputBuffer(device, 1);
  const destinations = createDestinations(device, 9);
  const secondFrame = SMOLVLM_TEST_RGBA.map((_, index) => (index % 4 === 3 ? 255 : 0));
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  try {
    graph.add(
      new GPUSmolVLMFrameTiles({
        device,
        availability: importGraphBuffer(graph, 'availability', availability, 'uint32', 1),
        source: {
          kind: 'texture',
          view: graph.createTextureView(graph.importTexture(descriptor, texture))
        },
        output: {tiles: destinations.views(graph)}
      })
    );
    compiled = graph.compile();
    expect(referenceSmolVLMFrameTile(SMOLVLM_TEST_RGBA, 0, 0, 0, 0)).not.toEqual(
      referenceSmolVLMFrameTile(secondFrame, 0, 0, 0, 0)
    );
    const random = createSeededRandom(0x881f92);
    const randomFrame = Uint8Array.from(SMOLVLM_TEST_RGBA, () => Math.floor(random() * 256));
    const probes = Array.from({length: 24}, (_, index) => ({
      column: index % 3 === 0 ? 0 : Math.floor(random() * 512),
      row: index % 3 === 1 ? 511 : Math.floor(random() * 512),
      channel: index % 3,
      tile: index % 9
    }));
    let firstSamples: number[] | undefined;
    for (const [availabilityWord, bytes] of [
      [1, SMOLVLM_TEST_RGBA],
      [0, SMOLVLM_TEST_RGBA],
      [2, SMOLVLM_TEST_RGBA],
      [1, secondFrame],
      [1, randomFrame],
      [0xffffffff, randomFrame],
      [1, randomFrame]
    ] as const) {
      texture.writeData(bytes);
      availability.write(Uint32Array.of(availabilityWord));
      submitGraph(device, compiled, undefined);
      const usable = Number(availabilityWord === 1);
      for (const [tileIndex, {complete}] of destinations.buffers.entries()) {
        expect(await readUint32(complete)).toEqual([usable]);
        for (const [column, row, channel] of [
          [0, 0, 0],
          [253, 219, 1],
          [511, 511, 2]
        ]) {
          const {color, valid} = await destinations.probe(tileIndex, column, row, channel);
          expect(Number.isFinite(color)).toBe(true);
          expect(valid).toBe(usable);
          expect(color).toBeCloseTo(
            usable ? referenceSmolVLMFrameTile(bytes, tileIndex, column, row, channel) : 0,
            6
          );
        }
      }
      if (bytes === randomFrame) {
        const samples: number[] = [];
        for (const {tile, column, row, channel} of probes) {
          const {color, valid} = await destinations.probe(tile, column, row, channel);
          const expected = usable
            ? referenceSmolVLMFrameTile(bytes, tile, column, row, channel)
            : 0;
          // Both filters round to exact bytes; normalization uses at most three f32 unit roundoffs.
          expect(Math.abs(color - expected)).toBeLessThanOrEqual(6 * 2 ** -24);
          expect(valid).toBe(usable);
          samples.push(color);
        }
        if (usable && firstSamples) expect(samples).toEqual(firstSamples);
        else if (usable) firstSamples = samples;
      }
    }
  } finally {
    compiled?.destroy();
    destinations.destroy();
    availability.destroy();
    texture.destroy();
  }
}, 60_000);

it('pins translucent local and global bytes from the processor and Pillow conversion order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const descriptor = {
    id: 'translucent-source',
    width: 8,
    height: 2,
    format: 'rgba8unorm' as const,
    usage: Texture.SAMPLE | Texture.COPY_DST
  };
  const texture = device.createTexture(descriptor);
  const destinations = createDestinations(device, 5);
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  try {
    graph.add(
      new GPUSmolVLMFrameTiles({
        device,
        source: {
          kind: 'texture',
          view: graph.createTextureView(graph.importTexture(descriptor, texture))
        },
        output: {tiles: destinations.views(graph)}
      })
    );
    compiled = graph.compile();
    // Idefics3 v4.51.3 and Pillow 11.2.1. The aspect resize makes 2048×512, and the
    // split resize is an identity. A constant remains constant through Lanczos.
    // For alpha 200, red 4 -> premultiplied 3 -> straight 3 -> composite 57.
    // For alpha 240, red 16 -> premultiplied 15 -> straight 15 -> composite 29.
    // The global resize of straight red 15 yields premultiplied 14, straight 14, composite 28.
    const cases = [
      {pixel: [4, 0, 0, 200], local: [57, 55, 55], global: [57, 55, 55]},
      {pixel: [16, 0, 0, 240], local: [29, 15, 15], global: [28, 15, 15]}
    ];
    for (const {pixel, local, global} of cases) {
      texture.writeData(Uint8Array.from({length: 8 * 2 * 4}, (_, index) => pixel[index % 4]));
      submitGraph(device, compiled, undefined);
      for (const [tile, expected] of [
        [0, local],
        [3, local],
        [4, global]
      ] as const) {
        expect(await readUint32(destinations.buffers[tile].complete)).toEqual([1]);
        for (const [channel, byte] of expected.entries()) {
          const {color, valid} = await destinations.probe(tile, 100, 200, channel);
          expect(valid).toBe(1);
          expect(color).toBeCloseTo((2 * byte) / 255 - 1, 6);
        }
      }
    }
  } finally {
    compiled?.destroy();
    destinations.destroy();
    texture.destroy();
  }
}, 60_000);

it('clears reusable outputs after a fresh external frame when the next frame is missing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const dropoutGraph = new GPUCommandGraph(device);
  const sourceSize = [8, 2] as const;
  const texture = graph.importExternalTexture({id: 'external-frame', width: 8, height: 2});
  const destinations = createDestinations(device, 5);
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  let dropout: CompiledGPUCommandGraph<void> | undefined;
  try {
    graph.add(
      new GPUSmolVLMFrameTiles({
        device,
        source: {kind: 'external', texture},
        output: {tiles: destinations.views(graph)}
      })
    );
    dropoutGraph.add(
      new GPUSmolVLMFrameTiles({
        device,
        source: {kind: 'unavailable', sourceSize},
        output: {tiles: destinations.views(dropoutGraph)}
      })
    );
    compiled = graph.compile();
    dropout = dropoutGraph.compile();
    const frame = new VideoFrame(new Uint8Array(8 * 2 * 4).fill(255), {
      format: 'RGBA',
      codedWidth: 8,
      codedHeight: 2,
      timestamp: 0,
      colorSpace: {primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'rgb', fullRange: true}
    });
    try {
      const binding = device.createExternalTexture({source: frame, colorSpace: 'srgb'});
      try {
        const encoder = device.createCommandEncoder();
        try {
          compiled.encode(encoder, {
            parameters: undefined,
            externalTextures: {[texture.id]: {texture: binding, frameId: 1}}
          });
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
        for (const [tile, {complete}] of destinations.buffers.entries()) {
          expect(await readUint32(complete)).toEqual([1]);
          const {color, valid} = await destinations.probe(tile, 511, 511, 2);
          expect(color).toBeCloseTo(1, 6);
          expect(valid).toBe(1);
        }
      } finally {
        binding.destroy();
      }
    } finally {
      frame.close();
    }
    // The caller received no VideoFrame on the next tick. The clear graph has no external binding.
    submitGraph(device, dropout, undefined);
    for (const [tile, {complete}] of destinations.buffers.entries()) {
      expect(await readUint32(complete)).toEqual([0]);
      for (const channel of [0, 1, 2]) {
        expect(await destinations.probe(tile, 511, 511, channel)).toEqual({color: 0, valid: 0});
      }
    }
  } finally {
    dropout?.destroy();
    compiled?.destroy();
    destinations.destroy();
  }
}, 60_000);
