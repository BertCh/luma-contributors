// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {buildSmolVLMPrompt} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {
  getGPUSmolVLMFramePlan,
  getGPUVideoFrameBatchCamera,
  getGPUVideoFrameRGBBands,
  getGPUVideoFrameTensorPlan,
  GPUSmolVLMFrameTiles,
  mapGPUVideoFrameTensorPixelToSource,
  type GPUSmolVLMFrameTilesProps
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function declarations() {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `port-${serial++}`, format, length);
  return {graph, device, view};
}

it('uses checkpoint aspect rounding, row-major crops, and the same image slots as the chat prompt', () => {
  const wide = getGPUSmolVLMFramePlan([7, 3]);
  expect(wide.firstResizeSize).toEqual([2048, 878]);
  expect(wide.splitSize).toEqual([2048, 1024]);
  expect(wide.tileGrid).toEqual({rows: 2, columns: 4});
  expect(wide.tiles.map(({kind, origin}) => [kind, ...origin])).toEqual([
    ['local', 0, 0],
    ['local', 512, 0],
    ['local', 1024, 0],
    ['local', 1536, 0],
    ['local', 0, 512],
    ['local', 512, 512],
    ['local', 1024, 512],
    ['local', 1536, 512],
    ['global', 0, 0]
  ]);
  const portrait = getGPUSmolVLMFramePlan([3, 7]);
  expect(portrait.firstResizeSize).toEqual([878, 2048]);
  expect(portrait.tileGrid).toEqual({rows: 4, columns: 2});
  expect(getGPUSmolVLMFramePlan([8192, 1]).firstResizeSize).toEqual([2048, 1]);
  expect(getGPUSmolVLMFramePlan([512, 512]).tiles).toHaveLength(17);
  const exact = getGPUSmolVLMFramePlan([1024, 512]);
  expect(mapGPUVideoFrameTensorPixelToSource(exact.tiles[5].cropTransform, [0, 0])).toEqual([
    255.75, 255.75
  ]);
  expect(mapGPUVideoFrameTensorPixelToSource(exact.tiles[8].cropTransform, [0, 0])).toEqual([
    0.5, 0
  ]);
  const prompt = buildSmolVLMPrompt([
    {role: 'user', content: [{type: 'image', tileGrid: wide.tileGrid}]}
  ]);
  expect(prompt.match(/<image>/g)).toHaveLength(576);
  expect(prompt.match(/<row_\d_col_\d>|<global-img>/g)).toEqual([
    '<row_1_col_1>',
    '<row_1_col_2>',
    '<row_1_col_3>',
    '<row_1_col_4>',
    '<row_2_col_1>',
    '<row_2_col_2>',
    '<row_2_col_3>',
    '<row_2_col_4>',
    '<global-img>'
  ]);
  expect(() => getGPUSmolVLMFramePlan([0, 7])).toThrow(
    /smolvlm-frame-tiles.*sourceSize.width.*8192/
  );
});

it('preflights split phases, fixed tile ports, availability and actual node count', () => {
  const {graph, device, view} = declarations();
  const source = graph.createTextureView(
    graph.importTexture({
      id: 'source',
      width: 7,
      height: 3,
      format: 'rgba8unorm',
      usage: Texture.SAMPLE
    })
  );
  const pixelCount = 512 ** 2;
  const tiles = Array.from({length: 9}, () => ({
    tensor: view('float32', 3 * pixelCount),
    validity: view('uint32', pixelCount),
    status: {complete: view('uint32', 1)}
  }));
  const props: GPUSmolVLMFrameTilesProps = {
    device,
    source: {kind: 'texture', view: source},
    output: {tiles}
  };
  expect(() => new GPUSmolVLMFrameTiles({...props, output: {tiles: tiles.slice(0, 8)}})).toThrow(
    /smolvlm-frame-tiles.*output.tiles.length.*9/
  );
  const malformed = [
    [{device: null}, /device must be WebGPU/],
    [{output: undefined}, /output\.tiles must supply an array of prepared tiles/],
    [
      {output: {tiles: [undefined, ...tiles.slice(1)]}},
      /output\.tiles\[0\] must supply tensor, validity and status\.complete/
    ],
    [
      {output: {tiles: [{...tiles[0], status: undefined}, ...tiles.slice(1)]}},
      /output\.tiles\[0\]\.status must supply complete/
    ],
    [
      {source: {kind: 'unavailable', sourceSize: [7, 3]}, availability: view('uint32', 1)},
      /availability requires a texture source/
    ],
    [{output: {tiles: [...tiles, tiles[0]]}}, /output\.tiles\.length.*9/]
  ] as const;
  for (const [patch, message] of malformed) {
    expect(
      () => new GPUSmolVLMFrameTiles({...props, ...patch} as GPUSmolVLMFrameTilesProps)
    ).toThrow(new RegExp(`^smolvlm-frame-tiles ${message.source}`));
  }
  const withFirstTile = (tile: (typeof tiles)[number]) => ({
    ...props,
    output: {tiles: [tile, ...tiles.slice(1)]}
  });
  expect(
    () => new GPUSmolVLMFrameTiles(withFirstTile({...tiles[0], tensor: view('float32', 4)}))
  ).toThrow(/smolvlm-frame-tiles.*output.tiles\[0\].tensor.*786432/);
  expect(
    () => new GPUSmolVLMFrameTiles(withFirstTile({...tiles[0], validity: view('uint32', 4)}))
  ).toThrow(/smolvlm-frame-tiles.*output.tiles\[0\].validity.*262144/);
  expect(
    () =>
      new GPUSmolVLMFrameTiles(withFirstTile({...tiles[0], status: {complete: view('uint32', 2)}}))
  ).toThrow(/smolvlm-frame-tiles.*output.tiles\[0\].status.complete.*1 row/);
  expect(() => new GPUSmolVLMFrameTiles({...props, availability: view('uint32', 2)})).toThrow(
    /smolvlm-frame-tiles.*availability.*1 row/
  );
  const shortIterator = tiles.slice();
  shortIterator[Symbol.iterator] = () => tiles.slice(0, 1)[Symbol.iterator]();
  const shrinkingTiles = tiles.slice();
  Object.defineProperty(shrinkingTiles, 0, {
    get: () => {
      shrinkingTiles.length = 1;
      return tiles[0];
    }
  });
  expect(() => new GPUSmolVLMFrameTiles({...props, output: {tiles: shrinkingTiles}})).toThrow(
    /smolvlm-frame-tiles.*output.tiles\[1\].*tensor.*validity.*complete/
  );
  const producer = new GPUSmolVLMFrameTiles({...props, output: {tiles: shortIterator}});
  shortIterator.length = 0;
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.id.includes('-horizontal')).map(node => node.id)).toEqual([
    'smolvlm-frame-tiles-resize-source-horizontal',
    'smolvlm-frame-tiles-resize-split-horizontal',
    'smolvlm-frame-tiles-resize-global-horizontal'
  ]);
  expect(nodes.at(-1)?.id).toBe('smolvlm-frame-tiles-publish-tile-8');
  const unavailable = {
    ...props,
    id: 'clear-tiles',
    source: {kind: 'unavailable', sourceSize: [7, 3]}
  } as const;
  expect(() => new GPUSmolVLMFrameTiles({...unavailable, availability: view('uint32', 1)})).toThrow(
    /clear-tiles.*availability.*texture source/
  );
  const clear = new GPUSmolVLMFrameTiles(unavailable);
  expect(clear.estimatedCommandNodeCount).toBe(9);
  expect(clear.getCommandNodes(graph).map(node => node.id)).toEqual(
    Array.from({length: 9}, (_, index) => `clear-tiles-publish-tile-${index}`)
  );
});

it('preserves parent offsets, per-camera certification and optional stamps when adapting legacy bands', () => {
  const {graph, view} = declarations();
  const offsetView = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    graph.createDataView(view(format, length + 1).buffer, {format, length, byteOffset: 4});
  const batch = {
    tensor: offsetView('float32', 36),
    validity: offsetView('uint32', 12),
    cameraValidity: offsetView('uint32', 2),
    frameStamps: offsetView('uint32', 8)
  };
  const plan = getGPUVideoFrameTensorPlan([3, 2]);
  const {image, frameStamp} = getGPUVideoFrameBatchCamera(graph, batch, plan, 1);
  expect(image.tensor.buffer).toBe(batch.tensor.buffer);
  expect([image.tensor.byteOffset, image.tensor.length]).toEqual([76, 18]);
  expect([image.validity.byteOffset, image.validity.length]).toEqual([28, 6]);
  expect(image.status.complete.buffer).toBe(batch.cameraValidity.buffer);
  expect([image.status.complete.byteOffset, image.status.complete.length]).toEqual([8, 1]);
  expect([frameStamp?.byteOffset, frameStamp?.length]).toEqual([20, 4]);
  const bands = getGPUVideoFrameRGBBands(graph, image, plan);
  expect(bands.map(band => band.storage.values.byteOffset)).toEqual([76, 100, 124]);
  expect(bands.every(band => band.validity === image.validity)).toBe(true);
  expect(() => getGPUVideoFrameBatchCamera(graph, batch, plan, 2)).toThrow(
    /video-frame-batch-camera.*cameraIndex.*1/
  );
  expect(() => getGPUVideoFrameBatchCamera(graph, batch, {...plan, dtype: 'float16'}, 0)).toThrow(
    /video-frame-batch-camera.*plan.*float32/
  );
  expect(() =>
    getGPUVideoFrameBatchCamera(graph, {...batch, frameStamps: view('uint32', 7)}, plan, 0)
  ).toThrow(/video-frame-batch-camera.*batch.frameStamps.*8/);
  expect(() =>
    getGPUVideoFrameRGBBands(graph, {...image, tensor: view('float32', 17)}, plan)
  ).toThrow(/video-frame-rgb-bands.*image.tensor.*18/);
});

it('checks seeded SmolVLM tile grids and camera slices against independent index arithmetic', () => {
  const random = createSeededRandom(0x7bc123);
  const {graph, view} = declarations();
  for (let scene = 0; scene < 24; scene++) {
    const width = [1, 8192][scene] ?? 2 + Math.floor(random() * 14);
    const height = [1, 1][scene] ?? 2 + Math.floor(random() * 16);
    const plan = getGPUSmolVLMFramePlan([width, height]);
    const long = Math.max(width, height);
    const firstResize = [width, height].map(length => {
      const scaled = Math.floor((2048 * length) / long);
      return Math.max(1, Math.ceil(scaled / 2) * 2);
    });
    const [columns, rows] = firstResize.map(length => Math.ceil(length / 512));
    expect(plan.firstResizeSize).toEqual(firstResize);
    expect(plan.splitSize).toEqual([columns * 512, rows * 512]);
    expect(plan.tileGrid).toEqual({rows, columns});
    expect(plan.tiles).toHaveLength(rows * columns + 1);
    for (const [index, tile] of plan.tiles.entries()) {
      const global = index === rows * columns;
      const column = global ? 0 : (index % columns) * 512;
      const row = global ? 0 : Math.floor(index / columns) * 512;
      expect(tile.kind).toBe(global ? 'global' : 'local');
      expect(tile.origin).toEqual([column, row]);
      const source = mapGPUVideoFrameTensorPixelToSource(tile.cropTransform, [31.5, 99.5]);
      const expectedX = ((column + 32) * width) / (global ? 512 : columns * 512) - 0.5;
      const expectedY = ((row + 100) * height) / (global ? 512 : rows * 512) - 0.5;
      // Fewer than six float64 operations on positions of at most 8192.
      expect(Math.abs(source[0] - expectedX)).toBeLessThan(6 * 8192 * 2 ** -53);
      expect(Math.abs(source[1] - expectedY)).toBeLessThan(6 * 8192 * 2 ** -53);
    }

    const patchWidth = 1 + Math.floor(7 * random());
    const patchHeight = 1 + Math.floor(5 * random());
    const pixels = patchWidth * patchHeight;
    const cameraCount = 1 + Math.floor(16 * random());
    const camera = Math.floor(random() * cameraCount);
    const start = (1 + Math.floor(random() * 11)) * 4;
    const portion = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
      graph.createDataView(view(format, length + start / 4 + 1).buffer, {
        format,
        length,
        byteOffset: start
      });
    const batch = {
      tensor: portion('float32', 3 * pixels * cameraCount),
      validity: portion('uint32', pixels * cameraCount),
      cameraValidity: portion('uint32', cameraCount),
      ...(scene % 2 ? {frameStamps: portion('uint32', 4 * cameraCount)} : {})
    };
    const slicePlan = {
      tensorSize: [patchWidth, patchHeight],
      layout: 'NCHW',
      dtype: 'float32'
    } as const;
    const {image, frameStamp} = getGPUVideoFrameBatchCamera(graph, batch, slicePlan, camera);
    const packed = Array.from({length: cameraCount * 3 * pixels}, (_, index) => index - pixels);
    const bands = getGPUVideoFrameRGBBands(graph, image, slicePlan);
    for (const [channel, band] of bands.entries()) {
      const {values} = band.storage;
      expect(values.buffer).toBe(batch.tensor.buffer);
      const address = (values.byteOffset - start) / 4;
      const firstIndex = camera * 3 * pixels + channel * pixels;
      expect(packed.slice(address, address + values.length)).toEqual(
        Array.from({length: pixels}, (_, index) => firstIndex + index - pixels)
      );
      expect(band.validity.byteOffset).toBe(start + camera * pixels * 4);
      expect(band.validity.length).toBe(pixels);
    }
    expect(image.status.complete.byteOffset).toBe(start + camera * 4);
    expect(frameStamp?.byteOffset).toBe(scene % 2 ? start + camera * 16 : undefined);
  }
});
