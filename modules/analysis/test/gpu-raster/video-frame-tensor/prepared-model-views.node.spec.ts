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
