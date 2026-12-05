// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {packGPUFrameStamp} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUCameraRigFrames} from '../../../src/raster-analysis/camera-rig-frames/index';
import {
  getGPUVideoFrameBatchCamera,
  getGPUVideoFrameRGBBands
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeRigCamera} from '../camera-rig-frames/camera-rig-frames-reference';

it('hands a healthy camera to a model despite dropout elsewhere and preserves its padding mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  const port = <Format extends 'float32' | 'uint32'>(format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `port-${buffers.length}`, buffer, format, length)
    };
  };
  try {
    const sources = [
      {width: 3, pixels: Uint8Array.of(255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255)},
      {width: 1, pixels: Uint8Array.of(0, 255, 255, 255)}
    ].map(({width, pixels}, index) => {
      const props = {
        id: `camera-${index}`,
        width,
        height: 1,
        format: 'rgba8unorm' as const,
        usage: Texture.SAMPLE | Texture.COPY_DST
      };
      const texture = device.createTexture(props);
      textures.push(texture);
      texture.writeData(pixels);
      return {
        kind: 'texture' as const,
        view: graph.createTextureView(graph.importTexture(props, texture))
      };
    });
    const acceptance = port('uint32', 2);
    const stamps = port('uint32', 8);
    stamps.buffer.write(
      Uint32Array.of(
        ...packGPUFrameStamp({frameIndex: 1, timestampMicroseconds: 85}),
        ...packGPUFrameStamp({frameIndex: 2n ** 32n + 5n, timestampMicroseconds: -7})
      )
    );
    const tensor = port('float32', 18);
    const validity = port('uint32', 6);
    const cameraValidity = port('uint32', 2);
    const batchComplete = port('uint32', 1);
    const outputStamps = port('uint32', 8);
    const batch = {
      tensor: tensor.view,
      validity: validity.view,
      cameraValidity: cameraValidity.view,
      frameStamps: outputStamps.view,
      status: {complete: batchComplete.view}
    };
    const rig = new GPUCameraRigFrames({
      device,
      sources,
      cameras: [makeRigCamera('front', 0), makeRigCamera('side', 0)],
      toleranceMicroseconds: 1,
      model: {tensorSize: [3, 1], resizeMode: 'letterbox', fillValue: -1},
      parameters: acceptance.view,
      frameStamps: stamps.view,
      output: batch
    });
    graph.add(rig);
    const plan = rig.cameraPlans[1];
    const {image, frameStamp} = getGPUVideoFrameBatchCamera(graph, batch, plan, 1);
    if (!frameStamp) throw new Error('expected the source stamp for camera 1');
    const [red, green, blue] = getGPUVideoFrameRGBBands(graph, image, plan);
    const observed = port('float32', 9);
    const state = port('uint32', 8);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'observe-model-input',
        operation: 'observe-model-input',
        invocationCount: 3,
        bindings: [
          getWGSLKernelBinding('red', red.storage.values),
          getWGSLKernelBinding('green', green.storage.values),
          getWGSLKernelBinding('blue', blue.storage.values),
          getWGSLKernelBinding('validity', green.validity),
          getWGSLKernelBinding('complete', image.status.complete),
          getWGSLKernelBinding('observed', observed.view, 'read_write'),
          getWGSLKernelBinding('state', state.view, 'read_write'),
          getWGSLKernelBinding('stamp', frameStamp)
        ],
        body: /* wgsl */ `
let usePixel = validity[validityOffset + index] != 0u;
observed[observedOffset + index] = select(9.0, red[redOffset + index], usePixel);
observed[observedOffset + index + 3u] = select(9.0, green[greenOffset + index], usePixel);
observed[observedOffset + index + 6u] = select(9.0, blue[blueOffset + index], usePixel);
state[stateOffset + index] = u32(usePixel);
if (index == 0u) {
  state[stateOffset + 3u] = complete[completeOffset];
  state[stateOffset + 4u] = stamp[stampOffset];
  state[stateOffset + 5u] = stamp[stampOffset + 1u];
  state[stateOffset + 6u] = stamp[stampOffset + 2u];
  state[stateOffset + 7u] = stamp[stampOffset + 3u];
}
`
      })
    );
    compiled = graph.compile();
    for (const [front, side] of [
      [0, 1],
      [1, 0],
      [1, 1]
    ]) {
      acceptance.buffer.write(Uint32Array.of(front, side));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(batchComplete.buffer)).toEqual([front * side]);
      expect(await readUint32(state.buffer)).toEqual([
        0,
        side,
        0,
        side,
        5,
        1,
        0xfffffff9,
        0xffffffff
      ]);
      expect(await readFloat32(observed.buffer)).toEqual(
        side ? [9, 0, 9, 9, 1, 9, 9, 1, 9] : [9, 9, 9, 9, 9, 9, 9, 9, 9]
      );
    }
  } finally {
    compiled?.destroy();
    for (const texture of textures) texture.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
