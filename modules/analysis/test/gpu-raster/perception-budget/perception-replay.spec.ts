// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  DEPTH_REPROJECTION_PARAMETER_COUNT,
  DEPTH_REPROJECTION_TRANSFORM_LENGTH
} from '../../../src/raster-analysis/depth-reprojection/index';
import {VIDEO_FRAME_IDENTITY_WORD_COUNT} from '../../../src/raster-analysis/video-frame-tensor/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {REPLAY_STAGES} from './perception-replay';
import {addReplayDepthCalibration} from './replay-depth';
import {
  addReplayOutputSummary,
  addReplayStageCounter,
  decodeReplayOutputSummary,
  REPLAY_OUTPUT_SUMMARY_WORDS
} from './replay-evidence';
import {
  addProductionDepthReprojection,
  addProductionVideoTensor,
  getProductionReprojectionParameters,
  getProductionReprojectionTransform,
  PRODUCTION_VIDEO_TEXTURE_FORMAT
} from './replay-production-stages';
import {REPLAY_TEXTURE_USAGE, uploadReplayVideoFrame} from './replay-video-tensor';

function makeGraphFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  return {
    graph,
    allocate<Format extends 'float32' | 'uint32' | 'float32x3'>(
      id: string,
      format: Format,
      length: number
    ) {
      const buffer = createOutputBuffer(device, format === 'float32x3' ? 3 * length : length);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
      return compiled.stats;
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('uses the production video and depth-reprojection adapters with caller frame identity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeGraphFixture(device);
  const texture = device.createTexture({
    format: PRODUCTION_VIDEO_TEXTURE_FORMAT,
    width: 4,
    height: 4,
    usage: REPLAY_TEXTURE_USAGE
  });
  try {
    const tensor = fixture.allocate('video-tensor', 'float32', 12);
    const videoValidity = fixture.allocate('video-validity', 'uint32', 4);
    const complete = fixture.allocate('video-complete', 'uint32', 1);
    const stamp = fixture.allocate('video-stamp', 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
    const identity = fixture.allocate('video-identity', 'uint32', VIDEO_FRAME_IDENTITY_WORD_COUNT);
    const stampWords = packGPUFrameStamp({frameIndex: 5, timestampMicroseconds: 166_667});
    stamp.buffer.write(stampWords);
    addProductionVideoTensor(fixture.graph, texture, [2, 2], stamp.view, {
      tensor: tensor.view,
      validity: videoValidity.view,
      status: {complete: complete.view},
      frameIdentity: identity.view
    });
    const rgba = new Uint8Array(4 * 4 * 4);
    for (let index = 0; index < 16; index++)
      rgba.set([index === 5 ? 200 : 0, 64, 128, 255], 4 * index);
    uploadReplayVideoFrame(texture, rgba, 166_667);

    const grid = {width: 4, height: 1};
    const sourceDepth = fixture.allocate('production-inferred-depth', 'float32', 4);
    const sourceValidity = fixture.allocate('production-inferred-validity', 'uint32', 4);
    const transform = fixture.allocate(
      'depth-transform',
      'float32',
      DEPTH_REPROJECTION_TRANSFORM_LENGTH
    );
    const gap = fixture.allocate('depth-frame-gap', 'uint32', 1);
    const parameters = fixture.allocate(
      'depth-parameters',
      'float32',
      DEPTH_REPROJECTION_PARAMETER_COUNT
    );
    const projected = fixture.allocate('production-depth', 'float32', 4);
    const projectedValidity = fixture.allocate('production-validity', 'uint32', 4);
    const age = fixture.allocate('production-age', 'uint32', 4);
    const pixelStatus = fixture.allocate('production-status', 'uint32', 4);
    const fraction = fixture.allocate('production-fraction', 'float32', 4);
    sourceDepth.buffer.write(Float32Array.of(0, 0, 0, 2));
    sourceValidity.buffer.write(Uint32Array.of(0, 0, 0, 1));
    transform.buffer.write(getProductionReprojectionTransform(5, 3));
    gap.buffer.write(Uint32Array.of(2));
    parameters.buffer.write(getProductionReprojectionParameters(grid));
    addProductionDepthReprojection(
      fixture.graph,
      grid,
      {depth: sourceDepth.view, validity: sourceValidity.view},
      transform.view,
      gap.view,
      parameters.view,
      {
        depth: projected.view,
        validity: projectedValidity.view,
        age: age.view,
        pixelStatus: pixelStatus.view,
        propagatedFraction: fraction.view
      }
    );
    const stats = fixture.submit();
    expect(stats.nodeOrder).toContain('production-video-frame-tensor-horizontal');
    expect(stats.nodeOrder).toContain('production-depth-reprojection-project');
    expect((await readUint32(identity.buffer)).slice(0, 8)).toEqual([...stampWords, 4, 4, 2, 2]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(Math.abs((await readFloat32(tensor.buffer))[0] - 50 / 255)).toBeLessThan(1 / 255 + 1e-6);
    expect(await readUint32(projectedValidity.buffer)).toEqual([0, 0, 1, 0]);
    expect((await readFloat32(projected.buffer))[2]).toBe(2);
    expect((await readUint32(age.buffer))[2]).toBe(2);
    expect((await readFloat32(fraction.buffer))[2]).toBe(1);
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});

it('rejects valid-marked nonfinite inverse depth before calibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeGraphFixture(device);
  try {
    const relative = fixture.allocate('relative-depth', 'float32', 6);
    const inputValidity = fixture.allocate('input-validity', 'uint32', 6);
    const complete = fixture.allocate('model-complete', 'uint32', 1);
    const outputDepth = fixture.allocate('metric-depth', 'float32', 6);
    const outputValidity = fixture.allocate('metric-validity', 'uint32', 6);
    relative.buffer.write(Float32Array.of(Infinity, NaN, -1, 0.5, 1, 0));
    inputValidity.buffer.write(Uint32Array.of(1, 1, 1, 1, 1, 1));
    complete.buffer.write(Uint32Array.of(1));
    addReplayDepthCalibration(
      fixture.graph,
      {depth: relative.view, validity: inputValidity.view, complete: complete.view},
      {depth: outputDepth.view, validity: outputValidity.view}
    );
    fixture.submit();
    const calibrated = await readFloat32(outputDepth.buffer);
    expect(calibrated.slice(0, 3)).toEqual([0, 0, 0]);
    expect(Math.abs(calibrated[3] - 4 / 3)).toBeLessThan(1e-6);
    expect(calibrated.slice(4)).toEqual([1, 2]);
    expect(await readUint32(outputValidity.buffer)).toEqual([0, 0, 0, 1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('records a GPU execution and distinguishes mask holes, invalid positions, and voxel weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeGraphFixture(device);
  try {
    const maskCoverage = fixture.allocate('mask-coverage', 'uint32', 3);
    const positions = fixture.allocate('positions', 'float32x3', 3);
    const pointValidity = fixture.allocate('point-validity', 'uint32', 3);
    const weights = fixture.allocate('volume-weights', 'float32', 4);
    const summary = fixture.allocate('summary', 'uint32', REPLAY_OUTPUT_SUMMARY_WORDS);
    const counts = fixture.allocate('stage-counts', 'uint32', REPLAY_STAGES.length);
    maskCoverage.buffer.write(Uint32Array.of(0, 1, 2));
    positions.buffer.write(Float32Array.of(1, 2, 3, 0, Infinity, 0, 0, 0, 0));
    pointValidity.buffer.write(Uint32Array.of(1, 1, 0));
    weights.buffer.write(Float32Array.of(0, 1, 3, NaN));
    addReplayOutputSummary(
      fixture.graph,
      {
        maskCoverage: maskCoverage.view,
        positions: positions.view,
        pointValidity: pointValidity.view,
        volumeWeights: weights.view
      },
      summary.view
    );
    addReplayStageCounter(fixture.graph, counts.view, 'fusion', summary.view);
    fixture.submit();
    expect(await readUint32(counts.buffer)).toEqual([0, 0, 0, 0, 0, 0, 1]);
    expect(decodeReplayOutputSummary(await readUint32(summary.buffer))).toEqual({
      coveredMaskPixels: 1,
      finiteValidPoints: 1,
      maximumVoxelWeight: 3
    });
    summary.buffer.write(new Uint32Array(REPLAY_OUTPUT_SUMMARY_WORDS));
    fixture.submit();
    expect(await readUint32(counts.buffer)).toEqual([0, 0, 0, 0, 0, 0, 2]);
  } finally {
    fixture.destroy();
  }
});
