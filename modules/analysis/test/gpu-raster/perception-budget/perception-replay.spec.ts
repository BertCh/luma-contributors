// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp,
  packGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {GPUPoseRecordConvert} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {GPUDepthTSDFFusion} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {
  IDENTITY_POSE,
  ROUNDED_GRAM_BOUNDARY_POSE
} from '../../analysis-core/contracts-camera-geometry/camera-geometry-oracle';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  DEPTH_REPROJECTION_MISSING_AGE,
  DEPTH_REPROJECTION_PARAMETER_COUNT,
  DEPTH_REPROJECTION_PIXEL_STATUS,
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
import {
  ANALYSIS_SIZE,
  createReplaySchedule,
  getReplayMaskBox,
  REPLAY_HEIGHT,
  REPLAY_STAGES,
  REPLAY_WIDTH
} from './perception-replay';
import {getReplayDepthByBruteForce, getSeededReplayDepthCases} from './replay-depth-oracle';
import {createReplayPipeline} from './replay-pipeline';
import {createProductionReplayScheduler} from './replay-scheduler';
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
  getReplayCameraToWorld,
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
    for (const unavailable of [0, 2]) {
      complete.buffer.write(Uint32Array.of(unavailable));
      fixture.submit();
      expect(await readFloat32(outputDepth.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
      expect(await readUint32(outputValidity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    }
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

function makeDepthReprojectionFixture(device: Device, width: number, height: number) {
  const fixture = makeGraphFixture(device);
  const grid = {width, height};
  const length = width * height;
  const sourceDepth = fixture.allocate('inferred-depth', 'float32', length);
  const sourceValidity = fixture.allocate('inferred-validity', 'uint32', length);
  const transform = fixture.allocate('transform', 'float32', DEPTH_REPROJECTION_TRANSFORM_LENGTH);
  const gap = fixture.allocate('frame-gap', 'uint32', 1);
  const parameters = fixture.allocate('parameters', 'float32', DEPTH_REPROJECTION_PARAMETER_COUNT);
  const projected = fixture.allocate('projected-depth', 'float32', length);
  const projectedValidity = fixture.allocate('projected-validity', 'uint32', length);
  const age = fixture.allocate('age', 'uint32', length);
  const pixelStatus = fixture.allocate('status', 'uint32', length);
  const fraction = fixture.allocate('fraction', 'float32', length);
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
  return {
    ...fixture,
    readDepthWords: () => readUint32(projected.buffer),
    async reproject(
      depth: readonly number[],
      validity: readonly number[],
      frameAdvance: number,
      frameGap = 1
    ) {
      sourceDepth.buffer.write(Float32Array.from(depth));
      sourceValidity.buffer.write(Uint32Array.from(validity));
      transform.buffer.write(getProductionReprojectionTransform(frameAdvance, 0));
      gap.buffer.write(Uint32Array.of(frameGap));
      fixture.submit();
      const [depths, usable, ages, codes, fractions] = await Promise.all([
        readFloat32(projected.buffer),
        readUint32(projectedValidity.buffer),
        readUint32(age.buffer),
        readUint32(pixelStatus.buffer),
        readFloat32(fraction.buffer)
      ]);
      return {depths, usable, ages, codes, fractions};
    }
  };
}

it('uses the lower bin just below the production half-pixel boundary and the upper bin on a tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeDepthReprojectionFixture(device, 5, 1);
  try {
    const below = 2 - 2 ** -23;
    // At x=4 the exact translated coordinates are 3.499999970197676 and 3.5.
    for (const [depth, target] of [
      [below, 3],
      [2, 4]
    ] as const) {
      const output = await fixture.reproject([0, 0, 0, 0, depth], [0, 0, 0, 0, 1], 1);
      expect(output.usable).toEqual(target === 3 ? [0, 0, 0, 1, 0] : [0, 0, 0, 0, 1]);
      expect(output.depths).toEqual(
        Array.from({length: 5}, (_, column) => (column === target ? depth : NaN))
      );
      expect(output.ages[target]).toBe(1);
      expect(output.codes[target]).toBe(DEPTH_REPROJECTION_PIXEL_STATUS.valid);
      expect(output.fractions[target]).toBe(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes one-pixel depth bounds, holes and status without leaving a prior value resident', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeDepthReprojectionFixture(device, 1, 1);
  try {
    const minimum = 2 ** -32;
    const maximum = 2 ** 32;
    for (const [depth, available, gap, expected] of [
      [minimum, 1, 1, minimum],
      [minimum - 2 ** -56, 1, 1, NaN],
      [maximum, 1, 3, maximum],
      [maximum + 2 ** 9, 1, 1, NaN],
      [2 ** 33, 1, 1, NaN],
      [4, 0, 1, NaN],
      [4, 1, 0, NaN],
      [NaN, 1, 1, NaN],
      [Infinity, 1, 1, NaN],
      [-1, 1, 1, NaN],
      [0, 1, 1, NaN],
      [minimum, 1, 1, minimum]
    ] as const) {
      const valid = Number.isFinite(expected);
      const result = await fixture.reproject([depth], [available], 0, gap);
      expect(result).toEqual({
        depths: [expected],
        usable: [Number(valid)],
        ages: [valid ? gap : DEPTH_REPROJECTION_MISSING_AGE],
        codes: [
          valid ? DEPTH_REPROJECTION_PIXEL_STATUS.valid : DEPTH_REPROJECTION_PIXEL_STATUS.hole
        ],
        fractions: [Number(valid)]
      });
      if (!valid) expect(await fixture.readDepthWords()).toEqual([0x7fc00000]);
    }
  } finally {
    fixture.destroy();
  }
});

it('carries fractional mask motion and source-frame age across dropped frames and reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = createReplayPipeline(device);
  try {
    const count = ANALYSIS_SIZE ** 2;
    const mask = new Uint32Array(count).fill(GPU_BACKGROUND_LABEL);
    const target = 5 * ANALYSIS_SIZE + 2;
    mask[target + 1] = 0;
    const rgba = new Uint8Array(REPLAY_WIDTH * REPLAY_HEIGHT * 4);
    const horizontal = new Float32Array(count).fill(0.25);
    const vertical = new Float32Array(count);
    const validity = new Uint32Array(count).fill(1);
    const schedule = createReplaySchedule(6, 4);
    const snapshots = [];
    for (const replay of [0, 1]) {
      pipeline.reset();
      for (const frameIndex of [0, 2, 5]) {
        const step = schedule[frameIndex];
        pipeline.startFrame(step, {
          mask,
          maskBox: getReplayMaskBox(mask),
          rgba,
          cameraToWorld: getReplayCameraToWorld(frameIndex),
          stamp: packGPUFrameStamp({
            frameIndex,
            timestampMicroseconds: step.timestampMicroseconds
          })
        });
        if (frameIndex > 0) {
          pipeline.flowInput.horizontal.write(horizontal);
          pipeline.flowInput.vertical.write(vertical);
          pipeline.flowInput.validity.write(validity);
          pipeline.flowInput.complete.write(Uint32Array.of(1));
        }
        const encoder = device.createCommandEncoder();
        try {
          if (frameIndex > 0)
            pipeline.stages.get('maskPropagation')!.encode(encoder, {parameters: undefined});
          pipeline.endFrame(encoder, step, frameIndex > 0 ? ['maskPropagation'] : []);
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
        expect(await readUint32(pipeline.objectAge, 1)).toEqual([frameIndex]);
        if (frameIndex > 0) {
          const values = await readUint32(pipeline.propagatedMask.values);
          const maskValidity = await readUint32(pipeline.propagatedMask.validity);
          // Nearest-centre gather from column 2 sees column 2 at 2.25,
          // then column 3 at 2.50. Slot zero is live even with a background neighbour.
          expect(values.slice(target, target + 2)).toEqual(
            frameIndex === 2 ? [GPU_BACKGROUND_LABEL, 0] : [0, GPU_BACKGROUND_LABEL]
          );
          expect(maskValidity[frameIndex === 2 ? target + 1 : target]).toBe(1);
          const snapshot = {values, maskValidity};
          if (replay === 0) snapshots.push(snapshot);
          else expect(snapshot).toEqual(snapshots[frameIndex === 2 ? 0 : 1]);
        }
      }
    }
  } finally {
    pipeline.destroy();
  }
});

it('matches a brute-force nearest-depth and validity oracle for 24 seeded frames on one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frames = getSeededReplayDepthCases();
  const {width, height} = frames[0];
  const fixture = makeDepthReprojectionFixture(device, width, height);
  try {
    for (const [index, frame] of frames.entries()) {
      const expected = getReplayDepthByBruteForce(frame);
      const gap = 1 + (index % 3);
      const result = await fixture.reproject(frame.depth, frame.validity, frame.advance, gap);
      // The depth output is an input binary32 word: parallel camera axes and pure X
      // translation keep Z exactly invariant. Comparisons need no float tolerance.
      expect(result.depths).toEqual(expected.depths);
      expect(result.usable).toEqual(expected.usable);
      expect(result.ages).toEqual(
        expected.usable.map(usable => (usable ? gap : DEPTH_REPROJECTION_MISSING_AGE))
      );
      expect(result.fractions).toEqual(expected.usable);
      for (const [pixel, usable] of expected.usable.entries()) {
        if (usable) expect(result.codes[pixel]).toBe(DEPTH_REPROJECTION_PIXEL_STATUS.valid);
        else
          expect([
            DEPTH_REPROJECTION_PIXEL_STATUS.hole,
            DEPTH_REPROJECTION_PIXEL_STATUS.disocclusion,
            DEPTH_REPROJECTION_PIXEL_STATUS.outside
          ]).toContain(result.codes[pixel]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps mask history paired with its color frame across a skipped propagation and a seek', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pipeline = createReplayPipeline(device);
  try {
    const admit = createProductionReplayScheduler();
    const schedule = createReplaySchedule(9, 4);
    const count = ANALYSIS_SIZE ** 2;
    const target = 5 * ANALYSIS_SIZE + 3;
    const mask = new Uint32Array(count).fill(GPU_BACKGROUND_LABEL);
    mask[target] = 0;
    const vertical = new Float32Array(count);
    const validity = new Uint32Array(count).fill(1);
    for (const [position, index] of [0, 1, 2, 3, 4, 5, 6, 7, 8, 3, 4].entries()) {
      const frame = schedule[index];
      if (index === 8 || position === 10) {
        expect(await readFloat32(pipeline.flowInput.referenceColor, 1)).toEqual([
          position === 10 ? 0 : 1
        ]);
      }
      const rgba = new Uint8Array(REPLAY_WIDTH * REPLAY_HEIGHT * 4);
      for (let alpha = 3; alpha < rgba.length; alpha += 4) {
        rgba[alpha - 3] = index === 6 || index === 4 || index === 8 ? 255 : 0;
        rgba[alpha] = 255;
      }
      pipeline.startFrame(frame, {
        rgba,
        mask,
        maskBox: getReplayMaskBox(mask),
        cameraToWorld: getReplayCameraToWorld(index),
        stamp: packGPUFrameStamp({
          frameIndex: index,
          timestampMicroseconds: frame.timestampMicroseconds
        })
      });
      const encoder = device.createCommandEncoder();
      try {
        const {step, stages, admissions} = admit(
          frame,
          stage => {
            if (stage === 'preprocessing')
              pipeline.stages.get(stage)!.encode(encoder, {parameters: undefined});
            if (stage === 'maskPropagation') {
              pipeline.flowInput.horizontal.write(
                new Float32Array(count).fill(index === 5 ? 1.25 : 0)
              );
              pipeline.flowInput.vertical.write(vertical);
              pipeline.flowInput.validity.write(validity);
              pipeline.flowInput.complete.write(Uint32Array.of(1));
              pipeline.stages.get(stage)!.encode(encoder, {parameters: undefined});
            }
          },
          index === 7 || index === 8
            ? [
                {
                  stageId: 'maskPropagation',
                  submittedFrameId: index === 7 ? 4 : 5,
                  resolutionIndex: 0,
                  gpuTimeMilliseconds: index === 7 ? 17 : 1
                }
              ]
            : undefined
        );
        pipeline.endFrame(encoder, step, stages);
        device.submit(encoder.finish());
        if (index === 7) {
          expect(admissions.status['maskPropagation']).toBe('budget');
          expect(await readUint32(pipeline.objectAge, 1)).toEqual([0]);
        }
        if (index === 8) {
          expect(admissions.outputs['maskPropagation']).toMatchObject({
            sourceFrameId: 6,
            ageFrames: 2
          });
          expect(await readUint32(pipeline.objectAge, 1)).toEqual([2]);
          const labels = await readUint32(pipeline.propagatedMask.values);
          expect(labels.slice(target - 1, target + 1)).toEqual([GPU_BACKGROUND_LABEL, 0]);
          expect((await readUint32(pipeline.propagatedMask.validity))[target]).toBe(1);
        }
        if (position >= 9) {
          expect(step).toMatchObject({maskSourceFrame: null, maskAge: null});
          expect(admissions.outputs['maskPropagation']).toBeUndefined();
          expect(stages.includes('opticalFlow')).toBe(position === 10);
        }
      } finally {
        encoder.destroy();
      }
    }
  } finally {
    pipeline.destroy();
  }
});

it('accepts the host-packed near-boundary pose in conversion, reprojection, and fusion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeGraphFixture(device);
  const grid = {width: 1, height: 1};
  const pose = fixture.allocate('pose', 'float32', 12);
  const converted = fixture.allocate('converted', 'float32', 12);
  const rowStatus = fixture.allocate('row-status', 'uint32', 1);
  const source = fixture.allocate('source', 'float32', 1);
  const usable = fixture.allocate('usable', 'uint32', 1);
  const projected = fixture.allocate('projected', 'float32', 1);
  const projectedValidity = fixture.allocate('projected-validity', 'uint32', 1);
  const gap = fixture.allocate('gap', 'uint32', 1);
  const reprojectionParameters = fixture.allocate(
    'parameters',
    'float32',
    DEPTH_REPROJECTION_PARAMETER_COUNT
  );
  const intrinsics = fixture.allocate('intrinsics', 'float32', 4);
  const placement = fixture.allocate('placement', 'float32', 4);
  const distance = fixture.allocate('distance', 'float32', 1);
  const weight = fixture.allocate('weight', 'float32', 1);
  const fusionValidity = fixture.allocate('fusion-validity', 'uint32', 1);
  const invalidParameters = fixture.allocate('invalid-parameters', 'uint32', 1);
  const complete = fixture.allocate('complete', 'uint32', 1);
  try {
    fixture.graph.add(
      new GPUPoseRecordConvert({
        mode: 'invert',
        poseCount: 1,
        records: pose.view,
        output: {records: converted.view, rowStatus: rowStatus.view}
      })
    );
    addProductionDepthReprojection(
      fixture.graph,
      grid,
      {depth: source.view, validity: usable.view},
      pose.view,
      gap.view,
      reprojectionParameters.view,
      {
        depth: projected.view,
        validity: projectedValidity.view,
        age: fixture.allocate('age', 'uint32', 1).view,
        propagatedFraction: fixture.allocate('fraction', 'float32', 1).view,
        pixelStatus: fixture.allocate('pixel-status', 'uint32', 1).view
      }
    );
    fixture.graph.add(
      new GPUDepthTSDFFusion({
        image: grid,
        depth: {
          id: 'depth',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view},
          validity: usable.view
        },
        cameraToWorld: pose.view,
        intrinsics: intrinsics.view,
        grid: {dimensions: [1, 1, 1], parameters: placement.view},
        truncation: 0.125,
        maximumWeight: 4,
        output: {
          distances: distance.view,
          weights: weight.view,
          validity: fusionValidity.view,
          status: {
            count: fixture.allocate('count', 'uint32', 1).view,
            complete: complete.view,
            invalidParameters: invalidParameters.view,
            inputIncomplete: fixture.allocate('input-incomplete', 'uint32', 1).view,
            invalidCount: fixture.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    source.buffer.write(Float32Array.of(1));
    usable.buffer.write(Uint32Array.of(1));
    gap.buffer.write(Uint32Array.of(1));
    reprojectionParameters.buffer.write(getProductionReprojectionParameters(grid));
    intrinsics.buffer.write(Float32Array.of(64, 64, 0, 0));
    placement.buffer.write(
      getGPUVolumeVoxelizationParameterValues({origin: [-0.5, -0.5, 0.5], voxelSize: 1})
    );
    const above = Float32Array.from(IDENTITY_POSE);
    above[1] = Math.fround(0.002);
    const below = above.slice();
    below[1] -= 2 ** -32;
    const diagonal = Float32Array.from(IDENTITY_POSE);
    diagonal[4] = Math.fround(Math.sqrt(0.002));
    diagonal[1] = -diagonal[4];
    for (const [record, valid] of [
      [Float32Array.from(IDENTITY_POSE), true],
      [below, true],
      [ROUNDED_GRAM_BOUNDARY_POSE, true],
      [above, false],
      [diagonal, false]
    ] as const) {
      if (valid) expect(packGPUPoseRecord(record)).toEqual(record);
      else expect(() => packGPUPoseRecord(record)).toThrow('within 0.002');
      pose.buffer.write(record);
      weight.buffer.write(Float32Array.of(0));
      fixture.submit();
      expect(await readUint32(rowStatus.buffer)).toEqual([Number(!valid)]);
      expect(await readUint32(invalidParameters.buffer)).toEqual([Number(!valid)]);
      expect(await readUint32(complete.buffer)).toEqual([Number(valid)]);
      expect(await readUint32(projectedValidity.buffer)).toEqual([Number(valid)]);
      expect(await readFloat32(projected.buffer)).toEqual([valid ? 1 : NaN]);
      expect(await readFloat32(weight.buffer)).toEqual([Number(valid)]);
    }
  } finally {
    fixture.destroy();
  }
});
