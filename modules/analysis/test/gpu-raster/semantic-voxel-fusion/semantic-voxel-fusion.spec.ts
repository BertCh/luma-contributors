// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {
  getGPUSemanticVoxelFusionParameterValues,
  GPUSemanticVoxelFusion
} from '../../../src/raster-analysis/voxelization/semantic-voxel-fusion/index';
import {getGPUSplatCameraParameterValues} from '../../../src/splat-analysis/operations/splat-camera';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CLIP_GRID,
  COLLISION_GRID,
  createCancellationFrame,
  createCentralFrame,
  createCollisionFrame,
  createEncodedFaceFrame,
  createNadirEndpointFrames,
  createPlaneFrames,
  ENCODED_FACE_GRID,
  NADIR_GRID,
  PLANE_GRID
} from './semantic-voxel-fusion-fixtures';
import {
  createSemanticVoxelOracle,
  type SemanticVoxelTestFrame,
  type SemanticVoxelTestGrid
} from './semantic-voxel-fusion-oracle';

function createFixture(
  device: Device,
  volume: SemanticVoxelTestGrid,
  first: SemanticVoxelTestFrame
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const allocate = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const [columns, rows, layers] = volume.dimensions;
  const cells = columns * rows * layers;
  const words = Math.ceil(cells / 32);
  const pixelCount = first.width * first.height;
  const gridParameters = allocate('grid-placement', 'float32', 4);
  gridParameters.buffer.write(getGPUVolumeVoxelizationParameterValues(volume));
  const settings = allocate('settings', 'float32', 1);
  const camera = allocate('camera', 'float32', 24);
  const depthValues = allocate('depth', 'float32', pixelCount);
  const depthValidity = allocate('depth-validity', 'uint32', pixelCount);
  const values = allocate('features', 'float32', pixelCount * volume.featureCount);
  const mask = allocate('mask', 'uint32', pixelCount);
  const pixelWeights = allocate('pixel-weights', 'float32', pixelCount);
  const occupancy = allocate('occupancy', 'uint32', words);
  const occupancyComplete = allocate('occupancy-complete', 'uint32', 1);
  const inputComplete = allocate('input-complete', 'uint32', 1);
  const mean = allocate('mean', 'float32', cells * volume.featureCount);
  const weightSum = allocate('weight-sum', 'float32', cells);
  const validity = allocate('validity', 'uint32', cells);
  const invalidCount = allocate('invalid-count', 'uint32', 1);
  const inputIncomplete = allocate('input-incomplete', 'uint32', 1);
  const approximation = allocate('approximation', 'uint32', 1);
  const complete = allocate('complete', 'uint32', 1);

  graph.add(
    new GPUSemanticVoxelFusion({
      grid: {dimensions: volume.dimensions, parameters: gridParameters.view},
      imageGrid: {width: first.width, height: first.height},
      cameraKind: first.camera.kind,
      splatCameraParameters: camera.view,
      depth: {
        id: 'camera-z',
        format: 'float32',
        storage: {kind: 'buffer', values: depthValues.view},
        validity: depthValidity.view
      },
      featureCount: volume.featureCount,
      values: values.view,
      mask: mask.view,
      pixelWeights: pixelWeights.view,
      occupancy: occupancy.view,
      occupancyComplete: occupancyComplete.view,
      inputComplete: inputComplete.view,
      parameters: settings.view,
      output: {
        mean: mean.view,
        weightSum: weightSum.view,
        validity: validity.view,
        status: {
          invalidCount: invalidCount.view,
          inputIncomplete: inputIncomplete.view,
          approximation: approximation.view,
          complete: complete.view
        }
      }
    })
  );
  const compiled = graph.compile();

  return {
    submit(frame: SemanticVoxelTestFrame, editCamera?: (packedCamera: Float32Array) => void) {
      const packedCamera = getGPUSplatCameraParameterValues(frame.camera);
      editCamera?.(packedCamera);
      camera.buffer.write(packedCamera);
      depthValues.buffer.write(frame.depth);
      depthValidity.buffer.write(frame.depthValidity ?? new Uint32Array(pixelCount).fill(1));
      values.buffer.write(frame.values);
      mask.buffer.write(frame.mask ?? new Uint32Array(pixelCount).fill(1));
      pixelWeights.buffer.write(frame.pixelWeights ?? new Float32Array(pixelCount).fill(1));
      occupancy.buffer.write(frame.occupancy ?? new Uint32Array(words).fill(0xffffffff));
      occupancyComplete.buffer.write(new Uint32Array([frame.occupancyComplete ?? 1]));
      inputComplete.buffer.write(new Uint32Array([frame.inputComplete ?? 1]));
      settings.buffer.write(getGPUSemanticVoxelFusionParameterValues({reset: frame.reset}));
      for (const port of [invalidCount, inputIncomplete, approximation, complete]) {
        port.buffer.write(new Uint32Array([0xdeadbeef]));
      }
      submitGraph(device, compiled, undefined);
    },
    async read() {
      const [means, weights, flags, occupancyBits, invalid, upstreamLoss, approximate, completed] =
        await Promise.all([
          readFloat32(mean.buffer),
          readFloat32(weightSum.buffer),
          readUint32(validity.buffer),
          readUint32(occupancy.buffer),
          readUint32(invalidCount.buffer),
          readUint32(inputIncomplete.buffer),
          readUint32(approximation.buffer),
          readUint32(complete.buffer)
        ]);
      return {
        mean: means,
        weightSum: weights,
        validity: flags,
        occupancy: occupancyBits,
        status: {
          invalidCount: invalid[0],
          inputIncomplete: upstreamLoss[0],
          approximation: approximate[0],
          complete: completed[0]
        }
      };
    },
    readMeanBits: () => readUint32(mean.buffer),
    readStateBits: () =>
      Promise.all([
        readUint32(mean.buffer),
        readUint32(weightSum.buffer),
        readUint32(validity.buffer)
      ]),
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectState(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>,
  expected: ReturnType<ReturnType<typeof createSemanticVoxelOracle>['read']>
): void {
  expect(actual.validity).toEqual(Array.from(expected.validity));
  expect(actual.weightSum).toEqual(Array.from(expected.weightSum));
  expect(actual.mean.length).toBe(expected.mean.length);
  for (const [index, reference] of expected.mean.entries()) {
    const value = actual.mean[index];
    if (Number.isNaN(reference)) {
      expect(value).toBeNaN();
    } else {
      expect(Number.isFinite(value)).toBe(true);
      expect(Math.abs(value - reference)).toBeLessThanOrEqual(2e-6);
    }
  }
}

it('fuses repeated and conflicting plane observations while a first-visible plane occludes previous evidence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frames = createPlaneFrames();
  const fixture = createFixture(device, PLANE_GRID, frames[0]);
  const oracle = createSemanticVoxelOracle(PLANE_GRID);
  try {
    for (const frame of frames) {
      fixture.submit(frame);
      const expectedStatus = oracle.submit(frame);
      const actual = await fixture.read();
      expectState(actual, oracle.read());
      expect(actual.status).toEqual({...expectedStatus, approximation: 0});
      expect(actual.occupancy).toEqual([0xffffffff]);
    }
    const result = await fixture.read();
    expect(result.mean.slice(26, 28)).toEqual([0.1875, 0.8125]);
    expect(result.weightSum[18]).toBe(5);
    expect(result.mean.slice(36, 38)).toEqual([0, 1]);
    expect(result.validity.slice(6, 12)).toEqual([0, 0, 0, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('merges colliding signed embeddings, copies singleton words, and suppresses incomplete input and geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = createCollisionFrame();
  const fixture = createFixture(device, COLLISION_GRID, frame);
  const oracle = createSemanticVoxelOracle(COLLISION_GRID);
  try {
    fixture.submit(frame);
    const expectedStatus = oracle.submit(frame);
    const actual = await fixture.read();
    expectState(actual, oracle.read());
    expect(actual.status).toEqual({...expectedStatus, approximation: 0});
    expect(actual.occupancy).toEqual([0xa5a5a5a7]);
    const originalBits = Array.from(new Uint32Array(frame.values.buffer, 12 * 4, 3));
    expect((await fixture.readMeanBits()).slice(3)).toEqual(originalBits);
    const savedBits = await fixture.readStateBits();
    const different = {...frame, values: new Float32Array(frame.values.length).fill(6)};

    for (const incomplete of [{inputComplete: 0}, {occupancyComplete: 0}]) {
      const refused = {...different, ...incomplete};
      fixture.submit(refused);
      const refusedStatus = oracle.submit(refused);
      expect((await fixture.read()).status).toEqual({...refusedStatus, approximation: 0});
      expect(await fixture.readStateBits()).toEqual(savedBits);
    }

    fixture.submit(different, camera => {
      camera[3] = 1;
    });
    const invalidPose = await fixture.read();
    expect(invalidPose.status).toEqual({
      invalidCount: 0,
      inputIncomplete: 0,
      approximation: 0,
      complete: 0
    });
    expect(await fixture.readStateBits()).toEqual(savedBits);

    const continued = {...different, reset: false, mask: Uint32Array.of(1, 0, 0, 0, 0, 0, 0, 0)};
    fixture.submit(continued);
    const continuedStatus = oracle.submit(continued);
    const continuedResult = await fixture.read();
    expectState(continuedResult, oracle.read());
    expect(continuedResult.weightSum).toEqual([5, Math.fround(0.3)]);
    expect(continuedResult.status).toEqual({...continuedStatus, approximation: 0});

    // Clear the second occupancy bit before replay. Keep the nonzero padding as a write sentinel.
    const filtered = {...frame, occupancy: new Uint32Array([0xa5a5a5a5])};
    fixture.submit(filtered);
    const filteredStatus = oracle.submit(filtered);
    const filteredResult = await fixture.read();
    expectState(filteredResult, oracle.read());
    expect(filteredResult.status).toEqual({...filteredStatus, approximation: 0});
    expect(filteredResult.validity).toEqual([1, 0]);
    expect(filteredResult.occupancy).toEqual([0xa5a5a5a5]);
  } finally {
    fixture.destroy();
  }
});

it('reports discarded tiny products only in multiple-hit voxels and clears status on an empty replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = createCollisionFrame();
  const values = base.values.slice();
  values[0] = 2 ** -100;
  values[3] = 0;
  const frame = {...base, values, mask: new Uint32Array([1, 1, 0, 0, 0, 0, 0, 0])};
  const fixture = createFixture(device, COLLISION_GRID, frame);
  try {
    fixture.submit(frame);
    const result = await fixture.read();
    expect(result.status).toEqual({
      invalidCount: 0,
      inputIncomplete: 0,
      approximation: 1,
      complete: 0
    });
    expect(result.mean.slice(0, 3)).toEqual([0, 2, -0.5]);
    expect(result.weightSum).toEqual([4, 0]);
    fixture.submit({...frame, mask: new Uint32Array(8)});
    const empty = await fixture.read();
    expect(empty.status).toEqual({
      invalidCount: 0,
      inputIncomplete: 0,
      approximation: 0,
      complete: 1
    });
    expect(empty.weightSum).toEqual([0, 0]);
    expect(empty.validity).toEqual([0, 0]);
    expect(empty.mean.every(Number.isNaN)).toBe(true);

    const depth = frame.depth.slice();
    depth[2] = NaN;
    fixture.submit({
      ...frame,
      depth,
      mask: new Uint32Array([1, 1, 1, 1, 0, 0, 0, 0]),
      pixelWeights: new Float32Array([1, Infinity, 1, 0, 0, 0, 0, 0])
    });
    const singleton = await fixture.read();
    expect(singleton.status).toEqual({
      invalidCount: 2,
      inputIncomplete: 0,
      approximation: 0,
      complete: 0
    });
    expect(singleton.weightSum).toEqual([1, 0]);
    expect(singleton.mean.slice(0, 3)).toEqual([2 ** -100, -4, 1]);
  } finally {
    fixture.destroy();
  }
});

it('recovers the signed product residual before it can cancel a nonzero numerator', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = createCancellationFrame();
  const fixture = createFixture(device, CLIP_GRID, frame);
  const oracle = createSemanticVoxelOracle(CLIP_GRID);
  try {
    fixture.submit(frame);
    const status = oracle.submit(frame);
    const result = await fixture.read();
    expectState(result, oracle.read());
    // 4097² - 4098 * 4096 = 1, and the two weights sum to 8195.
    expect(result.weightSum[1]).toBe(8195);
    expect(Math.abs(result.mean[1] - 1 / 8195)).toBeLessThan(2e-10);
    expect(result.status).toEqual({...status, approximation: 0});
  } finally {
    fixture.destroy();
  }
});

it('flags each replay whose positive weight disappears at float32 precision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const first = {...createCentralFrame(1, 1, 256), reset: true};
  const update = createCentralFrame(1, 0, 2 ** -16);
  const fixture = createFixture(device, CLIP_GRID, first);
  const oracle = createSemanticVoxelOracle(CLIP_GRID);
  try {
    fixture.submit(first);
    oracle.submit(first);
    expect((await fixture.read()).status.complete).toBe(1);
    for (const frame of [update, update]) {
      fixture.submit(frame);
      oracle.submit(frame);
      const result = await fixture.read();
      expect(result.status).toEqual({
        invalidCount: 0,
        inputIncomplete: 0,
        approximation: 1,
        complete: 0
      });
      expect(result.weightSum[1]).toBe(256);
      expect(result.mean[1]).toBeCloseTo(1, 6);
    }
    expect(oracle.read().weightSum[1]).toBe(256 + 2 ** -15);
    expect(oracle.read().mean[1]).toBeLessThan(1);
  } finally {
    fixture.destroy();
  }
});

it('treats either signed zero weight as exclusion before validating camera-z', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = {...createCentralFrame(NaN, NaN, 0), reset: true};
  const fixture = createFixture(device, CLIP_GRID, frame);
  try {
    for (const zero of [0, -0]) {
      fixture.submit({...frame, pixelWeights: Float32Array.of(zero)});
      const result = await fixture.read();
      expect(result.status).toEqual({
        invalidCount: 0,
        inputIncomplete: 0,
        approximation: 0,
        complete: 1
      });
      expect(result.validity).toEqual([0, 0, 0, 0]);
      expect(result.weightSum).toEqual([0, 0, 0, 0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('deposits a depth equal to the encoded voxel size into the upper cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = createEncodedFaceFrame();
  const fixture = createFixture(device, ENCODED_FACE_GRID, frame);
  const oracle = createSemanticVoxelOracle(ENCODED_FACE_GRID);
  try {
    fixture.submit(frame);
    const status = oracle.submit(frame);
    const result = await fixture.read();
    expectState(result, oracle.read());
    expect(result.validity).toEqual([0, 1]);
    expect(result.mean[0]).toBeNaN();
    expect(result.mean[1]).toBe(6);
    expect(result.status).toEqual({...status, approximation: 0});
  } finally {
    fixture.destroy();
  }
});

it('includes both ordinary clip endpoints and excludes other hits inside the voxel grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frames = [0.5, 1, 2, 3].map((depth, index) => ({
    ...createCentralFrame(depth, 10 + index),
    reset: index === 0
  }));
  const fixture = createFixture(device, CLIP_GRID, frames[0]);
  const oracle = createSemanticVoxelOracle(CLIP_GRID);
  try {
    for (const frame of frames) {
      fixture.submit(frame);
      const status = oracle.submit(frame);
      const result = await fixture.read();
      expectState(result, oracle.read());
      expect(result.status).toEqual({...status, approximation: 0, complete: 1});
    }
    const result = await fixture.read();
    expect(result.validity).toEqual([0, 1, 1, 0]);
    expect(result.mean).toEqual([NaN, 11, 12, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('excludes a rounded nadir endpoint below the bottom and includes the exact face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [roundedBelow, exactFace] = createNadirEndpointFrames();
  const fixture = createFixture(device, NADIR_GRID, roundedBelow);
  const oracle = createSemanticVoxelOracle(NADIR_GRID);
  try {
    for (const frame of [roundedBelow, exactFace]) {
      fixture.submit(frame);
      const status = oracle.submit(frame);
      const result = await fixture.read();
      expectState(result, oracle.read());
      expect(result.status).toEqual({...status, approximation: 0, complete: 1});
      if (frame === roundedBelow) {
        expect(result.validity).toEqual([0, 0, 0]);
      } else {
        expect(result.validity).toEqual([0, 1, 0]);
        expect(result.mean[1]).toBe(3);
      }
    }
  } finally {
    fixture.destroy();
  }
});
