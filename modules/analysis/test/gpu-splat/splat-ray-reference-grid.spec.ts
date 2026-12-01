// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatRayGridParameterValues,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatRayGrid,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_RAYCAST_STATUS,
  type GPUSplatOrthographicCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addRaycast,
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import {getSplatRayOnCPU} from './reference/splat-reference';
import {
  castSplatRayOnCPU,
  packSplatRayGridReferenceForGPU,
  type SplatReferenceRay
} from './reference/splat-ray-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

it('finds a candidate whose float32 support face touches the higher cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [2, 1, 1] as const;
    const packed = packSplatRayGridReferenceForGPU(
      {
        positions: [0.7, 0.5, 0.5],
        scales: [0.3, 0.3, 0.3],
        rotations: [1, 0, 0, 0],
        opacities: [1]
      },
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      dimensions
    );
    const ray: SplatReferenceRay = {
      origin: [1, 0, 0.5],
      direction: [0, 1, 0],
      tMin: 0,
      tMax: 1
    };
    const grid = uploadRaycastGrid(fixture, packed.scene, packed.settings, dimensions);
    const output = addRaycast(fixture, uploadRaycastScene(fixture, packed.scene), grid.port, [ray]);
    await fixture.run();
    const actual = await output.read();
    const expected = castSplatRayOnCPU(packed.scene, ray, packed.settings);
    expect(expected.responses.map(({row, t}) => [row, t])).toEqual([[0, 0.5]]);
    expect(
      actual.rows,
      `boundary ray row, status ${actual.codes}, opacity ${actual.opacity}`
    ).toEqual([0]);
    expect(actual.codes).toEqual([0]);
    expect(actual.loss).toEqual([0]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    // The fit and GPU opacity calculation round in float32.
    expectRaycastNumber(actual.opacity[0], expected.opacity, 3e-6, 'boundary ray opacity');
    expectRaycastNumber(actual.distances[0], 0.5, 3e-6, 'boundary ray distance');
  } finally {
    fixture.destroy();
  }
});

it('publishes a valid tile depth where an equally supported grid and raycast have no hit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = packSplatTestScene({
      positions: [0.5, 0.5, 1],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const camera: GPUSplatOrthographicCamera = {
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0],
      near: 0,
      far: 4
    };
    const side = 16;
    const supportSigma = 1;
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff));
    const frameOffsets = fixture.view('uint32', new Uint32Array(2));
    const frameRows = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const frameOverflow = scalar();
    const frame = new GPUSplatFrame({
      scene,
      width: side,
      height: side,
      tileSize: side,
      cameraKind: camera.kind,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      lowPassVariance: 0,
      supportSigma,
      output: {
        records: fixture.view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
        tileOffsets: frameOffsets.view,
        sceneRows: frameRows.view,
        status: {count: scalar().view, requiredCount: scalar().view, overflow: frameOverflow.view}
      }
    });
    fixture.graph.add(frame);

    const gridOffsets = fixture.view('uint32', new Uint32Array(2));
    const gridRows = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const gridComplete = scalar();
    const gridLoss = scalar();
    const grid = new GPUSplatRayGrid({
      scene,
      dimensions: [1, 1, 1],
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({origin: [0, 0, 0], cellSize: 4, supportSigma})
      ).view,
      output: {
        cellOffsets: gridOffsets.view,
        sceneRows: gridRows.view,
        status: {
          count: scalar().view,
          requiredCount: scalar().view,
          overflow: scalar().view,
          candidateOverflow: gridLoss.view,
          complete: gridComplete.view
        }
      }
    });
    fixture.graph.add(grid);

    const opacity = fixture.view('float32', new Float32Array(side * side));
    const depth = fixture.view('float32', new Float32Array(side * side));
    const validity = fixture.view('uint32', new Uint32Array(side * side));
    const coverageLoss = scalar();
    const depthLoss = scalar();
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        output: {opacity: opacity.view, status: {candidateOverflow: coverageLoss.view}}
      })
    );
    fixture.graph.add(
      new GPUSplatDepth({
        frame: frame.port,
        output: {
          expected: {depth: depth.view, validity: validity.view},
          status: {candidateOverflow: depthLoss.view}
        }
      })
    );
    const pixels = [
      [0.5, 0.5],
      [2.5, 0.5]
    ] as const;
    const rays = pixels.map(pixel => ({...getSplatRayOnCPU(camera, pixel), tMax: camera.far}));
    const cast = addRaycast(fixture, scene, grid.port, rays);
    await fixture.run();

    // Both rays traverse the coarse cell that lists row 0. No capacity loss explains the miss.
    expect(await readIntegers(frameOffsets.buffer)).toEqual([0, 1]);
    expect(await readIntegers(gridOffsets.buffer)).toEqual([0, 1]);
    expect(await readIntegers(frameRows.buffer)).toEqual([0]);
    expect(await readIntegers(gridRows.buffer)).toEqual([0]);
    expect(await readIntegers(gridComplete.buffer)).toEqual([1]);
    for (const loss of [frameOverflow, gridLoss, coverageLoss, depthLoss]) {
      expect(await readIntegers(loss.buffer)).toEqual([0]);
    }

    const frameOpacity = await readFloats(opacity.buffer);
    const frameDepth = await readFloats(depth.buffer);
    const frameValidity = await readIntegers(validity.buffer);
    const result = await cast.read();
    for (const pixel of [0, 2]) {
      expect(frameValidity[pixel], `frame validity at pixel ${pixel}`).toBe(1);
      expect(frameDepth[pixel], `frame depth at pixel ${pixel}`).toBe(1);
    }
    // The centre shares the cap. At x=2.5 the one tile still visits its row and Q=4.
    // The alpha budget covers float32 exp and complement rounding (under four unit roundoffs).
    expectRaycastNumber(frameOpacity[0], 0.99, 2e-7, 'frame centre opacity');
    expectRaycastNumber(frameOpacity[2], Math.exp(-2), 2e-7, 'frame offset opacity');
    expectRaycastNumber(result.opacity[0], frameOpacity[0], 2e-7, 'shared centre opacity');
    expect(result.rows).toEqual([0, 0xffffffff]);
    expect(result.distances[0]).toBe(1);
    expect(Number.isNaN(result.distances[1]), 'offset ray distance must be missing').toBe(true);
    expect(result.codes).toEqual([0, GPU_SPLAT_RAYCAST_STATUS.NO_HIT]);
    expect(result.opacity[1]).toBe(0);
    expect(result.transmission[1]).toBe(1);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
