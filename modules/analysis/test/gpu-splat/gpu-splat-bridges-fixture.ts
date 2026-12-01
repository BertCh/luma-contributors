// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatCameraParameterValues,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPUSplatFrame,
  type GPUSplatCamera,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import {expect} from 'vitest';
import {makeSpatialFixture} from '../spatial-test-utils';
import type {SplatReferenceScene} from './reference/splat-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

export type BridgeFixture = ReturnType<typeof makeSpatialFixture>;

export function makeBridgeScene(fixture: BridgeFixture, source: SplatReferenceScene) {
  const packed = packSplatTestScene(source);
  const rowCount = packed.opacities.length;
  const rotations = fixture.view('float32', packed.rotations);
  const mask = fixture.view('uint32', packed.mask ?? new Uint32Array(rowCount).fill(1));
  const positions = fixture.view('float32x3', packed.positions);
  const scene = {
    positions: positions.view,
    scales: fixture.view('float32x3', packed.scales).view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: fixture.view('float32', packed.opacities).view,
    semanticIds: packed.semanticIds ? fixture.view('uint32', packed.semanticIds).view : undefined,
    mask: mask.view
  } satisfies GPUSplatScene;
  return {scene, mask, positions};
}

export function addBridgeFrame(
  fixture: BridgeFixture,
  scene: GPUSplatScene,
  camera: GPUSplatCamera,
  width: number,
  height: number
) {
  return addBridgeFrameWithPairCapacity(fixture, scene, camera, width, height);
}

/** Adds a bridge frame with an optional deliberately bounded pair buffer. */
export function addBridgeFrameWithPairCapacity(
  fixture: BridgeFixture,
  scene: GPUSplatScene,
  camera: GPUSplatCamera,
  width: number,
  height: number,
  pairCapacity?: number
) {
  const tileSize = 8;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = scene.positions.length;
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
  const overflow = bridgeUint(fixture);
  const frame = new GPUSplatFrame({
    scene,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    width,
    height,
    tileSize,
    lowPassVariance: 0,
    output: {
      records: bridgeFloat(fixture, rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE).view,
      tileOffsets: bridgeUint(fixture, tileCount + 1).view,
      sceneRows: bridgeUint(fixture, pairCapacity ?? rowCount * tileCount).view,
      status: {
        count: bridgeUint(fixture).view,
        requiredCount: bridgeUint(fixture).view,
        overflow: overflow.view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame, overflow};
}

export function bridgeFloat(fixture: BridgeFixture, length: number) {
  return fixture.view('float32', new Float32Array(length).fill(NaN));
}

export function bridgeUint(fixture: BridgeFixture, length = 1) {
  return fixture.view('uint32', new Uint32Array(length).fill(0xffffffff));
}

export function expectBridgeNear(
  actual: number,
  expected: number,
  tolerance: number,
  label: string
) {
  const evidence = `${label}: got ${actual}, expected ${expected} ± ${tolerance}`;
  expect(Number.isFinite(actual), evidence).toBe(true);
  expect(Math.abs(actual - expected), evidence).toBeLessThanOrEqual(tolerance);
}
