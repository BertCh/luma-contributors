// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import {
  GPU_SPLAT_FRAME_RECORD_RADIUS,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  getGPUSplatCameraParameterValues,
  getSplatTileLayout,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {type makeSpatialFixture} from '../spatial-test-utils';
import {
  computeSplatFrameOnCPU,
  packSplatReferenceFrameForGPU,
  type SplatReferenceFrame,
  type SplatReferenceFrameOptions,
  type SplatReferenceScene
} from './reference/splat-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;

/** Allocate and poison all Coverage outputs, with distinct caller-owned buffers. */
export function makeCoverageViews(fixture: Fixture, pixels: number) {
  const opacity = fixture.view('float32', new Float32Array(pixels).fill(Number.NaN), 12);
  const transmittance = fixture.view('float32', new Float32Array(pixels).fill(Number.NaN));
  const alphaSum = fixture.view('float32', new Float32Array(pixels).fill(Number.NaN));
  const count = fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff));
  const validity = fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  return {
    opacity,
    transmittance,
    alphaSum,
    count,
    validity,
    candidateOverflow,
    output: {
      opacity: opacity.view,
      transmittance: transmittance.view,
      alphaSum: alphaSum.view,
      count: count.view,
      validity: validity.view,
      status: {candidateOverflow: candidateOverflow.view}
    }
  };
}

/** Compute and pack the reference frame using the same camera passed to the GPU upload. */
export function uploadReferenceCoverageFrame(
  fixture: Fixture,
  scene: SplatReferenceScene,
  camera: GPUSplatCamera,
  options: Omit<SplatReferenceFrameOptions, 'cameraPrecision'>
) {
  const reference = computeSplatFrameOnCPU(scene, camera, {...options, cameraPrecision: 'packed'});
  return {
    ...uploadCoverageFrame(fixture, packSplatReferenceFrameForGPU(reference), camera),
    reference
  };
}

/** Upload an explicitly supplied packed frame, including any synthetic CSR used by a test. */
export function uploadCoverageFrame(
  fixture: Fixture,
  frame: Pick<
    SplatReferenceFrame,
    | 'width'
    | 'height'
    | 'tileSize'
    | 'records'
    | 'tileOffsets'
    | 'sceneRows'
    | 'count'
    | 'requiredCount'
    | 'overflow'
  >,
  camera: GPUSplatCamera
) {
  const records = fixture.view('float32', frame.records, 16);
  const tileOffsets = fixture.view('uint32', frame.tileOffsets, 8);
  const sceneRows = fixture.view('uint32', frame.sceneRows, 4);
  const count = fixture.view('uint32', new Uint32Array([frame.count]));
  const requiredCount = fixture.view('uint32', new Uint32Array([frame.requiredCount]));
  const overflow = fixture.view('uint32', new Uint32Array([frame.overflow]));
  let precisionCulls = 0;
  for (
    let word = GPU_SPLAT_FRAME_RECORD_RADIUS;
    word < frame.records.length;
    word += GPU_SPLAT_FRAME_RECORD_STRIDE
  ) {
    precisionCulls += Number(Object.is(frame.records[word], -0));
  }
  const precisionCullCount = fixture.view('uint32', new Uint32Array([precisionCulls]));
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
  return {
    cameraParameters,
    records,
    tileOffsets,
    sceneRows,
    count,
    requiredCount,
    overflow,
    port: {
      width: frame.width,
      height: frame.height,
      cameraKind: camera.kind,
      rowCount: frame.records.length / GPU_SPLAT_FRAME_RECORD_STRIDE,
      tileSize: frame.tileSize,
      records: records.view,
      tileOffsets: tileOffsets.view,
      sceneRows: sceneRows.view,
      cameraParameters: cameraParameters.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        precisionCullCount: precisionCullCount.view
      }
    }
  };
}

/** Allocate an uninitialized output frame for the real frame-to-coverage graph. */
export function allocateCoverageFrame(
  fixture: Fixture,
  width: number,
  height: number,
  tileSize: number,
  rowCount: number,
  pairCapacity: number
) {
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  return {
    records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
      .view,
    tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
    sceneRows: fixture.view('uint32', new Uint32Array(pairCapacity)).view,
    status: {
      count: fixture.view('uint32', new Uint32Array(1)).view,
      requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
      overflow: fixture.view('uint32', new Uint32Array(1)).view
    }
  };
}

/** Float32 rasters agree with float64 oracles to 2e-5 absolute for these small scenes. */
export function expectCoverageValue(actual: number, expected: number, context: string) {
  expect(Number.isFinite(actual), `${context}: received ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${context}: received ${actual}, expected ${expected}`
  ).toBeLessThanOrEqual(2e-5);
}
