// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import {
  GPUSplatRaycast,
  getGPUSplatRaycastParameterValues,
  type GPUSplatRaycastProps,
  type GPUSplatRaycastSettings,
  type GPUSplatRayGridSettings
} from '@luma-contributors/analysis/splat-analysis';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import type {SplatReferenceScene} from './reference/splat-reference';
import {
  packSplatRayGridReferenceForGPU,
  type SplatReferenceRay
} from './reference/splat-ray-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;
type Dimensions = readonly [number, number, number];

export function uploadRaycastScene(fixture: SpatialFixture, scene: SplatReferenceScene) {
  const rotations = uploadRaycastPacked(fixture, 'float32x4', Float32Array.from(scene.rotations));
  return {
    positions: fixture.view('float32x3', Float32Array.from(scene.positions)).view,
    scales: fixture.view('float32x3', Float32Array.from(scene.scales)).view,
    rotations: rotations.view,
    opacities: fixture.view('float32', Float32Array.from(scene.opacities)).view,
    mask: scene.mask ? fixture.view('uint32', Uint32Array.from(scene.mask)).view : undefined
  };
}

function uploadRaycastPacked<Format extends 'float32x2' | 'float32x4'>(
  fixture: SpatialFixture,
  format: Format,
  data: Float32Array
) {
  const stride = format === 'float32x2' ? 2 : 4;
  const {buffer, view} = fixture.view('float32', data.length ? data : new Float32Array(stride));
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {format, length: data.length / stride})
  };
}

export function uploadRaycastGrid(
  fixture: SpatialFixture,
  scene: SplatReferenceScene,
  settings: GPUSplatRayGridSettings,
  dimensions: Dimensions
) {
  const packed = packSplatRayGridReferenceForGPU(scene, settings, dimensions);
  const {lists} = packed;
  const scalar = (value: number) => fixture.view('uint32', Uint32Array.of(value));
  const overflow = scalar(lists.overflow);
  const candidateOverflow = scalar(0);
  const complete = scalar(Number(!lists.overflow));
  return {
    ...packed,
    overflow,
    candidateOverflow,
    complete,
    port: {
      dimensions,
      rowCount: packed.scene.opacities.length,
      parameters: fixture.view('float32', packed.parameters).view,
      cellOffsets: fixture.view('uint32', lists.cellOffsets).view,
      sceneRows: fixture.view('uint32', lists.sceneRows).view,
      status: {
        count: scalar(lists.count).view,
        requiredCount: scalar(lists.requiredCount).view,
        overflow: overflow.view,
        candidateOverflow: candidateOverflow.view,
        complete: complete.view,
        invalidCount: scalar(lists.invalidCount).view
      }
    }
  };
}

export function makeRaycastOutputs(fixture: SpatialFixture, count: number) {
  const floats = () => fixture.view('float32', new Float32Array(count));
  const vectors = () => fixture.view('float32x3', new Float32Array(count * 3));
  const transmittances = floats();
  const opacities = floats();
  const hitDistances = floats();
  const hitPositions = vectors();
  const hitNormals = vectors();
  const densityIntegrals = floats();
  const hitRows = fixture.view('uint32', new Uint32Array(count));
  const status = fixture.view('uint32', new Uint32Array(count));
  const candidateOverflow = fixture.view('uint32', Uint32Array.of(0));
  return {
    output: {
      transmittances: transmittances.view,
      opacities: opacities.view,
      hitDistances: hitDistances.view,
      hitRows: hitRows.view,
      hitPositions: hitPositions.view,
      hitNormals: hitNormals.view,
      densityIntegrals: densityIntegrals.view,
      rowStatus: status.view,
      status: {candidateOverflow: candidateOverflow.view}
    },
    async read() {
      const [transmission, opacity, distances, positions, normals, density, rows, codes, loss] =
        await Promise.all([
          readFloats(transmittances.buffer),
          readFloats(opacities.buffer),
          readFloats(hitDistances.buffer),
          readFloats(hitPositions.buffer),
          readFloats(hitNormals.buffer),
          readFloats(densityIntegrals.buffer),
          readIntegers(hitRows.buffer),
          readIntegers(status.buffer),
          readIntegers(candidateOverflow.buffer)
        ]);
      return {transmission, opacity, distances, positions, normals, density, rows, codes, loss};
    }
  };
}

export function addRaycast(
  fixture: SpatialFixture,
  scene: GPUSplatRaycastProps['scene'],
  rayGrid: GPUSplatRaycastProps['rayGrid'],
  rays: readonly SplatReferenceRay[],
  opts: Pick<
    GPUSplatRaycastProps,
    'id' | 'hitMode' | 'maximumCellResponses' | 'maximumCellSplats' | 'maximumRayCells'
  > = {},
  settings: GPUSplatRaycastSettings = {},
  endpointForm = false
) {
  const outputs = makeRaycastOutputs(fixture, rays.length);
  const origins = fixture.view('float32x3', Float32Array.from(rays.flatMap(ray => ray.origin)));
  const directions = fixture.view(
    'float32x3',
    Float32Array.from(rays.flatMap(ray => ray.direction))
  );
  const segments = uploadRaycastPacked(
    fixture,
    'float32x2',
    Float32Array.from(rays.flatMap(ray => [ray.tMin ?? 0, ray.tMax ?? 50]))
  );
  const targets = endpointForm
    ? fixture.view(
        'float32x3',
        Float32Array.from(
          rays.flatMap(ray => {
            const length = Math.hypot(...ray.direction) || 1;
            return ray.origin.map(
              (origin, axis) => origin + (ray.direction[axis] / length) * (ray.tMax ?? 50)
            );
          })
        )
      )
    : undefined;
  const parameters = fixture.view('float32', getGPUSplatRaycastParameterValues(settings));
  fixture.graph.add(
    new GPUSplatRaycast({
      ...opts,
      scene,
      rayGrid,
      origins: origins.view,
      ...(targets
        ? {rayForm: 'segment-endpoints', targets: targets.view}
        : {directions: directions.view, segments: segments.view}),
      parameters: parameters.view,
      output: outputs.output
    })
  );
  return {...outputs, origins, directions, parameters};
}

export function expectRaycastNumber(
  actual: number,
  expected: number,
  tolerance: number,
  label: string
) {
  expect(Number.isFinite(actual), `${label} expected finite ${expected}, observed ${actual}`).toBe(
    true
  );
  expect(
    Math.abs(actual - expected),
    `${label} expected ${expected}, observed ${actual}, tolerance ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}
