// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPUPointBuffer,
  GPU_POINT_BUFFER_EARTH_RADIUS_METERS,
  getGPUPointBufferParameterValues
} from '../../src/geospatial-analysis/point-buffer/index';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources,
  type RecordedGPUKernelSource
} from '../utils/gpu-contributor-test-utils';

const EARTH_RADIUS_METERS = GPU_POINT_BUFFER_EARTH_RADIUS_METERS;
const RADIANS_PER_DEGREE = Math.PI / 180;
const VERTICES_PER_RING = 32;
const LATITUDES = [
  -90, -89.9999, -89.9, -88, -87.14, -87.13, -87.12, -85, -80, -60, -45, -30, -0.5, 0, 0.5, 30, 45,
  60, 80, 85, 87.12, 87.13, 87.14, 88, 89.9, 89.9999, 90
];
// The last two radii are the float32 immediately below the cutoff and the cutoff itself.
const SMALL_RADII_METERS = [0.001, 0.5, 1, 10, 100, 1000, 2500, 5000, 7500, 9999.9990234375, 10000];
// 32 bearings include exact east and west as well as their immediate neighbors.
const LARGER_RADII_METERS = [10000.0009765625, 20000, 50000, 100000, 500000, 1500000, 5000000];
const MAXIMUM_DESTINATION_ERROR_METERS = 3;
// Allow four float32 relative spacings at the scale of the ring radius for intermediate rounding.
const RELATIVE_COMPONENT_MARGIN = 4 * 2 ** -23;

// The HEAD latitude calculation. Substitute only this block so each reference dispatch uses the
// same coordinates, parameters, float32 operations elsewhere in the kernel, and output bindings.
const PREVIOUS_LATITUDE_BRANCH = `var latitudeOffset: f32;
  if (cosPhi < 0.05 || delta > 0.5 * cosPhi) {
    let sineTarget = sinPhi * cosDelta + cosPhi * sinDelta * cosTheta;
    let northTerm = cosPhi * cosDelta - sinPhi * sinDelta * cosTheta;
    let targetLatitude = atan2(sineTarget, length(vec2f(northTerm, sinTheta * sinDelta)));
    latitudeOffset = targetLatitude - phi;
  } else {
    let sineDifference = -sinPhi * versine + cosPhi * sinDelta * cosTheta;
    latitudeOffset = sineDifference / cosPhi;
    for (var iteration = 0u; iteration < 2u; iteration++) {
      let cosMean = max(cos(phi + 0.5 * latitudeOffset), 1e-6);
      latitudeOffset = 2.0 * asin(clamp(sineDifference / (2.0 * cosMean), -1.0, 1.0));
    }
  }
  `;

function getGeographicKernels(route: 'packed' | 'chunked') {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const latitudeBatches =
      route === 'packed' ? [LATITUDES] : [LATITUDES.slice(0, 11), LATITUDES.slice(11)];
    const pointViews = latitudeBatches.map((latitudes, index) =>
      createTransientView(graph, `points-${index}`, 'float32x2', latitudes.length)
    );
    const offsetViews = latitudeBatches.map((latitudes, index) =>
      createTransientView(
        graph,
        `offsets-${index}`,
        'float32x2',
        latitudes.length * VERTICES_PER_RING
      )
    );
    const contributor = new GPUPointBuffer({
      points:
        route === 'packed' ? pointViews[0] : createVectorView('points', 'float32x2', pointViews),
      offsets:
        route === 'packed' ? offsetViews[0] : createVectorView('offsets', 'float32x2', offsetViews),
      parameters: createTransientView(graph, 'parameters', 'float32', 2),
      verticesPerRing: VERTICES_PER_RING,
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
    });
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(kernels).toHaveLength(latitudeBatches.length);
    return kernels.map((kernel, index) => ({
      kernel,
      points: Float32Array.from(latitudeBatches[index].flatMap(latitude => [0, latitude]))
    }));
  } finally {
    device.destroy();
  }
}

function createGeographicRunner(
  kernel: RecordedGPUKernelSource,
  points: Float32Array,
  chunked: boolean
) {
  // WgslExec treats phony assignments as writes and reads a single multi-digit workgroup size
  // as separate dimensions. Spell out all three dimensions to execute the actual dispatch shape.
  const workgroupSize = Number(/@workgroup_size\((\d+)\)/.exec(kernel.source)?.[1]);
  const source = kernel.source
    .replace(/^\s*_ = .*;$/gm, '')
    .replace(`@workgroup_size(${workgroupSize})`, `@workgroup_size(${workgroupSize}, 1, 1)`);
  const execution = new WgslExec(new WgslParser().parse(source));
  const pointCount = points.length / 2;
  const vertexCount = pointCount * VERTICES_PER_RING;
  return (radius: number) => {
    const offsets = new Float32Array(vertexCount * 2).fill(NaN);
    const parameters = getGPUPointBufferParameterValues(radius);
    const bindings = chunked
      ? {0: Uint32Array.of(0, pointCount), 1: points, 2: parameters, 3: offsets}
      : {0: points, 1: parameters, 2: offsets};
    execution.dispatchWorkgroups(
      kernel.entryPoint,
      Math.ceil(vertexCount / workgroupSize),
      {0: bindings},
      {constants: kernel.constants}
    );
    return offsets;
  };
}

/** Float64 spherical direct formula for a center on the prime meridian. */
function getDestination(latitude: number, radius: number, bearing: number): [number, number] {
  const phi = latitude * RADIANS_PER_DEGREE;
  const delta = radius / EARTH_RADIUS_METERS;
  const east = Math.sin(delta) * Math.sin(bearing);
  const north = Math.sin(delta) * Math.cos(bearing);
  const radial = Math.cos(delta);
  const meridian = radial * Math.cos(phi) - north * Math.sin(phi);
  const sineLatitude = radial * Math.sin(phi) + north * Math.cos(phi);
  return [Math.atan2(east, meridian), Math.atan2(sineLatitude, Math.hypot(east, meridian))];
}

/** Component errors in metres and great-circle separation, accounting for longitude wrapping. */
function getDestinationError(
  offsets: Float32Array,
  index: number,
  latitude: number,
  [longitude, targetLatitude]: [number, number]
) {
  const actualLatitude = (latitude + offsets[2 * index + 1]) * RADIANS_PER_DEGREE;
  const actualLongitude = offsets[2 * index] * RADIANS_PER_DEGREE;
  const latitudeDifference = actualLatitude - targetLatitude;
  const longitudeDifference = actualLongitude - longitude;
  const wrappedLongitudeDifference = Math.atan2(
    Math.sin(longitudeDifference),
    Math.cos(longitudeDifference)
  );
  const haversine =
    Math.sin(latitudeDifference / 2) ** 2 +
    Math.cos(actualLatitude) * Math.cos(targetLatitude) * Math.sin(longitudeDifference / 2) ** 2;
  return {
    latitude: EARTH_RADIUS_METERS * Math.abs(latitudeDifference),
    longitude:
      EARTH_RADIUS_METERS * Math.cos(targetLatitude) * Math.abs(wrappedLongitudeDifference),
    destination: 2 * EARTH_RADIUS_METERS * Math.asin(Math.sqrt(haversine))
  };
}

it.each([
  'packed',
  'chunked'
] as const)('GPUPointBuffer %s WGSL preserves small rings and matches the spherical destination within 3 metres', route => {
  for (const {kernel, points} of getGeographicKernels(route)) {
    const currentLatitudeBranch =
      /var latitudeOffset: f32;[\s\S]*?(?=\/\/ The common cosPhi factor)/;
    expect(kernel.source).toMatch(currentLatitudeBranch);
    const previousSource = kernel.source.replace(currentLatitudeBranch, PREVIOUS_LATITUDE_BRANCH);
    const createRunner = (source: string) =>
      createGeographicRunner({...kernel, source}, points, route === 'chunked');
    const current = createRunner(kernel.source);
    const previous = createRunner(previousSource);
    const absolute = createRunner(
      previousSource.replace('cosPhi < 0.05 || delta > 0.5 * cosPhi', 'true')
    );
    // Compare the two-refinement result even beyond its old angular cutoff wherever cosPhi
    // is large enough to use the form. Nearer the poles only the absolute branch applies.
    const refined = createRunner(
      previousSource.replace('cosPhi < 0.05 || delta > 0.5 * cosPhi', 'cosPhi < 0.05')
    );

    for (const radius of [...SMALL_RADII_METERS, ...LARGER_RADII_METERS]) {
      const offsets = current(radius);
      const absoluteOffsets = radius > 10_000 ? absolute(radius) : undefined;
      const refinedOffsets = radius > 10_000 ? refined(radius) : undefined;
      if (!absoluteOffsets) {
        expect(new Uint32Array(offsets.buffer)).toEqual(new Uint32Array(previous(radius).buffer));
      }
      for (let vertex = 0; vertex < offsets.length / 2; vertex++) {
        const latitude = points[2 * Math.floor(vertex / VERTICES_PER_RING) + 1];
        const bearing = (2 * Math.PI * (vertex % VERTICES_PER_RING)) / VERTICES_PER_RING;
        const destination = getDestination(latitude, Math.fround(radius), bearing);
        const error = getDestinationError(offsets, vertex, latitude, destination);
        const description = `latitude ${latitude}, radius ${radius}, vertex ${vertex % VERTICES_PER_RING}`;
        expect(error.destination, description).toBeLessThan(MAXIMUM_DESTINATION_ERROR_METERS);
        if (absoluteOffsets && refinedOffsets) {
          const absoluteError = getDestinationError(absoluteOffsets, vertex, latitude, destination);
          const refinedError = getDestinationError(refinedOffsets, vertex, latitude, destination);
          for (const component of ['latitude', 'longitude'] as const) {
            const bestError = Math.min(absoluteError[component], refinedError[component]);
            expect(error[component], `${description}, ${component}`).toBeLessThanOrEqual(
              bestError + RELATIVE_COMPONENT_MARGIN * radius
            );
          }
        }
      }
    }
  }
}, 30000);
