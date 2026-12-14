// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {computeLongitudeDelta} from '../../../src/analysis-core/kernels/cpu-geodesic';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computeGeodesicPairsOnCPU,
  CPUGeodesicPairsOperation
} from '../../../src/gpu-spatial-analysis/geometry-measures/cpu-geodesic-pairs-operation';
import {
  GPUGeodesicPairsOperation,
  type GeodesicPairsOperationProps
} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-pairs-operation';
import {GEODESIC_WGSL} from '../../../src/gpu-spatial-analysis/geometry-measures/geodesic-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import fixtures from './geodesic-pairs-fixture.json';

it('reduces extreme equivalent longitudes before solving each inverse model', () => {
  for (const metric of ['great-circle', 'rhumb', 'ellipsoidal'] as const) {
    const result = computeGeodesicPairsOnCPU(
      {origins: Float32Array.of(2 ** 62, 0, -176, 0), targets: new Float32Array(4)},
      {coordinateSpace: 'longitude-latitude', metric, units: 'meters'}
    );
    // Integer remainder: 2^62 mod 360 = 184 = -176 degrees. On the equator,
    // the short arc is 176*pi/180, with WGS84 equatorial radius 6378137 m.
    const expected = Math.fround(
      ((176 * Math.PI) / 180) * (metric === 'ellipsoidal' ? 6378137 : 6371008.8)
    );
    expect(Array.from(result.converged)).toEqual([1, 1]);
    expect(Array.from(result.approximation)).toEqual([0, 0]);
    expect(result.distances).toHaveLength(2);
    for (const distance of result.distances) {
      expect(Number.isFinite(distance)).toBe(true);
      expect(distance).toBe(expected);
    }
  }
});

it('preserves a tiny trip from equivalent zero and whole-turn origins', () => {
  for (const metric of ['great-circle', 'rhumb', 'ellipsoidal'] as const) {
    const result = computeGeodesicPairsOnCPU(
      {origins: Float32Array.of(0, 0, 360, 0), targets: Float32Array.of(1e-6, 0, 1e-6, 0)},
      {coordinateSpace: 'longitude-latitude', metric, units: 'meters'}
    );
    expect(result.distances).toHaveLength(2);
    const expected =
      (((metric === 'ellipsoidal' ? 6378137 : 6371008.8) * Math.PI) / 180) * Math.fround(1e-6);
    for (const distance of result.distances) {
      expect(Number.isFinite(distance)).toBe(true);
      expect(Math.abs(distance - expected)).toBeLessThan(1e-7);
    }
    expect(Array.from(result.converged)).toEqual([1, 1]);
    expect(Array.from(result.approximation)).toEqual([0, 0]);
    expect(Array.from(result.iterationLimitReached)).toEqual([0, 0]);
  }
});

it('preserves sub-ulp displacements and both bearings after removing a whole turn', () => {
  const displacement = 2 ** -50;
  for (const origin of [0, 360]) {
    expect(computeLongitudeDelta(origin, displacement)).toBe(displacement);
    expect(computeLongitudeDelta(displacement, origin)).toBe(-displacement);
  }
  const result = computeGeodesicPairsOnCPU(
    {
      origins: Float32Array.of(360, 0, 0, 0, displacement, 0, displacement, 0),
      targets: Float32Array.of(displacement, 0, displacement, 0, 360, 0, 0, 0)
    },
    {coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'meters'}
  );
  const distance = Math.fround((displacement * Math.PI * 6371008.8) / 180);
  expect([...result.distances]).toEqual([distance, distance, distance, distance]);
  expect([...result.initialBearings]).toEqual([90, 90, -90, -90]);
  expect([...result.finalBearings]).toEqual([90, 90, -90, -90]);
});

it('retains removed-turn parity for exact half-turn longitude ties', () => {
  for (const [source, destination, expected] of [
    [0, 180, 180],
    [0, 540, -180],
    [360, 180, -180],
    [360, 540, 180],
    [0, -540, 180],
    [120, -420, 180],
    [-110, 790, 180]
  ]) {
    expect(computeLongitudeDelta(source, destination)).toBe(expected);
    expect(computeLongitudeDelta(destination, source)).toBe(-expected);
  }
});

it('uses the WGSL half-turn direction for float32 rhumb endpoints on either side of a rounded tie', () => {
  const tiny = 2 ** -25;
  const sources = Float32Array.of(180, 180, -tiny, tiny, 540);
  const destinations = Float32Array.of(-tiny, tiny, 180, 180, -tiny);
  const expected = Float32Array.of(-180, -180, 180, 180, 180);
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const start = createTransientView(graph, 'starts', 'float32', sources.length);
    const end = createTransientView(graph, 'ends', 'float32', sources.length);
    const deltas = createTransientView(graph, 'deltas', 'float32', sources.length);
    memory.write(start, sources);
    memory.write(end, destinations);
    executeCommandNodesOnCPU(
      [
        createWGSLKernelNode(graph, {
          id: 'half-turn-deltas',
          operation: 'GPUGeodesicPairs',
          invocationCount: sources.length,
          bindings: [
            {name: 'starts', view: start, type: 'f32', access: 'read'},
            {name: 'ends', view: end, type: 'f32', access: 'read'},
            {name: 'deltas', view: deltas, type: 'f32', access: 'read_write'}
          ],
          declarations: GEODESIC_WGSL,
          body: 'deltas[deltasOffset + index] = geodesicLongitudeDelta(starts[startsOffset + index], ends[endsOffset + index]);'
        })
      ],
      memory
    );
    expect(memory.readFloat32(deltas)).toEqual(expected);
    expect(sources.map((source, row) => computeLongitudeDelta(source, destinations[row]))).toEqual(
      expected
    );

    const result = computeGeodesicPairsOnCPU(
      {origins: Float32Array.of(180, 0), targets: Float32Array.of(-tiny, 0)},
      {coordinateSpace: 'longitude-latitude', metric: 'rhumb'}
    );
    expect(result.initialBearings).toEqual(Float32Array.of(-90));
    expect(result.finalBearings).toEqual(Float32Array.of(-90));
    expect(result.midpoints).toEqual(Float32Array.of(90, 0));
    // This target is a binary64 value between two float32 values.
    expect(computeLongitudeDelta(180, -tiny - 2 ** -55)).toBe(180 - tiny);
  } finally {
    device.destroy();
  }
});

it('retains the previous longitude delta words on ordinary inputs', () => {
  const sources = Float32Array.from({length: 25}, (_, sample) => -177 + sample * 14.37);
  const destination = Math.fround(23.764);
  const previous = sources.map(source => {
    const difference = destination - source;
    return difference - 360 * Math.round(difference / 360);
  });
  const actual = sources.map(source => computeLongitudeDelta(source, destination));
  expect(new Uint32Array(actual.buffer)).toEqual(new Uint32Array(previous.buffer));
});

it('documents the CPU longitude convention for a coincident north-pole midpoint', () => {
  for (const metric of ['great-circle', 'ellipsoidal'] as const) {
    const result = computeGeodesicPairsOnCPU(
      {origins: new Float32Array([20, 90]), targets: new Float32Array([20, 90])},
      {coordinateSpace: 'longitude-latitude', metric}
    );
    // Both unit vectors are (0, 0, 1). JavaScript atan2(0, 0) chooses longitude 0;
    // the pole's latitude is 90 and distance is 0. WGSL leaves that atan2 unspecified,
    // so this is deliberately a CPU-only test, not a GPU longitude comparison.
    expect(Array.from(result.midpoints)).toEqual([0, 90]);
    expect(Array.from(result.distances)).toEqual([0]);
    expect(Array.from(result.converged)).toEqual([1]);
  }
});

it('matches PROJ geodesics and independent SciPy rhumb quadrature, including a near antipode', () => {
  for (const fixture of fixtures) {
    const spatialContext: GPUSpatialContext = {
      coordinateSpace: 'longitude-latitude',
      metric: fixture.model as GPUSpatialContext['metric'],
      units: 'meters'
    };
    const result = computeGeodesicPairsOnCPU(
      {origins: new Float32Array(fixture.origin), targets: new Float32Array(fixture.target)},
      spatialContext
    );
    expect(result.distances[0]).toBe(Math.fround(fixture.distance));
    expect(Math.abs(result.initialBearings[0] - fixture.initial)).toBeLessThan(1e-5);
    expect(Math.abs(result.finalBearings[0] - fixture.final)).toBeLessThan(1e-5);
    for (let component = 0; component < 2; component++)
      expect(Math.abs(result.midpoints[component] - fixture.midpoint[component])).toBeLessThan(
        1.6e-5
      );
    expect(result.converged[0]).toBe(1);
  }
});

it('preserves tiny seam differences, longitude identity and documented coincident conventions', () => {
  const origins = new Float32Array([-180, 0, 180, 0, 179.999, 0, 0, 0]);
  const targets = new Float32Array([180, 0, -180, 0, -179.999, 0, 0, 0]);
  for (const metric of ['great-circle', 'rhumb', 'ellipsoidal'] as const) {
    const result = computeGeodesicPairsOnCPU(
      {origins, targets},
      {
        coordinateSpace: 'longitude-latitude',
        metric,
        ...(metric === 'ellipsoidal' ? {} : {sphereRadius: 1})
      }
    );
    expect(result.distances[0]).toBe(0);
    expect(result.distances[1]).toBe(0);
    expect(result.distances[3]).toBe(0);
    const radius = metric === 'ellipsoidal' ? 6378137 : 1;
    const expected = (((360 - origins[4] + targets[4]) * Math.PI) / 180) * radius;
    expect(result.distances[2]).toBe(Math.fround(expected));
    expect(Array.from(result.initialBearings)).toEqual([0, 0, 90, 0]);
    expect(result.finalBearings[3]).toBe(metric === 'great-circle' ? 180 : 0);
    expect(Object.is(result.initialBearings[0], -0)).toBe(false);
  }
});

it('uses kilometer units and a caller ellipsoid', () => {
  const result = computeGeodesicPairsOnCPU(
    {origins: new Float32Array([0, 0]), targets: new Float32Array([1, 0])},
    {
      coordinateSpace: 'longitude-latitude',
      metric: 'ellipsoidal',
      units: 'kilometers',
      ellipsoid: {semiMajorAxis: 1000000, flattening: 0}
    }
  );
  expect(result.distances[0]).toBe(Math.fround((1000 * Math.PI) / 180));
  expect(result.initialBearings[0]).toBe(90);
  expect(result.finalBearings[0]).toBe(90);
  expect(Array.from(result.midpoints)).toEqual([0.5, 0]);
});

it('rejects malformed arrays and gives NaN/zero status for unspecified coordinates', () => {
  const context: GPUSpatialContext = {
    coordinateSpace: 'longitude-latitude',
    metric: 'great-circle'
  };
  expect(() =>
    computeGeodesicPairsOnCPU({origins: new Float32Array(1), targets: new Float32Array(1)}, context)
  ).toThrow(/origins/);
  expect(() =>
    computeGeodesicPairsOnCPU({origins: new Float32Array(2), targets: new Float32Array(4)}, context)
  ).toThrow(/targets/);
  const result = computeGeodesicPairsOnCPU(
    {origins: new Float32Array([0, NaN, 0, 91]), targets: new Float32Array(4)},
    context
  );
  expect(result.distances.every(Number.isNaN)).toBe(true);
  expect(result.midpoints.every(Number.isNaN)).toBe(true);
  expect(Array.from(result.converged)).toEqual([0, 0]);
});

it('validates both operation contracts at construction and CPU context/options', () => {
  const props: GeodesicPairsOperationProps = {
    id: 'pair-check',
    origins: 'origins',
    targets: 'targets',
    pairCount: 2,
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'ellipsoidal'},
    output: {distances: 'distances', midpoints: 'midpoints', status: {converged: 'converged'}}
  };
  for (const Operation of [CPUGeodesicPairsOperation, GPUGeodesicPairsOperation]) {
    expect(() => new Operation(props)).not.toThrow();
    expect(() => new Operation({...props, pairCount: 0})).toThrow(/^pair-check/);
    expect(() => new Operation({...props, output: {distances: 'origins'}})).toThrow(/^pair-check/);
    expect(() => new Operation({...props, output: {}})).toThrow(/^pair-check.*output/);
    expect(() => new Operation({...props, spatialContext: undefined as never})).toThrow(
      /^pair-check/
    );
    expect(() => new Operation({...props, maximumIterations: 0})).toThrow(
      /^pair-check.*maximumIterations/
    );
    expect(
      () =>
        new Operation({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^pair-check.*converged/);
    expect(
      () =>
        new Operation({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'native'}
        })
    ).toThrow(/^pair-check/);
  }
});
