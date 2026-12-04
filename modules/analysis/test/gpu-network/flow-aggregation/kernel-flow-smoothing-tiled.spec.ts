// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUKernelFlowSmoothingParameterValues,
  GPUKernelFlowSmoothing
} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';
import {
  computeFlowSmoothingOracle,
  makeBoundaryShellFlowSmoothingScene,
  makeSparseFlowSmoothingScene,
  TILED_FLOW_TEST_ZONE_COUNT
} from './kernel-flow-smoothing-tiled-oracle';

function expectFloatRows(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number
) {
  expect(actual.length).toBe(expected.length);
  for (let row = 0; row < expected.length; row++) {
    const value = actual[row];
    const reference = expected[row];
    if (Number.isNaN(reference) && Number.isNaN(value)) continue;
    if (
      !Number.isFinite(value) ||
      !Number.isFinite(reference) ||
      Math.abs(reference - value) > tolerance * Math.max(1, Math.abs(reference))
    ) {
      throw new Error(`row ${row}: expected ${reference}, received ${value}`);
    }
  }
}

it('matches sparse OD sums above 1,024 zones and clears the graph on empty replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  const scene = makeSparseFlowSmoothingScene();
  const zoneCount = TILED_FLOW_TEST_ZONE_COUNT;
  const expected = computeFlowSmoothingOracle(scene);
  try {
    const originZoneIds = input('origins', 'uint32', [
      ...scene.flows.map(flow => flow[0]),
      zoneCount,
      0,
      0,
      0
    ]);
    const destinationZoneIds = input('destinations', 'uint32', [
      ...scene.flows.map(flow => flow[1]),
      0,
      0,
      10,
      64
    ]);
    const weights = input('weights', 'float32', [
      ...scene.flows.map(flow => flow[2]),
      99,
      Infinity,
      99,
      99
    ]);
    // Only the live prefix requires distinct pairs. The tail includes a repeated coordinate.
    const count = input('count', 'uint32', [scene.flows.length + 2]);
    const inputComplete = input('input-complete', 'uint32', [0]);
    const complete = output('complete', 'uint32');
    const smoothed = output('smoothed', 'float32', zoneCount ** 2);
    const radii = output('radii', 'float32', zoneCount);
    graph.add(
      new GPUKernelFlowSmoothing({
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          sphereRadius: scene.sphereRadius
        },
        positions: input('positions', 'float32x2', Array.from(scene.positions)),
        locationWeights: input('location-weights', 'float32', Array.from(scene.locationWeights)),
        parameters: input(
          'parameters',
          'float32',
          Array.from(getGPUKernelFlowSmoothingParameterValues(scene))
        ),
        flows: {
          kind: 'pairs',
          originZoneIds,
          destinationZoneIds,
          weights,
          status: {
            count,
            overflow: input('overflow', 'uint32', [0]),
            candidateOverflow: input('candidate-overflow', 'uint32', [0]),
            complete: inputComplete
          }
        },
        output: {smoothed, radii, status: {complete}}
      })
    );
    context.run();
    // Inherited incompleteness clears the certificate while preserving the bounded mean.
    expect(await read(complete)).toEqual([0]);
    expectFloatRows(await read(radii), expected.radii, 1e-6);
    const first = await read(smoothed);
    expectFloatRows(first, expected.smoothed, 2e-5);
    expect(first[63 * zoneCount + 64]).not.toBeCloseTo(first[64 * zoneCount + 63], 4);
    // The exact numerator exceeds float32 range before division.
    expect(first[1024 * zoneCount + 10] / 2 ** 127).toBeCloseTo(1, 5);

    write(count, [0]);
    write(inputComplete, [1]);
    context.run();
    expect(await read(complete)).toEqual([1]);
    const empty = await read(smoothed);
    expect(empty.length).toBe(zoneCount ** 2);
    expect(empty.every(value => value === 0)).toBe(true);
    expectFloatRows(await read(radii), expected.radii, 1e-6);
  } finally {
    context.destroy();
  }
}, 90_000);

it('checks a signed shell across sort blocks and skips distant NaN flows in a dense input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  const scene = makeBoundaryShellFlowSmoothingScene();
  const zoneCount = TILED_FLOW_TEST_ZONE_COUNT;
  const matrixLength = zoneCount ** 2;
  try {
    const expected = computeFlowSmoothingOracle(scene);
    expect(expected.radii[0]).toBe(1030);
    const dense = Array<number>(matrixLength + 2).fill(0);
    dense[0] = 913;
    for (const [origin, destination, weight] of scene.flows) {
      dense[1 + origin * zoneCount + destination] = weight;
    }
    const denseBacking = input('matrix-with-leading-word', 'float32', dense);
    const matrix = graph.createDataView(denseBacking.buffer, {
      format: 'float32',
      length: matrixLength,
      byteOffset: 4
    });
    const smoothedBacking = output('smoothed-with-padding', 'float32', matrixLength + 2);
    const smoothed = graph.createDataView(smoothedBacking.buffer, {
      format: 'float32',
      length: matrixLength,
      byteOffset: 4
    });
    const radii = output('radii', 'float32', zoneCount);
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', Array.from(scene.positions)),
        locationWeights: input('location-weights', 'float32', Array.from(scene.locationWeights)),
        parameters: input(
          'parameters',
          'float32',
          Array.from(getGPUKernelFlowSmoothingParameterValues(scene))
        ),
        flows: {kind: 'matrix', matrix},
        output: {smoothed, radii}
      })
    );
    context.run();
    const actualRadii = await read(radii);
    expect(actualRadii[0]).toBeCloseTo(1030, 3);
    expectFloatRows(actualRadii, expected.radii, 1e-6);
    const actual = await read(smoothedBacking);
    expect(actual[0]).toBe(913);
    expect(actual[matrixLength + 1]).toBe(913);
    // The narrow kernel makes this an identity case, including the one present NaN.
    expectFloatRows(actual.slice(1, -1), expected.smoothed, 0);
  } finally {
    context.destroy();
  }
}, 90_000);

it('keeps the net of opposite large flows and 1,022 unit flows on either axis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  const zoneCount = TILED_FLOW_TEST_ZONE_COUNT;
  const isolated = 1024;
  try {
    const positions = Array<number>(2 * zoneCount).fill(0);
    positions[2 * isolated] = 1;
    const matrix = Array<number>(zoneCount ** 2).fill(0);
    for (let zone = 0; zone < isolated; zone++) {
      const value = zone === 0 ? 2 ** 24 : zone === isolated - 1 ? -(2 ** 24) : 1;
      matrix[zone * zoneCount + isolated] = value;
      matrix[isolated * zoneCount + zone] = value;
    }
    const smoothed = output('smoothed', 'float32', zoneCount ** 2);
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', positions),
        locationWeights: input('location-weights', 'float32', Array<number>(zoneCount).fill(1)),
        parameters: input('parameters', 'float32', [1, 0.5, 0, 0]),
        flows: {kind: 'matrix', matrix: input('matrix', 'float32', matrix)},
        output: {smoothed}
      })
    );
    context.run();
    const actual = await read(smoothed);
    // All 1,024 coincident zones have weight one and the isolated endpoint has only itself.
    // The two +/-2^24 inputs cancel, leaving 1,022 exactly, before dividing by 1,024.
    const mean = 1022 / 1024;
    for (const zone of [0, 63, 64, 255, 256, 1023]) {
      expect(actual[zone * zoneCount + isolated]).toBeCloseTo(mean, 6);
      expect(actual[isolated * zoneCount + zone]).toBeCloseTo(mean, 6);
    }
    expect(actual[isolated * zoneCount + isolated]).toBe(0);
  } finally {
    context.destroy();
  }
}, 180_000);

it('selects a qualifying shell in the eighth block at the documented planar range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  const zoneCount = 2048;
  const spacing = 2 ** 51;
  const lastZone = zoneCount - 1;
  try {
    const positions = Array<number>(2 * zoneCount).fill(0);
    for (let zone = 0; zone < zoneCount; zone++) positions[2 * zone] = zone * spacing;
    positions[2 * lastZone] = 2 ** 62;
    const locationWeights = Array<number>(zoneCount).fill(1);
    locationWeights[0] = -1800;
    locationWeights[lastZone] = -3000;
    const radii = output('radii', 'float32', zoneCount);
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', positions),
        locationWeights: input('location-weights', 'float32', locationWeights),
        parameters: input('parameters', 'float32', [1, 1e-6, 0, 0]),
        flows: {
          kind: 'matrix',
          matrix: input('matrix', 'float32', Array<number>(zoneCount ** 2).fill(0))
        },
        output: {smoothed: output('smoothed', 'float32', zoneCount ** 2), radii}
      })
    );
    context.run();
    const actual = await read(radii);
    // Rank 1,800 totals zero and rank 1,801 first reaches one. The negative last
    // location makes the final total negative but does not undo the qualifying shell.
    expect(actual[0] / spacing).toBeCloseTo(1801, 2);
    expect(actual[1]).toBe(0);
    // The last zone's own -3,000 prevents any shell from qualifying.
    expect(actual[lastZone] / 2 ** 62).toBeCloseTo(1, 6);
  } finally {
    context.destroy();
  }
}, 180_000);
