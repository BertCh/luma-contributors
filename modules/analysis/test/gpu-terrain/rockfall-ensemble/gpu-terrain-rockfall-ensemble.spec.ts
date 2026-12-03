// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, onTestFinished} from 'vitest';
import {GPUTerrainRockfallEnsemble} from '../../../src/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeRockfallFixture, ROCKFALL_TEST_GRID} from './rockfall-ensemble-fixture';
import {
  computeRockfallRasterReference,
  getBallisticRockfallSamples,
  getRockfallReferenceWorldPosition,
  type RockfallReferenceSample
} from './rockfall-ensemble-oracle';

type RasterResult = ReturnType<typeof computeRockfallRasterReference>;

function expectRasters(actual: RasterResult, expected: RasterResult) {
  expect(actual.status).toEqual(expected.status);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.passageCounts).toEqual(expected.passageCounts);
  expect(actual.stoppingCounts).toEqual(expected.stoppingCounts);
  for (const [actualBand, expectedBand] of [
    [actual.reachProbability, expected.reachProbability],
    [actual.maximumKineticEnergy, expected.maximumKineticEnergy]
  ]) {
    expect(actualBand).toHaveLength(expectedBand.length);
    for (const [cell, expectedValue] of expectedBand.entries()) {
      if (Number.isNaN(expectedValue)) {
        expect(Number.isNaN(actualBand[cell])).toBe(true);
      } else {
        expect(Number.isFinite(actualBand[cell])).toBe(true);
        expect(Math.abs(actualBand[cell] - expectedValue)).toBeLessThanOrEqual(1e-5);
      }
    }
  }
}

it('counts independent trajectories on the signed affine, honors no-data and replays from a clean reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device);
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const grid = props.grid;
  const heights = Array<number>(28).fill(1200);
  heights[5] = -9999;
  heights[6] = NaN;
  const mask = Array<number>(28).fill(1);
  mask[11] = 0; // The second realization loses terrain on the edge from column 3 to 4.
  fixture.elevation.write(heights);
  fixture.mask.write(mask);
  props.elevation.noDataValue = -9999;
  const groundValidity = [...mask];
  groundValidity[5] = 0;
  groundValidity[6] = 0;

  const height = 1201.125;
  const velocity = [1.25, 2.5, 0] as const;
  const paths = [1, 3].map(column =>
    getBallisticRockfallSamples(
      getRockfallReferenceWorldPosition(grid, column, 1, height),
      velocity,
      0.25,
      3
    )
  );
  const expected = computeRockfallRasterReference(grid, groundValidity, paths, 3, 2, 0.125);
  expect(expected.reachProbability[10]).toBe(1);
  expect(expected.passageCounts[9]).toBe(1); // Two consecutive observations in (2, 1).
  expect(expected.status.unresolvedCount).toBe(2);

  const preparation = GPUTerrainRockfallEnsemble.create(graph, props);
  // The async preparation must snapshot settings, zones and destination maps before reading.
  props.settings.initialVelocity = [0, 0, 0];
  props.releaseZones = [{cells: [0], realizationCount: 1}];
  props.output.status.complete = props.output.status.converged;
  const ensemble = await preparation;
  onTestFinished(() => ensemble.destroy());
  expect(ensemble.realizationCount).toBe(2);
  expect(ensemble.estimatedCommandNodeCount).toBeGreaterThan(15);
  graph.add(ensemble);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  expect(compiled.stats.nodeOrder.length).toBe(15);
  expect(compiled.stats.nodeOrder.length).toBeLessThanOrEqual(ensemble.estimatedCommandNodeCount);
  fixture.poison();
  submitGraph(device, compiled);
  expectRasters(await fixture.read(), expected);
  ensemble.reset();
  fixture.poison();
  submitGraph(device, compiled);
  expectRasters(await fixture.read(), expected);
}, 60_000);

it('supports a falling sphere on the native flat height field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device);
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const allValid = Array<number>(28).fill(1);
  fixture.elevation.write(Array<number>(28).fill(521));
  fixture.mask.write(allValid);
  props.releaseZones = [{cells: [8], realizationCount: 1}];
  props.maximumIterations = 16;
  props.settings = {
    mass: 2,
    radius: 0.125,
    releaseHeight: 0,
    gravity: 2,
    timeStep: 0.015625,
    damping: 0,
    restitution: 0,
    sleepAfter: 0.0625
  };
  // Normal contact on an ideal horizontal plane balances vertical acceleration. The
  // published discrete solver may take a few extra steps to settle at its contact slop.
  const position = getRockfallReferenceWorldPosition(props.grid, 1, 1, 521.125);
  const supported: RockfallReferenceSample = {position, velocity: [0, 0, 0]};
  const expected = computeRockfallRasterReference(
    props.grid,
    allValid,
    [[supported, supported, supported, supported, {...supported, supportedRest: true}]],
    16,
    2,
    0.125
  );

  const ensemble = await GPUTerrainRockfallEnsemble.create(graph, props);
  onTestFinished(() => ensemble.destroy());
  graph.add(ensemble);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  const actual = await fixture.read();
  expect(actual.passageCounts).toEqual(expected.passageCounts);
  expect(actual.reachProbability).toEqual(expected.reachProbability);
  expect(actual.stoppingCounts).toEqual(expected.stoppingCounts);
  expect(actual.validity).toEqual(expected.validity);
  const {iterationCount, ...status} = actual.status;
  expect(iterationCount).toBeGreaterThanOrEqual(4);
  expect(iterationCount).toBeLessThanOrEqual(16);
  expect({...status, iterationCount: 4}).toEqual(expected.status);
  // At most three unsupported 0.03125 m/s increments are allowed before contact corrects.
  // The zero-restitution sphere on a flat plane should lose this energy on settling.
  expect(Number.isFinite(actual.maximumKineticEnergy[8])).toBe(true);
  expect(actual.maximumKineticEnergy[8]).toBeGreaterThanOrEqual(0);
  expect(actual.maximumKineticEnergy[8]).toBeLessThanOrEqual(0.01);
}, 60_000);

it('records gravity-driven kinetic energy before contact, including energy gained while dwelling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device, {
    ...ROCKFALL_TEST_GRID,
    pixelInterpretation: 'point'
  });
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const allValid = Array<number>(28).fill(1);
  fixture.elevation.write(Array<number>(28).fill(0));
  fixture.mask.write(allValid);
  props.releaseZones = [{cells: [8], realizationCount: 1}];
  props.settings = {
    mass: 2,
    radius: 0.125,
    releaseHeight: 2,
    initialVelocity: [0, 0, 0],
    gravity: 8,
    timeStep: 0.125,
    damping: 0
  };

  const [worldX, worldY] = getRockfallReferenceWorldPosition(props.grid, 1, 1);
  // Semi-implicit Euler before contact. v_n = -g*dt*n and displacement = -g*dt^2*n*(n+1)/2.
  // After three steps, the sphere center is at 1.375 m, so it has not contacted the flat DEM.
  const trajectory = Array.from(
    {length: 4},
    (_, step): RockfallReferenceSample => ({
      position: [worldX, worldY, 2.125 - (step * (step + 1)) / 16],
      velocity: [0, 0, -step]
    })
  );
  const expected = computeRockfallRasterReference(props.grid, allValid, [trajectory], 3, 2, 0.125);
  expect(expected.maximumKineticEnergy[8]).toBe(9);

  const ensemble = await GPUTerrainRockfallEnsemble.create(graph, props);
  onTestFinished(() => ensemble.destroy());
  graph.add(ensemble);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  expectRasters(await fixture.read(), expected);
}, 60_000);

it('publishes stopping cells and disarms analytical rounds once supported spheres rest', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device);
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const allValid = Array<number>(28).fill(1);
  fixture.elevation.write(Array<number>(28).fill(0));
  fixture.mask.write(allValid);
  props.releaseZones = [{cells: [8], realizationCount: 33}];
  props.maximumIterations = 6;
  props.settings = {
    mass: 2,
    radius: 0.125,
    releaseHeight: 0,
    initialVelocity: [0, 0, 0],
    gravity: 0,
    timeStep: 0.03125,
    sleepAfter: 0.0625,
    damping: 0
  };
  const position = getRockfallReferenceWorldPosition(props.grid, 1, 1, 0.125);
  const stationary: RockfallReferenceSample = {position, velocity: [0, 0, 0]};
  const one = [stationary, stationary, {...stationary, supportedRest: true}];
  const expected = computeRockfallRasterReference(
    props.grid,
    allValid,
    Array.from({length: 33}, () => one),
    6,
    2,
    0.125
  );
  expect(expected.stoppingCounts[8]).toBe(33);
  expect(expected.status.iterationCount).toBe(2);

  const ensemble = await GPUTerrainRockfallEnsemble.create(graph, props);
  onTestFinished(() => ensemble.destroy());
  graph.add(ensemble);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  expectRasters(await fixture.read(), expected);
}, 60_000);
