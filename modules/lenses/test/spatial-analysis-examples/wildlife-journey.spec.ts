// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  readWildlifeBridgeDensity,
  runWildlifeJourney
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/wildlife-journey/wildlife-journey.compute';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {sampleBridgeDensity, solveCircuitscapeConvention} from './wildlife-journey-oracle';

it('routes bridge utilization through a single barrier opening and certifies the closed case', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, tracks, density, opening, closed} = await runWildlifeJourney(device);
  // See wildlife-journey-compare-circuitscape.py for capture and comparison instructions.
  if (import.meta.env['VITE_WILDLIFE_CIRCUITSCAPE_CAPTURE'] === '1') {
    const captureScenario = ({surface, circuit}: typeof opening) => ({
      resistance: [...surface.resistance],
      habitatValidity: [...surface.validity],
      source: surface.source,
      sink: surface.sink,
      effectiveResistance: circuit.effectiveResistance,
      cellCurrents: [...circuit.cellCurrents],
      currentValidity: [...circuit.validity],
      status: circuit.status
    });
    const capture = {grid, opening: captureScenario(opening), closed: captureScenario(closed)};
    // biome-ignore lint/suspicious/noConsole: explicit capture mode emits the oracle's exact inputs.
    console.info(`WILDLIFE_CIRCUITSCAPE_CAPTURE ${JSON.stringify(capture)}`);
  }

  expect(grid).toMatchObject({width: 5, height: 3, affine: [1, 0, 0, 0, 1, 0]});
  const referenceDensity = sampleBridgeDensity(tracks, 5, 3, 16);
  for (const [cell, expected] of referenceDensity.entries()) {
    // Relative comparison keeps even the small, positive bridge tails visible.
    expect(Math.abs(density[cell] / expected - 1)).toBeLessThan(3e-5);
  }

  expect([opening.surface.source, opening.surface.sink]).toEqual([10, 9]);
  expect([closed.surface.source, closed.surface.sink]).toEqual([10, 9]);
  for (const [barrier, scenario] of [
    ['opening', opening],
    ['closed', closed]
  ] as const) {
    const blockedCells = new Set(barrier === 'opening' ? [7, 12] : [2, 7, 12]);
    const peak = Math.max(...referenceDensity.filter((_, cell) => !blockedCells.has(cell)));
    for (const [cell, resistance] of scenario.surface.resistance.entries()) {
      expect(scenario.surface.validity[cell]).toBe(Number(!blockedCells.has(cell)));
      if (blockedCells.has(cell)) {
        expect(resistance).toBeNaN();
      } else {
        const expected = 9 - (8 * referenceDensity[cell]) / peak;
        expect(Math.abs(resistance - expected)).toBeLessThan(3e-5);
      }
    }

    const reference = solveCircuitscapeConvention(scenario.surface.resistance, 5, 10, 9);
    expect(scenario.edges).toHaveLength(60);
    expect(scenario.conductances).toHaveLength(30);
    for (let cell = 0; cell < 15; cell++) {
      const neighbors = [cell % 5 < 4 ? cell + 1 : cell, cell < 10 ? cell + 5 : cell];
      for (const [direction, neighbor] of neighbors.entries()) {
        const edge = 2 * cell + direction;
        expect(scenario.edges[2 * edge]).toBe(cell);
        expect(scenario.edges[2 * edge + 1]).toBe(neighbor);
        expect(
          Math.abs(scenario.conductances[edge] - reference.conductance[cell][neighbor])
        ).toBeLessThan(8e-8);
      }
    }

    for (const [cell, expected] of reference.cellCurrents.entries()) {
      expect(scenario.circuit.validity[cell]).toBe(Number(Number.isFinite(expected)));
      if (Number.isNaN(expected)) {
        expect(scenario.circuit.cellCurrents[cell]).toBeNaN();
        expect(scenario.gpu.cellCurrents[cell]).toBeNaN();
      } else {
        expect(Math.abs(scenario.circuit.cellCurrents[cell] - expected)).toBeLessThan(5e-7);
        expect(Math.abs(scenario.gpu.cellCurrents[cell] - expected)).toBeLessThan(1e-3);
      }
    }

    expect(scenario.circuit.status.complete).toBe(1);
    expect(scenario.circuit.status.iterationLimitReached).toBe(0);
    expect(scenario.circuit.status.invalidCount).toBe(0);
    expect(scenario.gpu.status.invalidCount).toBe(0);
    if (barrier === 'opening') {
      expect(scenario.circuit.status).toMatchObject({reachable: 1, converged: 1});
      expect(scenario.gpu.status).toMatchObject({reachable: 1, converged: 1});
      expect(
        Math.abs(scenario.circuit.effectiveResistance - reference.effectiveResistance)
      ).toBeLessThan(8e-6);
      expect(
        Math.abs(scenario.gpu.effectiveResistance - reference.effectiveResistance)
      ).toBeLessThan(0.01);
      expect(scenario.circuit.maximumResidual).toBeLessThanOrEqual(1e-10);
      expect(scenario.gpu.maximumResidual).toBeLessThanOrEqual(1e-4);
      // The one opening is a cut vertex. Every possible route carries its amp through it.
      expect(scenario.circuit.cellCurrents[2]).toBeCloseTo(1, 9);
      expect(scenario.circuit.corridor.map(({cell}) => cell)).toEqual(
        [...reference.cellCurrents.entries()]
          .filter(([, current]) => current >= 0.55)
          .map(([cell]) => cell)
      );
      expect(scenario.circuit.corridor.find(({cell}) => cell === 2)).toEqual({
        cell: 2,
        center: [2.5, 0.5],
        polygon: [
          [2, 0],
          [3, 0],
          [3, 1],
          [2, 1]
        ]
      });
    } else {
      expect(scenario.circuit.status).toMatchObject({
        reachable: 0,
        converged: 0,
        iterationCount: 0
      });
      expect(scenario.gpu.status).toMatchObject({reachable: 0, converged: 0, iterationCount: 0});
      expect(reference.effectiveResistance).toBeNaN();
      expect(scenario.circuit.effectiveResistance).toBeNaN();
      expect(scenario.gpu.effectiveResistance).toBeNaN();
      expect(scenario.circuit.corridor).toEqual([]);
    }
  }
}, 120_000);

it('keeps a positive full tail beyond the default seven-sigma segment cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tracks = {
    positions: Float32Array.of(0.5, 0.5, 0.5, 0.5),
    timestamps: Float32Array.of(0, 1),
    trackOffsets: Uint32Array.of(0, 2),
    motionVariances: Float32Array.of(0, 0),
    locationErrors: Float32Array.of(0.5, 0.5)
  };
  const density = await readWildlifeBridgeDensity(device, tracks);
  const reference = sampleBridgeDensity(tracks, 5, 3, 16);
  // Cell 4 is four units from the stationary track. The cutoff radius is 7 * 0.5 = 3.5.
  expect(Math.fround(reference[4])).toBeGreaterThan(0);
  expect(Math.abs(density[4] / reference[4] - 1)).toBeLessThan(3e-5);
}, 120_000);
