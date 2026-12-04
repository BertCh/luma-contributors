// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {OptionsStore} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/options-state';
import {resolveWildlifeCircuit} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/wildlife-journey/wildlife-circuit';
import wildlifeScene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/wildlife-journey/wildlife-journey.scene';
import {
  getWildlifeGridCells,
  prepareWildlifeResistance,
  type WildlifeBarrier
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/wildlife-journey/wildlife-grid';
import {parseHash} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/router';
import circuitscapeComparatorSource from './wildlife-journey-compare-circuitscape.py?raw';
import {sampleBridgeDensity, solveCircuitscapeConvention} from './wildlife-journey-oracle';

it('ships the Circuitscape comparator with capture and evidence instructions', () => {
  // Import the companion as a source asset so a missing file fails in a fresh checkout.
  expect(circuitscapeComparatorSource).toContain('VITE_WILDLIFE_CIRCUITSCAPE_CAPTURE=1');
  expect(circuitscapeComparatorSource).toContain('version.txt');
  expect(circuitscapeComparatorSource).toContain('comparison.json');
});

it('validates the host handoff before constructing a raster circuit', () => {
  const density = new Float32Array(15).fill(1);
  expect(() => prepareWildlifeResistance(density, 'unknown' as WildlifeBarrier)).toThrow(
    /^wildlife-journey barrier must be opening or closed/
  );
  for (const invalid of [
    new Float32Array(14),
    Float32Array.from(density, (_, cell) => (cell === 1 ? -1 : 1)),
    Float32Array.from(density, (_, cell) => (cell === 2 ? NaN : 1))
  ]) {
    expect(() => prepareWildlifeResistance(invalid, 'opening')).toThrow(
      /^wildlife-journey density must contain 15 finite nonnegative cell values/
    );
  }
  const barrierOnly = new Float32Array(15);
  barrierOnly[2] = 1;
  expect(() => prepareWildlifeResistance(barrierOnly, 'closed')).toThrow(
    /^wildlife-journey density peak must be positive on traversable cells/
  );
});

it('maps utilization to positive resistance with a separate barrier mask and stable focal ties', () => {
  const density = Float32Array.of(2, 0, 0, 4, 0, 2, 1, 100, 0, 1, 1, 0, 100, 0, 4);
  const open = prepareWildlifeResistance(density, 'opening');
  expect([open.source, open.sink, open.peak]).toEqual([0, 14, 4]);
  expect(Array.from(open.resistance)).toEqual([5, 9, 9, 1, 9, 5, 7, NaN, 9, 7, 7, 9, NaN, 9, 1]);
  expect(Array.from(open.validity)).toEqual([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]);
  const closed = prepareWildlifeResistance(density, 'closed');
  expect(closed.resistance[2]).toBeNaN();
  expect(closed.validity[2]).toBe(0);
  expect([closed.source, closed.sink]).toEqual([0, 14]);
  expect(getWildlifeGridCells()[14]).toEqual({
    cell: 14,
    center: [4.5, 2.5],
    polygon: [
      [4, 2],
      [5, 2],
      [5, 3],
      [4, 3]
    ]
  });
});

it('checks the bridge oracle against a stationary, one-step Gaussian', () => {
  const density = sampleBridgeDensity(
    {
      positions: Float32Array.of(0.5, 0.5, 0.5, 0.5),
      timestamps: Float32Array.of(2, 6),
      trackOffsets: Uint32Array.of(0, 2),
      motionVariances: Float32Array.of(0.5, 0),
      locationErrors: Float32Array.of(1, 1)
    },
    1,
    2,
    1
  );
  // At the midpoint the bridge adds 4 * 1/4 * 1/2 to the location variance 1/4 + 1/4.
  expect(density[0]).toBeCloseTo(1 / (2 * Math.PI), 13);
  expect(density[1]).toBeCloseTo(Math.exp(-0.5) / (2 * Math.PI), 13);
});

it('checks unequal parallel routes and zero-flow leaves under Circuitscape cell-current rules', () => {
  const resistance = new Float32Array(15).fill(NaN);
  resistance[0] = 1;
  resistance[1] = 3;
  resistance[5] = 5;
  resistance[6] = 1;
  resistance[10] = 7;
  const reference = solveCircuitscapeConvention(resistance, 5, 0, 6);
  const edges = Uint32Array.of(0, 1, 1, 6, 0, 5, 5, 6, 5, 10);
  const conductances = Float32Array.of(0.5, 0.5, 1 / 3, 1 / 3, 1 / 6);
  const actual = resolveWildlifeCircuit(edges, conductances, 0, 6);
  // Routes of resistance 4 and 6 in parallel give 12/5 ohms and split one amp 3:2.
  expect(reference.effectiveResistance).toBeCloseTo(12 / 5, 12);
  expect(actual.effectiveResistance).toBeCloseTo(12 / 5, 6);
  for (const [cell, expected] of [
    [0, 1],
    [1, 0.6],
    [5, 0.4],
    [6, 1],
    [10, 0]
  ]) {
    expect(reference.cellCurrents[cell]).toBeCloseTo(expected, 12);
    expect(actual.cellCurrents[cell]).toBeCloseTo(expected, 6);
    expect(actual.validity[cell]).toBe(1);
  }
  expect(actual.cellCurrents[2]).toBeNaN();
  expect(actual.validity[2]).toBe(0);
  expect(actual.status).toMatchObject({complete: 1, reachable: 1, converged: 1, invalidCount: 0});
  expect(actual.corridor.map(({cell}) => cell)).toEqual([0, 1, 6]);

  const disconnected = resolveWildlifeCircuit(
    edges,
    Float32Array.of(0, 0.5, 0, 1 / 3, 1 / 6),
    0,
    6
  );
  expect(disconnected.status).toEqual({
    complete: 1,
    reachable: 0,
    converged: 0,
    iterationCount: 0,
    iterationLimitReached: 0,
    invalidCount: 0
  });
  expect(disconnected.effectiveResistance).toBeNaN();
  expect(disconnected.cellCurrents).toHaveLength(15);
  expect(disconnected.validity).toHaveLength(15);
  expect(disconnected.cellCurrents.every(Number.isNaN)).toBe(true);
  expect(disconnected.validity.every(value => value === 0)).toBe(true);
  expect(disconnected.corridor).toEqual([]);

  const invalid = resolveWildlifeCircuit(
    edges,
    Float32Array.of(NaN, 0.5, 1 / 3, 1 / 3, 1 / 6),
    0,
    6
  );
  expect(invalid.status).toMatchObject({complete: 0, reachable: 0, converged: 0, invalidCount: 1});
  expect(invalid.corridor).toEqual([]);
});

it('refuses malformed circuit terminals and mismatched packed edge lengths', () => {
  const edges = Uint32Array.of(0, 1);
  const conductances = Float32Array.of(1);
  expect(() => resolveWildlifeCircuit(edges, conductances, 15, 1)).toThrow(
    /^wildlife-journey source must be an integer in \[0, 14\]/
  );
  expect(() => resolveWildlifeCircuit(edges, conductances, 0, 1.5)).toThrow(
    /^wildlife-journey sink must be an integer in \[0, 14\]/
  );
  expect(() => resolveWildlifeCircuit(edges, conductances, 1, 1)).toThrow(
    /^wildlife-journey source and sink must be different vertices/
  );
  expect(() => resolveWildlifeCircuit(Uint32Array.of(0, 1, 1, 2), conductances, 0, 2)).toThrow(
    /^wildlife-journey edges must have 1 uint32x2 rows/
  );
  expect(() => resolveWildlifeCircuit(edges, Float32Array.of(1, 1), 0, 2)).toThrow(
    /^wildlife-journey edges must have 2 uint32x2 rows/
  );
});

it('restores only declared select choices and keeps the chosen step defaults', () => {
  for (const [stepId, saved, expectedBarrier, expectedLayer] of [
    ['corridor', 'barrier:unknown~layer:unknown', 'opening', 'current'],
    ['disconnected', 'barrier:unknown', 'closed', 'current'],
    ['disconnected', 'barrier:opening~layer:unknown', 'opening', 'current'],
    ['disconnected', 'barrier:%25~layer:resistance', 'closed', 'resistance']
  ]) {
    const route = parseHash(`#/story/wildlife-journey/${stepId}?o=${saved}`);
    if (route.name !== 'story' || route.options === null) throw new Error('Expected a story route');
    const store = new OptionsStore(wildlifeScene.options);
    // The story shell applies cumulative step options before restoring the URL overrides.
    for (const step of wildlifeScene.story) {
      store.setMany(step.options ?? {});
      if (step.id === route.stepId) break;
    }
    store.deserialize(route.options);
    expect(store.snapshot()).toEqual({layer: expectedLayer, barrier: expectedBarrier});
  }
});

it('declares an explicit control list and a substantive map alternative for each story step', () => {
  for (const step of wildlifeScene.story) {
    expect(step.controls).toBeDefined();
    expect(step.textAlternative?.trim().length ?? 0).toBeGreaterThanOrEqual(24);
  }
  const corridor = wildlifeScene.story.find(step => step.id === 'corridor');
  const disconnected = wildlifeScene.story.find(step => step.id === 'disconnected');
  expect(corridor?.body).toMatch(/with the gap open, one amp/i);
  expect(corridor?.body).toMatch(/close the gap to remove the through-current/i);
  expect(disconnected?.body).toMatch(
    /with the gap closed, the two habitat cells are disconnected/i
  );
  expect(disconnected?.body).toMatch(/reopen the gap to restore through-current/i);
});
