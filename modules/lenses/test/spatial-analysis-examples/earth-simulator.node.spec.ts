// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {getEarthSimulatorDevice} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-device';
import {getEarthSimulatorDisplay} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-display-fields';
import {EarthSimulator} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator';
import {createEarthSimulatorInputs} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-inputs';
import {
  computeEarthSimulatorReference,
  makeEarthSimulatorReferenceInput
} from './earth-simulator-reference';

it('rejects out-of-range geometry and time controls at construction', () => {
  const input = makeEarthSimulatorReferenceInput();
  expect(() => new EarthSimulator({...input, width: 0})).toThrow(
    'earth-simulator width must be an integer in [1, 64]'
  );
  expect(() => new EarthSimulator({...input, height: 65})).toThrow(
    'earth-simulator height must be an integer in [1, 64]'
  );
  const timeLimit = `earth-simulator timeStep must be a finite number in [${Math.fround(0.01)}, 0.5]`;
  for (const timeStep of [0, 0.51, NaN]) {
    expect(() => new EarthSimulator({...input, timeStep})).toThrow(timeLimit);
  }
});

it.each([
  'elevation',
  'depth',
  'sediment',
  'mass'
] as const)('requires one float32 %s value per cell', field => {
  const input = makeEarthSimulatorReferenceInput();
  const message = `earth-simulator ${field} must contain exactly 4 packed float32 cells`;
  expect(() => new EarthSimulator({...input, [field]: new Float32Array(3)})).toThrow(message);
  const integerValues = new Uint32Array(4) as unknown as Float32Array;
  expect(() => new EarthSimulator({...input, [field]: integerValues})).toThrow(message);
});

it('splits water and tracer into unequal east and south transfers and conserves material', () => {
  const result = computeEarthSimulatorReference();
  expect(result.timeStep).toBeCloseTo(0.15964, 5);
  expect(result.depth).toEqual([0.453125, 0.484375, 0.515625, 0.546875]);
  expect(result.tracerMass).toEqual([0.453125, 0.015625, 0.03125, 0]);
  expect(result.concentration).toEqual([1, 1 / 31, 2 / 33, 0]);
  // There is no incoming suspension at this cell. Mean unit discharge times duration
  // is sqrt(5) / 128, and the slope sine is sqrt(5 / 69). Apply capacity coefficient 1/2.
  expect(result.elevation[0]).toBe(Math.fround(3 / 8 - 5 / (256 * Math.sqrt(69))));
  expect(result.bedChange[1]).toBeGreaterThan(0.002);
  expect(result.sediment[1]).toBeLessThan(15 / 512);
  expect(result.sediment[3]).toBeGreaterThan(1 / 512);
  const storedMaterial =
    result.elevation.reduce((sum, bed) => sum + bed, 0) + result.storedSuspension;
  expect(storedMaterial).toBe(result.initialMaterial);
});

it('uses the same fixed terrain and water for either release', () => {
  const upstream = createEarthSimulatorInputs('upstream', 0.5);
  const tributary = createEarthSimulatorInputs('tributary', 0.5);
  expect([upstream.width, upstream.height]).toEqual([48, 32]);
  expect(upstream.elevation).toEqual(tributary.elevation);
  expect(upstream.depth).toEqual(tributary.depth);
  expect(upstream.sediment).toEqual(tributary.sediment);
  const upstreamRelease = 15 * upstream.width + 9;
  const tributaryRelease = 6 * upstream.width + 23;
  expect(upstream.mass[upstreamRelease]).toBe(upstream.depth[upstreamRelease]);
  expect(tributary.mass[tributaryRelease]).toBe(tributary.depth[tributaryRelease]);
  expect(tributary.mass[upstreamRelease]).toBeLessThan(upstream.mass[upstreamRelease]);
});

it('binds distinct ledger values to the labels used by the renderer', () => {
  const validity = Uint32Array.of(1);
  const zero = Float32Array.of(0);
  // Distinct display-only values expose a swapped binding even for words that usually agree.
  const {ledgers} = getEarthSimulatorDisplay({
    width: 1,
    height: 1,
    timeStep: 0.05,
    initialElevation: zero,
    water: {
      depth: zero,
      depthRemainder: zero,
      validity,
      massBalance: {
        initialStorage: 11,
        rainIn: 12,
        infiltrationLoss: 13,
        outflow: 14,
        stored: 15,
        residual: 16
      }
    },
    sediment: {
      elevation: zero,
      sediment: zero,
      validity,
      initialSuspension: 21,
      storedSuspension: 22,
      massBalance: {initialMaterial: 23, storedMaterial: 24, outflow: 25, residual: 26}
    },
    tracer: {
      mass: zero,
      concentration: zero,
      validity,
      massBalance: {
        initialMass: 31,
        inflow: 32,
        outflow: 33,
        reactionLoss: 34,
        totalMass: 35,
        residual: 36
      }
    },
    status: {complete: 1}
  });

  expect(ledgers).toEqual([
    {
      label: 'Water (m³)',
      rows: [
        ['Initial storage', 11],
        ['Rain in', 12],
        ['Infiltration loss', 13],
        ['Outflow', 14],
        ['Accepted storage', 15],
        ['Residual', 16]
      ]
    },
    {
      label: 'Material (m³ equivalent bed)',
      rows: [
        ['Initial suspension', 21],
        ['Accepted suspension', 22],
        ['Initial bed + suspension', 23],
        ['Accepted bed + suspension', 24],
        ['Outflow', 25],
        ['Residual', 26]
      ]
    },
    {
      label: 'Passive tracer (mass units)',
      rows: [
        ['Initial mass', 31],
        ['Inflow', 32],
        ['Outflow', 33],
        ['Reaction loss', 34],
        ['Accepted mass', 35],
        ['Residual', 36]
      ]
    }
  ]);
});

it('reuses a healthy device and acquires a replacement after loss', async () => {
  const first = {isLost: false, destroy: vi.fn()};
  const replacement = {isLost: false, destroy: vi.fn()};
  const createDevice = vi
    .fn(async () => first)
    .mockResolvedValueOnce(first)
    .mockResolvedValueOnce(replacement);

  const device = await getEarthSimulatorDevice(undefined, createDevice);
  expect(device).toBe(first);
  expect(await getEarthSimulatorDevice(device, createDevice)).toBe(first);
  expect(createDevice).toHaveBeenCalledTimes(1);
  expect(first.destroy).not.toHaveBeenCalled();

  first.isLost = true;
  expect(await getEarthSimulatorDevice(device, createDevice)).toBe(replacement);
  expect(createDevice).toHaveBeenCalledTimes(2);
  expect(first.destroy).toHaveBeenCalledOnce();
  expect(replacement.destroy).not.toHaveBeenCalled();
});
