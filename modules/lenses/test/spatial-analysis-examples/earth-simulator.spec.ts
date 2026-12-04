// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getEarthSimulatorDisplay} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-display-fields';
import {createEarthSimulatorInputs} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-inputs';
import {
  EarthSimulator,
  type EarthSimulatorResult
} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {runEarthSimulatorDirect} from './earth-simulator-direct';
import {
  computeEarthSimulatorReference,
  makeEarthSimulatorReferenceInput
} from './earth-simulator-reference';

function floatWords(values: Float32Array) {
  return new Uint32Array(values.buffer, values.byteOffset, values.length);
}

function expectLedgerWords<Field extends string>(
  actual: Record<Field, number>,
  expected: Record<Field, number>
) {
  expect(Object.keys(actual)).toEqual(Object.keys(expected));
  for (const field of Object.keys(actual) as Field[]) {
    expect(Number.isFinite(actual[field]), field).toBe(true);
    expect(Object.is(actual[field], expected[field]), field).toBe(true);
  }
}

function expectDirectResult(
  result: EarthSimulatorResult,
  direct: Awaited<ReturnType<typeof runEarthSimulatorDirect>>,
  input: ReturnType<typeof makeEarthSimulatorReferenceInput>
): void {
  const display = getEarthSimulatorDisplay(result);
  expect(result.status.complete).toBe(1);
  expect(direct.tracer.status.complete).toBe(1);
  expect(direct.tracer.simulatedTime).toBe(direct.water.timeStep);
  expect(result.timeStep).toBe(direct.water.timeStep);
  expect(floatWords(result.initialElevation)).toEqual(floatWords(input.elevation));
  expect(floatWords(result.water.depth)).toEqual(floatWords(direct.water.depth));
  expect(floatWords(result.water.depthRemainder)).toEqual(floatWords(direct.water.remainder));
  expect(floatWords(result.sediment.elevation)).toEqual(floatWords(direct.material.elevation));
  expect(floatWords(result.sediment.sediment)).toEqual(floatWords(direct.material.sediment));
  expect(floatWords(result.tracer.mass)).toEqual(floatWords(direct.tracer.mass));
  expect(floatWords(result.tracer.concentration)).toEqual(floatWords(direct.tracer.concentration));
  expect(
    display.panels.map(({label, unit, values, validity}) => ({label, unit, values, validity}))
  ).toEqual([
    {
      label: 'Water depth',
      unit: 'm',
      values: Float64Array.from(
        direct.water.depth,
        (depth, cell) => depth + direct.water.remainder[cell]
      ),
      validity: direct.water.validity
    },
    {
      label: 'Bed change',
      unit: 'm',
      values: Float64Array.from(
        direct.material.elevation,
        (bed, cell) => bed - input.elevation[cell]
      ),
      validity: direct.material.validity
    },
    {
      label: 'Suspended thickness',
      unit: 'm',
      values: direct.material.sediment,
      validity: direct.material.validity
    },
    {
      label: 'Tracer concentration',
      unit: 'mass/m³',
      values: direct.tracer.concentration,
      validity: direct.tracer.validity
    }
  ]);
  let initialSuspension = 0;
  let storedSuspension = 0;
  for (let cell = 0; cell < input.width * input.height; cell++) {
    if (direct.material.validity[cell]) {
      initialSuspension += input.sediment[cell];
      storedSuspension += direct.material.sediment[cell];
    }
  }
  expect(result.sediment.initialSuspension).toBe(initialSuspension);
  expect(result.sediment.storedSuspension).toBe(storedSuspension);
  expectLedgerWords(result.water.massBalance, direct.water.ledger);
  expectLedgerWords(result.sediment.massBalance, direct.material.ledger);
  expectLedgerWords(result.tracer.massBalance, direct.tracer.ledger);

  const waterLedger = direct.water.ledger;
  const materialLedger = direct.material.ledger;
  const tracerLedger = direct.tracer.ledger;
  expect(display.ledgers).toEqual([
    {
      label: 'Water (m³)',
      rows: [
        ['Initial storage', waterLedger.initialStorage],
        ['Rain in', waterLedger.rainIn],
        ['Infiltration loss', waterLedger.infiltrationLoss],
        ['Outflow', waterLedger.outflow],
        ['Accepted storage', waterLedger.stored],
        ['Residual', waterLedger.residual]
      ]
    },
    {
      label: 'Material (m³ equivalent bed)',
      rows: [
        ['Initial suspension', initialSuspension],
        ['Accepted suspension', storedSuspension],
        ['Initial bed + suspension', materialLedger.initialMaterial],
        ['Accepted bed + suspension', materialLedger.storedMaterial],
        ['Outflow', materialLedger.outflow],
        ['Residual', materialLedger.residual]
      ]
    },
    {
      label: 'Passive tracer (mass units)',
      rows: [
        ['Initial mass', tracerLedger.initialMass],
        ['Inflow', tracerLedger.inflow],
        ['Outflow', tracerLedger.outflow],
        ['Reaction loss', tracerLedger.reactionLoss],
        ['Accepted mass', tracerLedger.totalMass],
        ['Residual', tracerLedger.residual]
      ]
    }
  ]);
}

function expectNear(actual: number, expected: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  // The oracle uses real-valued face flows before the contributor's float32 rounding.
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(2e-6);
}

it('matches independent single-contributor submissions and the four-cell mass oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeEarthSimulatorReferenceInput();
  const mutableInput = makeEarthSimulatorReferenceInput();
  const simulation = new EarthSimulator(mutableInput);
  mutableInput.width = 1;
  mutableInput.depth.fill(-1);
  mutableInput.elevation.fill(8);
  mutableInput.sediment.fill(1);
  mutableInput.mass.fill(4);
  const result = await simulation.run(device);
  expectDirectResult(result, await runEarthSimulatorDirect(device, input), input);
  expect(result.timeStep).toBeLessThan(input.timeStep);

  const reference = computeEarthSimulatorReference();
  const [waterDepth, bedChange, suspension, tracerConcentration] =
    getEarthSimulatorDisplay(result).panels;
  expectNear(result.timeStep, reference.timeStep);
  for (let cell = 0; cell < 4; cell++) {
    expect(waterDepth.validity[cell]).toBe(1);
    expect(suspension.validity[cell]).toBe(1);
    expect(tracerConcentration.validity[cell]).toBe(1);
    expectNear(waterDepth.values[cell], reference.depth[cell]);
    expectNear(bedChange.values[cell], reference.bedChange[cell]);
    expectNear(suspension.values[cell], reference.sediment[cell]);
    expectNear(tracerConcentration.values[cell], reference.concentration[cell]);
    expectNear(result.tracer.mass[cell], reference.tracerMass[cell]);
  }
  expectNear(result.water.massBalance.initialStorage, reference.initialWater);
  expectNear(result.water.massBalance.stored, reference.storedWater);
  expectNear(result.sediment.massBalance.initialMaterial, reference.initialMaterial);
  expectNear(result.sediment.massBalance.storedMaterial, reference.storedMaterial);
  expectNear(result.sediment.storedSuspension, reference.storedSuspension);
  expectNear(result.tracer.massBalance.initialMass, reference.initialTracer);
  expectNear(result.tracer.massBalance.totalMass, reference.storedTracer);
  for (const balance of [
    result.water.massBalance,
    result.sediment.massBalance,
    result.tracer.massBalance
  ]) {
    expect(balance.outflow).toBe(0);
    expectNear(balance.residual, 0);
  }
  expect(result.water.massBalance.rainIn).toBe(0);
  expect(result.water.massBalance.infiltrationLoss).toBe(0);
  expect(result.tracer.massBalance.inflow).toBe(0);
  expect(result.tracer.massBalance.reactionLoss).toBe(0);
}, 60_000);

it('retains direct-execution words on the default synthetic catchment', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createEarthSimulatorInputs('upstream', 0.5);
  const result = await new EarthSimulator(input).run(device);
  expectDirectResult(result, await runEarthSimulatorDirect(device, input), input);
  expect(result.sediment.storedSuspension).not.toBe(result.sediment.initialSuspension);
}, 60_000);

it('accepts a 0.05-second request and distinguishes an isolated dry cell from a wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    width: 4,
    height: 2,
    timeStep: 0.05,
    // The NaN column separates the wet plane from the dry cell at row 0, column 3.
    elevation: Float32Array.of(3 / 8, 1 / 4, NaN, 0, 1 / 8, 0, NaN, NaN),
    depth: Float32Array.of(0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0),
    sediment: Float32Array.of(0, 1 / 32, 0, 0, 0, 0, 0, 0),
    mass: Float32Array.of(0.5, 0, 0, 0, 0, 0, 0, 0)
  };
  const result = await new EarthSimulator(input).run(device);
  expect(result.timeStep).toBe(Math.fround(0.05));
  const [waterDepth, bedChange, suspension, tracerConcentration] =
    getEarthSimulatorDisplay(result).panels;
  const active = Uint32Array.of(1, 1, 0, 1, 1, 1, 0, 0);
  expect(waterDepth.validity).toEqual(active);
  expect(bedChange.validity).toEqual(active);
  expect(suspension.validity).toEqual(active);
  expect(tracerConcentration.validity).toEqual(Uint32Array.of(1, 1, 0, 0, 1, 1, 0, 0));
  expect(waterDepth.values[3]).toBe(0);
  expect(bedChange.values[3]).toBe(0);
  expect(tracerConcentration.values[3]).toBeNaN();
  expect(bedChange.values[2]).toBeNaN();
  expectDirectResult(result, await runEarthSimulatorDirect(device, input), input);
}, 60_000);

it('withholds the shared timestep when runoff cannot accept the input state', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeEarthSimulatorReferenceInput();
  input.depth[2] = -1;
  await expect(new EarthSimulator(input).run(device)).rejects.toThrow(
    'earth-simulator runoff did not publish one complete accepted step'
  );
}, 30_000);

function makeStillPool(sediment: number, mass: number) {
  return {
    width: 1,
    height: 1,
    timeStep: 0.05,
    elevation: Float32Array.of(0),
    depth: Float32Array.of(0.5),
    sediment: Float32Array.of(sediment),
    mass: Float32Array.of(mass)
  };
}

it('withholds the shared timestep when sediment refuses the initial suspension', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = new EarthSimulator(makeStillPool(-1, 0));
  await expect(simulation.run(device)).rejects.toThrow('earth-simulator sediment step incomplete');
}, 30_000);

it('withholds the shared timestep after a full-length tracer step with a bound violation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeStillPool(0, 1);
  const {tracer} = await runEarthSimulatorDirect(device, input);
  expect(tracer.simulatedTime).toBe(Math.fround(0.05));
  expect(tracer.concentration[0]).toBe(2);
  expect(tracer.status.validity).toBe(1);
  expect(tracer.status.converged).toBe(1);
  expect(tracer.status.complete).toBe(0);
  expect(tracer.status.boundViolationCount).toBe(1);
  await expect(new EarthSimulator(input).run(device)).rejects.toThrow(
    'earth-simulator tracer interval incomplete (iteration limit 0, bound violations 1)'
  );
}, 60_000);
