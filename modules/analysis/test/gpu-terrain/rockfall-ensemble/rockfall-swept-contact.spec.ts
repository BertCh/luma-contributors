// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, onTestFinished} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainRockfallEnsemble} from '../../../src/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble';
import {getRockfallCommandNodes} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-nodes';
import {
  captureRockfallSettings,
  cookRockfallDem,
  getRockfallBasis,
  getRockfallParameterValues
} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeRockfallFixture} from './rockfall-ensemble-fixture';
import {
  CLEAR_ENDPOINT,
  EDGE_CONTACT,
  ENDPOINT_CONTACT,
  GRAZING_CONTACT,
  makeContactOutput,
  OUTWARD_CONTACT,
  PLANAR_CONTACT,
  RIDGE_AFTER_GAP,
  UNIT_CONTACT_GRID
} from './rockfall-swept-contact-fixture';
import {
  findRockfallContact,
  type ContactVector,
  type RockfallContactCase
} from './rockfall-swept-contact-oracle';

const STEP_SECONDS = 0.25;
// With mass 2 and inertia 0.05, the prescribed velocities and spin give 4 and 35 J.
const FIRST_ENERGY = 4;
const LAST_ENERGY = 35;

async function preparePrescribedContact(
  scenario: RockfallContactCase,
  maximumSweepIterations?: number,
  options: {
    repeatFirstPose?: boolean;
    peer?: Pick<RockfallContactCase, 'first' | 'last'>;
    leadingRows?: number;
  } = {}
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device, scenario.grid);
  const {graph} = fixture;
  onTestFinished(() => fixture.destroy());
  const contact = makeContactOutput(graph, 2, options.leadingRows);
  onTestFinished(() => contact.destroy());
  const basis = getRockfallBasis('prescribed-sweep', scenario.grid);
  const settings = captureRockfallSettings(
    'prescribed-sweep',
    {mass: 2, radius: scenario.radius, timeStep: STEP_SECONDS, sleepAfter: 0},
    basis
  );
  const terrain = cookRockfallDem(
    'prescribed-sweep',
    scenario.grid,
    basis,
    Float32Array.from(scenario.heights),
    scenario.mask && Uint32Array.from(scenario.mask),
    undefined
  );
  const values = getRockfallParameterValues(basis, settings, terrain, 0.05);
  const parameters = new GPUParameterBuffer(device, {
    id: 'prescribed-contact-parameters',
    format: 'float32',
    length: values.length,
    values
  });
  onTestFinished(() => parameters.destroy());

  // By default the second realization leaves from the far row, without leaving any active
  // realization that could mask the sweep exhaustion flag.
  const [columnX, rowX, , columnY, rowY] = scenario.grid.affine;
  const peerRow = scenario.grid.height - 1;
  const farRowPosition = (peerColumn: number): ContactVector => [
    peerColumn * columnX + peerRow * rowX,
    peerColumn * columnY + peerRow * rowY,
    20
  ];
  const makePositions = (position: ContactVector, peerPosition: ContactVector) => {
    const positions = new Float32Array(16);
    positions.set([...position, scenario.radius]);
    positions.set([...peerPosition, scenario.radius], 8);
    return positions;
  };
  const makeMotionBuffer = () => {
    const buffer = device.createBuffer({
      byteLength: 64,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    onTestFinished(() => buffer.destroy());
    return buffer;
  };
  const motion = {
    positions: makeMotionBuffer(),
    velocities: makeMotionBuffer(),
    angularVelocities: makeMotionBuffer()
  };
  const lastMotion = {
    positions: makeMotionBuffer(),
    velocities: makeMotionBuffer(),
    angularVelocities: makeMotionBuffer()
  };
  const sleepStates = makeMotionBuffer();
  const steps = options.repeatFirstPose ? 2 : 1;
  const nodes = getRockfallCommandNodes(graph, {
    id: 'prescribed-sweep',
    width: scenario.grid.width,
    height: scenario.grid.height,
    realizationCount: 2,
    maximumIterations: steps,
    visitationWordsPerCell: 1,
    output: fixture.props.output,
    ...(maximumSweepIterations !== undefined && {
      sweptContact: {maximumIterations: maximumSweepIterations, output: contact.output}
    }),
    parameters: parameters.importToGraph(graph),
    motion: {
      positions: importGraphBuffer(
        graph,
        'prescribed-sweep-positions',
        motion.positions,
        'float32x4',
        4
      ),
      velocities: importGraphBuffer(
        graph,
        'prescribed-sweep-velocities',
        motion.velocities,
        'float32x4',
        4
      ),
      angularVelocities: importGraphBuffer(
        graph,
        'prescribed-sweep-spin',
        motion.angularVelocities,
        'float32x4',
        4
      ),
      sleepStates: importGraphBuffer(graph, 'prescribed-sweep-sleep', sleepStates, 'float32x4', 4)
    },
    physicsStep: {
      workload: {commandCount: 3},
      encode: (encoder, step) => {
        if (step !== steps) return;
        for (const field of ['positions', 'velocities', 'angularVelocities'] as const) {
          encoder.copyBufferToBuffer({
            sourceBuffer: lastMotion[field],
            destinationBuffer: motion[field],
            size: 64
          });
        }
      }
    }
  });
  graph.add(nodes);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  return async (first = scenario.first, last = scenario.last) => {
    motion.positions.write(makePositions(first, options.peer?.first ?? farRowPosition(0)));
    lastMotion.positions.write(makePositions(last, options.peer?.last ?? farRowPosition(-1)));
    const velocities = new Float32Array(16);
    velocities[0] = 2;
    if (options.peer) velocities[8] = 3;
    motion.velocities.write(velocities);
    velocities[0] = 5;
    if (options.peer) velocities[8] = 4;
    lastMotion.velocities.write(velocities);
    motion.angularVelocities.write(new Float32Array(16));
    const finalSpin = new Float32Array(16);
    finalSpin[2] = 20;
    lastMotion.angularVelocities.write(finalSpin);
    sleepStates.write(new Float32Array(16));
    fixture.poison();
    contact.poison();
    submitGraph(device, compiled);
    const [raster, contacts] = await Promise.all([fixture.read(), contact.read()]);
    return {...raster, ...contacts};
  };
}

function expectContact(
  actual: {positionAndTime: readonly number[]; kineticEnergy: readonly number[]},
  scenario: RockfallContactCase,
  stepOffset = 0,
  tolerance = 2e-5
) {
  const expected = findRockfallContact(scenario);
  if (!expected) throw new Error('The contact oracle missed the fixture collision');
  const {fraction, point} = expected;
  for (const [component, value] of [...point, (stepOffset + fraction) * STEP_SECONDS].entries()) {
    expect(Number.isFinite(actual.positionAndTime[component])).toBe(true);
    expect(Math.abs(actual.positionAndTime[component] - value)).toBeLessThan(tolerance);
  }
  const energy = actual.kineticEnergy[0];
  expect(energy).toBeGreaterThanOrEqual(FIRST_ENERGY);
  expect(energy).toBeLessThanOrEqual(LAST_ENERGY);
  const expectedEnergy = FIRST_ENERGY + (LAST_ENERGY - FIRST_ENERGY) * fraction;
  expect(Math.abs(energy - expectedEnergy)).toBeLessThan((LAST_ENERGY - FIRST_ENERGY) * tolerance);
  expect(actual.positionAndTime.slice(4, 8)).toEqual([NaN, NaN, NaN, NaN]);
  expect(actual.kineticEnergy[1]).toBeNaN();
}

it('reports the metric contact on a sheared slope and clips raster energy to its time', async () => {
  const run = await preparePrescribedContact(PLANAR_CONTACT, 256);
  const actual = await run();
  expectContact(actual, PLANAR_CONTACT);
  expect(actual.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 1, 0, 0, 0]);
  expect(actual.maximumKineticEnergy[10]).toBeCloseTo(actual.kineticEnergy[0], 5);
  expect(actual.maximumKineticEnergy[11]).toBe(0);
  expect(actual.stoppingCounts[10]).toBe(0);
  expect(actual.status).toEqual({
    complete: 0,
    converged: 0,
    iterationCount: 1,
    iterationLimitReached: 0,
    unresolvedCount: 1,
    invalidCount: 0,
    approximation: 1
  });
}, 60_000);

it('reports attempted-slot time after a repeated pose and clears the witness on replay', async () => {
  const run = await preparePrescribedContact(GRAZING_CONTACT, 256, {repeatFirstPose: true});
  const grazing = await run();
  expectContact(grazing, GRAZING_CONTACT, 1, 2e-4);
  // The stationary publication consumes an attempt slot. The observer has no acceptance
  // signal for that sample, so its timestamp is (one slot + half a slot) × 0.25 seconds.
  expect(grazing.positionAndTime[3]).toBeCloseTo(0.375, 3);
  expect(grazing.status).toMatchObject({
    iterationCount: 2,
    iterationLimitReached: 0,
    unresolvedCount: 1
  });
  const nearMiss = await run([1.5625, 2.375, 8.15625], [2.5625, 1.875, 8.15625]);
  expect(nearMiss.positionAndTime.slice(0, 8)).toEqual(new Array<number>(8).fill(NaN));
  expect(nearMiss.kineticEnergy.slice(0, 2)).toEqual([NaN, NaN]);
  expect(nearMiss.status).toMatchObject({
    iterationCount: 2,
    iterationLimitReached: 1,
    unresolvedCount: 1
  });

  const runDiscrete = await preparePrescribedContact(GRAZING_CONTACT, undefined, {
    repeatFirstPose: true
  });
  const discrete = await runDiscrete();
  // All centers are above the whole DEM. The legacy route records the endpoint cell
  // after the tangent time and retains its entire energy.
  expect(discrete.maximumKineticEnergy[17]).toBeCloseTo(LAST_ENERGY, 5);
  expect(grazing.maximumKineticEnergy[17]).toBe(0);
  expect(discrete.status).toMatchObject({
    iterationCount: 2,
    iterationLimitReached: 1,
    unresolvedCount: 1
  });
}, 60_000);

it('reports a ridge-edge witness between vertices', async () => {
  const run = await preparePrescribedContact(EDGE_CONTACT, 256);
  expectContact(await run(), EDGE_CONTACT);
}, 60_000);

it('stops at a missing strip ahead of a distinct usable ridge', async () => {
  const unmaskedRun = await preparePrescribedContact(RIDGE_AFTER_GAP, 256);
  expectContact(await unmaskedRun(), RIDGE_AFTER_GAP);
  const maskedScenario = {
    ...RIDGE_AFTER_GAP,
    mask: Array.from({length: 28}, (_, cell) => Number(cell % 7 !== 2))
  };
  const unbounded = findRockfallContact(maskedScenario);
  expect(unbounded?.point[0]).toBeCloseTo(4, 8);
  // At x=1 the center reaches a quad whose two triangles both use missing column 2.
  const observableFraction = (1 - 0.75) / (5.25 - 0.75);
  expect(findRockfallContact(maskedScenario, observableFraction)).toBeUndefined();
  const runMasked = await preparePrescribedContact(maskedScenario, 256);
  const masked = await runMasked();
  expect(masked.positionAndTime.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
  expect(masked.kineticEnergy[0]).toBeNaN();
  expect(masked.passageCounts.slice(7, 14)).toEqual([0, 1, 0, 0, 0, 0, 0]);
  expect(masked.status).toMatchObject({complete: 0, iterationLimitReached: 0, unresolvedCount: 1});
}, 60_000);

it('publishes the verified prefix on exhaustion and distinguishes it from a contact', async () => {
  const scenario: RockfallContactCase = {
    grid: UNIT_CONTACT_GRID,
    heights: new Array<number>(28).fill(0),
    first: [1.25, 1.25, 1],
    last: [4.25, 1.25, -0.25],
    radius: 0.25
  };
  const runLimited = await preparePrescribedContact(scenario, 2);
  const limited = await runLimited();
  expect(limited.positionAndTime.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
  expect(limited.kineticEnergy[0]).toBeNaN();
  expect(limited.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 0, 0, 0, 0]);
  expect(limited.reachProbability[9]).toBe(0.5);
  // Two half-grid intervals end at x=2, one quarter of this step.
  expect(limited.maximumKineticEnergy[9]).toBe(11.75);
  expect(limited.maximumKineticEnergy[10]).toBe(0);
  expect(limited.status).toMatchObject({complete: 0, unresolvedCount: 1, iterationLimitReached: 1});
  const runFull = await preparePrescribedContact(scenario, 256);
  const full = await runFull();
  expectContact(full, scenario);
  expect(full.status).toMatchObject({complete: 0, unresolvedCount: 1, iterationLimitReached: 0});
}, 60_000);

it('includes the starting touch when the first movement is out of the grid', async () => {
  const run = await preparePrescribedContact(OUTWARD_CONTACT, 256);
  const actual = await run();
  expectContact(actual, OUTWARD_CONTACT);
  expect(actual.positionAndTime.slice(0, 4)).toEqual([0, 1, 0, 0]);
  expect(actual.passageCounts[7]).toBe(1);
  expect(actual.maximumKineticEnergy[7]).toBe(FIRST_ENERGY);
  expect(actual.status).toMatchObject({complete: 0, iterationLimitReached: 0, unresolvedCount: 1});

  const clear = await run([0, 1, 0.5], [-0.5, 1, 0.5]);
  expect(clear.positionAndTime.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
  expect(clear.status).toMatchObject({complete: 1, iterationLimitReached: 0, unresolvedCount: 0});
}, 60_000);

it('distinguishes exact endpoint contact from a positive final clearance', async () => {
  const run = await preparePrescribedContact(ENDPOINT_CONTACT, 256);
  const touching = await run();
  expectContact(touching, ENDPOINT_CONTACT);
  expect(touching.positionAndTime.slice(0, 4)).toEqual([1.25, 1.125, 0, STEP_SECONDS]);
  expect(touching.status).toMatchObject({iterationLimitReached: 0, unresolvedCount: 1});

  const clear = await run(ENDPOINT_CONTACT.first, CLEAR_ENDPOINT);
  expect(clear.positionAndTime.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
  expect(clear.kineticEnergy[0]).toBeNaN();
  expect(clear.maximumKineticEnergy[8]).toBe(LAST_ENERGY);
  expect(clear.status).toMatchObject({iterationLimitReached: 1, unresolvedCount: 1});

  // On z=3x/4 the analytic vertical offset is 5r/4. The final height is within
  // the triangle's elevation range, leaving the face clearance to resolve the miss.
  const tilted: RockfallContactCase = {
    ...ENDPOINT_CONTACT,
    heights: Array.from({length: 28}, (_, cell) => 0.75 * (cell % 7)),
    last: [1.25, 1.125, 1.09375 + 2 ** -20]
  };
  expect(findRockfallContact(tilted)).toBeUndefined();
  const runTilted = await preparePrescribedContact(tilted, 256);
  const tiltedClear = await runTilted();
  expect(tiltedClear.positionAndTime.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
  expect(tiltedClear.status).toMatchObject({iterationLimitReached: 1, unresolvedCount: 1});
}, 60_000);

it('publishes distinct contacts for two realizations into offset views', async () => {
  const run = await preparePrescribedContact(
    {
      ...OUTWARD_CONTACT,
      first: [1.25, 1.25, 0.75],
      last: [1.25, 1.25, -0.25]
    },
    256,
    {
      leadingRows: 1,
      peer: {first: [4.25, 2.25, 1], last: [4.25, 2.25, 0]}
    }
  );
  const actual = await run();
  expect(actual.positionAndTime).toEqual([
    1.25, 1.25, 0, 0.125, 4.25, 2.25, 0, 0.1875, 99, 99, 99, 99
  ]);
  expect(actual.kineticEnergy).toEqual([19.5, 14.25, 99]);
  expect(actual.leadingPositionAndTime).toEqual([99, 99, 99, 99]);
  expect(actual.leadingKineticEnergy).toEqual([99]);
  expect(actual.status).toMatchObject({complete: 0, iterationLimitReached: 0, unresolvedCount: 2});
}, 60_000);

it('matches independently fixed raw discrete words across three cells', async () => {
  const run = await preparePrescribedContact({
    ...OUTWARD_CONTACT,
    first: [1.25, 1.25, 1],
    last: [3.25, 1.25, 1]
  });
  const actual = await run();
  // The legacy walk changes cells at fractions 1/8 and 5/8. The peaks are 7.875,
  // 23.375, and 35 J. The far-row peer only records its zero-energy release at cell 21.
  const toWords = (values: readonly number[]) => new Uint32Array(Float32Array.from(values).buffer);
  const expectedEnergy = new Uint32Array(28);
  expectedEnergy.set([0x40fc0000, 0x41bb0000, 0x420c0000], 8);
  const expectedReach = new Uint32Array(28);
  const expectedPassages = new Array<number>(28).fill(0);
  for (const cell of [8, 9, 10, 21]) {
    expectedReach[cell] = 0x3f000000;
    expectedPassages[cell] = 1;
  }
  expect(toWords(actual.maximumKineticEnergy)).toEqual(expectedEnergy);
  expect(toWords(actual.reachProbability)).toEqual(expectedReach);
  expect(actual.passageCounts).toEqual(expectedPassages);
  expect(actual.stoppingCounts).toEqual(new Array<number>(28).fill(0));
  expect(actual.validity).toEqual(new Array<number>(28).fill(1));
  expect(actual.status).toEqual({
    complete: 0,
    converged: 0,
    iterationCount: 1,
    iterationLimitReached: 1,
    unresolvedCount: 1,
    invalidCount: 0,
    approximation: 1
  });
}, 60_000);

it('publishes first contact from the native ensemble and preserves unused contact-buffer capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRockfallFixture(device, UNIT_CONTACT_GRID);
  onTestFinished(() => fixture.destroy());
  const {graph, props} = fixture;
  const contact = makeContactOutput(graph, 1);
  onTestFinished(() => contact.destroy());
  fixture.elevation.write(new Array<number>(28).fill(0));
  fixture.mask.write(new Array<number>(28).fill(1));
  props.releaseZones = [{cells: [8], realizationCount: 1}];
  props.settings = {
    mass: 2,
    radius: 0.125,
    releaseHeight: 0.125,
    initialVelocity: [0, 0, -4],
    gravity: 8,
    timeStep: 0.125,
    damping: 0
  };
  const sweep: NonNullable<typeof props.sweptContact> = {};
  props.sweptContact = sweep;
  props.output.contact = contact.output;
  const ensemble = await GPUTerrainRockfallEnsemble.create(graph, props);
  onTestFinished(() => ensemble.destroy());
  // The prepared graph owns the validated option and port maps.
  sweep.maximumIterations = 0;
  delete props.output.contact;
  graph.add(ensemble);
  const compiled = await graph.compileAsync();
  onTestFinished(() => compiled.destroy());
  contact.poison();
  submitGraph(device, compiled);
  const [actual, raster] = await Promise.all([contact.read(), fixture.read()]);
  // The accepted discrete step is 0.625 m down. The first touch is 0.125 m down.
  for (const [component, expected] of [1, 1, 0].entries()) {
    expect(actual.positionAndTime[component]).toBeCloseTo(expected, 6);
  }
  expect(actual.positionAndTime[3]).toBeCloseTo(0.025, 6);
  expect(actual.kineticEnergy[0]).toBeCloseTo(16 + (25 - 16) * 0.2, 4);
  expect(raster.maximumKineticEnergy[8]).toBeCloseTo(actual.kineticEnergy[0], 5);
  expect(actual.positionAndTime.slice(4)).toEqual([99, 99, 99, 99]);
  expect(actual.kineticEnergy[1]).toBe(99);
  expect(raster.status).toMatchObject({
    iterationCount: 1,
    iterationLimitReached: 0,
    unresolvedCount: 1
  });
}, 60_000);
