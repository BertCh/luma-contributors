// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUCostDistanceParameterValues,
  GPUCostDistance,
  GPU_COST_DISTANCE_NONE,
  GPU_COST_DISTANCE_UNRESOLVED,
  type GPUCostDistanceOutput,
  type GPUCostDistanceStatus
} from '../../../src/raster-analysis/cost-distance/gpu-cost-distance';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createInvalidationBudgetFixture,
  createLegacyPredecessorFixtures,
  createRepairFixtures,
  createRoundedPlateauFixture,
  createSuccessiveRepairFixtures,
  solveRepairSurface,
  type RepairFixture,
  type RepairSurface
} from './cost-distance-repair-reference';

const FULL_ROUNDS = 16;

type CostFieldBuffers = {costs: Buffer; converged: Buffer};

function createComparison(
  device: Device,
  fixture: RepairFixture,
  options: {
    maximumIterations?: number;
    previousOverride?: {costs: Float32Array; converged: number};
    priorState?: CostFieldBuffers;
    latitude?: number;
  } = {}
) {
  const {maximumIterations = FULL_ROUNDS, previousOverride, priorState, latitude} = options;
  const {width, height, source, cellSize = [3, 4]} = fixture.after;
  const cellCount = width * height;
  const origin = latitude === undefined ? undefined : ([0, latitude] as const);
  const cellSizeMode = latitude === undefined ? 'uniform' : 'geographic';
  const grid = makeGPURasterMetadata({width, height, cellSize, origin});
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const createInput = <Format extends 'float32' | 'uint32'>(
    id: string,
    data: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, data.length)};
  };
  const createOutput = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  const importPrior = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    buffer?: Buffer
  ) =>
    buffer
      ? {buffer, view: importGraphBuffer(graph, id, buffer, format, length)}
      : createOutput(id, format, length);
  // A word before and after the rectangle makes a lost shader binding offset observable.
  const bounds = createInput(
    'edit-bounds',
    Uint32Array.of(0xffffffff, ...fixture.bounds, 0xffffffff),
    'uint32'
  );
  const editBounds = graph.createDataView(bounds.view.buffer, {
    format: 'uint32',
    length: 4,
    byteOffset: Uint32Array.BYTES_PER_ELEMENT
  });
  const seedRows = fixture.after.sources ?? [{cell: source, cost: 0}];
  const sources = createInput(
    'sources',
    Uint32Array.from(seedRows, seed => seed.cell),
    'uint32'
  ).view;
  const sourceCosts = createInput(
    'source-costs',
    Float32Array.from(seedRows, seed => seed.cost),
    'float32'
  ).view;
  const parameters = createInput(
    'settings',
    getGPUCostDistanceParameterValues({}, grid),
    'float32'
  ).view;
  const createBand = (id: string, surface: RepairSurface) =>
    makeGPURasterBand(createInput(`${id}-friction`, surface.friction, 'float32').view, grid, {
      id: `${id}-band`,
      validity: createInput(`${id}-validity`, surface.validity, 'uint32').view
    });
  const afterBand = createBand('after', fixture.after);
  const previousCosts = importPrior('previous-costs', 'float32', cellCount, priorState?.costs);
  const previousConverged = importPrior('previous-converged', 'uint32', 1, priorState?.converged);
  if (previousOverride) {
    previousCosts.buffer.write(previousOverride.costs);
    previousConverged.buffer.write(Uint32Array.of(previousOverride.converged));
  } else if (!priorState) {
    graph.add(
      new GPUCostDistance({
        id: 'previous',
        grid,
        friction: createBand('before', fixture.before),
        parameters,
        cellSizeMode,
        sources,
        sourceCosts,
        maximumIterations: FULL_ROUNDS,
        output: {costs: previousCosts.view, status: {converged: previousConverged.view}}
      })
    );
  }
  const createRun = (id: string, useRepair: boolean) => {
    const costs = createOutput(`${id}-costs`, 'float32', cellCount);
    const backLinks = createOutput(`${id}-back-links`, 'uint32', cellCount);
    const settledAt = createOutput(`${id}-settled-at`, 'uint32', cellCount);
    const converged = createOutput(`${id}-converged`, 'uint32', 1);
    const iterationCount = createOutput(`${id}-iteration-count`, 'uint32', 1);
    const iterationLimitReached = createOutput(`${id}-iteration-limit`, 'uint32', 1);
    converged.buffer.write(Uint32Array.of(0xdeadbeef));
    backLinks.buffer.write(new Uint32Array(cellCount).fill(0xdeadbeef));
    const status: GPUCostDistanceStatus = Object.assign(
      Object.create({
        get converged() {
          return converged.view;
        }
      }),
      {iterationCount: iterationCount.view, iterationLimitReached: iterationLimitReached.view}
    );
    const output: GPUCostDistanceOutput = Object.assign(
      Object.create({
        get backLinks() {
          return backLinks.view;
        }
      }),
      {costs: costs.view, settledAt: settledAt.view, status}
    );
    graph.add(
      new GPUCostDistance({
        id,
        grid,
        friction: afterBand,
        parameters,
        cellSizeMode,
        sources,
        sourceCosts,
        maximumIterations: useRepair ? maximumIterations : FULL_ROUNDS,
        maximumTieIterations: FULL_ROUNDS,
        repair: useRepair
          ? {
              previousCosts: previousCosts.view,
              previousConverged: previousConverged.view,
              editBounds
            }
          : undefined,
        output
      })
    );
    const read = async () => {
      const [costWords, links, stamps, [hasConverged], [iterations], [exhausted]] =
        await Promise.all([
          readUint32(costs.buffer, cellCount),
          readUint32(backLinks.buffer, cellCount),
          readUint32(settledAt.buffer, cellCount),
          readUint32(converged.buffer, 1),
          readUint32(iterationCount.buffer, 1),
          readUint32(iterationLimitReached.buffer, 1)
        ]);
      return {costWords, links, stamps, hasConverged, iterations, exhausted};
    };
    return {read, state: {costs: costs.buffer, converged: converged.buffer}};
  };
  const repaired = createRun('repaired', true);
  const full = createRun('full', false);
  const compiled = graph.compile();
  return {
    writeBounds: (values: Uint32Array) => bounds.buffer.write(values, editBounds.byteOffset),
    submit: () => submitGraph(device, compiled, undefined),
    readPrevious: async () => ({
      costs: await readFloat32(previousCosts.buffer, cellCount),
      converged: (await readUint32(previousConverged.buffer, 1))[0]
    }),
    readRepair: repaired.read,
    readFull: full.read,
    repairedState: repaired.state,
    destroy: () => {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

async function expectFullParity(
  run: ReturnType<typeof createComparison>,
  expected: ReturnType<typeof solveRepairSurface>
) {
  const [repair, full] = await Promise.all([run.readRepair(), run.readFull()]);
  const expectedWords = Array.from(new Uint32Array(Float32Array.from(expected.costs).buffer));
  expect(full.hasConverged).toBe(1);
  expect(full.exhausted).toBe(0);
  expect(full.costWords).toEqual(expectedWords);
  expect(full.links).toEqual(expected.backLinks);
  expect(repair.hasConverged).toBe(1);
  expect(repair.exhausted).toBe(0);
  expect(repair.costWords).toEqual(full.costWords);
  expect(repair.links).toEqual(full.links);
  return {repair, full};
}

for (const fixture of createRepairFixtures()) {
  it(`matches full cost words and back-links after ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const run = createComparison(device, fixture);
    try {
      run.submit();
      expect(await run.readPrevious()).toEqual({
        costs: solveRepairSurface(fixture.before).costs,
        converged: 1
      });
      const {repair, full} = await expectFullParity(run, solveRepairSurface(fixture.after));
      if (fixture.before.width === 35 && fixture.before.validity[16] === 0) {
        // The reopened tile boundary activates the distant tail, but the cheaper prefix was reused.
        expect(repair.stamps[1]).toBe(0);
        expect(full.stamps[1]).toBeGreaterThan(0);
        expect(repair.stamps[34]).toBeGreaterThan(0);
      }
      if (fixture.bounds[2] === 2) {
        // Cell 33 is a non-source on the unaffected, lower-cost side of both increases.
        expect(repair.stamps[33]).toBe(0);
        expect(full.stamps[33]).toBeGreaterThan(0);
      }
    } finally {
      run.destroy();
    }
  });
}

it('falls back for an uncertified field or out-of-grid bounds on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [fixture] = createRepairFixtures();
  const surface = fixture.after;
  const expected = solveRepairSurface(surface);
  const badPrior = new Float32Array(surface.width).fill(0);
  const noCertificate = createComparison(
    device,
    {...fixture, bounds: Uint32Array.of(0, 0, 0, 0)},
    {previousOverride: {costs: badPrior, converged: 0}}
  );
  const boundsReplay = createComparison(device, fixture);
  try {
    noCertificate.submit();
    await expectFullParity(noCertificate, expected);

    boundsReplay.submit();
    const warm = await expectFullParity(boundsReplay, expected);
    expect(warm.repair.stamps[1]).toBe(0);

    boundsReplay.writeBounds(Uint32Array.of(0xffffffff, 0, 2, 1));
    boundsReplay.submit();
    const cold = await expectFullParity(boundsReplay, expected);
    expect(cold.repair.stamps[1]).toBeGreaterThan(0);
  } finally {
    noCertificate.destroy();
    boundsReplay.destroy();
  }
});

it('falls back when invalidation exhausts its budget after blocking the only source', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInvalidationBudgetFixture();
  const run = createComparison(device, fixture, {maximumIterations: 1});
  try {
    run.submit();
    const previous = await run.readPrevious();
    expect(previous.converged).toBe(1);
    expect(Number.isFinite(previous.costs[14 * 16])).toBe(true);
    const {repair} = await expectFullParity(run, solveRepairSurface(fixture.after));
    expect(repair.iterations).toBe(1);
  } finally {
    run.destroy();
  }
});

it('publishes the existing unresolved words when the new cost wave exhausts its budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [fixture] = createRepairFixtures();
  const run = createComparison(
    device,
    {...fixture, after: fixture.before},
    {
      maximumIterations: 1,
      previousOverride: {costs: new Float32Array(fixture.before.width), converged: 0}
    }
  );
  try {
    run.submit();
    const repair = await run.readRepair();
    expect([repair.hasConverged, repair.iterations, repair.exhausted]).toEqual([0, 1, 1]);
    for (const [cell, validity] of fixture.before.validity.entries()) {
      expect(repair.costWords[cell]).toBe(validity ? 0x7fc00000 : 0x7f800000);
      expect(repair.links[cell]).toBe(
        validity ? GPU_COST_DISTANCE_UNRESOLVED : GPU_COST_DISTANCE_NONE
      );
    }
  } finally {
    run.destroy();
  }
});

for (const fixture of createLegacyPredecessorFixtures()) {
  it(`preserves the legacy GPU west back-link for ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const run = createComparison(device, fixture);
    try {
      run.submit();
      // Pin the pre-repair word even if both GPU routes adopt a different policy together.
      await expectFullParity(run, {costs: fixture.seedCosts, backLinks: [0, 16]});
    } finally {
      run.destroy();
    }
  });
}

it('invalidates across positive edges whose float32 sums stay at 4.5', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createRoundedPlateauFixture();
  const run = createComparison(device, fixture);
  try {
    run.submit();
    // The first mixed edge adds 1.5. Every subsequent edge adds 3*2^-25, less than half an ulp at 4.5.
    expect(await run.readPrevious()).toEqual({
      costs: [0, 3, 4.5, 4.5, 4.5, 4.5, 4.5],
      converged: 1
    });
    await expectFullParity(run, {
      costs: [0, 3, 4.5, 4.5, 4.5, Infinity, Infinity],
      backLinks: [0, 16, 16, 16, 16, GPU_COST_DISTANCE_NONE, GPU_COST_DISTANCE_NONE]
    });
  } finally {
    run.destroy();
  }
});

it('uses a full solve inside the geographic cosine uncertainty margin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A vertical raster isolates the guard: its distances are independent of the sign of cosine.
  const surface: RepairSurface = {
    width: 1,
    height: 3,
    cellSize: [0.0001, 0.0001],
    source: 0,
    friction: Float32Array.of(1, 1, 1),
    validity: Uint32Array.of(1, 1, 1)
  };
  const fixture = {
    name: 'a geographic no-op',
    before: surface,
    after: surface,
    bounds: Uint32Array.of(0, 0, 0, 0)
  };
  for (const [latitude, reuses] of [
    [89.94, true],
    [89.998, false]
  ] as const) {
    const run = createComparison(device, fixture, {latitude});
    try {
      run.submit();
      const prior = await run.readPrevious();
      expect(prior.converged).toBe(1);
      expect(prior.costs[1]).toBeGreaterThan(0);
      expect(Number.isFinite(prior.costs[2])).toBe(true);
      const {repair, full} = await expectFullParity(run, {
        costs: prior.costs,
        backLinks: [0, 64, 64]
      });
      expect(full.stamps[1]).toBeGreaterThan(0);
      if (reuses) expect(repair.stamps[1]).toBe(0);
      else expect(repair.stamps[1]).toBeGreaterThan(0);
    } finally {
      run.destroy();
    }
  }
});

it('feeds a repaired field and its certificate into the next submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [open, close] = createSuccessiveRepairFixtures();
  const first = createComparison(device, open);
  try {
    first.submit();
    await expectFullParity(first, solveRepairSurface(open.after));
    const second = createComparison(device, close, {priorState: first.repairedState});
    try {
      second.submit();
      const {repair, full} = await expectFullParity(second, solveRepairSurface(close.after));
      // Cell 25 was unreachable before the first edit and lies outside the second edit's tile halo.
      expect(repair.stamps[25]).toBe(0);
      expect(full.stamps[25]).toBeGreaterThan(0);
    } finally {
      second.destroy();
    }
  } finally {
    first.destroy();
  }
});
