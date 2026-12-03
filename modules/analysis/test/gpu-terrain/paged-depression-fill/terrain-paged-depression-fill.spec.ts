// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {TerrainPagedDepressionFill} from '../../../src/gpu-terrain/paged-depression-fill/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {createFillRunner} from '../hydrology/terrain-flow-spill-fill-gpu';
import {
  fillDepressionFixtureOnCPU,
  fillDepressionFixturePaged,
  getUntiledElevation,
  makeDepressionFixtures,
  makeDepressionGrid,
  makeSignedZeroDepressionFixture,
  type DepressionFixture
} from './terrain-paged-depression-fixture';

function expectSameCells(actual: Float32Array, expected: Float32Array, label: string): void {
  expect(actual.length, label).toBe(expected.length);
  const actualWords = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
  const expectedWords = new Uint32Array(expected.buffer, expected.byteOffset, expected.length);
  for (let cell = 0; cell < actual.length; cell++) {
    if (Number.isNaN(expected[cell])) {
      expect(Number.isNaN(actual[cell]), `${label} cell ${cell}`).toBe(true);
    } else {
      expect(actualWords[cell], `${label} cell ${cell}`).toBe(expectedWords[cell]);
    }
  }
}

async function runObservedPager(fixture: DepressionFixture, tileSize: number, device: Device) {
  const id = 'observed-depression-pager';
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  const submit = vi.spyOn(device, 'submit');
  try {
    const paged = await fillDepressionFixturePaged(fixture, tileSize, device, id);
    const compilations = compile.mock.results.filter(
      result => result.type === 'return' && result.value.id === id
    );
    const submissions = submit.mock.calls.filter(([command]) => command?.id === `${id}-page`);
    const tileCount =
      Math.ceil(fixture.grid.width / tileSize) * Math.ceil(fixture.grid.height / tileSize);
    expect(compilations).toHaveLength(1);
    expect(submissions).toHaveLength(tileCount);
    return paged;
  } finally {
    submit.mockRestore();
    compile.mockRestore();
  }
}

it('matches whole-raster CPU and resident GPU filling across spills and masked corners', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const fixture of makeDepressionFixtures()) {
    const untiledCPU = fillDepressionFixtureOnCPU(fixture);
    const resident = createFillRunner(
      device,
      'spill',
      getUntiledElevation(fixture),
      fixture.grid.width,
      fixture.grid.height
    );
    try {
      const untiledGPU = await resident.run();
      expect(untiledGPU.converged).toBe(1);
      for (const tileSize of [3, 4]) {
        const paged = await runObservedPager(fixture, tileSize, device);
        const label = `${fixture.name}, ${tileSize}-cell tile side`;
        expectSameCells(paged.result, untiledCPU, `${label}, CPU oracle`);
        expectSameCells(paged.result, untiledGPU.filled, `${label}, resident GPU oracle`);
        const validity = Uint32Array.from(untiledCPU, value => Number(Number.isFinite(value)));
        expect(paged.resultValidity).toEqual(validity);
        expect(paged.status).toEqual({
          complete: 1,
          invalidCount: validity.filter(value => value === 0).length
        });
      }
    } finally {
      resident.destroy();
    }
  }
});

it('replays one GPU graph for full, clipped and wholly invalid pages and preserves exact words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A one-row grid consists of real outlets. Includes -0, +0 and both subnormal signs.
  const words = Uint32Array.of(0x80000000, 0, 1, 0x80000001, 0x3f800000, 0x7f800000, 0x7fa12345);
  // A seven-cell strip at tile size two gives one compilation and four submissions.
  const paged = await runObservedPager(
    {
      name: 'exact words',
      grid: makeDepressionGrid(7, 1),
      elevation: new Float32Array(words.buffer)
    },
    2,
    device
  );
  expect(new Uint32Array(paged.result.buffer)).toEqual(
    Uint32Array.of(0x80000000, 0, 1, 0x80000001, 0x3f800000, 0x7fc00000, 0x7fc00000)
  );
  expect(paged.resultValidity).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 0, 0));
  expect(paged.status).toEqual({complete: 1, invalidCount: 2});
});

it('rejects a dropped second GPU publication before delivering stale buffered values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const id = 'dropped-publication-pager';
  const originalSubmit = device.submit.bind(device);
  let publicationCount = 0;
  const submit = vi.spyOn(device, 'submit').mockImplementation(command => {
    if (command?.id === `${id}-page` && ++publicationCount === 2) {
      command.destroy();
      return;
    }
    originalSubmit(command);
  });
  const received: number[][] = [];
  try {
    const pager = new TerrainPagedDepressionFill({
      id,
      grid: makeDepressionGrid(4, 1),
      tileSize: 2,
      device,
      readTile: tile => ({elevation: Float32Array.of(tile.column + 1, tile.column + 2)}),
      output: {
        writeTile: (tile, page) => {
          received.push([tile.column, ...page.filledElevation]);
        }
      }
    });
    await expect(pager.run()).rejects.toThrow(`${id} GPU publication did not complete for page 2`);
    expect(publicationCount).toBe(2);
    expect(received).toEqual([[0, 1, 2]]);
  } finally {
    submit.mockRestore();
  }
});

it('reaches the lower signed-zero outlet on both paged routes and the resident GPU route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSignedZeroDepressionFixture();
  const expected = fillDepressionFixtureOnCPU(fixture);
  // The center at -1 can drain directly north to -0. The northwest +0 is a higher spill.
  expect(new Uint32Array(expected.buffer)[4]).toBe(0x80000000);
  const resident = createFillRunner(device, 'spill', getUntiledElevation(fixture), 3, 3);
  try {
    const untiled = await resident.run();
    expect(untiled.converged).toBe(1);
    expectSameCells(untiled.filled, expected, 'resident GPU');
    for (const tileSize of [2, 3]) {
      const host = await fillDepressionFixturePaged(fixture, tileSize);
      const gpu = await runObservedPager(fixture, tileSize, device);
      expectSameCells(host.result, expected, `host, tile size ${tileSize}`);
      expectSameCells(gpu.result, expected, `WebGPU, tile size ${tileSize}`);
    }
  } finally {
    resident.destroy();
  }
});
