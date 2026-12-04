// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainDEMDifferenceParameterValues,
  GPUTerrainDEMDifference
} from '../../../src/gpu-terrain/dem-difference/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getCancellationFixture,
  getConstantFixture,
  getGroundAreaFixture,
  getGroundCellArea,
  getMixedFixture,
  getThresholdEqualityFixture,
  getWebMercatorUnitGainFixture,
  integrateDEMDifference,
  type DEMDifferenceFixture,
  WEB_MERCATOR_CRS_FIXTURES
} from './terrain-dem-difference-reference';

type ObservedResult = ReturnType<typeof integrateDEMDifference>;

function expectVolumes(actual: ObservedResult, expected: ObservedResult): void {
  expect(actual.volume).toHaveLength(3);
  for (const [index, expectedValue] of expected.volume.entries()) {
    const actualValue = actual.volume[index];
    if (Number.isNaN(expectedValue)) {
      expect(actualValue).toBeNaN();
    } else {
      expect(Number.isFinite(actualValue)).toBe(true);
      // Absolute 1e-6 for small volumes and relative 3e-6 for WGS84 scales in float32.
      expect(Math.abs(actualValue - expectedValue)).toBeLessThanOrEqual(
        Math.max(1e-6, Math.abs(expectedValue) * 3e-6)
      );
    }
  }
  expect(actual.validity).toBe(expected.validity);
  expect(actual.invalidCount).toBe(expected.invalidCount);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.approximation).toBe(expected.approximation);
}

async function withDifferenceGraph(
  device: Device,
  fixture: DEMDifferenceFixture,
  check: (controls: {
    parameters: Buffer;
    coverage: Buffer;
    after: Buffer;
    beforeValidity?: Buffer;
    read: () => Promise<ObservedResult>;
  }) => Promise<void>,
  afterConstruction?: () => void,
  rawBefore?: {values: Uint32Array; scale: number; offset: number; noDataValue: number}
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const status = (name: string) => {
    const buffer = createOutputBuffer(device, 1);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', 1)};
  };

  try {
    const before = rawBefore
      ? {
          format: 'uint32' as const,
          storage: {
            kind: 'buffer' as const,
            values: input('before', 'uint32', rawBefore.values).view
          },
          scale: rawBefore.scale,
          offset: rawBefore.offset,
          noDataValue: rawBefore.noDataValue
        }
      : {
          format: 'float32' as const,
          storage: {
            kind: 'buffer' as const,
            values: input('before', 'float32', fixture.before).view
          }
        };
    const after = input('after', 'float32', fixture.after);
    const beforeValidity = fixture.beforeValidity
      ? input('before-validity', 'uint32', fixture.beforeValidity)
      : undefined;
    const afterValidity = fixture.afterValidity
      ? input('after-validity', 'uint32', fixture.afterValidity)
      : undefined;
    const coverage = input('coverage', 'float32', fixture.coverage);
    const packed = getGPUTerrainDEMDifferenceParameterValues(fixture.grid, fixture);
    const parameters = input('parameters', 'float32', Float32Array.of(123, ...packed));
    const parameterView = graph.createDataView(parameters.view.buffer, {
      format: 'float32',
      length: packed.length,
      byteOffset: 4
    });
    const volume = createOutputBuffer(device, 5);
    buffers.push(volume);
    volume.write(Float32Array.of(101, -1, -1, -1, 202));
    const volumeHandle = importGraphBuffer(graph, 'volume', volume, 'float32', 5).buffer;
    const volumeView = graph.createDataView(volumeHandle, {
      format: 'float32',
      length: 3,
      byteOffset: 4
    });
    const validity = status('validity');
    const complete = status('complete');
    const approximation = status('approximation');
    const invalidCount = status('invalid-count');
    const contributor = new GPUTerrainDEMDifference({
      grid: fixture.grid,
      cellSizeMode: fixture.cellSizeMode,
      before: {
        id: 'before',
        ...before,
        validity: beforeValidity?.view
      },
      after: {
        id: 'after',
        format: 'float32',
        storage: {kind: 'buffer', values: after.view},
        validity: afterValidity?.view
      },
      coverage: coverage.view,
      parameters: parameterView,
      output: {
        volume: volumeView,
        validity: validity.view,
        status: {
          complete: complete.view,
          approximation: approximation.view,
          invalidCount: invalidCount.view
        }
      }
    });
    afterConstruction?.();
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      await check({
        parameters: parameters.buffer,
        coverage: coverage.buffer,
        after: after.buffer,
        beforeValidity: beforeValidity?.buffer,
        read: async () => {
          submitGraph(device, compiled, undefined);
          const words = await readFloat32(volume, 5);
          expect([words[0], words[4]]).toEqual([101, 202]);
          return {
            volume: words.slice(1, 4),
            validity: (await readUint32(validity.buffer, 1))[0],
            invalidCount: (await readUint32(invalidCount.buffer, 1))[0],
            complete: (await readUint32(complete.buffer, 1))[0],
            approximation: (await readUint32(approximation.buffer, 1))[0]
          };
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('calibrates a raw integer epoch and excludes its native nodata before differencing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getConstantFixture(3);
  fixture.before[0] = NaN;
  const values = Uint32Array.of(65535, 12, 12, 12, 12, 12, 12, 12);
  await withDifferenceGraph(
    device,
    fixture,
    async controls => {
      expectVolumes(await controls.read(), integrateDEMDifference(fixture));
    },
    undefined,
    {values, scale: 0.5, offset: 4, noDataValue: 65535}
  );
});

it('integrates uniform gains and losses using the full sheared affine determinant', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const change of [3, -3]) {
    const fixture = getConstantFixture(change);
    await withDifferenceGraph(device, fixture, async ({read}) => {
      expectVolumes(await read(), integrateDEMDifference(fixture));
    });
  }
});

it('compares the level of detection with the uploaded float32 elevation change', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getThresholdEqualityFixture();
  await withDifferenceGraph(device, fixture, async ({read}) => {
    const actual = await read();
    expectVolumes(actual, integrateDEMDifference(fixture));
    expect(actual.volume).toEqual([0, 0, 0]);
  });
});

it('integrates partial cells and replays detection, invalid weights, missing epochs and empty coverage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getMixedFixture();
  await withDifferenceGraph(
    device,
    fixture,
    async ({parameters, coverage, beforeValidity, read}) => {
      expectVolumes(await read(), integrateDEMDifference(fixture));

      const higherThreshold = {...fixture, levelOfDetection: 4};
      parameters.write(
        Float32Array.of(
          123,
          ...getGPUTerrainDEMDifferenceParameterValues(fixture.grid, higherThreshold)
        )
      );
      expectVolumes(await read(), integrateDEMDifference(higherThreshold));

      const doubledArea = {
        ...higherThreshold,
        grid: {...fixture.grid, affine: [4, 2, 100, 1, -3, 200] as const}
      };
      parameters.write(
        Float32Array.of(
          123,
          ...getGPUTerrainDEMDifferenceParameterValues(doubledArea.grid, doubledArea)
        )
      );
      expectVolumes(await read(), integrateDEMDifference(doubledArea));

      const malformedCoverage = fixture.coverage.slice();
      malformedCoverage.set([1.25, -0.5, NaN], 2);
      coverage.write(malformedCoverage);
      expectVolumes(
        await read(),
        integrateDEMDifference({...doubledArea, coverage: malformedCoverage})
      );

      const absent = {...doubledArea, beforeValidity: new Uint32Array(12)};
      coverage.write(fixture.coverage);
      expect(beforeValidity).toBeDefined();
      beforeValidity!.write(absent.beforeValidity);
      expectVolumes(await read(), integrateDEMDifference(absent));

      const empty = {...absent, coverage: new Float32Array(12)};
      coverage.write(empty.coverage);
      expectVolumes(await read(), integrateDEMDifference(empty));

      parameters.write(Float32Array.of(123, 7, 0, 0, -1));
      expectVolumes(await read(), {
        volume: [NaN, NaN, NaN],
        validity: 0,
        invalidCount: 0,
        complete: 0,
        approximation: 0
      });

      beforeValidity!.write(Uint32Array.of(0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1));
      const invalidCoverage = new Float32Array(12);
      invalidCoverage.set([1, -0.5]);
      coverage.write(invalidCoverage);
      expectVolumes(await read(), {
        volume: [NaN, NaN, NaN],
        validity: 0,
        invalidCount: 2,
        complete: 0,
        approximation: 0
      });
    }
  );
});

it('uses the captured width, per-cell before elevations and WGS84 row areas', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixtures = [
    getGroundAreaFixture('geographic', 'area'),
    getGroundAreaFixture('geographic', 'point'),
    getGroundAreaFixture('web-mercator', 'area')
  ];
  for (const fixture of fixtures) {
    const firstArea = getGroundCellArea(fixture, 0);
    const secondArea = getGroundCellArea(fixture, 1);
    // Row 0 contributes +1 at quarter coverage and -2 at half coverage.
    // Row 1 contributes +4 at half coverage and -3 at full coverage.
    const expected = {
      volume: [
        firstArea / 4 + 2 * secondArea,
        firstArea + 3 * secondArea,
        -0.75 * firstArea - secondArea
      ],
      validity: 1,
      invalidCount: 0,
      complete: 1,
      approximation: 1
    };
    expectVolumes(integrateDEMDifference(fixture), expected);
    await withDifferenceGraph(
      device,
      fixture,
      async ({parameters, read}) => {
        expectVolumes(await read(), expected);
        if (fixture.cellSizeMode === 'geographic') {
          // Both centers still lie inside the legal interval. The final edge is 90.5°.
          const origin = fixture.grid.pixelInterpretation === 'area' ? 86.5 : 87.5;
          parameters.write(Float32Array.of(123, 1, origin, 2, 0));
          expectVolumes(await read(), {
            volume: [NaN, NaN, NaN],
            validity: 0,
            invalidCount: 0,
            complete: 0,
            approximation: 1
          });
        }
      },
      () => {
        fixture.grid.width = 1;
      }
    );
  }
});

it('matches the same ground volume across authority, WKT and PROJJSON Web Mercator grids', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getWebMercatorUnitGainFixture();
  const expected = integrateDEMDifference(fixture);
  // A 100 m² map cell near 60° latitude covers about 25.08 m² on the ground.
  expect(expected.volume[0]).toBeGreaterThan(25);
  expect(expected.volume[0]).toBeLessThan(26);
  for (const coordinateReferenceSystem of WEB_MERCATOR_CRS_FIXTURES) {
    const grid = {...fixture.grid, coordinateReferenceSystem};
    await withDifferenceGraph(device, {...fixture, grid}, async ({read}) => {
      expectVolumes(await read(), expected);
    });
  }
});

it('retains a signed net of 8 when rounded gross totals are equal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCancellationFixture();
  await withDifferenceGraph(device, fixture, async ({read}) => {
    const actual = await read();
    expectVolumes(actual, integrateDEMDifference(fixture));
    expect(actual.volume).toEqual([2 ** 28, 2 ** 28, 8]);
  });
});

it('withholds a contribution whose covered-area intermediate underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: DEMDifferenceFixture = {
    grid: {
      width: 1,
      height: 1,
      affine: [2 ** -60, 0, 0, 0, -(2 ** -60), 0],
      pixelInterpretation: 'area'
    },
    levelOfDetection: 0,
    before: Float32Array.of(0),
    after: Float32Array.of(2 ** 120),
    coverage: Float32Array.of(2 ** -40)
  };
  expect(integrateDEMDifference(fixture).volume).toEqual([2 ** -40, 0, 2 ** -40]);
  await withDifferenceGraph(device, fixture, async ({read}) => {
    expectVolumes(await read(), {
      volume: [NaN, NaN, NaN],
      validity: 0,
      invalidCount: 1,
      complete: 0,
      approximation: 0
    });
  });
});

it('reduces across workgroups and checks the conservative gross range before summation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: DEMDifferenceFixture = {
    grid: {
      width: 513,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    },
    levelOfDetection: 0,
    before: new Float32Array(513),
    after: new Float32Array(513),
    coverage: new Float32Array(513)
  };
  fixture.after.set([4, -8], 255);
  fixture.after[512] = 3;
  fixture.coverage.set([1, 0.25], 255);
  fixture.coverage[512] = 0.5;
  await withDifferenceGraph(device, fixture, async ({coverage, after, read}) => {
    expectVolumes(await read(), integrateDEMDifference(fixture));

    const large = new Float32Array(513);
    coverage.write(new Float32Array(513).fill(1));
    large[0] = 2 ** 116;
    after.write(large);
    expectVolumes(await read(), {
      volume: [2 ** 116, 0, 2 ** 116],
      validity: 1,
      invalidCount: 0,
      complete: 1,
      approximation: 0
    });

    large[0] = 2 ** 117;
    after.write(large);
    const withheld = {
      volume: [NaN, NaN, NaN],
      validity: 0,
      invalidCount: 0,
      complete: 0,
      approximation: 0
    };
    expectVolumes(await read(), withheld);

    large.fill(2 ** 126, 0, 4);
    after.write(large);
    expectVolumes(await read(), withheld);
  });
});
