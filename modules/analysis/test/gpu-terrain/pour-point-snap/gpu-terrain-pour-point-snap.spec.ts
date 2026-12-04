// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {makeGPURasterBand} from '../../../src/analysis-core/contracts/raster-band';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainPourPointSnap} from '../../../src/gpu-terrain/hydrology/pour-point-snap/index';
import {
  GPU_TERRAIN_WATERSHED_NONE,
  GPUTerrainWatersheds
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-watersheds';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createShearedPourPointSnapCase,
  enumeratePourPointSnaps,
  POUR_POINT_SNAP_BOUNDARY_CASES,
  type PourPointSnapCase
} from './pour-point-snap-oracle';

const PADDING_WORD = 31337;
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function createSnapGraph(device: Device, input: PourPointSnapCase, buffers: Buffer[]) {
  const graph = new GPUCommandGraph(device);
  const port = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    data?: Uint32Array | Float32Array
  ) => {
    const backingLength = length === 0 ? 1 : length + 2;
    const buffer = createOutputBuffer(device, backingLength);
    buffers.push(buffer);
    buffer.write(Uint32Array.of(PADDING_WORD));
    if (data?.length) buffer.write(data, WORD_BYTES);
    const backing = importGraphBuffer(graph, name, buffer, format, backingLength);
    const view = graph.createDataView(backing.buffer, {format, length, byteOffset: WORD_BYTES});
    return {buffer, view};
  };
  const outletCount = input.pourPoints.length;
  const cellCount = input.grid.width * input.grid.height;
  const accumulation = port('accumulation', 'float32', cellCount, input.accumulation);
  const validity = input.validity && port('source-validity', 'uint32', cellCount, input.validity);
  const convergence =
    input.accumulationConverged === undefined
      ? undefined
      : port('convergence', 'uint32', 1, Uint32Array.of(input.accumulationConverged));
  const outletCells = port('outlets', 'uint32', outletCount, input.pourPoints);
  const outletIds = port('outlet-ids', 'uint32', outletCount, input.pourPointIds);
  const cells = port('snapped-cells', 'uint32', outletCount);
  const ids = port('published-ids', 'uint32', outletCount);
  const distance = port('distance', 'float32', outletCount);
  const resolved = port('resolved', 'uint32', outletCount);
  const unresolvedCount = port('unresolved-count', 'uint32', 1, Uint32Array.of(123));
  graph.add(
    new GPUTerrainPourPointSnap({
      grid: input.grid,
      searchDistance: input.searchDistance,
      accumulation: makeGPURasterBand(accumulation.view, input.grid, {
        validity: validity?.view,
        noDataValue: input.noDataValue,
        scale: input.scale,
        offset: input.offset
      }),
      accumulationConverged: convergence?.view,
      pourPoints: outletCells.view,
      pourPointIds: outletIds.view,
      output: {
        pourPoints: cells.view,
        pourPointIds: ids.view,
        distance: distance.view,
        validity: resolved.view,
        status: {unresolvedCount: unresolvedCount.view}
      }
    })
  );

  async function readWords(buffer: Buffer, length: number) {
    const [padding, ...words] = await readUint32(buffer, length + 1);
    expect(padding).toBe(PADDING_WORD);
    return words;
  }

  return {
    graph,
    port,
    readWords,
    accumulation: accumulation.buffer,
    convergence: convergence?.buffer,
    outletCells: outletCells.view,
    outletIds: outletIds.buffer,
    snappedCells: cells.view,
    async read(): Promise<ReturnType<typeof enumeratePourPointSnaps>> {
      const distances = await readFloat32(distance.buffer, outletCount + 1);
      expect(await readUint32(distance.buffer, 1)).toEqual([PADDING_WORD]);
      return {
        pourPoints: await readWords(cells.buffer, outletCount),
        pourPointIds: await readWords(ids.buffer, outletCount),
        validity: await readWords(resolved.buffer, outletCount),
        distance: distances.slice(1),
        unresolvedCount: (await readWords(unresolvedCount.buffer, 1))[0]
      };
    }
  };
}

type SnapFixture = ReturnType<typeof createSnapGraph>;
type CompileSnapGraph = SnapFixture['graph']['compile'];

async function withSnapGraph(
  device: Device,
  input: PourPointSnapCase,
  run: (fixture: SnapFixture, compile: CompileSnapGraph) => Promise<void>
) {
  const buffers: Buffer[] = [];
  let compiled: ReturnType<CompileSnapGraph> | undefined;
  try {
    const fixture = createSnapGraph(device, input, buffers);
    await run(fixture, () => {
      compiled = fixture.graph.compile();
      return compiled;
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}

function expectOracle(
  actual: ReturnType<typeof enumeratePourPointSnaps>,
  expected: ReturnType<typeof enumeratePourPointSnaps>
) {
  expect(actual.pourPoints).toEqual(expected.pourPoints);
  expect(actual.pourPointIds).toEqual(expected.pourPointIds);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.unresolvedCount).toBe(expected.unresolvedCount);
  expect(actual.distance).toHaveLength(expected.distance.length);
  for (const [row, separation] of expected.distance.entries()) {
    if (Number.isNaN(separation)) {
      expect(actual.distance[row]).toBeNaN();
    } else {
      expect(Number.isFinite(actual.distance[row])).toBe(true);
      expect(Math.abs(actual.distance[row] - separation)).toBeLessThanOrEqual(1e-5);
    }
  }
}

it('matches exhaustive enumeration on a sheared grid before and after loss and recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createShearedPourPointSnapCase();
  await withSnapGraph(device, input, async (fixture, compile) => {
    const compiled = compile();
    submitGraph(device, compiled, undefined);
    const first = await fixture.read();
    expectOracle(first, enumeratePourPointSnaps(input));
    expect(first.pourPoints.slice(0, 3)).toEqual([10, 10, 10]);

    input.accumulationConverged = 0;
    input.pourPointIds[0] = 319;
    fixture.convergence?.write(Uint32Array.of(0), WORD_BYTES);
    fixture.outletIds.write(input.pourPointIds, WORD_BYTES);
    submitGraph(device, compiled, undefined);
    expectOracle(await fixture.read(), enumeratePourPointSnaps(input));

    input.accumulationConverged = 1;
    input.accumulation[22] = 25;
    fixture.convergence?.write(Uint32Array.of(1), WORD_BYTES);
    fixture.accumulation.write(input.accumulation, WORD_BYTES);
    submitGraph(device, compiled, undefined);
    const recovered = await fixture.read();
    expectOracle(recovered, enumeratePourPointSnaps(input));
    expect(recovered.pourPoints.slice(0, 3)).toEqual([22, 22, 10]);
    expect(recovered.unresolvedCount).toBe(4);
  });
});

async function expectWatershedHandoff(
  device: Device,
  input: PourPointSnapCase,
  directions: Uint32Array,
  expectedCells: number[],
  expectedDirectLabels: number[],
  expectedSnappedLabels: number[]
) {
  await withSnapGraph(device, input, async (fixture, compile) => {
    const flowDirections = fixture.port('directions', 'uint32', directions.length, directions);
    const directLabels = fixture.port('direct-labels', 'uint32', directions.length);
    const snappedLabels = fixture.port('snapped-labels', 'uint32', directions.length);
    fixture.graph.add(
      new GPUTerrainWatersheds({
        id: 'direct',
        grid: input.grid,
        flowDirections: flowDirections.view,
        pourPoints: fixture.outletCells,
        output: {labels: directLabels.view}
      })
    );
    fixture.graph.add(
      new GPUTerrainWatersheds({
        id: 'snapped',
        grid: input.grid,
        flowDirections: flowDirections.view,
        pourPoints: fixture.snappedCells,
        output: {labels: snappedLabels.view}
      })
    );
    const compiled = compile();
    submitGraph(device, compiled, undefined);
    const snapped = await fixture.read();
    expectOracle(snapped, enumeratePourPointSnaps(input));
    expect(snapped.pourPoints).toEqual(expectedCells);
    expect(await fixture.readWords(directLabels.buffer, directions.length)).toEqual(
      expectedDirectLabels
    );
    expect(await fixture.readWords(snappedLabels.buffer, directions.length)).toEqual(
      expectedSnappedLabels
    );
  });
}

it('feeds unchanged winning outlets to watersheds and preserves the existing labels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: PourPointSnapCase = {
    grid: {width: 5, height: 2, affine: [0, -1, 0, 2, 0, 0], pixelInterpretation: 'point'},
    searchDistance: 1,
    accumulation: Float32Array.of(NaN, 5, NaN, 4, 15, NaN, 10, NaN, 4, 3),
    scale: -1,
    offset: 20,
    pourPoints: Uint32Array.of(1, 3, 1, 9),
    pourPointIds: Uint32Array.of(90, 11, 700, 51)
  };
  const labels = [0, 0, 1, 1, GPU_TERRAIN_WATERSHED_NONE, 3, 3, 3, 3, 3];
  await expectWatershedHandoff(
    device,
    input,
    Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1, 1, 0),
    [1, 3, 1, 9],
    labels,
    labels
  );
});

it('changes the downstream watershed label when the outlet moves from cell 1 to cell 2', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: PourPointSnapCase = {
    grid: {
      width: 4,
      height: 1,
      affine: [2, 0, 0, 0, -2, 0],
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {
        projectionJson: {
          type: 'ProjectedCRS',
          base_crs: {type: 'GeographicCRS'},
          coordinate_system: {
            subtype: 'Cartesian',
            axis: [{unit: 'US survey foot'}, {unit: 'US survey foot'}]
          }
        }
      }
    },
    searchDistance: 2,
    accumulation: Float32Array.of(1, 2, 9, 10),
    pourPoints: Uint32Array.of(1),
    pourPointIds: Uint32Array.of(77)
  };
  await expectWatershedHandoff(
    device,
    input,
    Uint32Array.of(1, 1, 1, 0),
    [2],
    [0, 0, GPU_TERRAIN_WATERSHED_NONE, GPU_TERRAIN_WATERSHED_NONE],
    [0, 0, 0, GPU_TERRAIN_WATERSHED_NONE]
  );
});

it('feeds an empty end-of-buffer snap output to watersheds as a supplied outlet list', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: PourPointSnapCase = {
    grid: {width: 3, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    searchDistance: 1,
    accumulation: Float32Array.of(1, 2, 3),
    pourPoints: new Uint32Array(0),
    pourPointIds: new Uint32Array(0)
  };
  await withSnapGraph(device, input, async (fixture, compile) => {
    expect(fixture.snappedCells.length).toBe(0);
    expect(fixture.snappedCells.byteOffset).toBe(WORD_BYTES);
    expect(fixture.snappedCells.buffer.byteLength).toBe(WORD_BYTES);
    const flowDirections = fixture.port('directions', 'uint32', 3, Uint32Array.of(1, 1, 0));
    const basinLabels = fixture.port('basin-labels', 'uint32', 3);
    const outletLabels = fixture.port('outlet-labels', 'uint32', 3);
    fixture.graph.add(
      new GPUTerrainWatersheds({
        id: 'basins',
        grid: input.grid,
        flowDirections: flowDirections.view,
        output: {labels: basinLabels.view}
      })
    );
    fixture.graph.add(
      new GPUTerrainWatersheds({
        id: 'empty-outlets',
        grid: input.grid,
        flowDirections: flowDirections.view,
        pourPoints: fixture.snappedCells,
        output: {labels: outletLabels.view}
      })
    );
    submitGraph(device, compile(), undefined);
    expect(await fixture.readWords(basinLabels.buffer, 3)).toEqual([2, 2, 2]);
    expect(await fixture.readWords(outletLabels.buffer, 3)).toEqual(
      Array(3).fill(GPU_TERRAIN_WATERSHED_NONE)
    );
  });
});

it.each(POUR_POINT_SNAP_BOUNDARY_CASES)('$name', async ({
  input,
  winner,
  distance,
  unresolvedCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withSnapGraph(device, input, async (fixture, compile) => {
    submitGraph(device, compile(), undefined);
    const result = await fixture.read();
    expectOracle(result, enumeratePourPointSnaps(input));
    expect(result.pourPoints).toEqual([winner]);
    expect(result.distance).toEqual([distance]);
    expect(result.unresolvedCount).toBe(unresolvedCount);
    expect(result.validity).toEqual([unresolvedCount === 0 ? 1 : 0]);
  });
});

it('includes the radius edge, excludes the next cell, and counts a second reduction level', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const accumulation = new Float32Array(34).fill(NaN);
  accumulation[32] = 10;
  accumulation[33] = 100;
  const pourPoints = new Uint32Array(257);
  pourPoints[0] = 0xffffffff;
  pourPoints[255] = 0xffffffff;
  pourPoints[256] = 0xffffffff;
  const input: PourPointSnapCase = {
    grid: {width: 34, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    searchDistance: 32,
    accumulation,
    pourPoints,
    pourPointIds: Uint32Array.from(pourPoints, (_, row) => 2000 + row)
  };
  await withSnapGraph(device, input, async (fixture, compile) => {
    submitGraph(device, compile(), undefined);
    const result = await fixture.read();
    expectOracle(result, enumeratePourPointSnaps(input));
    expect(result.pourPoints[1]).toBe(32);
    expect(result.distance[1]).toBeCloseTo(32, 5);
    expect(result.unresolvedCount).toBe(3);
  });
});

it('clears a seeded unresolved count with zero outlets at the end of their buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: PourPointSnapCase = {
    ...createShearedPourPointSnapCase(),
    searchDistance: 0,
    pourPoints: new Uint32Array(0),
    pourPointIds: new Uint32Array(0)
  };
  await withSnapGraph(device, input, async (fixture, compile) => {
    expect(fixture.outletCells.byteOffset).toBe(WORD_BYTES);
    expect(fixture.outletCells.buffer.byteLength).toBe(WORD_BYTES);
    expect((await fixture.read()).unresolvedCount).toBe(123);
    submitGraph(device, compile(), undefined);
    const result = await fixture.read();
    expectOracle(result, enumeratePourPointSnaps(input));
    expect(result.unresolvedCount).toBe(0);
  });
});

it('tests only the original cell at zero search distance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: PourPointSnapCase = {
    ...createShearedPourPointSnapCase(),
    searchDistance: 0,
    pourPoints: Uint32Array.of(16, 0),
    pourPointIds: Uint32Array.of(19, 28)
  };
  await withSnapGraph(device, input, async (fixture, compile) => {
    submitGraph(device, compile(), undefined);
    expectOracle(await fixture.read(), enumeratePourPointSnaps(input));
  });
});

it('releases the fixture buffers when graph compilation throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const observedBuffers: Buffer[] = [];
  await expect(
    withSnapGraph(device, createShearedPourPointSnapCase(), async (fixture, compile) => {
      observedBuffers.push(fixture.accumulation, fixture.outletIds);
      vi.spyOn(fixture.graph, 'compile').mockImplementationOnce(() => {
        throw new Error('deliberate graph compile failure');
      });
      compile();
    })
  ).rejects.toThrow('deliberate graph compile failure');
  expect(observedBuffers).toHaveLength(2);
  expect(observedBuffers.every(buffer => buffer.destroyed)).toBe(true);
});
