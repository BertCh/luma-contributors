// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTileSeamReconciliation,
  type GPUTileSeamReconciliationTile
} from '../../../src/raster-analysis/tile-seam-reconciliation/gpu-tile-seam-reconciliation';
import {getGPUTileSeamReconciliationParameterValues} from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeUntiledLabels,
  CORNER_CLASSES,
  CORNER_TILES,
  createPartitionedTiles,
  getSeamGrid,
  MISSING,
  RAGGED_CLASSES,
  RAGGED_TILES,
  reconcileSeamsOnCPU,
  type SeamOracleTile,
  SHIFTED_CLASSES,
  SHIFTED_TILES,
  sliceSeamTile
} from './tile-seam-oracle';

type GraphOptions = {
  connectivity: 4 | 8;
  maximumIterations?: number;
  signedClasses?: boolean;
  certificateTile?: number;
  dynamicNodata?: boolean;
  onAllocate?: (buffer: Buffer) => void;
};

function createSeamGraph(
  device: Device,
  grid: GPURasterMetadata,
  scene: readonly SeamOracleTile[],
  options: GraphOptions
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const ownedBuffers = new Set<Buffer>();
  const destroyBuffers = () => {
    for (const buffer of ownedBuffers) buffer.destroy();
  };
  const classFormat = options.signedClasses ? 'sint32' : 'uint32';
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32'>(
    format: Format,
    length: number,
    values?: readonly number[]
  ): GraphDataView<Format> => {
    const buffer = createOutputBuffer(device, length);
    ownedBuffers.add(buffer);
    options.onAllocate?.(buffer);
    const result = importGraphBuffer(graph, `seam-fixture-${serial++}`, buffer, format, length);
    if (values)
      buffer.write(format === 'sint32' ? Int32Array.from(values) : Uint32Array.from(values));
    buffers.set(result, buffer);
    return result;
  };
  try {
    const scalar = () => view('uint32', 1, [99]);
    const tiles = scene.map((tile, tileIndex): GPUTileSeamReconciliationTile => {
      const {
        pixelBounds,
        labels,
        classes,
        labelValidity,
        classValidity,
        labelNoDataValue,
        classNoDataValue
      } = tile;
      const length = labels.length;
      const classMask = classValidity && view('uint32', length, classValidity);
      return {
        pixelBounds,
        labels: {
          id: 'labels',
          format: 'uint32',
          noDataValue: labelNoDataValue,
          validity: labelValidity && view('uint32', length, labelValidity),
          storage: {kind: 'buffer', values: view('uint32', length, labels)}
        },
        classes: options.signedClasses
          ? {
              id: 'classes',
              format: 'sint32',
              noDataValue: classNoDataValue,
              validity: classMask,
              storage: {kind: 'buffer', values: view('sint32', length, classes)}
            }
          : {
              id: 'classes',
              format: 'uint32',
              noDataValue: classNoDataValue,
              validity: classMask,
              storage: {kind: 'buffer', values: view('uint32', length, classes)}
            },
        parameters: options.dynamicNodata
          ? view(
              'uint32',
              3,
              Array.from(
                getGPUTileSeamReconciliationParameterValues({
                  classFormat,
                  labelNoDataValue,
                  classNoDataValue
                })
              )
            )
          : undefined,
        inputComplete: tileIndex === options.certificateTile ? view('uint32', 1, [1]) : undefined
      };
    });
    const output = {
      tiles: scene.map(tile => ({
        labels: view('uint32', tile.labels.length),
        validity: view('uint32', tile.labels.length)
      })),
      status: {
        iterationCount: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar(),
        complete: scalar(),
        inputIncomplete: scalar()
      }
    };
    graph.add(
      new GPUTileSeamReconciliation({
        grid,
        tiles,
        output,
        connectivity: options.connectivity,
        maximumIterations: options.maximumIterations
      })
    );
    const compiled = graph.compile();
    const read = (source: GraphDataView<'uint32'>) =>
      readUint32(buffers.get(source)!, source.length);
    return {
      writeClassValidity(tileIndex: number, values: readonly number[]) {
        buffers.get(tiles[tileIndex].classes.validity!)!.write(Uint32Array.from(values));
      },
      writeCertificate(tileIndex: number, value: number) {
        buffers.get(tiles[tileIndex].inputComplete!)!.write(Uint32Array.of(value));
      },
      writeNodata(tileIndex: number, labelNoDataValue?: number, classNoDataValue?: number) {
        buffers.get(tiles[tileIndex].parameters!)!.write(
          getGPUTileSeamReconciliationParameterValues({
            classFormat,
            labelNoDataValue,
            classNoDataValue
          })
        );
      },
      async submitAndRead() {
        submitGraph(device, compiled);
        return {
          result: await Promise.all(
            output.tiles.map(async tile => ({
              labels: await read(tile.labels),
              validity: await read(tile.validity)
            }))
          ),
          status: {
            iterationCount: (await read(output.status.iterationCount))[0],
            converged: (await read(output.status.converged))[0],
            iterationLimitReached: (await read(output.status.iterationLimitReached))[0],
            complete: (await read(output.status.complete))[0],
            inputIncomplete: (await read(output.status.inputIncomplete))[0]
          }
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

const scenes = [
  {name: 'ragged tile joins', width: 6, height: 5, classes: RAGGED_CLASSES, bounds: RAGGED_TILES},
  {name: 'four-tile corner', width: 2, height: 2, classes: CORNER_CLASSES, bounds: CORNER_TILES},
  {
    name: 'shifted side diagonals',
    width: 6,
    height: 5,
    classes: SHIFTED_CLASSES,
    bounds: SHIFTED_TILES
  }
];

for (const scene of scenes) {
  for (const connectivity of [4, 8] as const) {
    it(`matches the monolithic minimum IDs for ${scene.name} with ${connectivity}-connectivity`, async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const {width, height, classes, bounds} = scene;
      const grid = getSeamGrid(width, height);
      const tiles = createPartitionedTiles(width, classes, bounds, connectivity);
      const oracle = reconcileSeamsOnCPU(grid, tiles, connectivity);
      const untiled = computeUntiledLabels(width, height, classes, connectivity);
      const fixture = createSeamGraph(device, grid, tiles, {connectivity});
      try {
        const {result, status} = await fixture.submitAndRead();
        expect(result).toEqual(oracle);
        expect(result.map(tile => tile.labels)).toEqual(
          bounds.map(tile => sliceSeamTile(width, untiled, tile))
        );
        expect(status).toMatchObject({
          complete: 1,
          converged: 1,
          iterationLimitReached: 0,
          inputIncomplete: 0
        });
        expect(status.iterationCount).toBeGreaterThan(0);
        expect(status.iterationCount).toBeLessThan(32);
      } finally {
        fixture.destroy();
      }
    });
  }
}

it('keeps stable local anchors through the multi-workgroup radix sort', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 260;
  const grid = getSeamGrid(width, 2);
  const classes = Array.from({length: width * 2}, (_, index) =>
    index === 14 ? MISSING : index < width && index % 9 === 0 ? 9 : 0x80000007
  );
  const bounds = [
    [129, 0, width, 2],
    [0, 0, 129, 2]
  ] as const;
  const tiles = createPartitionedTiles(width, classes, bounds, 4);
  // Keep a local label on the missing unsigned class so class eligibility is exercised too.
  tiles[1] = {
    ...tiles[1],
    labels: tiles[1].labels.map((label, index) => (index === 14 ? 0 : label))
  };
  const fixture = createSeamGraph(device, grid, tiles, {connectivity: 4});
  try {
    const {result, status} = await fixture.submitAndRead();
    const untiled = computeUntiledLabels(width, 2, classes, 4);
    expect(result).toEqual(reconcileSeamsOnCPU(grid, tiles, 4));
    expect(result.map(tile => tile.labels)).toEqual(
      bounds.map(tile => sliceSeamTile(width, untiled, tile))
    );
    expect(result[0].labels[1]).toBe(1);
    expect(result[1].labels[14]).toBe(MISSING);
    expect(status).toMatchObject({
      complete: 1,
      converged: 1,
      iterationLimitReached: 0,
      inputIncomplete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('replays both nodata words, independent validity masks and an input completeness certificate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = getSeamGrid(4, 3);
  const tiles: SeamOracleTile[] = [
    {
      pixelBounds: [0, 0, 2, 3],
      labels: [0, 0, 0, 0, 99, 31],
      classes: [-1, -1, 4, -9, 4, -8],
      labelNoDataValue: 99,
      labelValidity: [2, 1, 1, 0, 1, 1]
    },
    {
      pixelBounds: [2, 0, 4, 3],
      labels: [19, 19, 22, 19, 31, MISSING],
      classes: [-1, 2, -9, -1, -8, -8],
      classNoDataValue: -9,
      labelValidity: [1, 1, 1, 1, 1, 1],
      classValidity: [1, 1, 1, 0, 1, 1]
    }
  ];
  const fixture = createSeamGraph(device, grid, tiles, {
    connectivity: 4,
    signedClasses: true,
    certificateTile: 1,
    dynamicNodata: true
  });
  try {
    const first = await fixture.submitAndRead();
    expect(first.result).toEqual(reconcileSeamsOnCPU(grid, tiles, 4));
    expect(first.result.map(tile => tile.labels)).toEqual([
      [0, 0, 4, MISSING, MISSING, 9],
      [0, 3, MISSING, MISSING, 9, MISSING]
    ]);
    expect(first.status).toMatchObject({complete: 1, converged: 1, inputIncomplete: 0});

    const newValidity = [0, 1, 1, 1, 1, 1];
    fixture.writeClassValidity(1, newValidity);
    fixture.writeNodata(0, 77);
    fixture.writeNodata(1, undefined, -8);
    fixture.writeCertificate(1, 0);
    const second = await fixture.submitAndRead();
    expect(second.result).toEqual(
      reconcileSeamsOnCPU(
        grid,
        [
          {...tiles[0], labelNoDataValue: 77},
          {...tiles[1], classNoDataValue: -8, classValidity: newValidity}
        ],
        4
      )
    );
    expect(second.result.map(tile => tile.labels)).toEqual([
      [0, 0, 4, MISSING, 8, 9],
      [MISSING, 3, 6, 7, MISSING, MISSING]
    ]);
    expect(second.status).toMatchObject({
      complete: 0,
      converged: 1,
      iterationLimitReached: 0,
      inputIncomplete: 1
    });

    fixture.writeClassValidity(1, tiles[1].classValidity!);
    fixture.writeNodata(0, 99);
    fixture.writeNodata(1, undefined, -9);
    fixture.writeCertificate(1, 1);
    const restored = await fixture.submitAndRead();
    expect(restored.result).toEqual(first.result);
    expect(restored.status).toMatchObject({
      complete: 1,
      converged: 1,
      iterationLimitReached: 0,
      inputIncomplete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('preserves unsigned global IDs and counts the second round that observes the fixed point', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = getSeamGrid(65535, 65537);
  const tiles: SeamOracleTile[] = [
    {pixelBounds: [65534, 65536, 65535, 65537], labels: [0], classes: [6]},
    {pixelBounds: [65533, 65536, 65534, 65537], labels: [17], classes: [6]}
  ];
  for (const maximumIterations of [1, 2]) {
    const fixture = createSeamGraph(device, grid, tiles, {connectivity: 4, maximumIterations});
    try {
      const {result, status} = await fixture.submitAndRead();
      expect(result).toEqual(reconcileSeamsOnCPU(grid, tiles, 4));
      expect(result.map(tile => tile.labels)).toEqual([[0xfffffffd], [0xfffffffd]]);
      expect(status).toEqual(
        maximumIterations === 1
          ? {
              iterationCount: 1,
              converged: 0,
              iterationLimitReached: 1,
              complete: 0,
              inputIncomplete: 0
            }
          : {
              iterationCount: 2,
              converged: 1,
              iterationLimitReached: 0,
              complete: 1,
              inputIncomplete: 0
            }
      );
    } finally {
      fixture.destroy();
    }
  }
});

it('replays identical budget status for a four-anchor chain spanning workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = getSeamGrid(4, 256);
  const tiles = Array.from(
    {length: 4},
    (_, column): SeamOracleTile => ({
      pixelBounds: [column, 0, column + 1, 256],
      labels: Array<number>(256).fill(7),
      classes: Array<number>(256).fill(6)
    })
  );
  // From [0, 0, 1, 2] after round one, the snapshot in round two yields [0, 0, 0, 1].
  // Round three shortens the remaining path. Round four certifies the fixed point.
  for (const maximumIterations of [3, 4]) {
    const fixture = createSeamGraph(device, grid, tiles, {connectivity: 4, maximumIterations});
    try {
      const converged = Number(maximumIterations === 4);
      for (let replay = 0; replay < 3; replay++) {
        const {result, status} = await fixture.submitAndRead();
        expect(result.map(tile => tile.labels)).toEqual(
          tiles.map(() => Array<number>(256).fill(0))
        );
        expect(status).toEqual({
          iterationCount: maximumIterations,
          converged,
          iterationLimitReached: 1 - converged,
          complete: converged,
          inputIncomplete: 0
        });
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('publishes connected minimum-labeled groups after a one-round exhaustion through a shared border cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = getSeamGrid(257, 2);
  const above: SeamOracleTile = {pixelBounds: [255, 0, 256, 1], labels: [25], classes: [6]};
  const right: SeamOracleTile = {pixelBounds: [256, 1, 257, 2], labels: [29], classes: [6]};
  const shared: SeamOracleTile = {
    pixelBounds: [0, 1, 256, 2],
    labels: new Array<number>(256).fill(31),
    classes: new Array<number>(256).fill(6)
  };
  // The first order makes both seams compete to reparent the shared region. In the second,
  // both offers commit, leaving a two-hop chain that must be flattened on budget exit.
  for (const [tiles, expectedRightLabel] of [
    [[above, right, shared], 513],
    [[above, shared, right], 255]
  ] as const) {
    const fixture = createSeamGraph(device, grid, tiles, {connectivity: 4, maximumIterations: 1});
    try {
      const {result, status} = await fixture.submitAndRead();
      expect(status).toEqual({
        iterationCount: 1,
        converged: 0,
        iterationLimitReached: 1,
        complete: 0,
        inputIncomplete: 0
      });
      const published = new Array<number>(grid.width * grid.height).fill(MISSING);
      for (const [tileIndex, tile] of tiles.entries()) {
        const [minimumColumn, minimumRow] = tile.pixelBounds;
        const tileResult = result[tileIndex];
        expect(tileResult.validity).toEqual(tile.labels.map(() => 1));
        expect(tileResult.labels).toEqual(
          tile.labels.map(() => (tile === right ? expectedRightLabel : 255))
        );
        for (const [index, label] of tileResult.labels.entries()) {
          published[minimumRow * grid.width + minimumColumn + index] = label;
        }
      }
      // Treat each published label as a class and re-label it by an independent spatial flood
      // fill. Disconnected reuse of an ID and a wrong representative both change this result.
      expect(computeUntiledLabels(grid.width, grid.height, published, 4)).toEqual(published);
    } finally {
      fixture.destroy();
    }
  }
});

it('destroys fixture buffers on early allocation and graph setup failures', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = getSeamGrid(1, 1);
  const tiles: SeamOracleTile[] = [{pixelBounds: [0, 0, 1, 1], labels: [4], classes: [6]}];
  const early: Buffer[] = [];
  expect(() =>
    createSeamGraph(device, grid, tiles, {
      connectivity: 4,
      onAllocate(buffer) {
        early.push(buffer);
        throw new Error('fixture allocation observer failed');
      }
    })
  ).toThrow('fixture allocation observer failed');
  expect(early.map(buffer => buffer.destroyed)).toEqual([true]);

  for (const method of ['add', 'compile'] as const) {
    const setup: Buffer[] = [];
    const message = `fixture graph ${method} failed`;
    const failure = vi.spyOn(GPUCommandGraph.prototype, method).mockImplementationOnce(() => {
      throw new Error(message);
    });
    try {
      expect(() =>
        createSeamGraph(device, grid, tiles, {
          connectivity: 4,
          onAllocate: buffer => setup.push(buffer)
        })
      ).toThrow(message);
      expect(setup).toHaveLength(9);
      expect(setup.every(buffer => buffer.destroyed)).toBe(true);
    } finally {
      failure.mockRestore();
    }
  }
});
