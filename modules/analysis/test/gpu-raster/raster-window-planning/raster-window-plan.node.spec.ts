// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterTileCache,
  GPURasterTileHaloAssembler,
  GPURasterTileReader,
  makeRasterOverviewMetadata,
  type GPURasterDecodedTile
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  planRasterWindows,
  type RasterWindowPlanProps
} from '../../../src/raster-analysis/raster-window-planning/index';
import {planGPUTiledInference} from '../../../src/raster-analysis/tiled-inference/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  computeReferenceFocal,
  enumerateReferenceWindow,
  FOCAL_GRID,
  getFocalPlanProps,
  makeFocalRasterFixture,
  readFocalWindow
} from './raster-window-reference';

const BASE_PROPS: RasterWindowPlanProps = {
  grid: FOCAL_GRID,
  maximumByteLength: 1000,
  input: {bandByteWidths: [4]}
};

const MIXED_LAYOUT = {
  input: {bandByteWidths: [2, 4], validity: 'per-band'},
  output: {bandByteWidths: [4, 1], validity: 'shared'},
  scratch: {
    fixedByteLength: 3,
    bytesPerInputCell: 2,
    bytesPerClippedInputCell: 3,
    bytesPerCoreCell: 1
  },
  readback: {bandByteWidths: [2, 1], validity: 'per-band'}
} as const;

const REFUSALS: [Partial<RasterWindowPlanProps>, string][] = [
  [
    {grid: undefined as unknown as RasterWindowPlanProps['grid']},
    'grid must supply raster metadata'
  ],
  [{grid: {...FOCAL_GRID, width: 0}}, 'grid.width must be an integer in [1, 4294967295]'],
  [{grid: {...FOCAL_GRID, height: 1.5}}, 'grid.height must be an integer in [1, 4294967295]'],
  [
    {grid: {...FOCAL_GRID, affine: [1, 0, Infinity, 0, 1, 0]}},
    'grid.affine must contain six finite values'
  ],
  [
    {grid: {...FOCAL_GRID, affine: [1, 2, 0, 2, 4, 0]}},
    'grid.affine determinant must be finite and nonzero'
  ],
  [
    {
      grid: {...FOCAL_GRID, affine: [1e308, 0, 0, 0, 1, 0]},
      maximumCoreWidth: 1
    },
    'grid.affine must yield finite core, clipped and padded window origins'
  ],
  [
    {
      grid: {...FOCAL_GRID, pixelInterpretation: 'unknown' as 'area'}
    },
    "grid.pixelInterpretation must be 'area' or 'point'"
  ],
  [{grid: {...FOCAL_GRID, level: -1}}, 'grid.level must be an integer in [0, 9007199254740991]'],
  [
    {
      grid: {...FOCAL_GRID, levelZeroOrigin: [0, NaN]}
    },
    'grid.levelZeroOrigin must contain two finite coordinates'
  ],
  [{halo: [1] as unknown as readonly [number, number]}, 'halo must be a radius or two axis radii'],
  [{halo: [-1, 0]}, 'halo horizontal radius must be an integer in [0, 4294967295]'],
  [{halo: [0, 0.5]}, 'halo vertical radius must be an integer in [0, 4294967295]'],
  [{maximumByteLength: 0}, 'maximumByteLength must be an integer in [1, 9007199254740991]'],
  [{concurrentSlots: 0}, 'concurrentSlots must be an integer in [1, 9007199254740991]'],
  [{sharedByteLength: -1}, 'sharedByteLength must be an integer in [0, 9007199254740991]'],
  [{maximumCoreWidth: 0}, 'maximumCoreWidth must be an integer in [1, 4294967295]'],
  [{maximumCoreHeight: Infinity}, 'maximumCoreHeight must be an integer in [1, 4294967295]'],
  [{inputLayout: 'bad' as 'clipped'}, "inputLayout must be 'clipped' or 'padded'"],
  [{input: {bandByteWidths: []}}, 'input.bandByteWidths must contain at least one width'],
  [
    {input: {bandByteWidths: [4], bandIds: ['first', 'second']}},
    'input.bandIds must contain exactly 1 IDs in bandByteWidths order'
  ],
  [
    {input: {bandByteWidths: [4, 4], bandIds: ['first', 'first']}},
    'input.bandIds must contain unique nonempty strings'
  ],
  [
    {input: {bandByteWidths: [4], bandIds: [' ']}},
    'input.bandIds must contain unique nonempty strings'
  ],
  [
    {input: {bandByteWidths: [0]}},
    'input.bandByteWidths[0] must be an integer in [1, 9007199254740991]'
  ],
  [
    {output: {bandByteWidths: [1.5]}},
    'output.bandByteWidths[0] must be an integer in [1, 9007199254740991]'
  ],
  [
    {readback: {bandByteWidths: [NaN]}},
    'readback.bandByteWidths[0] must be an integer in [1, 9007199254740991]'
  ],
  [
    {
      input: {bandByteWidths: [4], validity: 'bad' as 'shared'}
    },
    "input.validity must be 'none', 'shared', 'per-band' or a plane count"
  ],
  [{input: {bandByteWidths: [1, 2], validity: 3}}, 'input.validity must be an integer in [0, 2]'],
  [
    {
      scratch: null as unknown as RasterWindowPlanProps['scratch']
    },
    'scratch must be an object of nonnegative safe-integer byte lengths'
  ],
  [
    {scratch: {fixedByteLength: -1}},
    'scratch.fixedByteLength must be an integer in [0, 9007199254740991]'
  ],
  [
    {scratch: {bytesPerInputCell: -1}},
    'scratch.bytesPerInputCell must be an integer in [0, 9007199254740991]'
  ],
  [
    {scratch: {bytesPerClippedInputCell: -1}},
    'scratch.bytesPerClippedInputCell must be an integer in [0, 9007199254740991]'
  ],
  [
    {scratch: {bytesPerCoreCell: -1}},
    'scratch.bytesPerCoreCell must be an integer in [0, 9007199254740991]'
  ],
  [
    {
      grid: {...FOCAL_GRID, width: 100000, height: 100000},
      halo: 32768
    },
    'halo and inputLayout must fit a one-cell core within 4294967295 input cells'
  ],
  [
    {
      grid: {...FOCAL_GRID, width: 4294967295, height: 4294967295},
      maximumByteLength: 4
    },
    'windowCount derived from grid and maximumByteLength must be an integer in [1, 9007199254740991]'
  ]
];

it.each(REFUSALS)('rejects invalid planning options for %j', (patch, message) => {
  expect(() => planRasterWindows({...BASE_PROPS, ...patch, id: 'named-plan'})).toThrow(
    `named-plan ${message}`
  );
});

it('refuses one byte below the one-cell coverage budget and reserves all requested slots', () => {
  const props = {
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, width: 3, height: 3},
    halo: 1,
    concurrentSlots: 2,
    sharedByteLength: 5
  };
  // Center cell needs 9 input words. The budget must also cover the second slot and shared bytes.
  expect(() => planRasterWindows({...props, maximumByteLength: 76})).toThrow(
    'raster-window-plan maximumByteLength must be at least 77 bytes for one-cell cores across 2 concurrent slots'
  );
  expect(planRasterWindows({...props, maximumByteLength: 77}).reservedByteLength).toBe(77);
  const single = planRasterWindows({
    ...props,
    grid: {...FOCAL_GRID, width: 1, height: 1},
    maximumByteLength: 13
  });
  expect(single.windowCount).toBe(1);
  expect(single.reservedByteLength).toBe(13);
  expect(single.getWindow(0).byteLengths.totalByteLength).toBe(4);
  expect(single.getWindow(0).haloRequest).toBeUndefined();
  expect(() => single.getWindow(1)).toThrow(
    'raster-window-plan window index must be an integer in [0, 0]'
  );
});

it('uses exact admission arithmetic and supports a lazy grid larger than uint32', () => {
  const nearLimit = {
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, width: 1, height: 1},
    input: {bandByteWidths: [4503599627370495]},
    maximumByteLength: Number.MAX_SAFE_INTEGER,
    concurrentSlots: 2
  };
  expect(planRasterWindows({...nearLimit, sharedByteLength: 1}).reservedByteLength).toBe(
    Number.MAX_SAFE_INTEGER
  );
  expect(() => planRasterWindows({...nearLimit, sharedByteLength: 2})).toThrow(
    'raster-window-plan maximumByteLength must be at least 9007199254740992 bytes'
  );
  expect(() => planRasterWindows({...nearLimit, sharedByteLength: 3})).toThrow(
    'raster-window-plan maximumByteLength must be at least 9007199254740993 bytes'
  );
  const large = planRasterWindows({
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, width: 100000, height: 100000},
    maximumByteLength: 4
  });
  expect(large.windowCount).toBe(10000000000);
  expect(large.getWindow(large.windowCount - 1).corePixelBounds).toEqual([
    99999, 99999, 100000, 100000
  ]);
});

it('tries height first when the width-first lattice has an unsafe window count', () => {
  const width = 2 ** 27 - 1;
  const height = 2 ** 27;
  const plan = planRasterWindows({
    grid: {...FOCAL_GRID, width, height},
    input: {bandByteWidths: [1]},
    maximumByteLength: 2
  });
  expect([plan.coreWidth, plan.coreHeight, plan.reservedByteLength]).toEqual([1, 2, 2]);
  expect(plan.windowCount).toBe(2 ** 53 - 2 ** 26);
  expect(plan.getWindow(plan.windowCount - 1).corePixelBounds).toEqual([
    width - 1,
    height - 2,
    width,
    height
  ]);
});

it('carries implicit level-zero pixels into published overview alignment checks', () => {
  const plan = planRasterWindows({
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, width: 5, height: 1, level: 0},
    maximumCoreWidth: 3
  });
  const first = plan.getWindow(0);
  const second = plan.getWindow(1);
  expect(first.coreGrid.levelZeroOrigin).toEqual([0, 0]);
  expect(makeRasterOverviewMetadata(first.coreGrid, 2).levelZeroOrigin).toEqual([0, 0]);
  expect(second.coreGrid.levelZeroOrigin).toEqual([3, 0]);
  const tiled = planGPUTiledInference({
    grid: {...FOCAL_GRID, width: 6, height: 1, level: 0},
    tileWidth: 3,
    tileHeight: 1,
    halo: 0
  });
  expect(tiled.getTile(1).grid.levelZeroOrigin).toEqual(second.coreGrid.levelZeroOrigin);
  expect(second.inputGrid.levelZeroOrigin).toEqual([3, 0]);
  expect(second.paddedInputGrid.levelZeroOrigin).toEqual([3, 0]);
  expect(() => makeRasterOverviewMetadata(second.coreGrid, 2)).toThrow(
    'source pixel origin must align to the generated overview grid'
  );
});

it('freezes nested copied CRS metadata shared by the published window grids', () => {
  const projectionJson = {datum: {name: 'Original datum', axes: [{name: 'Easting'}]}};
  const plan = planRasterWindows({
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, coordinateReferenceSystem: {projectionJson}},
    maximumCoreWidth: 3
  });
  const first = plan.getWindow(0);
  const publishedProjection = first.coreGrid.coordinateReferenceSystem?.projectionJson;
  const publishedDatum = publishedProjection?.['datum'] as typeof projectionJson.datum;
  expect(Reflect.set(publishedDatum, 'name', 'Changed through window')).toBe(false);
  expect(Reflect.set(publishedDatum.axes[0], 'name', 'Changed nested axis')).toBe(false);
  expect(Reflect.set(publishedDatum.axes, '0', {name: 'Replaced axis'})).toBe(false);
  projectionJson.datum.name = 'Changed by caller';
  expect(plan.grid.coordinateReferenceSystem?.projectionJson).toEqual({
    datum: {name: 'Original datum', axes: [{name: 'Easting'}]}
  });
  expect(plan.getWindow(1).inputGrid.coordinateReferenceSystem?.projectionJson).toEqual(
    plan.grid.coordinateReferenceSystem?.projectionJson
  );
});

it('checks finite affine origins on the selected core and padding lattices', () => {
  const plan = planRasterWindows({
    grid: {
      width: 1,
      height: 2,
      affine: [-1e308, 1e308, 0, 0, 1, 0],
      pixelInterpretation: 'point'
    },
    halo: [1, 0],
    input: {bandByteWidths: [4]},
    maximumByteLength: 8
  });
  const window = plan.getWindow(0);
  expect(plan.windowCount).toBe(1);
  expect(window.coreGrid.affine[2]).toBe(0);
  expect(window.inputGrid.affine[2]).toBe(0);
  expect(window.paddedInputGrid.affine[2]).toBe(1e308);
});

it('counts partially populated validity layouts without rounding packed band widths', () => {
  const plan = planRasterWindows({
    ...BASE_PROPS,
    grid: {...FOCAL_GRID, width: 2, height: 1},
    input: {bandByteWidths: [1, 2, 4], validity: 2},
    maximumByteLength: 30
  });
  const {byteLengths} = plan.getWindow(0);
  expect(plan.windowCount).toBe(1);
  expect(byteLengths.inputByteLength).toBe(14);
  expect(byteLengths.validityByteLength).toBe(16);
  expect(byteLengths.totalByteLength).toBe(30);
});

it('accounts for ragged edges, padding and each byte category with a sheared affine', () => {
  const plan = planRasterWindows({
    ...MIXED_LAYOUT,
    grid: {...FOCAL_GRID, width: 5, height: 3, levelZeroOrigin: [100, 200]},
    halo: [2, 1],
    inputLayout: 'padded',
    maximumByteLength: 1039,
    concurrentSlots: 2,
    sharedByteLength: 7,
    maximumCoreWidth: 2,
    maximumCoreHeight: 2
  });
  const first = plan.getWindow(0);
  const last = plan.getWindow(5);
  expect([plan.coreWidth, plan.coreHeight, plan.windowCount, plan.reservedByteLength]).toEqual([
    2, 2, 6, 1039
  ]);
  expect(first.paddedInputGrid.affine).toEqual([2, 3, 3, 1, -4, 22]);
  expect(first.paddedInputGrid.levelZeroOrigin).toEqual([98, 199]);
  expect(first.padding).toEqual([2, 1, 0, 0]);
  expect(first.coreOffsetInInput).toEqual([2, 1]);
  expect(first.byteLengths).toEqual({
    inputByteLength: 144,
    outputByteLength: 20,
    validityByteLength: 208,
    scratchByteLength: 91,
    readbackByteLength: 44,
    totalByteLength: 507
  });
  expect(last.corePixelBounds).toEqual([4, 2, 5, 3]);
  expect(last.availablePixelBounds).toEqual([2, 1, 5, 3]);
  expect(last.padding).toEqual([0, 0, 2, 1]);
  expect(last.coreGrid.affine).toEqual([2, 3, 24, 1, -4, 16]);
  expect(last.inputGrid.affine).toEqual([2, 3, 17, 1, -4, 18]);
  expect(last.byteLengths.totalByteLength).toBe(282);
});

it.each([
  'clipped',
  'padded'
] as const)('exhaustively covers small %s grids and charges enumerated cells', inputLayout => {
  for (let width = 1; width <= 4; width++) {
    for (let height = 1; height <= 4; height++) {
      for (const horizontalHalo of [0, 1, 4]) {
        for (const verticalHalo of [0, 2]) {
          const halo = [horizontalHalo, verticalHalo] as const;
          const rasterCells = enumerateReferenceWindow(
            width,
            height,
            [0, 0, width, height],
            [0, 0]
          ).owned;
          const getReferenceSlotBytes = (window: ReturnType<typeof enumerateReferenceWindow>) => {
            const inputCells = inputLayout === 'padded' ? window.padded : window.available;
            // Per input: 6 value, 8 validity, 2 scratch. Per clipped source: 3 scratch.
            // Per core: 5 value, 4 validity, 1 scratch, 11 readback. Each slot also holds 3 fixed.
            return (
              3 + inputCells.length * 16 + window.available.length * 3 + window.owned.length * 21
            );
          };
          const minimumSlot = Math.max(
            ...rasterCells.map(([column, row]) =>
              getReferenceSlotBytes(
                enumerateReferenceWindow(width, height, [column, row, column + 1, row + 1], halo)
              )
            )
          );
          const concurrentSlots = 2;
          const sharedByteLength = 7;
          const minimumBudget = minimumSlot * concurrentSlots + sharedByteLength;
          for (const maximumByteLength of [minimumBudget, minimumBudget + 97, 10000]) {
            const props = {
              ...MIXED_LAYOUT,
              grid: {...FOCAL_GRID, width, height},
              halo,
              inputLayout,
              maximumByteLength,
              concurrentSlots,
              sharedByteLength
            };
            const plan = planRasterWindows(props);
            expect(plan.reservedByteLength).toBeLessThanOrEqual(maximumByteLength);
            const coverage = new Uint8Array(rasterCells.length);
            let maximumWindowBytes = 0;
            for (let index = 0; index < plan.windowCount; index++) {
              const window = plan.getWindow(index);
              const reference = enumerateReferenceWindow(
                width,
                height,
                window.corePixelBounds,
                halo
              );
              const slotBytes = getReferenceSlotBytes(reference);
              expect(window.availablePixelBounds).toEqual(reference.availableBounds);
              expect(window.paddedPixelBounds).toEqual(reference.paddedBounds);
              expect(window.padding).toEqual(reference.padding);
              expect(window.byteLengths.totalByteLength).toBe(slotBytes);
              expect(window.corePixelBounds[0]).toBe((index % plan.windowColumns) * plan.coreWidth);
              expect(window.corePixelBounds[1]).toBe(
                Math.floor(index / plan.windowColumns) * plan.coreHeight
              );
              for (const [column, row] of reference.owned) coverage[row * width + column]++;
              maximumWindowBytes = Math.max(maximumWindowBytes, slotBytes);
            }
            expect(coverage).toEqual(new Uint8Array(coverage.length).fill(1));
            expect(maximumWindowBytes * concurrentSlots + sharedByteLength).toBeLessThanOrEqual(
              plan.reservedByteLength
            );
          }
        }
      }
    }
  }
}, 15000);

it('forwards snapshotted bands and matching overview metadata through published raster APIs', async () => {
  const grid = {
    ...FOCAL_GRID,
    affine: [2, 3, 10, 1, -6, 20] as const,
    level: 1,
    levelZeroOrigin: [100, 200] as const
  };
  const halo: [number, number] = [2, 1];
  const bandByteWidths = [4];
  const bandIds = ['values'];
  const plan = planRasterWindows({
    ...BASE_PROPS,
    grid,
    halo,
    input: {bandByteWidths, bandIds},
    maximumByteLength: 112,
    maximumCoreWidth: 3,
    maximumCoreHeight: 2
  });
  grid.width = 1;
  halo[0] = 100;
  bandByteWidths[0] = 100;
  bandIds[0] = 'first';
  let decoderCalls = 0;
  const device = createNullWebGPUDevice();
  const reader = new GPURasterTileReader({
    metadata: {
      width: 14,
      height: 15,
      affine: [1, 1, 10, 0.5, -2, 20],
      pixelInterpretation: 'area',
      levelZeroOrigin: [100, 200],
      bands: [
        {id: 'first', format: 'float32'},
        {id: 'values', format: 'float32'},
        {id: 'last', format: 'float32'}
      ],
      levels: [
        {level: 0, width: 14, height: 15, tileWidth: 4, tileHeight: 4, downsample: [1, 1]},
        {level: 1, width: 7, height: 5, tileWidth: 2, tileHeight: 2, downsample: [2, 3]}
      ]
    },
    async readTile(request): Promise<GPURasterDecodedTile> {
      decoderCalls++;
      expect(request.bandIds).toEqual(['values']);
      return {
        level: 1,
        column: 0,
        row: 0,
        pixelBounds: [4, 3, 7, 5],
        levelZeroBounds: [8, 9, 14, 15],
        metadata: {
          width: 3,
          height: 2,
          level: 1,
          levelZeroOrigin: [108, 209],
          affine: [2, 3, 27, 1, -6, 6],
          pixelInterpretation: 'area'
        },
        bands: [{id: 'values', format: 'float32', values: new Float32Array(6)}]
      };
    }
  });
  const cache = new GPURasterTileCache({
    reader,
    device,
    maxTiles: 2,
    maxGraphs: 1,
    maxCpuBytes: 1024,
    maxGpuBytes: 1024
  });
  try {
    const assembler = new GPURasterTileHaloAssembler(cache);
    const last = plan.getWindow(plan.windowCount - 1);
    const request = last.haloRequest;
    if (!request) throw new Error('expected a halo request for the declared input bands');
    const upstream = assembler.plan(request);
    expect(decoderCalls).toBe(0);
    expect(plan.grid.width).toBe(7);
    expect(plan.reservedByteLength).toBe(112);
    expect(upstream.corePixelBounds).toEqual([6, 4, 7, 5]);
    expect(upstream.availablePixelBounds).toEqual([4, 3, 7, 5]);
    expect(upstream.availablePixelBounds).toEqual(last.availablePixelBounds);
    expect(upstream.levelZeroHalo).toEqual([4, 3]);
    expect(upstream.requests).toEqual([
      {
        level: 1,
        pixelBounds: [4, 3, 7, 5],
        bandIds: ['values'],
        coordinateSpace: 'level'
      }
    ]);
    expect(last.byteLengths.inputByteLength).toBe(24);
    expect(last.coreGrid.levelZeroOrigin).toBeUndefined();
    expect(plan.getWindow(0).coreGrid.levelZeroOrigin).toEqual([100, 200]);
    const decoded = await reader.readTile(upstream.requests[0]);
    expect(decoderCalls).toBe(1);
    expect(decoded.metadata.affine).toEqual(last.inputGrid.affine);
    expect(decoded.metadata.levelZeroOrigin).toEqual([108, 209]);
    expect(decoded.bands[0].values.byteLength).toBe(last.byteLengths.inputByteLength);
  } finally {
    cache.destroy();
    device.destroy();
  }
});

it.each([
  'clipped',
  'padded'
] as const)('stitches %s focal cores to a whole-grid CPU result', inputLayout => {
  const source = makeFocalRasterFixture();
  const whole = computeReferenceFocal(source);
  // The upper-left tap rows contribute 1 + 4 + 9 and -2 + 5 + 3*14, with weight sum 8.
  expect(whole.values[0]).toBe(7.375);
  expect(whole.validity[6]).toBe(0);
  expect(whole.validity[2 * source.width + 3]).toBe(0);
  const plan = planRasterWindows(getFocalPlanProps(inputLayout));
  expect([plan.coreWidth, plan.coreHeight, plan.windowCount]).toEqual([3, 2, 9]);
  const values = new Float32Array(source.values.length).fill(NaN);
  const validity = new Uint32Array(source.values.length).fill(9);
  for (let index = 0; index < plan.windowCount; index++) {
    const window = plan.getWindow(index);
    const input = readFocalWindow(source, window, inputLayout);
    const result = computeReferenceFocal(input);
    const [left, top] = window.corePixelBounds;
    const [inputColumn, inputRow] = window.coreOffsetInInput;
    for (let row = 0; row < window.coreGrid.height; row++) {
      for (let column = 0; column < window.coreGrid.width; column++) {
        const sourceIndex = (inputRow + row) * input.width + inputColumn + column;
        const destinationIndex = (top + row) * source.width + left + column;
        values[destinationIndex] = result.values[sourceIndex];
        validity[destinationIndex] = result.validity[sourceIndex];
      }
    }
  }
  expect(values).toEqual(whole.values);
  expect(validity).toEqual(whole.validity);
});
