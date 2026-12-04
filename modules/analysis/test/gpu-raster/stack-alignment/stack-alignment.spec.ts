// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NumericRasterData} from '@loaders.gl/core/loader-utils';
import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterWindow} from '../../../src/raster-analysis/raster-window/index';
import {
  addRasterStackAlignmentRecipe,
  getGPURasterStackAlignmentPixelBounds,
  type GPURasterStackAlignmentBand
} from '../../../src/raster-analysis/stack-alignment/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeStackOracle,
  makeAreaGrid,
  MISSING_ZONE,
  overviewBands,
  overviewDestination,
  shiftedBands,
  shiftedDestination,
  sliverBands,
  sliverDestination,
  tinyTapBands,
  tinyTapDestination,
  type OracleBand
} from './stack-alignment-oracle';
import {gdalAverage, gdalBilinear, gdalMode} from './stack-alignment-gdal-fixtures';

const SENTINEL = 12345;
const FLOAT_TOLERANCE = 2e-5;
type Window = readonly [number, number, number, number];
type Frame = {zones: readonly number[]; overflow?: boolean; window?: Window};
type ComparisonOptions = {
  window?: Window;
  frames?: readonly Frame[];
  expectedValues?: readonly (readonly number[])[];
  knownTotal?: number;
  tolerance?: number;
};

async function compareAlignment(
  destinationGrid: GPURasterMetadata,
  fixtures: readonly OracleBand[],
  options: ComparisonOptions = {}
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const count = destinationGrid.width * destinationGrid.height;
  const {frames, knownTotal} = options;
  try {
    const bands = fixtures.map((fixture, bandIndex): GPURasterStackAlignmentBand => {
      const id = `source-${bandIndex}`;
      const validity = fixture.validity
        ? makeInput(`${id}-validity`, 'uint32', Uint32Array.from(fixture.validity)).view
        : undefined;
      const format = fixture.method === 'mode' ? 'uint32' : 'float32';
      if (format === 'uint32') {
        const values = makeInput(id, 'uint32', Uint32Array.from(fixture.values)).view;
        return {
          kind: 'categorical',
          sourceGrid: fixture.grid,
          input: {
            id,
            format: 'uint32',
            storage: {kind: 'buffer', values},
            validity,
            noDataValue: fixture.noDataValue
          }
        };
      }
      const values = makeInput(id, 'float32', Float32Array.from(fixture.values)).view;
      const input = {
        id,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values},
        validity,
        scale: fixture.scale,
        offset: fixture.offset,
        noDataValue: fixture.noDataValue
      };
      if (fixture.method === 'total') {
        return {kind: 'total', sourceGrid: fixture.grid, input, cellSizeMode: 'uniform'};
      }
      if (fixture.method === 'average') {
        return {
          kind: 'continuous',
          sourceGrid: fixture.grid,
          input,
          method: 'average',
          cellSizeMode: 'uniform'
        };
      }
      return {kind: 'continuous', sourceGrid: fixture.grid, input};
    });
    const destinations = fixtures.map((fixture, bandIndex) => ({
      values: makeOutput(
        `values-${bandIndex}`,
        fixture.method === 'mode' ? 'uint32' : 'float32',
        count + 1,
        1
      ),
      validity: makeOutput(`validity-${bandIndex}`, 'uint32', count + 1, 1),
      invalidCount: makeOutput(`invalid-count-${bandIndex}`, 'uint32', 1)
    }));
    const zones = frames
      ? makeInput('zones', 'uint32', Uint32Array.from(frames[0].zones))
      : undefined;
    const overflow = frames ? makeInput('clip-overflow', 'uint32', new Uint32Array(1)) : undefined;
    const window = options.window
      ? makeInput(
          'window',
          'uint32',
          getGPURasterStackAlignmentPixelBounds(destinationGrid, options.window)
        )
      : undefined;
    const recipe = addRasterStackAlignmentRecipe(graph, {
      destinationGrid,
      bands,
      pixelBounds: window?.view,
      clip: zones && overflow ? {zones: zones.view, status: {overflow: overflow.view}} : undefined,
      output: {
        bands: destinations.map(band => ({
          values: band.values.view,
          validity: band.validity.view,
          status: {invalidCount: band.invalidCount.view}
        }))
      }
    });
    try {
      const raster = new GPURaster({
        id: 'stack-consumer',
        metadata: recipe.outputs.grid,
        bands: recipe.outputs.bands
      });
      expect(raster.pixelCount).toBe(count);
      for (const [bandIndex, band] of recipe.outputs.bands.entries()) {
        const {values, validity} = destinations[bandIndex];
        expect(band.storage.values.length).toBe(count);
        expect(band.storage.values.buffer).toBe(values.view.buffer);
        expect(band.storage.values.byteOffset).toBe(4);
        expect(band.validity?.length).toBe(count);
        expect(band.validity?.buffer).toBe(validity.view.buffer);
        expect(band.validity?.byteOffset).toBe(4);
      }
      const compiled = await graph.compileAsync();
      try {
        expect(compiled.stats.nodeOrder.length).toBeLessThanOrEqual(
          recipe.estimatedCommandNodeCount
        );
        expect(recipe.outputs.grid.affine).toEqual(destinationGrid.affine);
        for (const frame of frames ?? [undefined]) {
          if (frame && zones && overflow) {
            zones.buffer.write(Uint32Array.from(frame.zones));
            overflow.buffer.write(Uint32Array.of(Number(frame.overflow ?? false)));
          }
          const activeWindow = frame?.window ?? options.window;
          if (window && activeWindow) {
            // Use raw words to also exercise the GPU's fail-closed path for malformed windows.
            window.buffer.write(Uint32Array.from(activeWindow));
          }
          submitGraph(device, compiled);
          for (const [bandIndex, fixture] of fixtures.entries()) {
            const {values, validity, invalidCount} = destinations[bandIndex];
            const isCategory = fixture.method === 'mode';
            const malformedWindow =
              activeWindow &&
              (activeWindow[2] > destinationGrid.width || activeWindow[3] > destinationGrid.height);
            const reference = computeStackOracle(fixture, destinationGrid, {
              window: activeWindow,
              zones: frame?.zones,
              overflow: frame?.overflow || malformedWindow
            });
            const expectedValues = options.expectedValues?.[bandIndex] ?? reference.values;
            const expectedValidity = options.expectedValues
              ? expectedValues.map(value =>
                  Number(isCategory ? value !== MISSING_ZONE : Number.isFinite(value))
                )
              : reference.validity;
            const [rawValues, actualValidity, actualInvalidCount] = await Promise.all([
              isCategory ? readUint32(values.buffer) : readFloat32(values.buffer),
              readUint32(validity.buffer),
              readUint32(invalidCount.buffer)
            ]);
            const actualValues = rawValues.slice(1);
            expect(rawValues[0]).toBe(SENTINEL);
            expect(actualValidity).toEqual([SENTINEL, ...expectedValidity, SENTINEL]);
            expect(actualInvalidCount).toEqual([
              count - expectedValidity.reduce((sum, value) => sum + value, 0)
            ]);
            expect(actualValues[count]).toBe(SENTINEL);
            for (const [index, expectedValue] of expectedValues.entries()) {
              if (isCategory || Number.isNaN(expectedValue)) {
                expect(actualValues[index]).toBe(expectedValue);
              } else {
                expect(Number.isFinite(actualValues[index])).toBe(true);
                expect(Math.abs(actualValues[index] - expectedValue)).toBeLessThanOrEqual(
                  options.tolerance ?? FLOAT_TOLERANCE
                );
              }
            }
            if (fixture.method === 'total' && knownTotal !== undefined) {
              const sum = actualValues
                .slice(0, count)
                .filter(Number.isFinite)
                .reduce((total, value) => total + value, 0);
              expect(Math.abs(sum - knownTotal)).toBeLessThanOrEqual(
                options.tolerance ?? FLOAT_TOLERANCE
              );
            }
          }
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      recipe.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }

  function makeInput<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device!, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, data.length)};
  }

  function makeOutput<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    prefixLength = 0
  ) {
    const fullLength = length + prefixLength;
    const buffer = createOutputBuffer(device!, fullLength);
    buffers.push(buffer);
    if (format === 'float32') buffer.write(new Float32Array(fullLength).fill(SENTINEL));
    else buffer.write(new Uint32Array(fullLength).fill(SENTINEL));
    const view = importGraphBuffer(graph, id, buffer, format, fullLength);
    return {
      buffer,
      view: prefixLength
        ? graph.createDataView(view.buffer, {format, length, byteOffset: prefixLength * 4})
        : view
    };
  }
}

it('aligns four band rules on a common north-up grid with partial footprints and exterior padding', async () => {
  await compareAlignment(overviewDestination, overviewBands, {knownTotal: 346});
});

it.each([
  'bilinear',
  'average',
  'total'
] as const)('stacks independent raster window uploads and calibrates integer measurements through %s', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const sourceGrid = makeAreaGrid(6, 1, 0, 1, 1, 1);
  const destinationGrid = method === 'bilinear' ? sourceGrid : makeAreaGrid(2, 1, 0, 1, 3, 1);
  const count = destinationGrid.width;
  const metadata: Pick<NumericRasterData, 'width' | 'height' | 'bandCount' | 'transform'> = {
    width: sourceGrid.width,
    height: sourceGrid.height,
    bandCount: 1,
    transform: [...sourceGrid.affine]
  };
  try {
    const red = upload('red-upload', 'float32', {
      ...metadata,
      dtype: 'float32',
      data: Float32Array.of(0.125, 0.25, 0.75, 0.5, 0.25, 0.125),
      bands: [{index: 3, dtype: 'float32'}]
    });
    const nearInfrared = upload('near-infrared-upload', 'uint32', {
      ...metadata,
      dtype: 'uint16',
      data: Uint16Array.of(2500, 6000, 4500, 6000, 6000, 6000),
      bands: [{index: 7, dtype: 'uint16', scale: 0.0001, offset: -0.05, noData: 6000}]
    });
    expect([red.input.id, nearInfrared.input.id]).toEqual(['band-0', 'band-0']);
    expect(nearInfrared.input.format).toBe('uint32');

    // The first valid signed code and the nodata code both round to -33554432 in f32.
    // The direct signed band therefore distinguishes native nodata comparison from a float comparison.
    const signedBuffer = createInputBuffer(
      device,
      Int32Array.of(-33554432, -33554433, -16777216, -33554433, -33554433, -33554433)
    );
    buffers.push(signedBuffer);
    const signedInput: GPURasterBufferBand<'sint32'> = {
      id: 'signed-source',
      format: 'sint32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'signed-source', signedBuffer, 'sint32')
      },
      noDataValue: -33554433,
      scale: 2 ** -25,
      offset: 2
    };
    const destinations = ['red', 'near-infrared', 'signed-measurement'].map(id => ({
      id,
      values: makeOutput(`${id}-values`, 'float32', count),
      validity: makeOutput(`${id}-validity`, 'uint32', count),
      invalidCount: makeOutput(`${id}-invalid-count`, 'uint32', 1)
    }));
    const result = addRasterStackAlignmentRecipe(graph, {
      destinationGrid,
      bands: [
        {kind: 'continuous', ...red},
        measurement(nearInfrared),
        measurement({sourceGrid, input: signedInput})
      ],
      output: {
        bands: destinations.map(({id, values, validity, invalidCount}) => ({
          id,
          values: values.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }))
      }
    });
    try {
      const aligned = new GPURaster({metadata: result.outputs.grid, bands: result.outputs.bands});
      expect(aligned.bands.map(band => [band.id, band.format])).toEqual(
        destinations.map(({id}) => [id, 'float32'])
      );
      expect(
        aligned.bands.every(band => band.scale === undefined && band.offset === undefined)
      ).toBe(true);
      const compiled = await graph.compileAsync();
      try {
        submitGraph(device, compiled);
        const expected = {
          bilinear: [
            [0.125, 0.25, 0.75, 0.5, 0.25, 0.125],
            [0.2, NaN, 0.4, NaN, NaN, NaN],
            [1, NaN, 1.5, NaN, NaN, NaN]
          ],
          average: [
            [0.25, 0.25],
            [0.3, NaN],
            [1.25, NaN]
          ],
          total: [
            [0.25, 0.25],
            [0.6, NaN],
            [2.5, NaN]
          ]
        }[method];
        for (const [index, {values, validity, invalidCount}] of destinations.entries()) {
          const actual = await readFloat32(values.buffer);
          const expectedValues = expected[index];
          expect(await readUint32(validity.buffer)).toEqual(
            expectedValues.map(value => (Number.isFinite(value) ? 1 : 0))
          );
          expect(await readUint32(invalidCount.buffer)).toEqual([
            expectedValues.filter(Number.isNaN).length
          ]);
          for (const [cell, expectedValue] of expectedValues.entries()) {
            if (Number.isNaN(expectedValue)) expect(actual[cell]).toBeNaN();
            else expect(actual[cell]).toBeCloseTo(expectedValue, 6);
          }
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      result.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }

  function upload(id: string, format: 'float32' | 'uint32', raster: NumericRasterData) {
    const usage = Buffer.STORAGE | Buffer.COPY_DST;
    const contributor = new GPURasterWindow({
      id,
      raster,
      output: {
        bands: [
          {
            values: createTransientView(graph, `${id}-values`, format, sourceGrid.width, usage),
            validity: createTransientView(
              graph,
              `${id}-validity`,
              'uint32',
              sourceGrid.width,
              usage
            )
          }
        ],
        status: {complete: createTransientView(graph, `${id}-complete`, 'uint32', 1, usage)}
      }
    });
    graph.add(contributor);
    const input = contributor.raster.getBand('band-0');
    if (input.storage.kind !== 'buffer') throw new Error('Expected a resident buffer band');
    return {sourceGrid: contributor.raster.metadata, input: input as GPURasterBufferBand};
  }

  function measurement(source: {
    sourceGrid: GPURasterMetadata;
    input: GPURasterBufferBand;
  }): GPURasterStackAlignmentBand {
    if (method === 'total') return {...source, kind: 'total', cellSizeMode: 'uniform'};
    if (method === 'average')
      return {...source, kind: 'continuous', method, cellSizeMode: 'uniform'};
    return {...source, kind: 'continuous'};
  }

  function makeOutput<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(graph.device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  }
});

it('fractionally remaps average and total with a translated north-up affine', async () => {
  await compareAlignment(shiftedDestination, shiftedBands, {
    knownTotal: 64,
    expectedValues: [
      gdalAverage.values.map(value => (value === gdalAverage.noData ? NaN : value)),
      [4, 7, 9, NaN, 10, 16, 18, NaN]
    ]
  });
});

it('preserves coverage below the general remapper cutoff for both area rules', async () => {
  await compareAlignment(sliverDestination, sliverBands, {
    knownTotal: 2 ** -20,
    tolerance: 2 ** -30
  });
});

it('uses coordinate-plane area only when uniform is explicit on a latitude grid', async () => {
  const coordinateReferenceSystem = {authority: 'EPSG:4326'};
  await compareAlignment(
    {...makeAreaGrid(1, 2, 0, 80, 1, 10), coordinateReferenceSystem},
    [
      {
        grid: {...makeAreaGrid(1, 1, 0, 80, 1, 20), coordinateReferenceSystem},
        values: [8],
        method: 'total'
      }
    ],
    {knownTotal: 8, expectedValues: [[4, 4]]}
  );
});

it('matches unequal-weight GDAL bilinear and applies the separate strict masking policy', async () => {
  await compareAlignment(
    gdalBilinear.destination,
    [gdalBilinear.unmasked.band, gdalBilinear.masked.band],
    {
      expectedValues: [gdalBilinear.unmasked.values, gdalBilinear.masked.strictValues]
    }
  );
});

it('matches the GDAL minimum-label mode tie fixture', async () => {
  await compareAlignment(gdalMode.destination, [gdalMode.band], {
    expectedValues: [gdalMode.values]
  });
});

it('requires a positive diagonal bilinear tap even below 1e-12', async () => {
  await compareAlignment(tinyTapDestination, tinyTapBands, {expectedValues: [[8], [NaN]]});
});

it('reports an overview outside its documented float32 accumulation range as invalid', async () => {
  await compareAlignment(
    makeAreaGrid(1, 1, 0, 1, 2, 1),
    [
      {
        grid: makeAreaGrid(2, 1, 0, 1, 1, 1),
        values: [2e38, 2e38],
        method: 'average'
      }
    ],
    {expectedValues: [[NaN]]}
  );
});

it('breaks mode ties by smallest exact label and excludes the source nodata code', async () => {
  await compareAlignment(makeAreaGrid(2, 1, 0, 2, 2, 2), [
    {
      grid: makeAreaGrid(4, 2, 0, 2, 1, 1),
      method: 'mode',
      values: [33554435, 33554433, 0, 5, 33554435, 33554433, 0, 5],
      noDataValue: 0
    }
  ]);
});

it('replays polygon holes, zone zero, an incomplete clip and explicit padding without stale values', async () => {
  const zones = Array<number>(20).fill(0);
  const withHole = [...zones];
  withHole[6] = MISSING_ZONE;
  withHole[7] = 2;
  await compareAlignment(overviewDestination, overviewBands, {
    window: [1, 0, 3, 3],
    frames: [
      {zones: withHole},
      {zones, window: [2, 0, 4, 3]},
      {zones, overflow: true},
      {zones, window: [1, 0, 6, 3]},
      {zones}
    ]
  });
});

it('preserves signed label bits through explicit destination-to-source nearest reprojection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const input = createInputBuffer(device, Int32Array.of(-2147483647, 33554435));
  const labels = createOutputBuffer(device, 3);
  const validity = createOutputBuffer(device, 3);
  const invalidCount = createOutputBuffer(device, 1);
  const sourceGrid = {
    ...makeAreaGrid(2, 1, 0, 1, 1, 1),
    coordinateReferenceSystem: {authority: 'LOCAL:source'}
  };
  const destinationGrid = {
    ...makeAreaGrid(3, 1, 10, 1, 1, 1),
    coordinateReferenceSystem: {authority: 'LOCAL:destination'}
  };
  try {
    const recipe = addRasterStackAlignmentRecipe(graph, {
      destinationGrid,
      bands: [
        {
          kind: 'categorical',
          method: 'nearest',
          sourceGrid,
          inverseProjection: compileProjectionProgram({
            precision: 'local-f32',
            operations: [{type: 'affine', scale: [1, 1], offset: [-10, 0]}]
          }),
          input: {
            id: 'labels',
            format: 'sint32',
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(graph, 'source-labels', input, 'sint32')
            }
          }
        }
      ],
      output: {
        bands: [
          {
            values: importGraphBuffer(graph, 'labels', labels, 'sint32'),
            validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
            status: {
              invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32')
            }
          }
        ]
      }
    });
    try {
      const compiled = await graph.compileAsync();
      try {
        submitGraph(device, compiled);
        expect((await readUint32(labels)).map(bits => bits | 0)).toEqual([
          -2147483647, 33554435, -1
        ]);
        expect(await readUint32(validity)).toEqual([1, 1, 0]);
        expect(await readUint32(invalidCount)).toEqual([1]);
      } finally {
        compiled.destroy();
      }
    } finally {
      recipe.destroy();
    }
  } finally {
    for (const buffer of [input, labels, validity, invalidCount]) buffer.destroy();
  }
});
