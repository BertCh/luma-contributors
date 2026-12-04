// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import {expect, it, vi} from 'vitest';
import {
  addPreparedRecipe,
  scheduleRecipeStage
} from '../../../src/analysis-core/graph-support/prepared-recipe';
import {
  addRasterStackAlignmentRecipe,
  getGPURasterStackAlignmentPixelBounds,
  type GPURasterStackAlignmentBand,
  type GPURasterStackAlignmentRecipeProps
} from '../../../src/raster-analysis/stack-alignment/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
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
  tinyTapDestination
} from './stack-alignment-oracle';
import {GDAL_VERSION, gdalAverage, gdalBilinear, gdalMode} from './stack-alignment-gdal-fixtures';

it('derives bilinear, average and mode expectations and conserves the calibrated total', () => {
  const [bilinear, average, mode, total] = overviewBands.map(band =>
    computeStackOracle(band, overviewDestination)
  );
  expect(bilinear.values.slice(0, 10)).toEqual([
    NaN,
    5.75,
    7.25,
    8.75,
    NaN,
    NaN,
    16.25,
    18.75,
    21.25,
    NaN
  ]);
  expect(average.values.slice(5, 15)).toEqual([
    NaN,
    3.75,
    29 / 3,
    23.5,
    NaN,
    NaN,
    7.5,
    17.5,
    25,
    NaN
  ]);
  expect(mode.values.slice(5, 15)).toEqual([
    MISSING_ZONE,
    33554435,
    2,
    4,
    MISSING_ZONE,
    MISSING_ZONE,
    9,
    8,
    6,
    MISSING_ZONE
  ]);
  expect(total.values.filter(Number.isFinite).reduce((sum, value) => sum + value, 0)).toBe(346);
  expect(total.values[6]).toBe(34);
  expect(total.values[11]).toBe(32);
});

it(`checks unequal bilinear weights and the strict nodata policy against GDAL ${GDAL_VERSION}`, () => {
  expect(computeStackOracle(gdalBilinear.unmasked.band, gdalBilinear.destination).values).toEqual(
    gdalBilinear.unmasked.values
  );
  const strict = computeStackOracle(gdalBilinear.masked.band, gdalBilinear.destination);
  expect(strict.values).toEqual(gdalBilinear.masked.strictValues);
  expect(strict.validity).toEqual([0, 1]);
  expect(gdalBilinear.masked.values[0]).toBeCloseTo(148 / 13, 12);
  expect(strict.values[1]).toBe(gdalBilinear.masked.values[1]);
  expect(gdalBilinear.unmasked.values[1]).not.toBe((4 + 20 + 18 + 40) / 4);
  expect(computeStackOracle(gdalMode.band, gdalMode.destination).values).toEqual(gdalMode.values);
  const average = computeStackOracle(
    {
      grid: gdalAverage.source,
      method: 'average',
      values: gdalAverage.sourceValues
    },
    gdalAverage.destination
  );
  expect(average.values).toEqual(
    gdalAverage.values.map(value => (value === gdalAverage.noData ? NaN : value))
  );
});

it('distinguishes tiny geometric coverage from tiny missing bilinear support', () => {
  const average = computeStackOracle(sliverBands[0], sliverDestination);
  const total = computeStackOracle(sliverBands[1], sliverDestination);
  expect(average.values).toEqual([8]);
  expect(average.validity).toEqual([1]);
  expect(total.values).toEqual([2 ** -20]);
  expect(total.validity).toEqual([1]);
  expect(computeStackOracle(tinyTapBands[0], tinyTapDestination).values).toEqual([8]);
  expect(computeStackOracle(tinyTapBands[1], tinyTapDestination).values).toEqual([NaN]);
  const exterior = makeAreaGrid(1, 1, -(2 ** -21), 2, 1, 1);
  expect(computeStackOracle(tinyTapBands[0], exterior).values).toEqual([NaN]);
});

it('uses overlap fraction for totals and valid covered area for averages', () => {
  const [average, total] = shiftedBands.map(band => computeStackOracle(band, shiftedDestination));
  expect(average.values).toEqual([8, 28 / 3, 12, NaN, 20, 64 / 3, 24, NaN]);
  expect(total.values).toEqual([4, 7, 9, NaN, 10, 16, 18, NaN]);
  expect(total.values.filter(Number.isFinite).reduce((sum, value) => sum + value, 0)).toBe(64);
  const clipped = computeStackOracle(shiftedBands[1], shiftedDestination, {
    window: [1, 0, 4, 2],
    zones: [0, 0, 4, 0, 0, MISSING_ZONE, 0, 0]
  });
  expect(clipped.values).toEqual([NaN, 7, 9, NaN, NaN, NaN, 18, NaN]);
  expect(clipped.invalidCount).toBe(5);
});

it('diagnoses invalid registrations, band kinds, packed ports and output aliases at declaration', () => {
  const {graph, grid, view} = createRasterContributorFixture(2, 2);
  const input = {
    id: 'source',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32')}
  };
  const band = {kind: 'continuous' as const, input, sourceGrid: grid};
  const output = {
    values: view('float32'),
    validity: view('uint32'),
    status: {invalidCount: view('uint32', 1)}
  };
  const props = {destinationGrid: grid, bands: [band], output: {bands: [output]}};
  const declare = (changes: Partial<GPURasterStackAlignmentRecipeProps>) =>
    addRasterStackAlignmentRecipe(graph, {...props, ...changes});
  try {
    expect(() => declare({bands: []})).toThrow(/^raster-stack-alignment bands.length.*1, 128/);
    expect(() => declare({output: {bands: []}})).toThrow(
      /^raster-stack-alignment output.bands.*1 rows/
    );
    expect(() => declare({destinationGrid: {...grid, width: 2 ** 24 + 1}})).toThrow(
      /^raster-stack-alignment destinationGrid.width.*16777216/
    );
    expect(() => declare({destinationGrid: {...grid, affine: [0, 0, 0, 0, 1, 0]}})).toThrow(
      /^raster-stack-alignment destinationGrid.affine.*nonzero determinant/
    );
    expect(() => declare({destinationGrid: {...grid, level: -1}})).toThrow(
      /^raster-stack-alignment destinationGrid.level must be a non-negative integer/
    );
    expect(() => declare({destinationGrid: {...grid, levelZeroOrigin: [NaN, 0]}})).toThrow(
      /^raster-stack-alignment destinationGrid.levelZeroOrigin must contain two finite coordinates/
    );
    expect(() => getGPURasterStackAlignmentPixelBounds(grid, [0, 0, 3, 2])).toThrow(
      /^raster-stack-alignment pixelBounds.*inside/
    );
    expect(() => declare({pixelBounds: view('uint32', 3)})).toThrow(
      /^raster-stack-alignment pixelBounds.*4 rows/
    );
    expect(() => declare({clip: {zones: view('uint32', 3)}})).toThrow(
      /^raster-stack-alignment clip.zones.*4 rows/
    );
    expect(() =>
      declare({clip: {zones: view('uint32'), status: {overflow: view('uint32', 2)}}})
    ).toThrow(/^raster-stack-alignment clip.status.overflow.*1 rows/);
    expect(() =>
      declare({bands: [{...band, kind: 'unspecified'} as unknown as GPURasterStackAlignmentBand]})
    ).toThrow(/^raster-stack-alignment bands\[0\] kind must be continuous, categorical or total/);
    expect(() =>
      declare({bands: [{...band, method: 'mode'} as unknown as GPURasterStackAlignmentBand]})
    ).toThrow(/^raster-stack-alignment bands\[0\] method must be bilinear or average/);
    expect(() =>
      declare({bands: [{...band, kind: 'categorical'} as unknown as GPURasterStackAlignmentBand]})
    ).toThrow(/^raster-stack-alignment bands\[0\] input.format must be uint32 or sint32/);
    expect(() =>
      declare({
        bands: [{...band, input: {...input, storage: {kind: 'buffer', values: view('float32', 3)}}}]
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] input.storage.values.*4 rows/);
    expect(() => declare({bands: [{...band, input: {...input, scale: Number.MAX_VALUE}}]})).toThrow(
      /^raster-stack-alignment bands\[0\] input.scale.*finite number/
    );
    expect(() =>
      declare({
        bands: [
          {
            ...band,
            input: {
              id: 'integer-measurement',
              format: 'uint32',
              storage: {kind: 'buffer', values: view('uint32')},
              noDataValue: 2 ** 32
            }
          }
        ]
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] input.noDataValue.*4294967295/);
    expect(() => declare({output: {bands: [{...output, values: view('uint32')}]}})).toThrow(
      /^raster-stack-alignment bands\[0\] output.values.*float32/
    );
    expect(() => declare({output: {bands: [{...output, validity: view('uint32', 3)}]}})).toThrow(
      /^raster-stack-alignment bands\[0\] output.validity.*4 entries/
    );
    expect(() =>
      declare({output: {bands: [{...output, status: {invalidCount: view('uint32', 2)}}]}})
    ).toThrow(/^raster-stack-alignment bands\[0\] output.status.invalidCount/);
    expect(() => declare({output: {bands: [{...output, values: input.storage.values}]}})).toThrow(
      /^raster-stack-alignment .*must not overlap/
    );
    expect(() =>
      declare({destinationGrid: {...grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}}})
    ).toThrow(/^raster-stack-alignment bands\[0\] .*coordinate reference system/);
    const inverseProjection = compileProjectionProgram({precision: 'local-f32', operations: []});
    expect(() =>
      declare({
        bands: [
          {
            ...band,
            method: 'average',
            cellSizeMode: 'uniform',
            inverseProjection
          } as unknown as GPURasterStackAlignmentBand
        ]
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] inverseProjection is supported only/);
    expect(() =>
      declare({
        bands: [
          {
            ...band,
            kind: 'total',
            cellSizeMode: 'uniform',
            sourceGrid: {...grid, pixelInterpretation: 'point'}
          }
        ]
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] sourceGrid must be an axis-aligned area grid/);
    const category = {
      kind: 'categorical' as const,
      input: {
        id: 'labels',
        format: 'sint32' as const,
        storage: {
          kind: 'buffer' as const,
          values: createTransientView(graph, 'labels', 'sint32', 4)
        }
      },
      sourceGrid: grid
    };
    const categoryOutput = {
      ...output,
      values: createTransientView(graph, 'output-labels', 'sint32', 4)
    };
    expect(() =>
      declare({
        bands: [{...category, input: {...category.input, offset: 1}}],
        output: {bands: [categoryOutput]}
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] input.scale and input.offset must be identity/);
    expect(() =>
      declare({
        bands: [{...category, input: {...category.input, noDataValue: 0x80000000}}],
        output: {bands: [categoryOutput]}
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] input.noDataValue.*2147483647/);
    expect(() =>
      declare({
        bands: [category],
        output: {bands: [categoryOutput]},
        destinationGrid: {...grid, affine: [1, 0, 0.5, 0, 1, 0]}
      })
    ).toThrow(/^raster-stack-alignment bands\[0\] .*aligned overview lattice/);
    const eastings = {
      ...grid,
      affine: [1 / 128, 0, 500000, 0, 1 / 128, 0] as const
    };
    expect(Math.fround(500000 + 0.5 / 128)).toBe(Math.fround(500000 + 1.5 / 128));
    expect(() =>
      declare({
        bands: [
          {
            ...category,
            method: 'nearest',
            sourceGrid: {...eastings, affine: [1 / 128, 0, 0, 0, 1 / 128, 0]},
            inverseProjection: compileProjectionProgram({
              precision: 'local-f32',
              operations: [{type: 'affine', scale: [1, 1], offset: [-500000, 0]}]
            })
          }
        ],
        destinationGrid: eastings,
        output: {bands: [categoryOutput]}
      })
    ).toThrow(
      /^raster-stack-alignment bands\[0\] destinationGrid.affine must preserve projected centers/
    );
  } finally {
    graph.device.destroy();
  }
});

it('validates destination IDs including source-local defaults', () => {
  const {graph, grid, view} = createRasterContributorFixture(2, 1);
  const bands = Array.from(
    {length: 2},
    (): GPURasterStackAlignmentBand => ({
      kind: 'continuous',
      sourceGrid: grid,
      input: {id: 'band-0', format: 'float32', storage: {kind: 'buffer', values: view('float32')}}
    })
  );
  const outputs = bands.map(() => ({
    values: view('float32'),
    validity: view('uint32'),
    status: {invalidCount: view('uint32', 1)}
  }));
  const declare = (first?: string, second?: string) =>
    addRasterStackAlignmentRecipe(graph, {
      destinationGrid: grid,
      bands,
      output: {
        bands: [
          {...outputs[0], id: first},
          {...outputs[1], id: second}
        ]
      }
    });
  try {
    expect(() => declare()).toThrow(/^raster-stack-alignment destination band IDs must be unique/);
    expect(() => declare('red', 'red')).toThrow(
      /^raster-stack-alignment destination band IDs must be unique/
    );
    expect(() => declare('', 'near-infrared')).toThrow(
      /^raster-stack-alignment bands\[0\] output.id must be a nonempty string/
    );
    const result = declare(undefined, 'near-infrared');
    try {
      expect(result.outputs.bands.map(band => band.id)).toEqual(['band-0', 'near-infrared']);
    } finally {
      result.destroy();
    }
  } finally {
    graph.device.destroy();
  }
});

it('declares signed mode and bounded publication with a borrowed clip overflow status', () => {
  const graph = new GPUCommandGraph<never>(createNullWebGPUDevice());
  const grid = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  } as const;
  const values = createTransientView(graph, 'signed-input', 'sint32', 4);
  const output = {
    values: createTransientView(graph, 'signed-output', 'sint32', 4),
    validity: createTransientView(graph, 'output-validity', 'uint32', 4),
    status: {invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)}
  };
  const overflow = createTransientView(graph, 'clip-overflow', 'uint32', 1);
  try {
    const result = addRasterStackAlignmentRecipe(graph, {
      bands: [
        {
          kind: 'categorical',
          sourceGrid: grid,
          input: {
            id: 'signed-band',
            format: 'sint32',
            storage: {kind: 'buffer', values}
          }
        }
      ],
      destinationGrid: grid,
      clip: {zones: createTransientView(graph, 'zones', 'uint32', 4), status: {overflow}},
      pixelBounds: createTransientView(graph, 'window', 'uint32', 4),
      output: {bands: [output]}
    });
    expect(result.outputs.bands[0].storage.values).toBe(output.values);
    expect(result.status.stages[0].status.overflow).toBe(overflow);
    expect(result.status.stages[1].status.invalidCount).toBe(output.status.invalidCount);
    // The glue contributor returns its captured node. Avoid expanding the other stages again.
    const publication = result.contributors[1].getCommandNodes(graph);
    expect(publication).toHaveLength(1);
    const [kernel] = getGPUCommandNodeKernelSources(publication);
    expect(kernel.source).toContain('bitcast<i32>(0xffffffffu)');
    expect(kernel.source).toContain('clipOverflow[clipOverflowOffset] == 0u');
    expect(kernel.source).toContain('column >= windowLeft && column < windowRight');
    result.destroy();
  } finally {
    graph.device.destroy();
  }
});

it('requires a coordinate-plane area choice for average and totals on geographic grids', () => {
  const {graph, view} = createRasterContributorFixture(1, 2);
  const reference = {coordinateReferenceSystem: {authority: 'EPSG:4326'}};
  const sourceGrid = {...makeAreaGrid(1, 1, 0, 80, 1, 20), ...reference};
  const destinationGrid = {...makeAreaGrid(1, 2, 0, 80, 1, 10), ...reference};
  const input = {
    id: 'area-band',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', 1)}
  };
  const output = {
    bands: [
      {values: view('float32'), validity: view('uint32'), status: {invalidCount: view('uint32', 1)}}
    ]
  };
  try {
    for (const route of [{kind: 'total'}, {kind: 'continuous', method: 'average'}]) {
      for (const cellSizeMode of [undefined, 'geographic', 'web-mercator']) {
        const band = {
          ...route,
          cellSizeMode,
          input,
          sourceGrid
        } as unknown as GPURasterStackAlignmentBand;
        expect(() =>
          addRasterStackAlignmentRecipe(graph, {bands: [band], destinationGrid, output})
        ).toThrow(/^raster-stack-alignment bands\[0\] cellSizeMode must explicitly be uniform/);
      }
    }
  } finally {
    graph.device.destroy();
  }
});

it.each([
  false,
  true
])('transfers nested reprojection ownership only after the finalizers succeed (failure=%s)', fail => {
  const {graph, grid, view} = createRasterContributorFixture(2, 2);
  const allocation = vi.spyOn(graph.device, 'createBuffer');
  const props: GPURasterStackAlignmentRecipeProps = {
    destinationGrid: grid,
    bands: [
      {
        kind: 'continuous',
        sourceGrid: grid,
        inverseProjection: compileProjectionProgram({
          precision: 'local-f32',
          operations: [{type: 'affine', scale: [1, 1], offset: [0, 0]}]
        }),
        input: {id: 'input', format: 'float32', storage: {kind: 'buffer', values: view('float32')}}
      }
    ],
    output: {
      bands: [
        {
          values: view('float32'),
          validity: view('uint32'),
          status: {invalidCount: view('uint32', 1)}
        }
      ]
    }
  };
  const declare = () =>
    addPreparedRecipe(graph, props, (target, captured) => {
      const result = addRasterStackAlignmentRecipe(target, captured);
      scheduleRecipeStage(target, () => {
        if (fail && target === graph) throw new Error('committed sibling stage failed');
      });
      return result;
    });
  const getParameters = () =>
    allocation.mock.results.flatMap(allocationResult => {
      if (allocationResult.type !== 'return') return [];
      const buffer = allocationResult.value;
      return /-reproject-(affine|projection)-parameters$/.test(buffer.id) ? [buffer] : [];
    });
  try {
    if (fail) {
      expect(declare).toThrow('committed sibling stage failed');
      expect(getParameters().map(buffer => buffer.destroyed)).toEqual([true, true, true, true]);
    } else {
      const result = declare();
      try {
        expect(getParameters().map(buffer => buffer.destroyed)).toEqual([true, true, false, false]);
      } finally {
        result.destroy();
      }
      expect(getParameters().map(buffer => buffer.destroyed)).toEqual([true, true, true, true]);
    }
  } finally {
    allocation.mockRestore();
    graph.device.destroy();
  }
});
