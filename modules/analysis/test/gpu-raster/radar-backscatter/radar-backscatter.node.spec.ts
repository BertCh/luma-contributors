// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getGalileoEncoderGroupBands,
  getGalileoEncoderWeightLength,
  GPURasterGalileoEncoder
} from '../../../src/raster-analysis/galileo-encoder/index';
import {
  getGPURasterLeeSpeckleFilterParameterValues,
  GPUGalileoRadarNormalize,
  GPURasterLeeSpeckleFilter,
  GPURasterBackscatter,
  GPUTesseraRadarPack,
  type GPURasterLeeSpeckleFilterProps,
  type GPUGalileoRadarNormalizeProps,
  type GPURasterBackscatterProps,
  type GPUTesseraRadarPackProps
} from '../../../src/raster-analysis/radar-backscatter/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  getTesseraNanoWeightLayout,
  GPUTesseraNanoEncoder
} from '../../../src/raster-analysis/tessera-encoder/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {applyLeeFilter, convertBackscatter} from './radar-backscatter-reference';

function setup() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length = 6) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  const values = view('float32');
  const input = {
    id: 'polarization',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values},
    validity: view('uint32'),
    noDataValue: -999
  };
  const complete = view('uint32', 1);
  const props: GPURasterBackscatterProps = {
    grid,
    encoding: 'decibels',
    input,
    inputComplete: view('uint32', 1),
    output: {values: view('float32'), validity: view('uint32'), status: {complete}}
  };
  const filter: GPURasterLeeSpeckleFilterProps = {
    ...props,
    radius: 1,
    parameters: view('float32', 1)
  };
  const pack: GPUTesseraRadarPackProps = {
    grid,
    encoding: 'linear-rtc',
    acquisitions: [{verticalCopolarized: input, verticalCrossPolarized: input}],
    dayOfYear: view('uint32', 1),
    output: {observations: view('float32', 18), mask: view('uint32'), status: {complete}}
  };
  return {device, graph, view, input, values, props, filter, pack};
}

it('distinguishes intensity from dB power, preserving the distinction between zero and missing', () => {
  const input = [0, -10, 10, -999, Infinity, 400, 20];
  expect(convertBackscatter(input, 'decibels', [7, 1, 1, 1, 1, 1, 0], -999)).toEqual([
    1,
    0.1,
    10,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(convertBackscatter([0, 2, -1, 32, NaN], 'intensity', [1, 1, 1, 0, 1])).toEqual([
    0,
    2,
    NaN,
    NaN,
    NaN
  ]);
  expect(convertBackscatter(new Float32Array([0.1, 0.5]), 'intensity', undefined, 0.1)).toEqual([
    NaN,
    0.5
  ]);
});

it('matches hand-calculated plain Lee windows with fixed ENL = 4', () => {
  const constant = Array(9).fill(13);
  expect(applyLeeFilter(constant, 3, 3, 1, 0.25)).toEqual(constant);
  expect(applyLeeFilter(Array(9).fill(0), 3, 3, 1, 0.25)).toEqual(Array(9).fill(0));
  const impulse = [1, 1, 1, 1, 9, 1, 1, 1, 1];
  const clipped = applyLeeFilter(impulse, 3, 3, 1, 0.25);
  const clamped = applyLeeFilter(impulse, 3, 3, 1, 0.25, 'clamp');
  // Interior mean = 17/9 and sample variance = 64/9. Mean weight = 289/2304.
  expect(clipped[4]).toBeCloseTo(2627 / 324, 13);
  // The clipped corner contains [1, 1, 1, 9], mean 3, sample variance 16.
  expect(clipped[0]).toBeCloseTo(41 / 32, 13);
  // Clamping repeats pixels, giving the corner the same moments as the center.
  expect(clamped[0]).toBeCloseTo(1 + 289 / 2592, 13);
  expect(applyLeeFilter(impulse, 3, 3, 1, 0)).toEqual(impulse);
  expect(applyLeeFilter(impulse, 3, 3, 0, 0.25)).toEqual(impulse);
  // With a large variance budget, the gain clips to zero.
  expect(applyLeeFilter(impulse, 3, 3, 1, 3)[4]).toBeCloseTo(17 / 9, 13);
});

it('uses only finite surviving taps, keeps missing centers missing and preserves singleton support', () => {
  const linear = convertBackscatter([1, 500, 9, 3, 7, 11], 'intensity', [1, 0, 1, 1, 1, 0]);
  const result = applyLeeFilter(linear, 3, 2, 1, 1);
  // At the upper-left center the three surviving values are 1, 3 and 7.
  // Their mean is 11/3, sample variance 28/3, and relative variance < 1.
  expect(result[0]).toBeCloseTo(11 / 3, 13);
  expect(result[1]).toBeNaN();
  expect(result[5]).toBeNaN();
  expect(applyLeeFilter([NaN, 9, NaN], 3, 1, 1, 0.25)).toEqual([NaN, 9, NaN]);
  expect(applyLeeFilter([NaN, NaN], 2, 1, 8, 0.25)).toEqual([NaN, NaN]);
});

it('validates radar shape, encoding, band metadata, output and aliases with named messages', () => {
  const {device, graph, view, input, props, values} = setup();
  try {
    const create = (changes: Partial<GPURasterBackscatterProps>) => () =>
      new GPURasterBackscatter({...props, ...changes});
    expect(
      () => new GPURasterBackscatter(undefined as unknown as GPURasterBackscatterProps)
    ).toThrow('raster-backscatter props must supply grid, input, encoding and output');
    expect(create({id: 'vv', encoding: 'amplitude' as 'intensity'})).toThrow(
      "vv encoding must be 'intensity' or 'decibels'"
    );
    expect(create({grid: undefined as unknown as typeof props.grid})).toThrow(
      'raster-backscatter grid must supply raster metadata'
    );
    expect(create({grid: {...props.grid, width: 0}})).toThrow(
      'raster-backscatter grid dimensions must be positive integers'
    );
    expect(create({grid: {...props.grid, width: 2 ** 24 + 1, height: 1}})).toThrow(
      'raster-backscatter grid pixel count must be an integer in [1, 16777216]'
    );
    expect(create({grid: {...props.grid, affine: [1, 0, NaN, 0, -1, 0]}})).toThrow(
      'raster-backscatter grid.affine must contain six finite values'
    );
    expect(
      create({grid: {...props.grid, width: 1, height: 1, affine: [0, 0, 0, 0, 0, 0]}})
    ).toThrow('raster-backscatter grid.affine must have a finite nonzero determinant');
    expect(create({grid: {...props.grid, affine: [1e300, 0, 0, 0, 1e300, 0]}})).toThrow(
      'raster-backscatter grid.affine must have a finite nonzero determinant'
    );
    expect(create({grid: {...props.grid, level: -1}})).toThrow(
      'raster-backscatter grid.level must be a nonnegative safe integer'
    );
    expect(create({grid: {...props.grid, levelZeroOrigin: [0, Infinity]}})).toThrow(
      'raster-backscatter grid.levelZeroOrigin must contain two finite coordinates'
    );
    expect(create({grid: {...props.grid, pixelInterpretation: 'cell' as 'area'}})).toThrow(
      "raster-backscatter grid.pixelInterpretation must be 'area' or 'point'"
    );
    expect(create({input: undefined as unknown as typeof props.input})).toThrow(
      'raster-backscatter input must supply a float32 buffer band'
    );
    expect(create({input: {...input, format: 'uint32' as 'float32'}})).toThrow(
      'raster-backscatter input.format must be float32'
    );
    expect(
      create({input: {...input, storage: {...input.storage, kind: 'texture' as 'buffer'}}})
    ).toThrow('raster-backscatter input.storage must be a buffer');
    expect(create({input: {...input, scale: 3}})).toThrow(
      'raster-backscatter input.scale must equal 1'
    );
    expect(create({input: {...input, offset: 1}})).toThrow(
      'raster-backscatter input.offset must equal 0'
    );
    expect(create({input: {...input, noDataValue: 1e40}})).toThrow(
      'raster-backscatter input.noDataValue must be finite in float32 or NaN'
    );
    expect(create({input: {...input, validity: view('uint32', 5)}})).toThrow(
      'raster-backscatter input.validity must have 6 rows'
    );
    expect(
      create({
        input: {
          ...input,
          storage: {...input.storage, values: view('uint32') as unknown as GraphDataView<'float32'>}
        }
      })
    ).toThrow(
      'raster-backscatter input.storage.values must be packed, uint32-aligned float32 GPU data'
    );
    const noStorage = graph.createDataView(
      graph.createTransientBuffer({id: 'no-storage', byteLength: 24, usage: Buffer.COPY_DST}),
      {format: 'float32', length: 6}
    );
    expect(create({input: {...input, storage: {...input.storage, values: noStorage}}})).toThrow(
      'raster-backscatter input.storage.values must include Buffer.STORAGE usage'
    );
    expect(create({inputComplete: view('uint32', 2)})).toThrow(
      'raster-backscatter inputComplete must have 1 rows'
    );
    expect(create({output: undefined as unknown as typeof props.output})).toThrow(
      'raster-backscatter output must supply values, validity and status.complete'
    );
    expect(create({output: {...props.output, values: view('float32', 7)}})).toThrow(
      'raster-backscatter output.values must have 6 rows'
    );
    expect(
      create({
        output: {...props.output, status: undefined as unknown as typeof props.output.status}
      })
    ).toThrow('raster-backscatter output.status must supply complete');
    expect(create({output: {...props.output, status: {complete: view('uint32', 2)}}})).toThrow(
      'raster-backscatter output.status.complete must have 1 rows'
    );
    const unsupportedStatus = {...props.output.status, invalidCount: view('uint32', 1)};
    expect(create({output: {...props.output, status: unsupportedStatus}})).toThrow(
      'raster-backscatter output.status.invalidCount has no writer; supported fields: complete'
    );
    expect(create({output: {...props.output, values}})).toThrow(
      'raster-backscatter outputs must not share buffers with inputs: output.values conflicts with input.storage.values'
    );
    const statusAlias = graph.createDataView(props.output.validity.buffer, {
      format: 'uint32',
      length: 1
    });
    expect(create({output: {...props.output, status: {complete: statusAlias}}})).toThrow(
      /raster-backscatter output\..+ aligned binding byte ranges must not overlap/
    );

    const grid = {
      ...props.grid,
      affine: [2, 1, 100, 1, -2, 200] as const,
      level: 2,
      levelZeroOrigin: [5, 7] as const
    };
    const converter = new GPURasterBackscatter({...props, grid});
    const raster = new GPURaster({metadata: converter.grid, bands: [converter.band]});
    expect(raster.metadata).toMatchObject(grid);
    expect(raster.pixelCount).toBe(6);
  } finally {
    device.destroy();
  }
});

it('checks Lee radius, borders and the one-word float32 noise variance', () => {
  const {device, view, filter} = setup();
  try {
    expect(
      () => new GPURasterLeeSpeckleFilter(undefined as unknown as GPURasterLeeSpeckleFilterProps)
    ).toThrow('lee-speckle-filter props must supply grid, input, radius, parameters and output');
    for (const radius of [-1, 1.5, 9, Infinity]) {
      expect(() => new GPURasterLeeSpeckleFilter({...filter, radius})).toThrow(
        'lee-speckle-filter radius must be an integer in [0, 8]'
      );
    }
    expect(
      () => new GPURasterLeeSpeckleFilter({...filter, borderMode: 'reflect' as 'nodata'})
    ).toThrow("lee-speckle-filter borderMode must be 'nodata' or 'clamp'");
    expect(
      () => new GPURasterLeeSpeckleFilter({...filter, parameters: view('float32', 2)})
    ).toThrow('lee-speckle-filter parameters must have 1 rows');
    for (const variance of [-1, NaN, Infinity, 1e40]) {
      expect(() => getGPURasterLeeSpeckleFilterParameterValues(variance)).toThrow(
        'lee-speckle-filter noiseVariance must be nonnegative and finite in float32'
      );
    }
    expect(getGPURasterLeeSpeckleFilterParameterValues(1 / 4)).toEqual(new Float32Array([0.25]));
  } finally {
    device.destroy();
  }
});

it('captures grid and output bindings before mutation and bounds maximal kernel layouts', () => {
  const {device, graph, view, props, filter, pack} = setup();
  try {
    const converter = new GPURasterBackscatter(props);
    const lee = new GPURasterLeeSpeckleFilter({...filter, radius: 8, borderMode: 'clamp'});
    const packer = new GPUTesseraRadarPack(pack);
    const galileo = new GPUGalileoRadarNormalize({...props, polarization: 'VH'});
    const originalValidity = props.output.validity;
    props.output.validity = view('uint32');
    Object.assign(props.grid, {width: 1});
    expect(converter.band.validity).toBe(originalValidity);
    expect(lee.band.validity).toBe(originalValidity);
    expect(lee.grid.width).toBe(3);
    expect(lee.requiredHalo).toBe(8);

    const nodes = [
      ...converter.getCommandNodes(graph),
      ...lee.getCommandNodes(graph),
      ...packer.getCommandNodes(graph),
      ...galileo.getCommandNodes(graph)
    ];
    const sources = getParsedKernelSources(nodes);
    expect(sources.size).toBe(4);
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
    expect(sources.get('raster-backscatter-compute')).toContain('decibels > 385.318359375');
    const leeSource = sources.get('lee-speckle-filter-compute')!;
    expect(leeSource).toContain('centeredSquares / f32(count - 1u)');
    expect(leeSource).toContain('clamp(column, 0, lastColumn)');
    expect(sources.constantsById.get('lee-speckle-filter-compute')).toMatchObject({
      GRID_WIDTH: 3,
      GRID_HEIGHT: 2,
      WINDOW_RADIUS: 8
    });
    expect(sources.get('galileo-radar-normalize-compute')).toContain('isFiniteValue(value)');
    expect(() => converter.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'raster-backscatter views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('refuses incompatible TESSERA pack layouts before declaring nodes', () => {
  const {device, view, pack} = setup();
  try {
    const create = (changes: Partial<GPUTesseraRadarPackProps>) => () =>
      new GPUTesseraRadarPack({...pack, ...changes});
    expect(() => new GPUTesseraRadarPack(undefined as unknown as GPUTesseraRadarPackProps)).toThrow(
      'tessera-radar-pack props must supply grid, encoding, acquisitions, dayOfYear and output'
    );
    expect(create({encoding: 'decibels' as 'prepared'})).toThrow(
      "tessera-radar-pack encoding must be 'linear-rtc' or 'prepared'"
    );
    expect(create({grid: {...pack.grid, width: 65, height: 1}})).toThrow(
      'tessera-radar-pack grid pixel count must be an integer in [1, 64]'
    );
    expect(create({acquisitions: []})).toThrow(
      'tessera-radar-pack acquisitions.length must be an integer in [1, 512]'
    );
    expect(create({acquisitions: undefined as unknown as typeof pack.acquisitions})).toThrow(
      'tessera-radar-pack acquisitions must be an array'
    );
    expect(create({acquisitions: Array.from({length: 513}, () => pack.acquisitions[0])})).toThrow(
      'tessera-radar-pack acquisitions.length must be an integer in [1, 512]'
    );
    expect(create({acquisitions: Array(1)})).toThrow(
      'tessera-radar-pack acquisitions[0] must supply verticalCopolarized and verticalCrossPolarized bands'
    );
    expect(create({dayOfYear: view('uint32', 2)})).toThrow(
      'tessera-radar-pack dayOfYear must have 1 rows'
    );
    expect(create({output: undefined as unknown as typeof pack.output})).toThrow(
      'tessera-radar-pack output must supply observations, mask and status.complete'
    );
    expect(create({output: {...pack.output, observations: view('float32', 17)}})).toThrow(
      'tessera-radar-pack output.observations must have 18 rows'
    );
    expect(create({output: {...pack.output, mask: view('uint32', 5)}})).toThrow(
      'tessera-radar-pack output.mask must have 6 rows'
    );
  } finally {
    device.destroy();
  }
});

it('passes normalized bands and the packed radar stream to the existing encoder constructors', () => {
  const {device, view, filter, pack} = setup();
  try {
    const grid = makeGPURasterMetadata({width: 2, height: 2});
    const input = {
      id: 'linear',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 4)}
    };
    const filterBand = (id: string) =>
      new GPURasterLeeSpeckleFilter({
        ...filter,
        id,
        grid,
        input,
        output: {
          values: view('float32', 4),
          validity: view('uint32', 4),
          status: {complete: view('uint32', 1)}
        }
      }).band;
    const verticalCopolarized = filterBand('vv');
    const verticalCrossPolarized = filterBand('vh');
    const normalizeBand = (band: typeof verticalCopolarized, polarization: 'VV' | 'VH') =>
      new GPUGalileoRadarNormalize({
        grid,
        id: `normalize-${polarization}`,
        input: band,
        polarization,
        output: {
          values: view('float32', 4),
          validity: view('uint32', 4),
          status: {complete: view('uint32', 1)}
        }
      }).band;
    expect(
      () => new GPUGalileoRadarNormalize(undefined as unknown as GPUGalileoRadarNormalizeProps)
    ).toThrow('galileo-radar-normalize props must supply grid, input, polarization and output');
    expect(() => normalizeBand(verticalCopolarized, 'HH' as 'VV')).toThrow(
      "normalize-HH polarization must be 'VV' or 'VH'"
    );
    const packer = new GPUTesseraRadarPack({
      ...pack,
      grid,
      acquisitions: [{verticalCopolarized, verticalCrossPolarized}],
      output: {...pack.output, observations: view('float32', 12), mask: view('uint32', 4)}
    });
    const weightLayout = getTesseraNanoWeightLayout();
    expect(
      () =>
        new GPUTesseraNanoEncoder({
          pixelCount: 4,
          sentinel1Ascending: packer.stream,
          weights: view('float32', weightLayout.elementCount),
          weightLayout,
          output: {
            vectors: view('float32', 4 * 128),
            validity: view('uint32', 4),
            status: {invalidCount: view('uint32', 1)}
          }
        })
    ).not.toThrow();
    expect(getGalileoEncoderGroupBands('S1')).toEqual(['VV', 'VH']);
    expect(
      () =>
        new GPURasterGalileoEncoder({
          grid,
          model: 'nano',
          patchSize: 2,
          timeCount: 1,
          months: view('uint32', 1),
          groups: {
            S1: [
              normalizeBand(verticalCopolarized, 'VV'),
              normalizeBand(verticalCrossPolarized, 'VH')
            ]
          },
          parameters: view('float32', 1),
          weights: view('float32', getGalileoEncoderWeightLength('nano', 2)),
          output: {
            patches: {vectors: view('float32', 128), validity: view('uint32', 1)},
            status: {complete: view('uint32', 1)}
          }
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});
