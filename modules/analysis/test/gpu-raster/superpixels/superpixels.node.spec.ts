// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterSuperpixelsParameterValues,
  GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH,
  GPURasterSuperpixels,
  type GPURasterSuperpixelsProps
} from '../../../src/raster-analysis/superpixels/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  clippedTileScene,
  computeSuperpixels,
  expectedStripedLabels,
  ISLAND_LABELS,
  ISLAND_VALIDITY,
  islandsScene,
  MISSING,
  stripedScene,
  tieScene
} from './superpixels-reference';
import scikitImageFixture from './scikit-image-0.26.0-slic.json';
import {makeGrid, makeOutput} from './superpixels-test-utils';

const ID = 'superpixels-check';

function makeFixture(width = 7, height = 5, seedSpacing = 3) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `test-view-${viewCount++}`, format, length);
  const cellCount = width * height;
  const band: GPURasterSuperpixelsProps['bands'][number] = {
    id: 'feature',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', cellCount)}
  };
  const props: GPURasterSuperpixelsProps = {
    id: ID,
    grid: makeGrid(width, height),
    bands: [band],
    seedSpacing,
    maximumIterations: 4,
    maximumConnectivityIterations: 3,
    parameters: view('float32', GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH),
    output: makeOutput(length => view('uint32', length), cellCount)
  };
  return {device, graph, props, band, view};
}

it('checks aligned scikit-image inputs and hand-derived boundaries after SLIC updates', () => {
  const scene = stripedScene(3);
  expect(scikitImageFixture).toMatchObject({
    scikitImageVersion: '0.26.0',
    width: scene.width,
    height: scene.height,
    seedSpacing: 3
  });
  expect(scikitImageFixture.cases.map(entry => entry.compactness)).toEqual([0.25, 2]);
  for (const {compactness, labels} of scikitImageFixture.cases) {
    const boundary = compactness === 0.25 ? 1 : 3;
    const rounds = compactness === 0.25 ? 3 : 2;
    const first = computeSuperpixels(scene, compactness, 1);
    expect(first.labels).toEqual(expectedStripedLabels(3, 3));
    expect(first.converged).toBe(0);
    const result = computeSuperpixels(scene, compactness, 10);
    expect(result.labels).toEqual(labels);
    expect(result.labels).toEqual(expectedStripedLabels(3, boundary));
    expect(result.converged).toBe(1);
    expect(result.iterationCount).toBe(rounds);
  }
});

it('computes the lower seed for a hand-derived exact spatial and feature tie', () => {
  // At (2,0), seed zero costs (1² + 1²) + 0² and seed one costs (0² + 1²) + 1².
  const result = computeSuperpixels(tieScene(1), 2, 1);
  expect(result.labels).toEqual([0, 0, 0, 0, 0, 1]);
  expect(result.labels[2]).toBe(0);
});

it('distinguishes clipped tiles, a bounded candidate halo, row-major ties and the second channel', () => {
  const result = computeSuperpixels(clippedTileScene(), 0, 8);
  expect(result.labels).toEqual([0, 0, 0, 0, 1, 1, 2]);
  expect(result.validity).toEqual([1, 1, 1, 1, 1, 1, 1]);
  expect(result.iterationCount).toBe(2);
});

it('splits disconnected and diagonal-only contacts and intersects every band validity rule', () => {
  const scene = islandsScene();
  const split = computeSuperpixels(scene, 1, 10, 4);
  const raw = computeSuperpixels(scene, 1, 10);
  expect(split.labels).toEqual(ISLAND_LABELS);
  expect(split.validity).toEqual(ISLAND_VALIDITY);
  expect(raw.labels).toEqual(ISLAND_VALIDITY.map(usable => (usable ? 0 : MISSING)));
});

it('rejects invalid dimensions, shape limits, modes and iteration budgets by name', () => {
  const {device, props} = makeFixture();
  try {
    const invalid = (patch: Partial<GPURasterSuperpixelsProps>, message: RegExp) =>
      expect(() => new GPURasterSuperpixels({...props, ...patch})).toThrow(message);
    invalid({grid: null as unknown as typeof props.grid}, /^superpixels-check grid must supply/);
    invalid(
      {grid: {...props.grid, width: 0}},
      /^superpixels-check grid dimensions must be positive integers/
    );
    invalid(
      {grid: makeGrid(4194305, 1)},
      /^superpixels-check grid cell count must be at most 4194304/
    );
    invalid(
      {grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}},
      /^superpixels-check grid affine must be six finite values/
    );
    invalid(
      {grid: {...props.grid, affine: null as unknown as typeof props.grid.affine}},
      /^superpixels-check grid affine must be six finite values/
    );
    for (const seedSpacing of [0, 1.5, 33]) {
      invalid({seedSpacing}, /^superpixels-check seedSpacing must be an integer in \[1, 32\]/);
    }
    for (const budget of [0, 1.5, 65]) {
      invalid(
        {maximumIterations: budget},
        /^superpixels-check maximumIterations must be an integer in \[1, 64\]/
      );
      invalid(
        {maximumConnectivityIterations: budget},
        /^superpixels-check maximumConnectivityIterations must be an integer in \[1, 64\]/
      );
    }
    invalid({connectivity: 8 as 4}, /^superpixels-check connectivity must be 4 or 'none'/);
    invalid(
      {connectivity: 'none'},
      /^superpixels-check maximumConnectivityIterations requires connectivity 4/
    );
  } finally {
    device.destroy();
  }
});

it('checks feature layouts, runtime parameters and all caller output ports once', () => {
  const {device, props, band, view} = makeFixture();
  const {output} = props;
  try {
    const invalid = (patch: Partial<GPURasterSuperpixelsProps>, message: RegExp) =>
      expect(() => new GPURasterSuperpixels({...props, ...patch})).toThrow(message);
    invalid(
      {bands: null as unknown as typeof props.bands},
      /^superpixels-check bands must be an array/
    );
    invalid({bands: []}, /^superpixels-check bands length must be an integer in \[1, 4\]/);
    invalid(
      {bands: Array(5).fill(band)},
      /^superpixels-check bands length must be an integer in \[1, 4\]/
    );
    invalid(
      {bands: [null as unknown as typeof band]},
      /^superpixels-check bands\[0\] must be a buffer-backed float32 band/
    );
    invalid(
      {bands: [{...band, storage: {kind: 'texture'}} as unknown as typeof band]},
      /^superpixels-check bands\[0\].storage.kind must be buffer/
    );
    invalid(
      {bands: [{...band, format: 'uint32'} as unknown as typeof band]},
      /^superpixels-check bands\[0\].format must be float32/
    );
    invalid(
      {bands: [{...band, scale: 2}]},
      /^superpixels-check bands\[0\].scale and offset must be identity/
    );
    invalid(
      {bands: [{...band, noDataValue: -99}]},
      /^superpixels-check bands\[0\].noDataValue must be omitted; pack raw sentinels/
    );
    invalid(
      {bands: [{...band, storage: {...band.storage, values: view('float32', 34)}}]},
      /^superpixels-check bands\[0\].storage.values must have 35 rows/
    );
    const wrongFormat = view('uint32', 35) as unknown as typeof band.storage.values;
    invalid(
      {bands: [{...band, storage: {...band.storage, values: wrongFormat}}]},
      /^superpixels-check bands\[0\].storage.values.*float32/
    );
    invalid(
      {bands: [{...band, validity: view('uint32', 36)}]},
      /^superpixels-check bands\[0\].validity must have 35 rows/
    );
    invalid(
      {bands: [{...band, validity: view('float32', 35) as unknown as typeof band.validity}]},
      /^superpixels-check bands\[0\].validity.*uint32/
    );
    invalid(
      {parameters: view('uint32', 1) as unknown as typeof props.parameters},
      /^superpixels-check parameters.*float32/
    );
    invalid({parameters: view('float32', 1)}, /^superpixels-check parameters must have 9 rows/);
    invalid({output: null as unknown as typeof output}, /^superpixels-check output must contain/);
    invalid(
      {output: {...output, status: null as unknown as typeof output.status}},
      /^superpixels-check output.status must contain one-row uint32 views/
    );
    invalid(
      {output: {...output, labels: view('uint32', 34)}},
      /^superpixels-check output.labels must have 35 rows/
    );
    invalid(
      {output: {...output, validity: view('float32', 35) as unknown as typeof output.validity}},
      /^superpixels-check output.validity.*uint32/
    );
    for (const path of Object.keys(output.status) as (keyof typeof output.status)[]) {
      invalid(
        {output: {...output, status: {...output.status, [path]: view('uint32', 2)}}},
        new RegExp(`^superpixels-check output.status.${path} must have 1 rows`)
      );
    }
    const unsupportedStatus = {...output.status, overflow: view('uint32', 1)};
    invalid(
      {output: {...output, status: unsupportedStatus}},
      /^superpixels-check output.status.overflow has no writer/
    );
    invalid(
      {output: {...output, validity: output.labels}},
      /^superpixels-check.*output.labels.*output.validity.*must not overlap/
    );
    invalid(
      {bands: [{...band, validity: output.validity}]},
      /^superpixels-check outputs must not share buffers with inputs: output.validity conflicts with bands\[0\].validity/
    );
  } finally {
    device.destroy();
  }
});

it('packs bounded compactness and four nodata flag/value pairs and clears old sentinels', () => {
  const destination = new Float32Array(GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH + 1).fill(9);
  const parameters = {compactness: 0.25, noDataValues: [-99, undefined, NaN, 0]};
  expect(getGPURasterSuperpixelsParameterValues(parameters, destination)).toBe(destination);
  expect(Array.from(destination)).toEqual([0.25, 1, -99, 0, 0, 0, 0, 1, 0, 9]);
  getGPURasterSuperpixelsParameterValues({compactness: 0}, destination);
  expect(Array.from(destination)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 9]);
  expect(getGPURasterSuperpixelsParameterValues({compactness: 2 ** -58})[0]).toBe(2 ** -58);
  for (const compactness of [-1, Infinity, NaN, 2 ** 51, 2 ** -80, Number.MIN_VALUE]) {
    expect(() => getGPURasterSuperpixelsParameterValues({compactness})).toThrow(
      /^getGPURasterSuperpixelsParameterValues compactness must be zero or a finite float32/
    );
  }
  expect(() =>
    getGPURasterSuperpixelsParameterValues({
      compactness: 1,
      noDataValues: [Infinity]
    })
  ).toThrow(/^getGPURasterSuperpixelsParameterValues noDataValues\[0\] must be a finite number/);
  expect(() =>
    getGPURasterSuperpixelsParameterValues({
      compactness: 1,
      noDataValues: [1, 2, 3, 4, 5]
    })
  ).toThrow(/^getGPURasterSuperpixelsParameterValues noDataValues length must be an integer/);
  expect(() =>
    getGPURasterSuperpixelsParameterValues({
      compactness: 1,
      noDataValues: null as unknown as number[]
    })
  ).toThrow(/^getGPURasterSuperpixelsParameterValues noDataValues must be an array/);
  expect(() =>
    getGPURasterSuperpixelsParameterValues({compactness: 1}, new Float32Array(0))
  ).toThrow(/^getGPURasterSuperpixelsParameterValues target must hold 9 values/);
  expect(() =>
    Reflect.apply(getGPURasterSuperpixelsParameterValues, undefined, [
      {compactness: 1},
      Uint32Array.of(0)
    ])
  ).toThrow(/^getGPURasterSuperpixelsParameterValues destination must be a Float32Array/);
});

it('snapshots dimensions, band bindings, output status and budgets and gates the heavy round kernels', () => {
  const {device, graph, props, band, view} = makeFixture();
  try {
    const original = new GPURasterSuperpixels(props);
    props.grid.width = 100;
    props.seedSpacing = 20;
    props.maximumIterations = 64;
    props.output.status.complete = view('uint32', 2);
    band.storage.values = view('float32', 1);
    const nodes = original.getCommandNodes(graph);
    expect(nodes.length).toBe(original.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.startsWith(`${ID}-assign-`))).toHaveLength(4);
    expect(nodes.filter(node => node.id.startsWith(`${ID}-centroid-`))).toHaveLength(4);
    for (const node of nodes.filter(({id}) => /-(assign|centroid)-/.test(id))) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    for (const node of nodes.filter(({id}) =>
      /-connectivity-round-\d+-(snapshot|offer|commit)$/.test(id)
    )) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-seed`)).toContain('const WIDTH: u32 = 7u;');
    expect(sources.get(`${ID}-seed`)).toContain('const SEED_SPACING: u32 = 3u;');
    expect(sources.get(`${ID}-band-0`)).toContain('value != parameters[parametersOffset + 2u]');
    expect(sources.get(`${ID}-centroid-0`)).toContain('loadFeatures(cell) - featureReference');
    expect(sources.get(`${ID}-assign-0`)).toContain('if (distanceSquared < bestDistance)');
    expect(sources.get(`${ID}-connectivity-start`)).toContain(
      'clusteringState[clusteringStateOffset + PARAMETERS_VALID] == 0u'
    );
    expect(sources.get(`${ID}-publish-status`)).toContain(
      'iterationCount[iterationCountOffset] = rounds;'
    );
  } finally {
    device.destroy();
  }
});

it('uses the validated indexed band entries even if an iterator would introduce a fifth band', () => {
  const {device, graph, props, band} = makeFixture();
  try {
    const bands = [band, band, band, band];
    Object.defineProperty(bands, Symbol.iterator, {
      value: function* extraBand() {
        for (let index = 0; index < 5; index++) yield band;
      }
    });
    const contributor = new GPURasterSuperpixels({...props, bands});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.startsWith(`${ID}-band-`))).toHaveLength(4);
    const fourthBand = getParsedKernelSources(nodes).get(`${ID}-band-3`);
    expect(fourthBand).toContain('features[featuresOffset + index * 4u + 3u]');
    expect(fourthBand).toContain('value != parameters[parametersOffset + 8u]');
  } finally {
    device.destroy();
  }
});

it('preflights storage and workgroup limits before declaring graph nodes', () => {
  const {device, graph, props} = makeFixture(16, 16, 1);
  const limits = device.limits;
  try {
    const contributor = new GPURasterSuperpixels(props);
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBufferBindingSize: 2048}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^superpixels-check seed centers scratch.*6144.*2048/
    );
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxComputeWorkgroupStorageSize: 2052}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^superpixels-check centroid workgroup storage bytes must be at most 2052/
    );
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 6}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^superpixels-check storage bindings per shader stage must be at most 6/
    );
    Object.defineProperty(device, 'limits', {value: limits});
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});
