// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPURasterTileCache,
  GPURasterTileHaloAssembler,
  GPURasterTileReader
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUReliefBlend,
  type GPUReliefBlendPercentileStretch,
  type GPUReliefBlendProps
} from '../../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeReferencePercentileBlend,
  getReferencePercentileBounds
} from './relief-blend-percentiles-oracle';

const OPTIONS = {lowerPercentile: 0.25, upperPercentile: 0.75};

function createProps(graph: GPUCommandGraph, width = 3, height = 2): GPUReliefBlendProps {
  const pixelCount = width * height;
  return {
    id: 'test-relief-blend',
    grid: makeGPURasterMetadata({width, height}),
    layers: [createTransientView(graph, 'layer', 'float32', pixelCount)],
    parameters: createTransientView(graph, 'style', 'float32', 5),
    output: {blend: createTransientView(graph, 'blend', 'float32', pixelCount)}
  };
}

it.each([
  {options: [], message: /percentileStretch length must equal layers.length \(1\)/},
  {options: [null], message: /percentileStretch\[0\] must be an options object or undefined/},
  {
    options: [{...OPTIONS, lowerPercentile: -Number.EPSILON}],
    message: /percentileStretch\[0\].lowerPercentile must be a finite number in \[0, 1\]/
  },
  {
    options: [{...OPTIONS, upperPercentile: 1 + Number.EPSILON}],
    message: /percentileStretch\[0\].upperPercentile must be a finite number in \[0, 1\]/
  },
  {
    options: [{...OPTIONS, lowerPercentile: NaN}],
    message: /percentileStretch\[0\].lowerPercentile must be a finite number/
  },
  {
    options: [{...OPTIONS, upperPercentile: Infinity}],
    message: /percentileStretch\[0\].upperPercentile must be a finite number/
  },
  {
    options: [{lowerPercentile: 0.75, upperPercentile: 0.25}],
    message: /percentileStretch\[0\].upperPercentile must exceed lowerPercentile/
  },
  {
    options: [{lowerPercentile: 0.5, upperPercentile: 0.5 + Number.EPSILON}],
    message: /percentileStretch\[0\].upperPercentile.*after float32 rounding/
  },
  {
    options: [{...OPTIONS, method: 'unknown'}],
    message: /percentileStretch\[0\].method must be 'exact' or 'histogram'/
  }
])('refuses malformed percentile stretch settings %#', ({options, message}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    expect(
      () =>
        new GPUReliefBlend({
          ...props,
          percentileStretch: options as GPUReliefBlendProps['percentileStretch']
        })
    ).toThrow(new RegExp(`^test-relief-blend ${message.source}`));
  } finally {
    device.destroy();
  }
});

it('validates the percentile pixel cap and the writable approximation status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 2);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 1);
    const unused = createTransientView(graph, 'unsupported', 'uint32', 1);
    const invalidStatus = {complete: unused};
    expect(
      () =>
        new GPUReliefBlend({
          ...props,
          output: {...props.output, status: {approximation: wrongLength}}
        })
    ).toThrow(/^test-relief-blend output.status.approximation must contain 1 uint32/);
    expect(
      () =>
        new GPUReliefBlend({
          ...props,
          output: {
            ...props.output,
            status: {approximation: wrongFormat as unknown as typeof wrongLength}
          }
        })
    ).toThrow(/^test-relief-blend output.status.approximation must be packed/);
    expect(
      () =>
        new GPUReliefBlend({
          ...props,
          output: {
            ...props.output,
            status: invalidStatus as unknown as {approximation?: typeof unused}
          }
        })
    ).toThrow(/^test-relief-blend output.status.complete has no writer/);
    const sharedBlend = createTransientView(graph, 'shared-output', 'float32', 6);
    const aliasedStatus = graph.createDataView(sharedBlend.buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUReliefBlend({
          ...props,
          output: {blend: sharedBlend, status: {approximation: aliasedStatus}}
        })
    ).toThrow(/^test-relief-blend output\[1\].*logical byte ranges must not overlap/);
    const largeGraph = new GPUCommandGraph(device);
    const largeProps = createProps(largeGraph, 2 ** 24 + 1, 1);
    expect(() => new GPUReliefBlend({...largeProps, percentileStretch: [OPTIONS]})).toThrow(
      /^test-relief-blend percentileStretch grid pixel count must be at most 16777216/
    );
    expect(() => new GPUReliefBlend(largeProps)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('selects observed ranks, distinguishes histogram centres and skips nonfinite observations', () => {
  const values = new Float32Array([256, 40, NaN, 80, -Infinity, 0, 140, Infinity]);
  expect(getReferencePercentileBounds(values, OPTIONS)).toEqual([40, 140]);
  expect(getReferencePercentileBounds(values, {...OPTIONS, method: 'histogram'})).toEqual([
    40.5, 140.5
  ]);
  expect(
    getReferencePercentileBounds(values, {
      lowerPercentile: 0,
      upperPercentile: 1,
      method: 'histogram'
    })
  ).toEqual([0, 256]);
  expect(getReferencePercentileBounds(new Float32Array([3, 3, 3]), OPTIONS)).toBeUndefined();
  expect(getReferencePercentileBounds(new Float32Array([NaN, Infinity]), OPTIONS)).toBeUndefined();
  const sameBin = new Float32Array([0, 40, 40.25, 40.5, 256]);
  expect(getReferencePercentileBounds(sameBin, OPTIONS)).toEqual([40, 40.5]);
  expect(getReferencePercentileBounds(sameBin, {...OPTIONS, method: 'histogram'})).toBeUndefined();
  const bottom = new Float32Array([0, 4, 2, 1, 3, Infinity]);
  const top = new Float32Array([256, 40, NaN, 80, 0, 140]);
  const reference = computeReferencePercentileBlend(
    [bottom, top],
    [
      {minimum: 0, maximum: 4},
      {minimum: 0, maximum: 256, invert: true, opacity: 0.5, blendMode: 'screen'}
    ],
    [undefined, OPTIONS]
  );
  expect(reference.blend[3]).toBeCloseTo(0.475, 12);
  expect(reference.blend[5]).toBeNaN();
  expect(reference.approximation).toBe(0);
});

it('uses linear quartiles and retries equal exact bounds with the observed extrema', () => {
  const manual = [{minimum: 0, maximum: 100}];
  const quartiles = new Float32Array([0, 10, 20, 30]);
  expect(getReferencePercentileBounds(quartiles, OPTIONS)).toEqual([7.5, 22.5]);
  expect(computeReferencePercentileBlend([quartiles], manual, [OPTIONS]).blend).toEqual([
    0,
    1 / 6,
    5 / 6,
    1
  ]);
  const plateau = new Float32Array([0, 0, 0, 0, 30]);
  expect(getReferencePercentileBounds(plateau, OPTIONS)).toEqual([0, 30]);
  expect(computeReferencePercentileBlend([plateau], manual, [OPTIONS]).blend).toEqual([
    0, 0, 0, 0, 1
  ]);
});

it('rounds histogram centres before choosing fallback and setting the approximation flag', () => {
  const values = new Float32Array([1, 1, 1, 1 + 2 ** -23]);
  const histogram = {method: 'histogram', lowerPercentile: 0, upperPercentile: 0.5} as const;
  expect(getReferencePercentileBounds(values, histogram)).toBeUndefined();
  const result = computeReferencePercentileBlend([values], [{minimum: 0, maximum: 2}], [histogram]);
  expect(result.approximation).toBe(0);
  expect(result.blend).toEqual([0.5, 0.5, 0.5, 0.5 + 2 ** -24]);
});

it('permits zero-halo manual tiles and rejects automatic bounds in the published halo planner', () => {
  const device = createNullWebGPUDevice();
  const reader = new GPURasterTileReader({
    metadata: {
      width: 4,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area',
      bands: [{id: 'height', format: 'float32'}],
      levels: [{level: 0, width: 4, height: 1, tileWidth: 2, tileHeight: 1, downsample: [1, 1]}]
    },
    async readTile() {
      throw new Error('halo planning must not read pixels');
    }
  });
  const cache = new GPURasterTileCache({
    reader,
    device,
    maxTiles: 2,
    maxGraphs: 1,
    maxCpuBytes: 64,
    maxGpuBytes: 64
  });
  try {
    const assembler = new GPURasterTileHaloAssembler(cache);
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 2, 1);
    const request = {level: 0, row: 0, column: 0};
    const manual = new GPUReliefBlend({...props, percentileStretch: [undefined]});
    expect(manual.requiresWholeGrid).toBe(false);
    expect(assembler.plan({...request, stages: [manual]}).availablePixelBounds).toEqual([
      0, 0, 2, 1
    ]);
    const automatic = new GPUReliefBlend({
      ...props,
      percentileStretch: [{lowerPercentile: 0, upperPercentile: 1}]
    });
    expect(automatic.requiresWholeGrid).toBe(true);
    expect(() => assembler.plan({...request, stages: [automatic]})).toThrow(/raster halo stages/i);
  } finally {
    cache.destroy();
    device.destroy();
  }
});

it('preflights histogram dispatch before allocating and permits an exact same-ID retry', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 8 * 65_535 + 1, 1);
    const histogram = new GPUReliefBlend({
      ...props,
      percentileStretch: [{...OPTIONS, method: 'histogram'}]
    });
    expect(() => graph.add(histogram)).toThrow(
      /^test-relief-blend percentileStretch histogram grid\.width must be at most 524280/
    );
    const exact = new GPUReliefBlend({...props, percentileStretch: [OPTIONS]});
    expect(() => graph.add(exact)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('validates and captures the exact runtime probability view', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const short = createTransientView(graph, 'short-probabilities', 'float32', 1);
    const probabilities = createTransientView(graph, 'probabilities', 'float32', 2);
    const integer = createTransientView(graph, 'integer-probabilities', 'uint32', 2);
    const cast = (option: unknown) => option as GPUReliefBlendPercentileStretch;
    for (const [option, message] of [
      [{probabilities: short}, /must contain 2 float32 values/],
      [{probabilities: integer}, /must be packed/],
      [{probabilities, method: 'histogram'}, /requires method 'exact'/],
      [{probabilities, ...OPTIONS}, /requires omitting lowerPercentile and upperPercentile/],
      [{probabilities: null}, /must be a packed float32 view with 2 rows/]
    ] as const) {
      expect(() => new GPUReliefBlend({...props, percentileStretch: [cast(option)]})).toThrow(
        new RegExp(`^test-relief-blend percentileStretch\\[0\\].probabilities ${message.source}`)
      );
    }
    const option = {probabilities};
    const contributor = new GPUReliefBlend({...props, percentileStretch: [option]});
    option.probabilities = short;
    expect(contributor.props.percentileStretch?.[0]?.probabilities).toBe(probabilities);
    const pack = contributor
      .getCommandNodes(graph)
      .filter(node => node.id.endsWith('-parameters-pack'));
    const [kernel] = getGPUCommandNodeKernelSources(pack);
    expect(kernel.source).toContain('probabilities[probabilitiesOffset + 1u]');
    expect(kernel.source).toContain('0.0, 1.0, 0.0, 1.0');
  } finally {
    device.destroy();
  }
});

it('captures percentile options and returns the upstream commands before the settings consumer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const stretch: GPUReliefBlendPercentileStretch = {...OPTIONS, method: 'histogram'};
    const options = [stretch];
    const contributor = new GPUReliefBlend({...props, percentileStretch: options});
    stretch.lowerPercentile = 0;
    stretch.method = 'exact';
    options.length = 0;
    expect(contributor.props.percentileStretch).toEqual([{...OPTIONS, method: 'histogram'}]);
    const nodes = contributor.getCommandNodes(graph);
    const ids = nodes.map(node => node.id);
    const prefix = 'test-relief-blend-layer-0-percentile';
    expect(ids.slice(0, 2)).toEqual([`${prefix}-prepare-finite`, `${prefix}-initialize`]);
    expect(ids).toContain(`${prefix}-statistics-tile-statistics-count-finalize`);
    expect(ids).toContain(`${prefix}-histogram-merge-merge`);
    const [prepare] = nodes;
    const [unknownSource, finiteValues, validity] = prepare.resources ?? [];
    expect(unknownSource).toBeDefined();
    expect(finiteValues).toBeDefined();
    expect(validity).toBeDefined();
    for (const pass of ['statistics-tile-statistics-prepare', 'histogram-merge-calibrate']) {
      const consumer = nodes.find(node => node.id === `${prefix}-${pass}`);
      expect(consumer?.resources).toContainEqual({...finiteValues, usage: 'storage-read'});
      expect(consumer?.resources).toContainEqual({...validity, usage: 'storage-read'});
    }
    const [prepareKernel] = getGPUCommandNodeKernelSources([prepare]);
    expect(prepareKernel.source).toContain('0x7f800000u');
    expect(prepareKernel.source).toContain('bitcast<f32>(select(0u, sourceWord, isValid))');
    expect(ids.slice(-4)).toEqual([
      `${prefix}-lower`,
      `${prefix}-upper`,
      `${prefix}-settings`,
      'test-relief-blend-blend'
    ]);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const manualGraph = new GPUCommandGraph(device);
    const manual = new GPUReliefBlend(createProps(manualGraph));
    const [manualKernel] = getGPUCommandNodeKernelSources(manual.getCommandNodes(manualGraph));
    const [percentileKernel] = getGPUCommandNodeKernelSources(nodes.slice(-1));
    expect(percentileKernel.source).toBe(manualKernel.source);
    // Adding the returned nodes must not collide with nodes captured during declaration.
    expect(() => graph.add(nodes)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('binds only one settings buffer with five mixed layers', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const layers = Array.from({length: 5}, (_, layer) =>
      createTransientView(graph, `input-${layer}`, 'float32', 6)
    );
    const contributor = new GPUReliefBlend({
      ...props,
      layers,
      parameters: createTransientView(graph, 'five-styles', 'float32', 25),
      percentileStretch: [undefined, OPTIONS, undefined, {...OPTIONS, method: 'histogram'}, OPTIONS]
    });
    const nodes = contributor.getCommandNodes(graph);
    const blend = nodes.find(node => node.id === 'test-relief-blend-blend');
    expect(blend?.resources).toHaveLength(7);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const layerPrefix = 'test-relief-blend-layer-1-percentile';
    const upload = nodes.find(node => node.id === `${layerPrefix}-quantile-parameters-upload`);
    expect(upload?.type).toBe('copy');
    const settings = nodes.filter(node => node.id === `${layerPrefix}-settings`);
    const [kernel] = getGPUCommandNodeKernelSources(settings);
    expect(kernel.source).toContain('var upper = bounds[boundsOffset + 1u];');
    expect(kernel.source).toContain('upper = bounds[boundsOffset + 3u];');
    expect(kernel.source).toContain('let word = 5u + index;');
    expect(kernel.source).toContain('if (accepted && index < 2u)');
  } finally {
    device.destroy();
  }
});
