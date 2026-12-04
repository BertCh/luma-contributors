// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPURasterSpectralClassification,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CELLS,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES,
  type GPURasterSpectralClassificationProps
} from '../../../src/raster-analysis/spectral-classification/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CANCELLATION_CASES,
  classifySpectraOnCPU,
  DECIMAL_NODATA_SPECTRUM,
  LARGE_SPECTRA,
  MIXED_SPECTRA,
  NEAR_PARALLEL_SPECTRA,
  NO_CLASS,
  OVERFLOW_COMPETITION_SPECTRA
} from './spectral-classification-oracle';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `spectral-fixture-${serial++}`, format, length);
  const band = {
    id: 'band',
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', 6)},
    validity: view('uint32', 6)
  } as const;
  const props: GPURasterSpectralClassificationProps = {
    id: 'spectral-test',
    grid: {width: 3, height: 2, affine: [1, 2, 3, 1, -2, 5], pixelInterpretation: 'area'},
    bands: [band, {...band, id: 'second-band'}],
    zones: view('uint32', 6),
    classCount: 2,
    method: 'spectral-angle',
    output: {
      labels: view('uint32', 6),
      distance: view('float32', 6),
      validity: view('uint32', 6),
      mean: view('float32', 4),
      classCounts: view('uint32', 2),
      status: {invalidCount: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  };
  return {device, graph, view, props, band};
}

it('derives class means from complete spectra and distinguishes brightness from direction', () => {
  const minimum = classifySpectraOnCPU(MIXED_SPECTRA, 'minimum-distance');
  const angle = classifySpectraOnCPU(MIXED_SPECTRA, 'spectral-angle');
  expect(minimum.classCounts).toEqual([2, 1, 1, 0, 1]);
  expect(minimum.mean).toEqual([1, 0, 8, 2, 0, 0, NaN, NaN, 1, 0]);
  expect(minimum.labels).toEqual([0, 0, 1, 2, NO_CLASS, 0, 1, 0, 2, 0, NO_CLASS, NO_CLASS]);
  expect(minimum.distance).toEqual([1, 1, 0, 0, NaN, 2, 2, 0.5, 1, 0, NaN, NaN]);
  expect(angle.labels).toEqual([0, 1, 1, NO_CLASS, NO_CLASS, 0, 0, 0, 1, 0, NO_CLASS, NO_CLASS]);
  expect(angle.distance[0]).toBeCloseTo(Math.PI / 4, 12);
  expect(angle.distance[1]).toBeCloseTo(Math.PI / 4 - Math.atan(0.25), 12);
  expect(angle.distance[8]).toBeCloseTo(Math.PI - Math.atan(0.25), 12);
  expect(angle.distance.slice(5, 7)).toEqual([0, 0]);
  expect(angle.invalidCount).toBe(3);
  expect(angle.unresolvedCount).toBe(1);
  expect(minimum.unresolvedCount).toBe(0);
});

it('keeps the mathematical oracle in binary64 for large magnitudes and antiparallel vectors', () => {
  const minimum = classifySpectraOnCPU(LARGE_SPECTRA, 'minimum-distance');
  const angle = classifySpectraOnCPU(LARGE_SPECTRA, 'spectral-angle');
  expect(minimum.mean).toEqual([NaN, NaN, 2 ** 127, 0]);
  expect(minimum.classCounts).toEqual([0, 2]);
  expect(minimum.distance.map(Math.fround)).toEqual([0, 0, Infinity, 2 ** 127, Infinity, 2 ** 126]);
  expect(minimum.labels).toEqual([1, 1, 1, 1, 1, 1]);
  expect(angle.distance[2]).toBeCloseTo((3 * Math.PI) / 4, 12);
  expect(angle.distance[3]).toBeNaN();
  expect(angle.distance[4]).toBeCloseTo(Math.PI, 12);
});

it('resolves a shallow angle whose cosine rounds to one in float32', () => {
  const angle = classifySpectraOnCPU(NEAR_PARALLEL_SPECTRA, 'spectral-angle');
  expect(Math.fround(Math.cos(Math.atan(2 ** -17)))).toBe(1);
  expect(angle.labels).toEqual([0, 1, 1, 1]);
  expect(angle.distance[3]).toBeCloseTo(Math.atan(2 ** -17), 12);
});

it('keeps the positive training residual when it is representable in the binary64 sum', () => {
  const {scene, expected} = CANCELLATION_CASES[0];
  expect(classifySpectraOnCPU(scene, 'spectral-angle')).toEqual(expected);
});

it('matches a float NoData sentinel in its stored format and keeps integer sentinels distinct', () => {
  expect(classifySpectraOnCPU(DECIMAL_NODATA_SPECTRUM, 'minimum-distance')).toEqual({
    classCounts: [0],
    invalidCount: 1,
    unresolvedCount: 0,
    labels: [NO_CLASS],
    mean: [NaN],
    distance: [NaN],
    validity: [0]
  });
  const integerScene = {
    ...DECIMAL_NODATA_SPECTRUM,
    bands: [{values: Uint32Array.of(16777216), noDataValue: 16777217}]
  };
  expect(classifySpectraOnCPU(integerScene, 'minimum-distance').classCounts).toEqual([1]);
});

it('orders the two overflow candidates before converting the winning distance to float32', () => {
  const scene = OVERFLOW_COMPETITION_SPECTRA;
  expect(Math.fround(Math.sqrt(8) * 2 ** 127)).toBe(Infinity);
  expect(Math.fround(Math.sqrt(5) * 2 ** 127)).toBe(Infinity);
  const minimum = classifySpectraOnCPU(scene, 'minimum-distance');
  expect(minimum.distance[2] / 2 ** 127).toBeCloseTo(Math.sqrt(5), 12);
  expect({
    label: minimum.labels[2],
    distance: Math.fround(minimum.distance[2]),
    validity: minimum.validity[2]
  }).toEqual({label: 1, distance: Infinity, validity: 1});
});

it('validates declared limits, view shapes, unsupported status words and buffer ownership', () => {
  const {device, graph, props, view, band} = createFixture();
  const {grid, output} = props;
  try {
    const copyOnly = graph.createTextureView(
      graph.createTransientTexture({
        id: 'copy-only-spectrum',
        width: grid.width,
        height: grid.height,
        format: 'r32float',
        usage: Texture.COPY_DST
      })
    );
    const invalidProps: [object, string][] = [
      [{grid: {...grid, width: 0}}, 'grid dimensions'],
      [{grid: {...grid, affine: [1, 0, 0, 0, 1, NaN]}}, 'grid affine must be six finite values'],
      [
        {grid: {...grid, width: MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CELLS, height: 2}},
        'grid cell count'
      ],
      [{bands: []}, 'bands length must be an integer in [1, 16]'],
      [{bands: Array(MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS + 1).fill(band)}, 'bands length'],
      [{classCount: 0}, 'classCount must be an integer in [1, 32]'],
      [{classCount: MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES + 1}, 'classCount'],
      [{method: 'cosine'}, 'method must be minimum-distance or spectral-angle'],
      [{zones: view('uint32', 5)}, 'zones must have 6 rows'],
      [{zones: view('float32', 6)}, 'zones must be packed, uint32-aligned uint32'],
      [{bands: [{...band, scale: 1e100}]}, 'bands[0].scale must fit in finite float32'],
      [{bands: [{...band, offset: Infinity}]}, 'bands[0].offset must fit in finite float32'],
      [
        {bands: [{...band, noDataValue: 1e100}]},
        'bands[0].noDataValue must fit in finite float32 or be NaN'
      ],
      [
        {bands: [{...band, validity: view('uint32', 2)}]},
        'bands[0] band validity must contain exactly one flag per pixel'
      ],
      [
        {bands: [{...band, storage: {...band.storage, values: view('float32', 5)}}]},
        'bands[0] band values must contain exactly one sample per pixel'
      ],
      [
        {bands: [{...band, storage: {kind: 'texture', view: copyOnly}}]},
        'bands[0].storage.view.texture.usage must include Texture.SAMPLE'
      ],
      [{output: {...output, labels: view('uint32', 5)}}, 'output.labels must have 6 rows'],
      [
        {output: {...output, distance: view('uint32', 6)}},
        'output.distance must be packed, uint32-aligned float32'
      ],
      [{output: {...output, validity: view('uint32', 5)}}, 'output.validity must have 6 rows'],
      [{output: {...output, mean: view('float32', 3)}}, 'output.mean must have 4 rows'],
      [
        {output: {...output, classCounts: view('uint32', 3)}},
        'output.classCounts must have 2 rows'
      ],
      [
        {output: {...output, status: {invalidCount: view('uint32', 2)}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {output: {...output, status: {unresolvedCount: view('float32', 1)}}},
        'output.status.unresolvedCount must be packed, uint32-aligned uint32'
      ],
      [{output: {...output, status: {complete: view('uint32', 1)}}}, 'output.status.complete'],
      [{output: {...output, labels: props.zones}}, 'output.labels conflicts with zones'],
      [
        {output: {...output, validity: output.labels}},
        'output.validity conflicts with output.labels'
      ]
    ];
    for (const [overrides, message] of invalidProps) {
      expect(() => new GPURasterSpectralClassification({...props, ...overrides}), message).toThrow(
        /^spectral-test /
      );
      expect(() => new GPURasterSpectralClassification({...props, ...overrides})).toThrow(message);
    }
    const spectral = new GPURasterSpectralClassification(props);
    expect(() => spectral.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /^spectral-test views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('rejects copy-only buffers at construction with the named input or output port', () => {
  const {device, graph, props, band} = createFixture();
  let serial = 0;
  const copyOnly = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    graph.createDataView(
      graph.createTransientBuffer({
        id: `copy-only-port-${serial++}`,
        byteLength: length * Uint32Array.BYTES_PER_ELEMENT,
        usage: Buffer.COPY_DST
      }),
      {format, length}
    );
  try {
    const cases: [Partial<GPURasterSpectralClassificationProps>, string][] = [
      [{zones: copyOnly('uint32', 6)}, 'zones'],
      [
        {bands: [{...band, storage: {kind: 'buffer', values: copyOnly('float32', 6)}}, band]},
        'bands[0].storage.values'
      ],
      [{bands: [{...band, validity: copyOnly('uint32', 6)}, band]}, 'bands[0].validity'],
      [{output: {...props.output, labels: copyOnly('uint32', 6)}}, 'output.labels'],
      [
        {output: {...props.output, status: {unresolvedCount: copyOnly('uint32', 1)}}},
        'output.status.unresolvedCount'
      ]
    ];
    for (const [overrides, name] of cases) {
      expect(() => new GPURasterSpectralClassification({...props, ...overrides})).toThrow(
        `spectral-test ${name} buffer usage must include Buffer.STORAGE`
      );
    }
  } finally {
    device.destroy();
  }
});

it('refuses an oversized raster calibration pass before reserving scratch and accepts a retry', () => {
  const {device, graph, props, view, band} = createFixture();
  const makeScaledProps = (width: number): GPURasterSpectralClassificationProps => ({
    ...props,
    grid: {...props.grid, width, height: 1},
    bands: [
      {
        ...band,
        scale: 2,
        storage: {kind: 'buffer', values: view('float32', width)},
        validity: undefined
      }
    ],
    zones: view('uint32', width),
    classCount: 1,
    output: {
      labels: view('uint32', width),
      distance: view('float32', width),
      validity: view('uint32', width),
      mean: view('float32', 1),
      classCounts: view('uint32', 1)
    }
  });
  try {
    const wide = new GPURasterSpectralClassification(makeScaledProps(524288));
    const smaller = new GPURasterSpectralClassification(makeScaledProps(8));
    const allocations = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => graph.add(wide)).toThrow(
      /^spectral-test grid\.width raster calibration workgroups must be at most 65535/
    );
    expect(allocations).not.toHaveBeenCalled();
    expect(() => graph.add(smaller)).not.toThrow();
    expect(allocations).toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it.each([
  'maxComputeWorkgroupSizeX',
  'maxComputeInvocationsPerWorkgroup'
] as const)('preflights the published grouped count against %s before reserving scratch', limit => {
  const {device, graph, props} = createFixture();
  try {
    Object.assign(device.limits, {[limit]: 128});
    const spectral = new GPURasterSpectralClassification(props);
    const allocations = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => graph.add(spectral)).toThrow(
      /^spectral-test classCounts grouped reduction workgroup size must be at most 128/
    );
    expect(allocations).not.toHaveBeenCalled();
    Object.assign(device.limits, {[limit]: 256});
    expect(() => graph.add(spectral)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  'minimum-distance',
  'spectral-angle'
] as const)('declares bounded %s kernels and snapshots mutable construction props', method => {
  const {device, graph, props, band, view} = createFixture();
  try {
    const bands = Array.from({length: 16}, (_, index) => ({...band, id: `band-${index}`}));
    const output = {
      ...props.output,
      mean: view('float32', 16 * 32),
      classCounts: view('uint32', 32)
    };
    const mutable = {...props, bands, output, classCount: 32, method};
    const spectral = new GPURasterSpectralClassification(mutable);
    mutable.classCount = 1;
    mutable.bands.pop();
    mutable.output.labels = props.zones;
    const nodes = spectral.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(spectral.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    const classification = kernels.get(`spectral-test-internal-classify-${method}`)!;
    expect(classification).toContain('const BAND_COUNT = 16u;');
    expect(classification).toContain('const CLASS_COUNT = 32u;');
    expect(classification).toContain('classIndex < CLASS_COUNT');
    expect(classification).toContain('bandIndex < BAND_COUNT');
    expect(classification).toContain('labels[labelsOffset + index] = label');
    expect(kernels.get('spectral-test-internal-training-band-0-accumulate')).toContain(
      'atomicAdd(&meanDigits'
    );
    expect(kernels.get('spectral-test-internal-training-band-0-publish')).toContain(
      'return encodeExactMean(exactSum, count)'
    );
    expect(nodes.find(node => node.id.endsWith(`classify-${method}`))?.resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: props.output.labels})])
    );
    for (const {source} of kernels.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
    expect(kernels.has('spectral-test-internal-normalize-means')).toBe(method === 'spectral-angle');
  } finally {
    device.destroy();
  }
});
