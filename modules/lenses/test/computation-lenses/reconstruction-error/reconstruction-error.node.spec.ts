// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {LensCommandGraph} from '../../../src/computation-lenses/lens-view-snapshot';
import {getLensScenario} from '../../../src/computation-lenses/index';
import type {
  RasterLensFormat,
  RasterLensSession
} from '../../../src/computation-lenses/scenarios/gpu-raster/raster-lens-harness';
import '../../../src/gpu-raster/computation-pack/reconstruction-error/reconstruction-error.lens';
import {buildReconstructionErrorScenario} from '../../../src/gpu-raster/computation-pack/reconstruction-error/reconstruction-error.run';
import {getLensElementId} from '../../computation-docs/lens-directives';
import {declareLensScenario} from '../scenario-declaration.test-utils';
import {fitSingleFourierAdamStep, measureReconstructionError} from './reconstruction-error-oracle';

test('CPU calculation uses paired samples, strict tolerance and clipped tile rows', () => {
  const report = measureReconstructionError(
    3,
    2,
    2,
    {values: [0, 4, 20, 2, 99, 8], validity: [1, 2, 1, 1, 0, 1]},
    {values: [0, 6, NaN, 1, 77, 9], validity: [1, 1, 1, 1, 1, 1]},
    10,
    1
  );
  // Left errors: 0, +2, -1 and one reconstruction-only cell. Right: +1 and one source-only cell.
  const rootMeanSquareError = Math.sqrt(5 / 3);
  expect(report.tiles).toEqual([
    {
      metrics: [2, rootMeanSquareError, 20 * Math.log10(10 / rootMeanSquareError), 1 / 3],
      counts: [3, 0, 0, 1],
      diagnostics: [1, 0, 1, 0]
    },
    {metrics: [1, 1, 20, 1], counts: [1, 0, 1, 0], diagnostics: [0, 0, 1, 0]}
  ]);
  const globalRootMeanSquareError = Math.sqrt(6 / 4);
  expect(report.global).toEqual({
    metrics: [2, globalRootMeanSquareError, 20 * Math.log10(10 / globalRootMeanSquareError), 0.5],
    counts: [4, 0, 1, 1],
    diagnostics: [1, 0, 1, 0]
  });
});

test('CPU calculation gives infinite PSNR for exact pairs and weights the global row by cells', () => {
  const report = measureReconstructionError(
    3,
    1,
    2,
    {values: [1, 2, 3], validity: [1, 1, 1]},
    {values: [1, 2, 5], validity: [1, 1, 1]},
    8,
    2
  );
  expect(report.tiles[0]).toEqual({
    metrics: [0, 0, Infinity, 0],
    counts: [2, 0, 0, 0],
    diagnostics: [0, 1, 1, 0]
  });
  expect(report.tiles[1].metrics).toEqual([2, 2, 20 * Math.log10(4), 2]);
  expect(report.global.metrics[1]).toBe(Math.sqrt(4 / 3));
  expect(report.global.diagnostics).toEqual([0, 0, 1, 0]);
});

test('the single-step fit uses the valid sample count and the signs of Fourier features', () => {
  const [[cosine, sine, bias]] = fitSingleFourierAdamStep(
    {width: 2, height: 1},
    2,
    1,
    {values: [3, 99], validity: [1, 0]},
    [0.5, 0]
  );
  // The one usable center has phase -π/2 and contributes features [0, -1, 1].
  expect(cosine).toBeCloseTo(0, 12);
  expect(sine).toBeCloseTo(-6 / 7, 12);
  expect(bias).toBeCloseTo(6 / 7, 12);
});

function createConstructionSession(
  graph: LensCommandGraph,
  {shortView, aliases = {}}: {shortView?: string; aliases?: Partial<Record<string, string>>}
): RasterLensSession {
  const buffers = new Map<string, GraphBufferHandle>();
  const view = <Format extends RasterLensFormat>(name: string, format: Format, length: number) => {
    const rows = name === shortView ? length - 1 : length;
    const alias = aliases[name];
    const buffer =
      (alias ? buffers.get(alias) : undefined) ??
      graph.createTransientBuffer({id: name, byteLength: rows * 4, usage: Buffer.STORAGE});
    buffers.set(name, buffer);
    return graph.createDataView(buffer, {format, length: rows});
  };
  return {
    device: graph.device,
    graph,
    input: (name, format, values) => view(name, format, values.length),
    output: (name, format, _captureSpec, length = 21) => view(name, format, length),
    capture() {},
    track() {}
  };
}

test.each([
  [
    'blockCompressed',
    /^raster-block-codec-encode output\.compressed length must be an integer in \[8, 4294967295\]/
  ],
  ['errorParameters', /^block-reconstruction-error parameters must have 2 rows/],
  ['neuralModels', /^raster-neural-tile-codec output\.encoded\.models must have 4 rows/]
] as const)('construction refuses a short %s view with the contributor limit', async (shortView, limit) => {
  const device = createNullWebGPUDevice();
  const graph = new LensCommandGraph(device);
  try {
    await expect(
      buildReconstructionErrorScenario(createConstructionSession(graph, {shortView}))
    ).rejects.toThrow(limit);
  } finally {
    device.destroy();
  }
});

test.each([
  [
    {blockReconstruction: 'sourceValues'},
    /^representation-error-report-comparison outputs must not share buffers with inputs: block\.reconstruction\.values conflicts with band\.storage\.values/
  ],
  [
    {neuralModels: 'blockCompressed'},
    /^representation-error-report-comparison block\.encoded\.compressed chunk 0 and neural\.output\.encoded\.models chunk 0 logical byte ranges must not overlap/
  ]
] as const)('construction refuses cross-stage aliases before adding any nodes', async (aliases, message) => {
  const device = createNullWebGPUDevice();
  const graph = new LensCommandGraph(device);
  const add = vi.spyOn(graph, 'add');
  try {
    await expect(
      buildReconstructionErrorScenario(createConstructionSession(graph, {aliases}))
    ).rejects.toThrow(message);
    expect(add).not.toHaveBeenCalled();
  } finally {
    add.mockRestore();
    device.destroy();
  }
});

test('declares the two report paths and lossless snapshot views without submitting work', async () => {
  // Use the same element-to-slug rule as central lens coverage, independent of the descriptor.
  const element = 'GPURepresentationErrorReport';
  const scenario = getLensScenario(`gpu-raster.${getLensElementId(element)}`);
  if (!scenario) throw new Error('Reconstruction error scenario was not registered');
  expect(scenario).toMatchObject({id: 'gpu-raster.representation-error-report', element});
  const {record, captureNames, missingChoices} = await declareLensScenario(scenario);
  expect(missingChoices).toEqual([]);
  expect(record.choices).toEqual(
    expect.arrayContaining([
      expect.objectContaining({name: 'tileSize', value: 4}),
      expect.objectContaining({name: 'haloSize', value: 1}),
      expect.objectContaining({name: 'dataRange', value: 14}),
      expect.objectContaining({name: 'tolerance', value: 0.5})
    ])
  );
  const nodes = record.graphs.flatMap(graph => graph.nodes);
  const blockDecode = nodes.find(node => node.id === 'raster-block-codec-decode');
  expect(blockDecode?.reads).toContain('blockCompressed');
  const blockReport = nodes.find(node => node.id === 'block-reconstruction-error-tile-partials');
  const neuralReport = nodes.find(
    node => node.id === 'raster-neural-tile-codec error report-tile-partials'
  );
  expect(blockReport?.reads).toEqual(
    expect.arrayContaining([
      'sourceValues',
      'sourceValidity',
      'blockReconstruction',
      'errorParameters'
    ])
  );
  expect(neuralReport?.reads).toEqual(
    expect.arrayContaining([
      'sourceValues',
      'sourceValidity',
      'neuralReconstruction',
      'errorParameters'
    ])
  );
  expect(captureNames).toEqual(
    expect.arrayContaining([
      'blockCompressed',
      'blockReconstructionWords',
      'blockTileMetrics',
      'blockGlobalMetrics',
      'neuralModels',
      'neuralPackedValidity',
      'neuralReconstructionWords',
      'neuralTileMetrics',
      'neuralGlobalMetrics',
      'representationBytes',
      'sourceValidity'
    ])
  );
}, 60_000);
