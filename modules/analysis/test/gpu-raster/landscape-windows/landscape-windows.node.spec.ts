// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterLandscapeDiversity,
  GPURasterMapDisagreement,
  type GPURasterLandscapeDiversityProps
} from '../../../src/raster-analysis/landscape-windows/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length = 6) =>
    createTransientView(graph, `plane-${sequence++}`, format, length);
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const props: GPURasterLandscapeDiversityProps = {
    grid,
    id: 'diversity-scene',
    radius: 2,
    input: {
      landCover: makeGPURasterBand(view('uint32'), grid, {
        noDataValue: 42,
        validity: view('uint32')
      })
    },
    output: {
      shannon: view('float32'),
      simpson: view('float32'),
      richness: view('uint32'),
      validity: view('uint32')
    }
  };
  return {device, graph, props, view};
}

it('captures halo, grid, raw no-data and nested views before declaration', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const original = props.input.landCover.storage.values;
    const originalOutput = props.output.richness;
    const contributor = new GPURasterLandscapeDiversity(props);
    props.radius = 9;
    props.grid.width = 9;
    props.input.landCover.storage.values = view('uint32', 2);
    props.input.landCover.noDataValue = 5;
    props.output.richness = view('uint32', 2);
    expect(contributor.requiredHalo).toBe(2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(1);
    const source = getParsedKernelSources(nodes).get('diversity-scene');
    expect(source).toContain('const GRID_WIDTH = 3u;');
    expect(source).toContain('const RADIUS = 2u;');
    expect(source).toContain('code == 42u');
    for (const expected of [original, originalOutput]) {
      expect(
        nodes[0].resources?.some(resource => 'buffer' in resource && resource.buffer === expected)
      ).toBe(true);
    }
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /diversity-scene.*target graph/
    );
  } finally {
    device.destroy();
  }
});

it('rejects malformed categorical windows and overlapping read/write buffers before dispatch', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const construct = (changes: Partial<GPURasterLandscapeDiversityProps>) =>
      new GPURasterLandscapeDiversity({...props, ...changes});
    for (const radius of [0, 1.5, 9, NaN]) {
      expect(() => construct({radius})).toThrow(/diversity-scene.*radius/);
    }
    const {landCover} = props.input;
    const buffer = graph.createTransientBuffer({
      id: 'copy-only',
      byteLength: 24,
      usage: Buffer.COPY_DST
    });
    const copyOnly = graph.createDataView(buffer, {format: 'uint32', length: 6});
    expect(() => construct({output: {...props.output, validity: copyOnly}})).toThrow(
      /diversity-scene.*validity.*STORAGE/
    );
    expect(() => construct({input: {landCover: {...landCover, validity: copyOnly}}})).toThrow(
      /diversity-scene.*validity.*STORAGE/
    );
    expect(() => construct({grid: {...props.grid, affine: undefined!}})).toThrow(
      /diversity-scene.*grid.affine/
    );
    expect(() => construct({input: {landCover: {...landCover, storage: undefined!}}})).toThrow(
      /diversity-scene.*landCover/
    );
    expect(() => construct({input: {landCover: {...landCover, scale: 2}}})).toThrow(
      /diversity-scene.*landCover.*identity/
    );
    expect(() => construct({output: {...props.output, validity: view('uint32', 5)}})).toThrow(
      /diversity-scene.*validity/
    );
    expect(() =>
      construct({output: {...props.output, richness: landCover.storage.values}})
    ).toThrow(/diversity-scene.*overlap/);
    expect(() => construct({output: {...props.output, shannon: props.output.simpson}})).toThrow(
      /diversity-scene.*overlap/
    );
    expect(() =>
      construct({
        input: {landCover: {...landCover, storage: {kind: 'buffer', values: view('uint32', 3)}}}
      })
    ).toThrow(/diversity-scene.*landCover/);
  } finally {
    device.destroy();
  }
});

it('binds a shared observation mask once for both map fields', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const reference = props.input.landCover;
    const comparison = makeGPURasterBand(view('uint32'), props.grid, {
      validity: reference.validity
    });
    const contributor = new GPURasterMapDisagreement({
      grid: props.grid,
      radius: 1,
      input: {reference, comparison},
      output: {
        quantity: props.output.shannon,
        allocation: props.output.simpson,
        sampleCount: props.output.richness,
        validity: props.output.validity
      }
    });
    const source = getParsedKernelSources(contributor.getCommandNodes(graph)).get(contributor.id);
    expect(source).toContain('referenceMask');
    expect(source).not.toContain('comparisonMask');
  } finally {
    device.destroy();
  }
});
