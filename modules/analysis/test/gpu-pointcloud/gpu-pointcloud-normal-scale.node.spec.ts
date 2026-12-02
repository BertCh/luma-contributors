// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {fp64arithmetic, preprocess} from '@luma.gl/shaders';
import {
  GPUPointCloudNormalScale,
  getGPUPointCloudNormalScaleParameterValues,
  type GPUPointCloudNormalScaleProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';

function makeDeclaration(rows = 4, candidates = 25) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x3'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `normal-scale-${sequence++}`, format, length);
  const props: GPUPointCloudNormalScaleProps = {
    parameters: view('float32', 5),
    positions: view('float32x3', candidates),
    queryRows: view('uint32', rows),
    radii: [0.1, 0.4, 0.8],
    capacity: 64,
    output: {
      normals: view('float32x3', rows),
      normalScales: view('float32', rows),
      normalVariances: view('float32', rows),
      status: view('uint32', rows)
    }
  };
  return {graph, props, view};
}

it('validates scale, capacity, support, view and coordinate limits at construction', () => {
  const {props, view} = makeDeclaration();
  for (const radii of [
    [],
    [0],
    [-1],
    [NaN],
    [Infinity],
    [1e-30],
    [1e30],
    [0.8, 0.4],
    [0.4, 0.4],
    [0.4, 0.4 + 1e-10],
    Array.from({length: 33}, (_, index) => index + 1)
  ]) {
    expect(() => new GPUPointCloudNormalScale({...props, radii})).toThrow(
      /^gpu-pointcloud-normal-scale radii/
    );
  }
  for (const capacity of [0, 2, 65, 3.5]) {
    expect(() => new GPUPointCloudNormalScale({...props, capacity})).toThrow(/capacity/);
  }
  for (const minimumSupport of [2, 65, 3.5]) {
    expect(() => getGPUPointCloudNormalScaleParameterValues({minimumSupport})).toThrow(
      /minimumSupport/
    );
  }
  expect(
    () =>
      new GPUPointCloudNormalScale({
        ...props,
        output: {...props.output, normals: view('float32x3', 3)}
      })
  ).toThrow(/normals/);
  expect(() => getGPUPointCloudNormalScaleParameterValues({viewpoint: [Infinity, 0, 0]})).toThrow(
    /viewpoint/
  );
  expect(
    () =>
      new GPUPointCloudNormalScale({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/longitude-latitude/);
  const large = makeDeclaration(65536, 65536);
  expect(() => new GPUPointCloudNormalScale(large.props)).toThrow(/pass grid/);
});

it('rejects non-array and nonnumeric radii before adding resources to the graph', () => {
  const {graph, props} = makeDeclaration();
  try {
    const addWithRadii = (radii: unknown) =>
      graph.add(
        new GPUPointCloudNormalScale({
          ...props,
          radii: radii as GPUPointCloudNormalScaleProps['radii']
        })
      );
    expect(() => addWithRadii('12')).toThrow(/^gpu-pointcloud-normal-scale radii must be an array/);
    expect(() => addWithRadii([1, '2'])).toThrow(
      /^gpu-pointcloud-normal-scale radii\[1\] must be a finite number/
    );
    expect(() => addWithRadii(new Array(2))).toThrow(
      /^gpu-pointcloud-normal-scale radii\[0\] must be a finite number/
    );
    expect(() => addWithRadii([1, 2])).not.toThrow();
  } finally {
    graph.device.destroy();
  }
});

it('checks the radii count before reading entries and snapshots each valid entry once', () => {
  const {graph, props} = makeDeclaration();
  try {
    let reads = 0;
    const radii = Array.from({length: 33}, (_, index) => index + 1);
    Object.defineProperty(radii, 0, {get: () => (++reads === 1 ? 1 : NaN)});
    expect(() => new GPUPointCloudNormalScale({...props, radii})).toThrow(
      /^gpu-pointcloud-normal-scale radii.length/
    );
    expect(reads).toBe(0);

    radii.length = 2;
    const contributor = new GPUPointCloudNormalScale({...props, radii});
    expect(contributor.props.radii).toEqual([1, 2]);
    expect(() => graph.add(contributor)).not.toThrow();
    expect(reads).toBe(1);
  } finally {
    graph.device.destroy();
  }
});

it('passes captured grid tuple values to the child without invoking a caller iterator', () => {
  const {graph, props} = makeDeclaration();
  try {
    class GridTuple extends Array<number> {
      override [Symbol.iterator](): ArrayIterator<number> {
        throw new Error('grid tuple iterator called');
      }
    }
    const dimensions = new GridTuple(1, 1, 1) as unknown as readonly [number, number, number];
    const grid = {origin: [0, 0, 0] as const, cellSize: 1, dimensions};
    const contributor = new GPUPointCloudNormalScale({...props, grid});
    expect(contributor.props.grid?.dimensions).toEqual([1, 1, 1]);
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    graph.device.destroy();
  }
});

it('checks the widest dispatch before allocating scratch, including for identity queries', () => {
  for (const useQueryRows of [false, true]) {
    const {graph, props} = makeDeclaration(4, 4);
    try {
      const contributor = new GPUPointCloudNormalScale({
        ...props,
        queryRows: useQueryRows ? props.queryRows : undefined
      });
      graph.device.limits.maxStorageBuffersPerShaderStage = 7;
      expect(() => graph.add(contributor)).toThrow(
        /^gpu-pointcloud-normal-scale storage binding count must be at most 7/
      );
      graph.device.limits.maxStorageBuffersPerShaderStage = 8;
      expect(() => graph.add(contributor)).not.toThrow();
    } finally {
      graph.device.destroy();
    }
  }
});

it('audits shaders and bounds command counts at 32 scales, with and without an index', () => {
  for (const indexed of [false, true]) {
    const {graph, props} = makeDeclaration();
    const contributor = new GPUPointCloudNormalScale({
      ...props,
      radii: Array.from({length: 32}, (_, index) => 0.1 + index * 0.1),
      ...(indexed
        ? {grid: {origin: [-4, -4, -4] as const, cellSize: 1, dimensions: [8, 8, 8] as const}}
        : {})
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    for (const {id: identifier, source, constants} of getParsedKernelSources(nodes)
      .configurations) {
      expect(auditWGSLModule(source, constants), identifier).toEqual([]);
    }
  }
});

it('checks row-proportional scratch against the device before building kernels', () => {
  const {graph, props} = makeDeclaration(1000000, 1);
  graph.device.limits.maxStorageBufferBindingSize = 128 * 1024 * 1024;
  expect(() => new GPUPointCloudNormalScale(props).getCommandNodes(graph)).toThrow(
    /rows x capacity scratch/
  );
});

it('accepts an empty query selection and emits no kernels', () => {
  const {graph, props} = makeDeclaration(0);
  expect(new GPUPointCloudNormalScale(props).getCommandNodes(graph)).toEqual([]);
});

it('keeps integer norm refinement in both shader assembly routes', () => {
  const fullModule = preprocess(fp64arithmetic.source ?? '', {
    defines: {LUMA_FP64_INTEGER_ARITHMETIC: true}
  });
  const functions = /^fn (\w+)\([\s\S]*?^}/gm;
  const originalBodies = new Map(
    Array.from(fullModule.matchAll(functions), ([body, name]) => [name, body])
  );
  for (const explicitQueries of [false, true]) {
    const {graph, props} = makeDeclaration(4, 4);
    try {
      const nodes = new GPUPointCloudNormalScale({
        ...props,
        queryRows: explicitQueries ? props.queryRows : undefined
      }).getCommandNodes(graph);
      const sources = getParsedKernelSources(nodes).configurations.map(kernel => kernel.source);
      const support = sources.filter(source => source.includes('fn writeScaleCounts'));
      const neighborhoods = sources.filter(source =>
        source.includes('fn pointCloudNeighborBefore')
      );
      expect(support.length).toBeGreaterThan(0);
      expect(neighborhoods.length).toBeGreaterThan(0);
      for (const source of support) {
        expect(source.match(/var<storage,/g)).toHaveLength(explicitQueries ? 8 : 7);
      }
      for (const source of [...support, ...neighborhoods]) {
        expect(source).not.toContain('var<uniform> fp64arithmetic');
        const retained = Array.from(source.matchAll(functions)).filter(([, name]) =>
          originalBodies.has(name)
        );
        expect(retained).toHaveLength(29);
        for (const [body, name] of retained) {
          expect(body, name).toBe(originalBodies.get(name));
        }
        for (const name of [
          'fp64_decode_f32_bits',
          'fp64_two_prod_integer',
          'sum_fp64',
          'sub_fp64',
          'mul_fp64',
          'comparePointCloudNorms'
        ]) {
          expect(source.match(new RegExp(`\\bfn ${name}\\(`, 'g'))).toHaveLength(1);
        }
        expect(source).not.toMatch(/\bfn (?:sqrt_fp64|div_fp64|sub_fp64u32_to_f32)\(/);
      }
    } finally {
      graph.device.destroy();
    }
  }
});

it('packs mutable eligibility/orientation settings and rejects parameter shape and aliases', () => {
  expect(Array.from(getGPUPointCloudNormalScaleParameterValues())).toEqual([3, 0, 0, 0, 0]);
  expect(
    Array.from(
      getGPUPointCloudNormalScaleParameterValues({minimumSupport: 6, viewpoint: [1, 2, 3]})
    )
  ).toEqual([6, 1, 2, 3, 1]);
  const {props, view} = makeDeclaration();
  expect(() => new GPUPointCloudNormalScale({...props, parameters: view('float32', 4)})).toThrow(
    /parameters/
  );
  expect(
    () =>
      new GPUPointCloudNormalScale({
        ...props,
        output: {...props.output, normalVariances: props.output.normalScales}
      })
  ).toThrow(
    /^gpu-pointcloud-normal-scale normalScales and normalVariances logical byte ranges must not overlap$/
  );
});

it('bounds the published index allowance at the storage-limited position count', () => {
  const {graph, props} = makeDeclaration(1, Math.floor((128 * 1024 * 1024) / 12));
  const contributor = new GPUPointCloudNormalScale({
    ...props,
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]}
  });
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});
