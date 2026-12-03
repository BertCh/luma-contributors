// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPURasterWaveletTransform} from '../../../src/raster-analysis/wavelet-transform/index';
import {
  GPURasterTemporalWaveletTransform,
  type GPURasterTemporalWaveletTransformProps
} from '../../../src/raster-analysis/wavelet-transform/temporal/index';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
import {liftTemporalWaveletOnCPU} from './temporal-wavelet-transform-reference';

function createFixture(width = 3, height = 2, frameCount = 5) {
  const {graph, grid, view} = createRasterContributorFixture(width, height);
  const values = (name: string, length = width * height * frameCount) =>
    createTransientView(graph, name, 'sint32', length);
  const props = {
    grid,
    frameCount,
    direction: 'forward',
    input: values('samples'),
    output: {
      values: values('coefficients'),
      status: {complete: view('uint32', 1), overflow: view('uint32', 1)}
    }
  } satisfies GPURasterTemporalWaveletTransformProps;
  return {graph, props, view, values};
}

it('checks odd, even and singleton endpoints against hand-derived temporal words', () => {
  // Two independent cells. The first has details [-3, -7] and updates [-1, -2, -3].
  // The second is a linear ramp, so its two details are zero.
  const odd = [3, 8, -1, 5, 2, 2, -4, -1, 5, -4];
  const oddCoefficients = [2, 8, 0, 2, 2, -4, -3, 0, -7, 0];
  expect(liftTemporalWaveletOnCPU(odd, 5, 'forward')).toEqual(oddCoefficients);
  expect(liftTemporalWaveletOnCPU(oddCoefficients, 5, 'inverse')).toEqual(odd);

  // Only the last odd frame sees a reflected even neighbor and has nonzero detail, 8 - 5.
  const even = [-7, -4, -1, 2, 5, 8];
  const evenCoefficients = [-7, -1, 6, 0, 0, 3];
  expect(liftTemporalWaveletOnCPU(even, 6, 'forward')).toEqual(evenCoefficients);
  expect(liftTemporalWaveletOnCPU(evenCoefficients, 6, 'inverse')).toEqual(even);
  expect(liftTemporalWaveletOnCPU([3, -2], 2, 'forward')).toEqual([1, -5]);
  expect(liftTemporalWaveletOnCPU([1, -5], 2, 'inverse')).toEqual([3, -2]);

  const singleton = [-2147483648, 2147483647, -7];
  expect(liftTemporalWaveletOnCPU(singleton, 1, 'forward')).toEqual(singleton);
  expect(liftTemporalWaveletOnCPU(singleton, 1, 'inverse')).toEqual(singleton);
});

it('accepts one packed view spanning three 2 by 2 frames', () => {
  const {graph, props} = createFixture(2, 2, 3);
  try {
    const contributor = new GPURasterTemporalWaveletTransform(props);
    expect(contributor.layout).toMatchObject({frameStride: 4, lowFrameCount: 2, length: 12});
    const lifting = contributor.getCommandNodes(graph)[1];
    expect(
      lifting.resources?.some(resource => 'buffer' in resource && resource.buffer === props.input)
    ).toBe(true);
  } finally {
    graph.device.destroy();
  }
});

it('refuses malformed sequences, packed views, lengths, certificates and aliases at construction', () => {
  const {graph, props, view, values} = createFixture();
  const {output} = props;
  const reject = (override: object, reason: string) => {
    expect(() => new GPURasterTemporalWaveletTransform({...props, ...override})).toThrow(
      `raster-temporal-wavelet-transform ${reason}`
    );
  };
  try {
    expect(() => new GPURasterTemporalWaveletTransform(null as never)).toThrow(
      /^raster-temporal-wavelet-transform props must be a temporal wavelet transform configuration object/
    );
    reject({direction: 'backward'}, 'direction must be forward or inverse');
    reject({grid: null}, 'grid must be a raster metadata object');
    reject({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers');
    reject(
      {grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}},
      'grid.affine must be invertible with a finite, nonzero determinant'
    );
    for (const frameCount of [undefined, 0, -1, 1.5, NaN, 715827883]) {
      reject({frameCount}, 'frameCount must be an integer in [1, 715827882]');
    }
    reject({input: null}, 'input must be one packed view');
    reject(
      {input: {id: 'band', format: 'sint32', storage: {kind: 'buffer', values: props.input}}},
      'input must be a graph data view'
    );
    const oneFrame = values('one-frame', 6);
    const wrongFormat = view('uint32', 30);
    for (const [inputValues, reason] of [
      [oneFrame, 'input must have 30 rows'],
      [wrongFormat, 'input must be packed, uint32-aligned sint32']
    ] as const) {
      reject({input: inputValues}, reason);
    }
    reject({output: null}, 'output must be an object with values and status');
    reject({output: {...output, values: oneFrame}}, 'output.values must have 30 rows');
    reject(
      {output: {...output, values: wrongFormat}},
      'output.values must be packed, uint32-aligned sint32'
    );
    reject({output: {values: output.values}}, 'output.status must supply complete and overflow');
    reject(
      {output: {...output, status: {...output.status, validity: view('uint32', 1)}}},
      'output.status.validity is unsupported'
    );
    reject(
      {output: {...output, status: {complete: output.status.complete}}},
      'output.status.overflow must be one packed view'
    );
    reject(
      {inputStatus: {...output.status, overflow: view('float32', 1)}},
      'inputStatus.overflow must be packed, uint32-aligned uint32'
    );
    reject(
      {inputStatus: {...output.status, complete: view('uint32', 2)}},
      'inputStatus.complete must have 1 rows'
    );
    reject(
      {output: {...output, values: props.input}},
      'outputs must not share buffers with inputs: output.values conflicts with input'
    );
    reject(
      {output: {...output, status: {...output.status, overflow: output.status.complete}}},
      'output.status.complete chunk 0 and output.status.overflow chunk 0 logical byte ranges must not overlap'
    );
  } finally {
    graph.device.destroy();
  }
});

it('accepts cross-realm status records and still rejects genuine extra fields', () => {
  const {graph, props, values, view} = createFixture();
  try {
    const outputScope = {...props.output.status};
    const inputScope = {complete: view('uint32', 1), overflow: view('uint32', 1)};
    const outputStatus = runInNewContext('({complete, overflow})', {...outputScope});
    const inputStatus = runInNewContext('({complete, overflow})', inputScope);
    const inheritedExtraStatus = runInNewContext(
      'Object.assign(Object.create({validity: 1}), {complete, overflow})',
      {...outputScope}
    );
    const ownExtraStatus = runInNewContext('({complete, overflow, toString: 1})', {...outputScope});
    const createTemporal = (status: typeof props.output.status) =>
      new GPURasterTemporalWaveletTransform({
        ...props,
        inputStatus,
        output: {...props.output, status}
      });
    const spatialInput = values('spatial-input', 6);
    const spatialOutput = values('spatial-output', 6);
    const createSpatial = (status: typeof props.output.status) =>
      new GPURasterWaveletTransform({
        grid: props.grid,
        direction: 'forward',
        levelCount: 1,
        input: {id: 'spatial', format: 'sint32', storage: {kind: 'buffer', values: spatialInput}},
        inputStatus,
        output: {values: spatialOutput, status}
      });
    for (const create of [createTemporal, createSpatial]) {
      expect(() => create(outputStatus)).not.toThrow();
      expect(() => create(inheritedExtraStatus)).toThrow('output.status.validity is unsupported');
      expect(() => create(ownExtraStatus)).toThrow('output.status.toString is unsupported');
    }
  } finally {
    graph.device.destroy();
  }
});

it('counts the storage binding prefix in the uint32 addressing limit', () => {
  const {graph, props, values} = createFixture();
  try {
    // Only graph handles are declared in this Node fixture. No backing buffer is allocated.
    const frameCount = 4294967295;
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxBufferSize: 20 * 1024 ** 3}
    });
    const input = values('large-input', frameCount);
    const output = values('large-output', frameCount);
    const offsetInput = graph.createDataView(values('offset-input', frameCount + 1).buffer, {
      format: 'sint32',
      byteOffset: Int32Array.BYTES_PER_ELEMENT,
      length: frameCount
    });
    const offsetOutput = graph.createDataView(values('offset-output', frameCount + 1).buffer, {
      format: 'sint32',
      byteOffset: Int32Array.BYTES_PER_ELEMENT,
      length: frameCount
    });
    const settings = {...props, grid: {...props.grid, width: 1, height: 1}, frameCount};
    const create = (inputValues = input, outputValues = output) =>
      new GPURasterTemporalWaveletTransform({
        ...settings,
        input: inputValues,
        output: {...props.output, values: outputValues}
      });
    expect(create().layout.length).toBe(frameCount);
    expect(() => create(offsetInput)).toThrow(
      'raster-temporal-wavelet-transform input aligned binding word count must be at most 4294967295'
    );
    expect(() => create(input, offsetOutput)).toThrow(
      'raster-temporal-wavelet-transform output.values aligned binding word count must be at most 4294967295'
    );
  } finally {
    graph.device.destroy();
  }
});

it('snapshots spatial metadata and ports and declares one bounded time pass', () => {
  const {graph, props, view} = createFixture();
  try {
    const affine = [2, 1, -14, 0.5, -3, 12] as [number, number, number, number, number, number];
    const grid = {...props.grid, affine};
    const settings = {...props, grid};
    const outputComplete = props.output.status.complete;
    const contributor = new GPURasterTemporalWaveletTransform(settings);
    settings.frameCount = 2;
    grid.width = 1;
    affine[0] = 10;
    props.output.status.complete = view('uint32', 2);
    expect(contributor.grid).toMatchObject({
      width: 3,
      height: 2,
      affine: [2, 1, -14, 0.5, -3, 12]
    });
    expect(contributor.layout).toEqual({
      rowStride: 3,
      frameStride: 6,
      frameCount: 5,
      lowFrameCount: 3,
      length: 30
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'raster-temporal-wavelet-transform-clear-overflow',
      'raster-temporal-wavelet-transform-lift-time',
      'raster-temporal-wavelet-transform-publish-status'
    ]);
    expect(nodes[1].workload).toMatchObject({
      operation: 'GPURasterTemporalWaveletTransform',
      maximumInvocationCount: 18
    });
    expect(
      nodes[2].resources?.some(resource => 'buffer' in resource && resource.buffer === outputComplete)
    ).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    for (const {id, source} of kernels) {
      expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
    }
    const liftingKernel = kernels.find(kernel => kernel.id.endsWith('-lift-time'));
    expect(liftingKernel?.constants).toMatchObject({
      AXIS_LENGTH: 5,
      PAIR_GRID_WIDTH: 6,
      ROW_STRIDE: 6,
      VERTICAL: 1
    });
    expect(liftingKernel?.source).toContain('atomicOr');
    expect(liftingKernel?.source).not.toMatch(/\b(?:for|while|loop|workgroupBarrier|f32)\b/);
  } finally {
    graph.device.destroy();
  }
});

it('preflights sequence and status binding limits before declaring the overflow transient', () => {
  const {graph, props, view} = createFixture();
  try {
    const contributor = new GPURasterTemporalWaveletTransform({
      ...props,
      inputStatus: {complete: view('uint32', 1), overflow: view('uint32', 1)}
    });
    const limits = graph.device.limits;
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    Object.defineProperty(graph.device, 'limits', {
      configurable: true,
      value: {...limits, maxStorageBufferBindingSize: 64}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-temporal-wavelet-transform input chunk 0.*limit 64/
    );
    Object.defineProperty(graph.device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 4}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'raster-temporal-wavelet-transform status storage bindings must be an integer in [1, 4]'
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    graph.device.destroy();
  }
});

it('preflights an impossible dispatch and retries with a power of two below a 192 lane cap', () => {
  const {graph, props} = createFixture(17, 9, 5);
  try {
    const contributor = new GPURasterTemporalWaveletTransform(props);
    const limits = {
      ...graph.device.limits,
      maxComputeInvocationsPerWorkgroup: 192,
      maxComputeWorkgroupSizeX: 192
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    Object.defineProperty(graph.device, 'limits', {
      configurable: true,
      value: {...limits, maxComputeWorkgroupsPerDimension: 1}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-temporal-wavelet-transform requires 4 workgroups, exceeding the 3D dispatch limit of 1/
    );
    expect(allocate).not.toHaveBeenCalled();

    Object.defineProperty(graph.device, 'limits', {
      value: {...limits, maxComputeWorkgroupsPerDimension: 2}
    });
    const [, lifting] = contributor.getCommandNodes(graph);
    expect(lifting.type === 'compute' ? lifting.kernel?.workgroupSize : undefined).toEqual([
      128, 1, 1
    ]);
    expect(lifting.workload).toMatchObject({
      maximumInvocationCount: 459,
      maximumWorkgroupCount: 4
    });
    expect(allocate).toHaveBeenCalledTimes(1);
  } finally {
    graph.device.destroy();
  }
});
