// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPUBayesianChangeAccumulation,
  type GPUBayesianChangeAccumulationProps
} from '../../../src/gpu-spatial-analysis/bayesian-change/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {computeBayesianChangeOracle} from './bayesian-change-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createFixture(objectCount = 2, epochCount = 3, fixtureDevice = device) {
  const graph = new GPUCommandGraph(fixtureDevice);
  let viewIndex = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${viewIndex++}`, format, length);
  const rowCount = objectCount * epochCount;
  const props = {
    epochCount,
    priors: view('float32x3', objectCount),
    likelihoods: view('float32x3', rowCount),
    mask: view('uint32', rowCount),
    output: {
      posterior: view('float32x4', rowCount),
      validity: view('uint32', rowCount),
      status: {
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  } satisfies GPUBayesianChangeAccumulationProps;
  return {graph, props, view};
}

it('normalizes exact likelihood products, separates the change classes and preserves occluded epochs', () => {
  const priors = new Float32Array([0.5, 0.25, 0.25, 0, 1, 0.5]);
  const likelihoods = new Float32Array([
    0.25,
    1,
    0.5,
    NaN,
    Infinity,
    -1,
    0.5,
    0.25,
    1,
    1,
    -0,
    1,
    1,
    1,
    0.5,
    1,
    1,
    0
  ]);
  const actual = computeBayesianChangeOracle(
    priors,
    likelihoods,
    3,
    new Uint32Array([2, 0, 1, 1, 1, 1])
  );
  // Object 0's weights are 1:2:1, then 1:1:2. Object 1 has only modification left,
  // until its last observation excludes that hypothesis too.
  expect(Array.from(actual.posterior)).toEqual([
    0.25,
    0.5,
    0.25,
    0.75,
    0.25,
    0.5,
    0.25,
    0.75,
    0.25,
    0.25,
    0.5,
    0.75,
    0,
    0,
    1,
    1,
    0,
    0,
    1,
    1,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(Array.from(actual.validity)).toEqual([1, 1, 1, 1, 1, 0]);
  expect(actual.invalidCount).toBe(1);
  expect(actual.complete).toBe(0);
});

it('excludes malformed evidence without poisoning later valid epochs and rejects empty prior support', () => {
  const result = computeBayesianChangeOracle(
    new Float32Array([1, 1, 0, 0, -0, 0]),
    new Float32Array([0, 2, 0, 0.5, 1, 1, 1, 1, 1, 1, 1, 1]),
    2
  );
  expect(Array.from(result.posterior)).toEqual([
    NaN,
    NaN,
    NaN,
    NaN,
    Math.fround(1 / 3),
    Math.fround(2 / 3),
    0,
    Math.fround(2 / 3),
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(Array.from(result.validity)).toEqual([0, 1, 0, 0]);
  expect(result.invalidCount).toBe(3);
});

it('rounds the exact ratio directly across a float32 midpoint', () => {
  const result = computeBayesianChangeOracle(
    new Float32Array([1, 2 ** -25, 33 * 2 ** -55]),
    new Float32Array([1, 1, 1]),
    1
  );
  // The unchanged ratio is just below the midpoint 1 - 2^-25. Rounding through a
  // JavaScript number would land on the midpoint and round the float32 result up to 1.
  expect(result.posterior[0]).toBe(1 - 2 ** -24);
});

it('validates counts, packed input formats and matching lengths', () => {
  const {props, view} = createFixture();
  const reject = (changes: Partial<GPUBayesianChangeAccumulationProps>, message: string) =>
    expect(() => new GPUBayesianChangeAccumulation({...props, ...changes})).toThrow(
      `bayesian-change-accumulation ${message}`
    );
  reject({epochCount: 257}, 'epochCount must be an integer in [0, 256]');
  reject({epochCount: -1}, 'epochCount must be an integer in [0, 256]');
  reject({epochCount: 0.5}, 'epochCount must be an integer in [0, 256]');
  reject(
    {epochCount: 256, priors: view('float32x3', 4097)},
    'priors.length × epochCount must be at most 1048576'
  );
  reject(
    {priors: view('float32', 2) as unknown as typeof props.priors},
    'priors must be packed, uint32-aligned float32x3 GPU data'
  );
  reject(
    {likelihoods: view('float32x4', 6) as unknown as typeof props.likelihoods},
    'likelihoods must be packed, uint32-aligned float32x3 GPU data'
  );
  reject({likelihoods: view('float32x3', 5)}, 'likelihoods must have 6 rows');
  reject({mask: view('float32', 6) as unknown as typeof props.mask}, 'mask must be packed');
  reject({mask: view('uint32', 7)}, 'mask must have 6 rows');
});

it('validates each destination and rejects unsupported writable status and aliases', () => {
  const {graph, props, view} = createFixture();
  const {output} = props;
  const reject = (changes: Partial<typeof output>, message: string) =>
    expect(
      () => new GPUBayesianChangeAccumulation({...props, output: {...output, ...changes}})
    ).toThrow(`bayesian-change-accumulation ${message}`);
  expect(
    () =>
      new GPUBayesianChangeAccumulation({
        ...props,
        output: undefined as unknown as typeof output
      })
  ).toThrow('bayesian-change-accumulation output must provide posterior, validity and status');
  reject({status: undefined as unknown as typeof output.status}, 'output.status must provide');
  reject(
    {posterior: view('float32x3', 6) as unknown as typeof output.posterior},
    'output.posterior must be packed, uint32-aligned float32x4 GPU data'
  );
  reject({posterior: view('float32x4', 7)}, 'output.posterior must have 6 rows');
  reject(
    {validity: view('float32', 6) as unknown as typeof output.validity},
    'output.validity must be packed, uint32-aligned uint32 GPU data'
  );
  reject({validity: view('uint32', 5)}, 'output.validity must have 6 rows');
  for (const name of ['invalidCount', 'complete', 'approximation'] as const) {
    reject(
      {status: {...output.status, [name]: view('uint32', 2)}},
      `output.status.${name} must have 1 rows`
    );
    const wrongFormat = view('float32', 1) as unknown as (typeof output.status)[typeof name];
    reject(
      {status: {...output.status, [name]: wrongFormat}},
      `output.status.${name} must be packed, uint32-aligned uint32 GPU data`
    );
  }
  const unsupported = {...output.status, overflow: view('uint32', 1)};
  reject({status: unsupported}, 'output.status.overflow has no writer');
  reject(
    {validity: props.mask},
    'outputs must not share buffers with inputs: output.validity conflicts with mask'
  );
  reject(
    {status: {...output.status, complete: output.status.invalidCount}},
    'output.status.invalidCount chunk 0 and output.status.complete chunk 0 logical byte ranges must not overlap'
  );
  const buffer = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 24,
    usage: Buffer.COPY_DST
  });
  reject(
    {validity: graph.createDataView(buffer, {format: 'uint32', length: 6})},
    'output.validity buffer usage must include Buffer.STORAGE'
  );
});

it('allows disjoint outputs in separate dispatches to share one aligned binding range', () => {
  const {graph, props} = createFixture(1, 1);
  const buffer = graph.createTransientBuffer({id: 'shared', byteLength: 20, usage: Buffer.STORAGE});
  const posterior = graph.createDataView(buffer, {format: 'float32x4', length: 1});
  const complete = graph.createDataView(buffer, {format: 'uint32', length: 1, byteOffset: 16});
  const output = {...props.output, posterior, status: {...props.output.status, complete}};
  const contributor = new GPUBayesianChangeAccumulation({...props, output});
  expect(() => graph.add(contributor)).not.toThrow();

  const overlapping = graph.createDataView(buffer, {format: 'uint32', length: 1, byteOffset: 12});
  expect(
    () =>
      new GPUBayesianChangeAccumulation({
        ...props,
        output: {...output, status: {...output.status, complete: overlapping}}
      })
  ).toThrow(
    'output.posterior chunk 0 and output.status.complete chunk 0 logical byte ranges must not overlap'
  );
  const statusBuffer = graph.createTransientBuffer({
    id: 'status-pair',
    byteLength: 8,
    usage: Buffer.STORAGE
  });
  const firstStatus = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
  const secondStatus = graph.createDataView(statusBuffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUBayesianChangeAccumulation({
        ...props,
        output: {
          ...output,
          status: {...output.status, invalidCount: firstStatus, complete: secondStatus}
        }
      })
  ).toThrow(
    'output.status.invalidCount chunk 0 and output.status.complete chunk 0 aligned binding byte ranges must not overlap'
  );
  expect(
    () =>
      new GPUBayesianChangeAccumulation({
        ...props,
        output: {...props.output, posterior, validity: complete}
      })
  ).toThrow(
    'output.posterior chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('rejects a foreign graph and preflights the input binding against device limits', () => {
  const {props} = createFixture();
  expect(() =>
    new GPUBayesianChangeAccumulation(props).getCommandNodes(new GPUCommandGraph(device))
  ).toThrow('bayesian-change-accumulation views must belong to the target graph');
  const limitedDevice = createNullWebGPUDevice();
  try {
    Object.defineProperty(limitedDevice.limits, 'maxStorageBufferBindingSize', {value: 64});
    const limited = createFixture(2, 3, limitedDevice);
    expect(() =>
      new GPUBayesianChangeAccumulation(limited.props).getCommandNodes(limited.graph)
    ).toThrow(
      'bayesian-change-accumulation likelihoods chunk 0 needs 72 bytes in one binding (limit 64)'
    );
  } finally {
    limitedDevice.destroy();
  }
});

it('rejects multiple writable graph handles for the same physical buffer', () => {
  const {graph, props} = createFixture();
  const buffer = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const first = graph.importBuffer(
      {id: 'first-import', byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const second = graph.importBuffer(
      {id: 'second-import', byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const output = {
      ...props.output,
      status: {
        ...props.output.status,
        invalidCount: graph.createDataView(first, {format: 'uint32', length: 1}),
        complete: graph.createDataView(second, {format: 'uint32', length: 1, byteOffset: 256})
      }
    };
    expect(() => new GPUBayesianChangeAccumulation({...props, output})).toThrow(
      'bayesian-change-accumulation output.status.complete and output.status.invalidCount must use one graph handle'
    );
  } finally {
    buffer.destroy();
  }
});

it('preflights shader storage bindings before declaring scratch and can retry the same graph', () => {
  const limitedDevice = createNullWebGPUDevice();
  try {
    const {graph, props} = createFixture(1, 2, limitedDevice);
    const id = 'retry-bayesian-change';
    const unmasked = new GPUBayesianChangeAccumulation({...props, id, mask: undefined});
    Object.defineProperty(limitedDevice.limits, 'maxStorageBuffersPerShaderStage', {value: 4});
    expect(() => graph.add(new GPUBayesianChangeAccumulation({...props, id}))).toThrow(
      `${id} storage bindings required per shader stage must be at most 4`
    );
    Object.defineProperty(limitedDevice.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
    expect(() => graph.add(unmasked)).toThrow(
      `${id} storage bindings required per shader stage must be at most 7`
    );
    Object.defineProperty(limitedDevice.limits, 'maxStorageBuffersPerShaderStage', {value: 8});
    expect(() => graph.add(unmasked)).not.toThrow();
  } finally {
    limitedDevice.destroy();
  }
});

it('snapshots bindings and declares bounded segmented prefixes on a three-level scan', () => {
  const {graph, props, view} = createFixture(21_846, 3);
  const originalComplete = props.output.status.complete;
  const replacementComplete = view('uint32', 1);
  const contributor = new GPUBayesianChangeAccumulation(props);
  props.epochCount = 2;
  props.likelihoods = view('float32x3', 0);
  props.output.status.complete = replacementComplete;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const nodeIds = nodes.map(node => node.id);
  for (const stream of ['unchanged', 'disappearance', 'modification', 'zeroCounts']) {
    const prefix = `${contributor.id}-scan-${stream}`;
    expect(nodeIds).toContain(`${prefix}-level-2-scan`);
    expect(nodeIds).toContain(`${prefix}-level-1-add-offsets`);
    expect(nodeIds).toContain(`${prefix}-level-0-add-offsets`);
  }
  const statusNode = nodes.find(node => node.id === `${contributor.id}-publish-status`);
  const writableViews = statusNode?.resources?.flatMap(resource =>
    'buffer' in resource && resource.usage === 'storage-read-write' ? [resource.buffer] : []
  );
  expect(writableViews?.some(view => view === originalComplete)).toBe(true);
  expect(writableViews?.some(view => view === replacementComplete)).toBe(false);
  const sources = [...getParsedKernelSources(nodes).values()];
  expect(sources.join('\n')).toContain('index % 3u == 0u');
  expect(sources.join('\n')).toContain('index / 3u');
  expect(sources.join('\n')).toContain('f32(cost - minimumCost)');
  expect(sources.some(source => source.includes('summarySegmentFlags'))).toBe(true);
  expect(Math.max(...sources.map(getStorageBindingCount))).toBe(8);
});

it('clears status in one command for a zero-epoch batch', () => {
  const {graph, props} = createFixture(2, 0);
  const contributor = new GPUBayesianChangeAccumulation(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(1);
  expect(contributor.estimatedCommandNodeCount).toBe(1);
  const source = [...getParsedKernelSources(nodes).values()].join('\n');
  expect(source).toContain('invalidCount[invalidCountOffset] = 0u;');
  expect(source).toContain('complete[completeOffset] = 1u;');
  expect(source).toContain('approximation[approximationOffset] = 0u;');
});
