// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it} from 'vitest';
import {
  GPUEmbeddingMixture,
  getGPUEmbeddingMixtureParameterValues,
  type GPUEmbeddingMixtureProps
} from '../../../src/dataframe-analysis/embedding-mixture/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeEmbeddingMixtureReference,
  getOverlappingMixtureClosedForm,
  IDENTICAL_FAR_TAIL_FIXTURE,
  OVERLAPPING_MIXTURE_FIXTURE
} from './embedding-mixture-reference';

const contexts: KernelAuditContext[] = [];
afterEach(() => {
  for (const context of contexts.splice(0)) context.device.destroy();
});

function fixture(rowCount = 5, maximumIterations = 1) {
  const context = createKernelAuditContext('embedding-mixture');
  contexts.push(context);
  const props: GPUEmbeddingMixtureProps = {
    id: 'mixture-test',
    rowCount,
    dimensions: 2,
    componentCount: 2,
    maximumIterations,
    vectors: context.view('float32', rowCount * 2),
    mask: context.view('uint32', rowCount),
    initialWeights: context.view('float32', 2),
    initialMeans: context.view('float32', 4),
    initialVariance: context.view('float32', 4),
    parameters: context.view('float32', 2),
    output: {
      labels: context.view('uint32', rowCount),
      responsibilities: context.view('float32', rowCount * 2),
      weights: context.view('float32', 2),
      means: context.view('float32', 4),
      variance: context.view('float32', 4),
      logLikelihood: context.view('float32', 1),
      validity: context.view('uint32', 1),
      status: {
        invalidCount: context.view('uint32', 1),
        emptyComponentCount: context.view('uint32', 1),
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1)
      }
    }
  };
  return {context, props};
}

it.each([
  ['rowCount', 0, '1, 65536'],
  ['rowCount', 65537, '1, 65536'],
  ['dimensions', 0, '1, 128'],
  ['dimensions', 129, '1, 128'],
  ['componentCount', 0, '1, 16'],
  ['componentCount', 17, '1, 16'],
  ['maximumIterations', -1, '0, 64'],
  ['maximumIterations', 65, '0, 64'],
  ['maximumIterations', 1.5, '0, 64']
] as const)('checks %s = %d against its named cap', (name, value, range) => {
  const {props} = fixture();
  expect(() => new GPUEmbeddingMixture({...props, [name]: value})).toThrow(
    `mixture-test ${name} must be an integer in [${range}]`
  );
});

it('validates the model validity output as a separate one-row view', () => {
  const {context, props} = fixture();
  expect(
    () =>
      new GPUEmbeddingMixture({
        ...props,
        output: {...props.output, validity: context.view('uint32', 2)}
      })
  ).toThrow('mixture-test output.validity must have 1 rows');
});

it('checks the joint sweep budget before view validation', () => {
  const {props} = fixture();
  expect(
    () =>
      new GPUEmbeddingMixture({
        ...props,
        rowCount: 65536,
        dimensions: 128,
        componentCount: 3
      })
  ).toThrow(
    'mixture-test rowCount * dimensions * componentCount must be an integer in [1, 16777216]'
  );
});

it('checks the format, packed layout and exact length of every declared view', () => {
  const {context, props} = fixture();
  const {output} = props;
  const inputNames = [
    'vectors',
    'mask',
    'initialWeights',
    'initialMeans',
    'initialVariance',
    'parameters'
  ] as const;
  const outputNames = [
    'labels',
    'responsibilities',
    'weights',
    'means',
    'variance',
    'logLikelihood'
  ] as const;
  for (const name of inputNames) {
    const {format, length} = props[name]!;
    const wrongFormat = format === 'float32' ? 'uint32' : 'float32';
    expect(
      () => new GPUEmbeddingMixture({...props, [name]: context.view(format, length + 1)})
    ).toThrow(`mixture-test ${name} must have ${length} rows`);
    expect(
      () => new GPUEmbeddingMixture({...props, [name]: context.view(wrongFormat, length)})
    ).toThrow(`mixture-test ${name} must be packed, uint32-aligned ${format} GPU data`);
    if (name !== 'mask') {
      expect(() => new GPUEmbeddingMixture({...props, [name]: undefined})).toThrow(
        `mixture-test ${name} must be one packed view`
      );
    }
  }
  for (const name of outputNames) {
    const {format, length} = output[name];
    const wrongFormat = format === 'float32' ? 'uint32' : 'float32';
    expect(
      () =>
        new GPUEmbeddingMixture({
          ...props,
          output: {...output, [name]: context.view(format, length + 1)}
        })
    ).toThrow(`mixture-test output.${name} must have ${length} rows`);
    expect(
      () =>
        new GPUEmbeddingMixture({
          ...props,
          output: {...output, [name]: context.view(wrongFormat, length)}
        })
    ).toThrow(`mixture-test output.${name} must be packed, uint32-aligned ${format} GPU data`);
    expect(
      () => new GPUEmbeddingMixture({...props, output: {...output, [name]: undefined}})
    ).toThrow(`mixture-test output.${name} must be one packed view`);
  }
  for (const name of Object.keys(output.status)) {
    expect(
      () =>
        new GPUEmbeddingMixture({
          ...props,
          output: {...output, status: {...output.status, [name]: context.view('uint32', 2)}}
        })
    ).toThrow(`mixture-test output.status.${name} must have 1 rows`);
    expect(
      () =>
        new GPUEmbeddingMixture({
          ...props,
          output: {...output, status: {...output.status, [name]: context.view('float32', 1)}}
        })
    ).toThrow(`mixture-test output.status.${name} must be packed, uint32-aligned uint32 GPU data`);
    expect(
      () =>
        new GPUEmbeddingMixture({
          ...props,
          output: {...output, status: {...output.status, [name]: undefined}}
        })
    ).toThrow(`mixture-test output.status.${name} must be one packed view`);
  }
  const strided = context.graph.createDataView(context.buffer(80), {
    format: 'float32',
    length: props.vectors.length,
    byteStride: 8
  });
  expect(() => new GPUEmbeddingMixture({...props, vectors: strided})).toThrow(
    'mixture-test vectors must be packed, uint32-aligned float32 GPU data'
  );
});

it('refuses missing ports, unhandled status destinations and writable aliases', () => {
  const {context, props} = fixture();
  const {output} = props;
  expect(() => new GPUEmbeddingMixture({...props, output: null!})).toThrow(
    'mixture-test output must be a map of caller-owned graph views'
  );
  expect(() => new GPUEmbeddingMixture({...props, output: {...output, status: null!}})).toThrow(
    'mixture-test output.status must contain all five caller-owned uint32 views'
  );
  const status = {...output.status, overflow: context.view('uint32', 1)};
  expect(() => new GPUEmbeddingMixture({...props, output: {...output, status}})).toThrow(
    'mixture-test output.status.overflow has no writer'
  );
  expect(
    () =>
      new GPUEmbeddingMixture({
        ...props,
        output: {...output, status: {...output.status, converged: output.validity}}
      })
  ).toThrow(
    'mixture-test output.validity chunk 0 and output.status.converged chunk 0 ' +
      'aligned binding byte ranges must not overlap'
  );
  expect(
    () => new GPUEmbeddingMixture({...props, output: {...output, weights: props.initialWeights}})
  ).toThrow(
    'mixture-test outputs must not share buffers with inputs: output.weights conflicts with initialWeights'
  );
  expect(() => new GPUEmbeddingMixture(props).getCommandNodes(fixture().context.graph)).toThrow(
    'mixture-test views must belong to the target graph'
  );
});

it('preflights scratch limits before reserving graph resources', () => {
  const {context, props} = fixture(5, 0);
  Object.assign(context.device.limits, {maxStorageBufferBindingSize: 64});
  const contributor = new GPUEmbeddingMixture(props);
  const before = getAuditResourceCounts(context);
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    'mixture-test dispatch gate scratch needs 72 bytes in one binding (limit 64)'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('declares a complete update after a late scratch-ID collision without replacing the caller view', () => {
  const {context, props} = fixture();
  const resourceId = 'embedding-mixture-internal-next-means';
  const occupied = createTransientView(context.graph, resourceId, 'float32', 4);
  const contributor = new GPUEmbeddingMixture({...props, id: undefined});
  const before = getAuditResourceCounts(context);
  const nodes = contributor.getCommandNodes(context.graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(getAuditResourceCounts(context)).toEqual({...before, buffers: before.buffers + 9});
  const means = nodes.find(node => node.id === 'embedding-mixture-update-1-means');
  expect(means).toBeDefined();
  expect(means?.resources).toEqual(
    expect.arrayContaining([
      expect.objectContaining({
        usage: 'storage-read-write',
        buffer: expect.objectContaining({
          buffer: expect.objectContaining({id: `${resourceId}-1`})
        })
      })
    ])
  );
  expect(context.graph.createDataView(occupied.buffer, {format: 'float32', length: 4}).buffer).toBe(
    occupied.buffer
  );
});

it('packs regularization and tolerance as floats and rejects unencodable settings', () => {
  const pack = getGPUEmbeddingMixtureParameterValues;
  expect(pack()).toEqual(Float32Array.of(1e-6, 1e-4));
  expect(pack({regularization: 0.125, tolerance: 0})).toEqual(Float32Array.of(0.125, 0));
  for (const regularization of [0, 2 ** -33, 2 ** 61, NaN, Infinity]) {
    expect(() => pack({regularization})).toThrow(
      'getGPUEmbeddingMixtureParameterValues regularization must be a finite number in ['
    );
  }
  for (const tolerance of [-1, NaN, Infinity, Number.MAX_VALUE]) {
    expect(() => pack({tolerance})).toThrow(
      'getGPUEmbeddingMixtureParameterValues tolerance must be a finite number in [0, Infinity]'
    );
  }
});

it('snapshots validated shapes and getter-backed views, and gates multi-tile reductions', () => {
  const {context, props} = fixture(257, 2);
  const validity = props.output.validity;
  let currentValidity = validity;
  Object.defineProperty(props.output, 'validity', {get: () => currentValidity});
  const contributor = new GPUEmbeddingMixture(props);
  currentValidity = context.view('uint32', 2);
  props.dimensions = 17;
  props.rowCount = 5;
  props.maximumIterations = 0;
  const nodes = contributor.getCommandNodes(context.graph);
  expect(contributor.getCommandNodes(context.graph)).toBe(nodes);
  expect(contributor.props.output.validity).toBe(validity);
  expect(nodes).toHaveLength(28);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const gated = nodes.filter(node => node.condition?.source === 'gpu');
  expect(gated).toHaveLength(18);
  const initial = nodes.find(node => node.id === 'mixture-test-initial-evaluate');
  expect(initial).toBeDefined();
  const checks = nodes.filter(node => node.id.endsWith('-check'));
  expect(checks.map(node => node.id)).toEqual([
    'mixture-test-initial-check',
    'mixture-test-update-1-check',
    'mixture-test-update-2-check'
  ]);
  expect(initial?.condition).toBeUndefined();
  for (const check of checks) expect(check.condition).toBeUndefined();
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('mixture-test-update-2-evaluate')).toContain('const ROW_COUNT = 257u;');
  expect(sources.get('mixture-test-update-2-evaluate')).toContain('const DIMENSIONS = 2u;');
  expect(sources.get('mixture-test-update-2-evaluate')).toContain(
    'exp((*scores)[component] - peak.score)'
  );
  expect(sources.get('mixture-test-update-2-mean-offset-merge')).toContain('workgroupBarrier()');
  expect(sources.get('mixture-test-update-2-variance-merge')).toContain('workgroupBarrier()');
  expect(sources.get('mixture-test-publish-status')).toContain('iterationLimitReachedOut');
});

it('uses the supplied priors when identical densities share a log penalty of 2^59', () => {
  const result = computeEmbeddingMixtureReference(IDENTICAL_FAR_TAIL_FIXTURE);
  expect([...result.labels]).toEqual([1, 1]);
  expect([...result.responsibilities]).toEqual([0.25, 0.75, 0.25, 0.75]);
  expect(result.logLikelihood).toBe(-(2 ** 60));
});

it('matches the closed form after one update and evaluates the new model', () => {
  const result = computeEmbeddingMixtureReference(OVERLAPPING_MIXTURE_FIXTURE);
  const expected = getOverlappingMixtureClosedForm();
  for (const field of ['means', 'variance', 'weights', 'responsibilities'] as const) {
    expect(Array.from(result[field])).toHaveLength(expected[field].length);
    for (const [index, value] of result[field].entries()) {
      expect(value).toBeCloseTo(expected[field][index], 12);
    }
  }
  expect(result.logLikelihood).toBeCloseTo(expected.logLikelihood, 12);
  expect([...result.labels]).toEqual(expected.labels);
  expect(result.status).toEqual({
    validity: 1,
    invalidCount: 1,
    emptyComponentCount: 0,
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 1
  });
});

it('uses population variance, additive regularization and the masked source-row order', () => {
  const result = computeEmbeddingMixtureReference({
    dimensions: 1,
    vectors: [1, 99, 3],
    mask: [7, 0, 1],
    initialWeights: [0.25],
    initialMeans: [0],
    initialVariance: [1],
    maximumIterations: 1,
    regularization: 0.25,
    tolerance: 0
  });
  expect(result.means).toEqual([2]);
  expect(result.variance).toEqual([1.25]);
  expect(result.weights).toEqual([1]);
  expect([...result.labels]).toEqual([0, 0xffffffff, 0]);
  expect([...result.responsibilities]).toEqual([1, 0, 1]);
  expect(result.logLikelihood).toBeCloseTo(-Math.log(2 * Math.PI * 1.25) - 1 / 1.25, 12);
  expect(result.status.invalidCount).toBe(0);
});
