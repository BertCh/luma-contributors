// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import * as contributorValidation from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSplatCodebookQuery,
  type GPUSplatCodebookQueryProps
} from '../../../src/splat-analysis/feature-lifting/codebook-query/gpu-splat-codebook-query';
import {GPU_SPLAT_MAXIMUM_RAY_COUNT} from '../../../src/splat-analysis/operations/gpu-splat-raycast';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {gatherSplatRayCodebookReference} from './splat-ray-codebook-reference';

const QUERY_ID = 'gpu-splat-codebook-query';

function makeFixture(rayCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const words = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const output = (name: string, length: number) => ({
    scores: floats(`${name}-scores`, length),
    validity: words(`${name}-validity`, length),
    sourceIds: words(`${name}-source-ids`, length),
    status: {
      complete: words(`${name}-complete`),
      inputIncomplete: words(`${name}-input-incomplete`),
      approximation: words(`${name}-approximation`)
    }
  });
  const props = {
    rowCount: 4,
    featureCount: 2,
    codebookCount: 2,
    codebook: floats('codebook', 4),
    codes: words('codes', 2),
    query: floats('query', 2),
    sourceIds: words('ids', 4),
    rayHits: {
      hitRows: words('hit-rows', rayCount),
      rowStatus: words('ray-row-status', rayCount),
      status: {
        complete: words('raycast-complete'),
        inputIncomplete: words('raycast-input-incomplete'),
        candidateOverflow: words('raycast-candidate-overflow')
      }
    },
    output: {...output('scene', 4), rayHits: output('ray', rayCount)}
  } satisfies GPUSplatCodebookQueryProps;
  return {graph, props, words, floats};
}

it('gathers score words by Gaussian row even when source IDs repeat', () => {
  const scene = {
    scoreWords: [0x3f800000, 0x7fc00000, 0, 0xbf800000],
    validity: [1, 0, 1, 1],
    sourceIds: [40, 88, 0xffffffff, 40]
  };
  expect(gatherSplatRayCodebookReference([3, 0, 2, 0xffffffff, 1, 3, 4], scene)).toEqual({
    scoreWords: [0xbf800000, 0x3f800000, 0, 0x7fc00000, 0x7fc00000, 0xbf800000, 0x7fc00000],
    validity: [1, 1, 1, 0, 0, 1, 0],
    sourceIds: [40, 40, 0xffffffff, 0xffffffff, 88, 40, 0xffffffff]
  });
});

it('requires paired ray ports, packed selected rows and exact result lengths', () => {
  const {props, words, floats} = makeFixture();
  const {rayHits, output} = props;
  const reject = (overrides: Partial<GPUSplatCodebookQueryProps>, message: string) => {
    expect(() => new GPUSplatCodebookQuery({...props, ...overrides})).toThrow(
      `${QUERY_ID} ${message}`
    );
  };
  reject({rayHits: undefined}, 'rayHits and output.rayHits must be supplied together');
  reject(
    {output: {...output, rayHits: undefined}},
    'rayHits and output.rayHits must be supplied together'
  );
  reject({rayHits: [] as unknown as typeof rayHits}, 'rayHits must be given as an object');
  reject(
    {output: {...output, rayHits: [] as unknown as typeof output.rayHits}},
    'output.rayHits must be given as an object'
  );
  const wrongHitFormat = floats('float-hits', 3) as unknown as GraphDataView<'uint32'>;
  reject(
    {rayHits: {...rayHits, hitRows: wrongHitFormat}},
    'rayHits.hitRows must be packed, uint32-aligned uint32'
  );
  reject(
    {rayHits: {...rayHits, hitRows: words('too-many-rays', GPU_SPLAT_MAXIMUM_RAY_COUNT + 1)}},
    'rayHits.hitRows.length must be an integer in [0, 2097152]'
  );
  reject(
    {rayHits: {...rayHits, rowStatus: words('short-ray-status', 2)}},
    'rayHits.rowStatus must have 3 rows'
  );
  const result = output.rayHits;
  reject(
    {output: {...output, rayHits: {...result, scores: floats('short-rays', 2)}}},
    'output.rayHits.scores must have 3 rows'
  );
  reject(
    {output: {...output, rayHits: {...result, validity: words('short-validity', 2)}}},
    'output.rayHits.validity must have 3 rows'
  );
  reject(
    {output: {...output, rayHits: {...result, sourceIds: words('short-source-ids', 2)}}},
    'output.rayHits.sourceIds must have 3 rows'
  );
});

it('rejects dropped certificates, unwritten status views and aliased ray outputs', () => {
  const {graph, props, words} = makeFixture();
  const {rayHits, output} = props;
  const result = output.rayHits;
  const unsupportedInput = {...rayHits.status, overflow: words('input-overflow')};
  expect(
    () => new GPUSplatCodebookQuery({...props, rayHits: {...rayHits, status: unsupportedInput}})
  ).toThrow(`${QUERY_ID} rayHits.status.overflow is unsupported`);
  const missingView = {} as GraphDataView<'uint32'>;
  expect(
    () =>
      new GPUSplatCodebookQuery({
        ...props,
        rayHits: {...rayHits, status: {complete: missingView}}
      })
  ).toThrow(`${QUERY_ID} rayHits.status.complete must be one packed uint32 view`);
  for (const field of ['complete', 'inputIncomplete', 'candidateOverflow'] as const) {
    const status = {...rayHits.status, [field]: words(`oversized-${field}`, 2)};
    expect(() => new GPUSplatCodebookQuery({...props, rayHits: {...rayHits, status}})).toThrow(
      `${QUERY_ID} rayHits.status.${field} must have 1 rows`
    );
  }
  const rejectOutput = (rayOutput: typeof result, message: string) => {
    expect(
      () => new GPUSplatCodebookQuery({...props, output: {...output, rayHits: rayOutput}})
    ).toThrow(message);
  };
  const unsupportedOutput = {
    ...result.status,
    candidateOverflow: words('output-candidate-overflow')
  };
  rejectOutput(
    {...result, status: unsupportedOutput},
    `${QUERY_ID} output.rayHits.status.candidateOverflow has no writer`
  );
  for (const field of ['complete', 'inputIncomplete', 'approximation'] as const) {
    rejectOutput(
      {...result, status: {...result.status, [field]: words(`oversized-output-${field}`, 2)}},
      `${QUERY_ID} output.rayHits.status.${field} must have 1 rows`
    );
  }
  rejectOutput(
    {...result, sourceIds: rayHits.hitRows},
    'output.rayHits.sourceIds conflicts with rayHits.hitRows'
  );
  rejectOutput(
    {...result, status: {...result.status, complete: output.status.complete}},
    'output.rayHits.status.complete conflicts with output.status.complete'
  );
  rejectOutput({...result, sourceIds: result.validity}, 'output.rayHits.sourceIds chunk 0');
  const adjacent = words('adjacent-status', 2);
  const firstScalar = graph.createDataView(adjacent.buffer, {format: 'uint32', length: 1});
  const secondScalar = graph.createDataView(adjacent.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  rejectOutput(
    {...result, status: {...result.status, complete: firstScalar, approximation: secondScalar}},
    'aligned binding byte ranges must not overlap'
  );
});

it('captures ray views and declares bounded gather and producer-status kernels', () => {
  const {graph, props, words, floats} = makeFixture();
  const originalRows = props.rayHits.hitRows;
  const originalStatus = props.rayHits.status.complete;
  const originalScores = props.output.rayHits.scores;
  const contributor = new GPUSplatCodebookQuery(props);
  props.rayHits.hitRows = words('replaced-hit-rows');
  props.rayHits.status.complete = words('replaced-complete');
  props.output.rayHits.scores = floats('replaced-ray-scores', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const bindings = (name: string) =>
    nodes
      .find(node => node.id === `${QUERY_ID}-${name}`)
      ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
  expect(bindings('initialize-ray-status')).toContain(originalStatus);
  expect(bindings('check-ray-hits')).toContain(originalRows);
  expect(bindings('gather-ray-scores')).toContainEqual(
    expect.objectContaining({buffer: originalScores.buffer, format: 'uint32', length: 3})
  );
  const names = nodes.map(node => node.id);
  const scenePublication = `${QUERY_ID}-publish-status`;
  const rayInitialization = `${QUERY_ID}-initialize-ray-status`;
  expect(names).toContain(scenePublication);
  expect(names).toContain(rayInitialization);
  expect(names.indexOf(scenePublication)).toBeLessThan(names.indexOf(rayInitialization));
  expect(names).toContain(`${QUERY_ID}-gather-ray-validity`);
  expect(names).toContain(`${QUERY_ID}-gather-ray-source-ids`);
  const sources = getParsedKernelSources(nodes.slice(-6));
  expect(sources.get(`${QUERY_ID}-check-ray-hits`)).toContain('gaussianRow != 4294967295u');
  expect(sources.get(`${QUERY_ID}-initialize-ray-status`)).toContain(
    'rayComplete[rayCompleteOffset] != 1u'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('checks the shared command budget at construction for every ray configuration', () => {
  const {props} = makeFixture();
  const {props: emptyBatch} = makeFixture(0);
  const budget = vi.spyOn(contributorValidation, 'validateCommandNodeBudget');
  try {
    const sceneOnly = new GPUSplatCodebookQuery({
      ...props,
      rayHits: undefined,
      output: {...props.output, rayHits: undefined}
    });
    const empty = new GPUSplatCodebookQuery(emptyBatch);
    const nonempty = new GPUSplatCodebookQuery(props);
    expect([sceneOnly, empty, nonempty].map(query => query.estimatedCommandNodeCount)).toEqual([
      8, 10, 14
    ]);
    expect(budget.mock.calls).toEqual([
      [QUERY_ID, 8],
      [QUERY_ID, 10],
      [QUERY_ID, 14]
    ]);
  } finally {
    budget.mockRestore();
  }
});

it('checks graph ownership before lowering and publishes status for empty ray batches', () => {
  const {graph, props} = makeFixture(0);
  const contributor = new GPUSplatCodebookQuery(props);
  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(foreignGraph)).toThrow(
    `${QUERY_ID} views must belong to the target graph`
  );
  expect(
    contributor
      .getCommandNodes(graph)
      .map(node => node.id)
      .slice(-2)
  ).toEqual([`${QUERY_ID}-initialize-ray-status`, `${QUERY_ID}-publish-ray-status`]);
});
