// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatCodebookEncode,
  GPUSplatCodebookQuery,
  type GPUSplatCodebookEncodeProps,
  type GPUSplatCodebookQueryProps
} from '../../../src/splat-analysis/feature-lifting/codebook-query/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeCodebookCosine,
  decodeCodebookFixtureIndices,
  getCodebookFixtureIndices,
  getExactCodebookFixtureMatch,
  makeCodebookRetrievalFixture,
  rankCodebookScores,
  scoreDecodedCodebookFixture
} from './splat-codebook-reference';

function makeGraphFixture(rowCount = 3, device = createNullWebGPUDevice()) {
  const graph = new GPUCommandGraph(device);
  const words = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const status = (name: string) => ({
    complete: words(`${name}-complete`, 1),
    inputIncomplete: words(`${name}-input-incomplete`, 1),
    approximation: words(`${name}-approximation`, 1)
  });
  const shape = {
    rowCount,
    featureCount: 2,
    codebookCount: 2,
    codebook: floats('codebook', 4)
  };
  const encode = {
    ...shape,
    features: floats('features', rowCount * shape.featureCount),
    mask: words('mask', rowCount),
    validity: words('feature-validity', rowCount),
    weightSum: floats('weight', rowCount),
    inputStatus: {
      ...status('input'),
      candidateOverflow: words('input-candidate-overflow', 1),
      precisionCullCount: words('input-precision-cull-count', 1)
    },
    output: {codes: words('codes', Math.ceil(rowCount / 2)), status: status('encode')}
  } satisfies GPUSplatCodebookEncodeProps;
  const query = {
    ...shape,
    codes: encode.output.codes,
    query: floats('query', shape.featureCount),
    sourceIds: words('source-ids', rowCount),
    inputStatus: encode.output.status,
    output: {
      scores: floats('scores', rowCount),
      validity: words('scores-validity', rowCount),
      sourceIds: words('output-ids', rowCount),
      status: status('query')
    }
  } satisfies GPUSplatCodebookQueryProps;
  return {graph, encode, query, words, floats};
}

it('derives packed assignments, decoded ranks, storage and top-1 recall by hand', () => {
  const fixture = makeCodebookRetrievalFixture();
  const expectedIndices = [0, 0, 1, 2, 1, -1, -1, -1, -1, -1, 2];
  const codes = Uint32Array.of(0, 0x00020001, 0xffff0001, 0xffffffff, 0xffffffff, 0xffff0002);
  expect(getCodebookFixtureIndices(fixture)).toEqual(expectedIndices);
  expect(decodeCodebookFixtureIndices(codes, fixture.rowCount)).toEqual(expectedIndices);

  const scores = scoreDecodedCodebookFixture(fixture, expectedIndices, fixture.query);
  const expectedScores = [0.6, 0.6, 0.8, -0.6, 0.8, NaN, NaN, NaN, NaN, NaN, -0.6];
  for (const [row, expected] of expectedScores.entries()) {
    if (Number.isNaN(expected)) {
      expect(scores[row]).toBeNaN();
    } else {
      expect(scores[row]).toBeCloseTo(expected, 14);
    }
  }
  expect(rankCodebookScores(scores)).toEqual([2, 4, 0, 1, 3, 10]);

  // Baseline is an exhaustive search over the original float32 feature words with the same mask.
  const exactMatches = fixture.recallQueries.map(query =>
    getExactCodebookFixtureMatch(fixture, query)
  );
  const decodedMatches = fixture.recallQueries.map(
    query => rankCodebookScores(scoreDecodedCodebookFixture(fixture, expectedIndices, query))[0]
  );
  const exactMatchCount = exactMatches.filter((row, index) => row === decodedMatches[index]).length;
  expect(exactMatches).toEqual([1, 3]);
  expect(decodedMatches).toEqual([0, 3]);
  expect(exactMatchCount / fixture.recallQueries.length).toBe(0.5);
  expect(fixture.features.byteLength).toBe(352);
  expect(codes.byteLength).toBe(24);
  expect(codes.byteLength + fixture.codebook.byteLength).toBe(152);
});

it('checks the cosine reference on signed, scaled, zero and nonfinite vectors', () => {
  expect(computeCodebookCosine([3, 4], [-8, 6])).toBeCloseTo(0, 14);
  expect(computeCodebookCosine([3e38, 0], [-(2 ** 126), 0])).toBe(-1);
  expect(computeCodebookCosine([0, 0], [1, 2])).toBeNaN();
  expect(computeCodebookCosine([2 ** -149, 0], [1, 2])).toBeNaN();
  expect(computeCodebookCosine([0, Infinity], [1, 2])).toBeNaN();
  expect(computeCodebookCosine([1, NaN], [1, 2])).toBeNaN();
});

it('names bad source sizes, packed inputs, output views, and certificate destinations', () => {
  const {encode, words, floats} = makeGraphFixture();
  for (const [fields, message] of [
    [{rowCount: -1}, 'rowCount must be an integer in [0, 4194304]'],
    [{featureCount: 1025}, 'featureCount must be an integer in [1, 1024]'],
    [{codebookCount: 0}, 'codebookCount must be an integer in [1, 256]'],
    [{codebookCount: 257}, 'codebookCount must be an integer in [1, 256]'],
    [{codebook: words('integer-codebook', 4)}, 'codebook must be packed, uint32-aligned float32'],
    [{codebook: floats('short-codebook', 3)}, 'codebook must have 4 rows'],
    [{features: floats('short-features', 5)}, 'features must have 6 rows'],
    [{features: undefined}, 'features must be one packed float32 view'],
    [{mask: words('short-mask', 2)}, 'mask must have 3 rows'],
    [{validity: floats('float-validity', 3)}, 'validity must be packed, uint32-aligned uint32'],
    [{weightSum: floats('short-weight', 2)}, 'weightSum must have 3 rows'],
    [{inputStatus: null}, 'inputStatus must be given as an object'],
    [{inputStatus: {}}, 'inputStatus.complete must be one packed uint32 view'],
    [
      {inputStatus: {...encode.inputStatus, overflow: words('unsupported-overflow', 1)}},
      'inputStatus.overflow is unsupported'
    ],
    [
      {inputStatus: {...encode.inputStatus, precisionCullCount: words('long-cull', 2)}},
      'inputStatus.precisionCullCount must have 1 rows'
    ],
    [{output: undefined}, 'output must be given as an object'],
    [{output: {...encode.output, codes: words('short-codes', 1)}}, 'output.codes must have 2 rows'],
    [{output: {...encode.output, status: null}}, 'output.status must be given as an object'],
    [
      {output: {...encode.output, status: {...encode.output.status, complete: undefined}}},
      'output.status.complete must be one packed uint32 view'
    ],
    [
      {
        output: {
          ...encode.output,
          status: {...encode.output.status, overflow: words('overflow', 1)}
        }
      },
      'output.status.overflow has no writer'
    ]
  ] as const) {
    expect(
      () => new GPUSplatCodebookEncode({...encode, ...fields} as GPUSplatCodebookEncodeProps)
    ).toThrow(`gpu-splat-codebook-encode ${message}`);
  }
  expect(
    () =>
      new GPUSplatCodebookEncode({
        ...encode,
        id: 'bounded-encoder',
        rowCount: 4194304,
        featureCount: 1024,
        codebook: floats('wide-codebook', 2048)
      })
  ).toThrow('bounded-encoder features word count (rowCount * featureCount) must be at most');
});

it('validates query shape, exact scalar lengths, and physical output separation', () => {
  const {query, words, floats} = makeGraphFixture();
  for (const [fields, message] of [
    [{codes: words('long-codes', 3)}, 'codes must have 2 rows'],
    [{query: words('wrong-query-format', 2)}, 'query must be packed, uint32-aligned float32'],
    [{query: floats('short-query', 1)}, 'query must have 2 rows'],
    [{sourceIds: words('short-source-ids', 2)}, 'sourceIds must have 3 rows'],
    [
      {output: {...query.output, sourceIds: words('short-output-ids', 2)}},
      'output.sourceIds must have 3 rows'
    ],
    [
      {output: {...query.output, scores: words('wrong-score-type', 3)}},
      'output.scores must be packed'
    ],
    [
      {output: {...query.output, validity: words('short-validity', 2)}},
      'output.validity must have 3 rows'
    ],
    [
      {
        output: {
          ...query.output,
          status: {...query.output.status, approximation: words('long-flag', 2)}
        }
      },
      'output.status.approximation must have 1 rows'
    ],
    [
      {inputStatus: {...query.inputStatus, candidateOverflow: words('candidate-overflow', 1)}},
      'inputStatus.candidateOverflow is unsupported'
    ],
    [
      {inputStatus: {...query.inputStatus, inputIncomplete: words('long-input-incomplete', 2)}},
      'inputStatus.inputIncomplete must have 1 rows'
    ],
    [
      {inputStatus: {...query.inputStatus, inputIncomplete: 1}},
      'inputStatus.inputIncomplete must be one packed uint32 view'
    ],
    [
      {output: {...query.output, sourceIds: query.sourceIds}},
      'outputs must not share buffers with inputs: output.sourceIds conflicts with sourceIds'
    ],
    [
      {output: {...query.output, sourceIds: query.output.validity}},
      'output.validity chunk 0 and output.sourceIds chunk 0 logical byte ranges must not overlap'
    ]
  ] as const) {
    expect(
      () => new GPUSplatCodebookQuery({...query, ...fields} as GPUSplatCodebookQueryProps)
    ).toThrow(`gpu-splat-codebook-query ${message}`);
  }
  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => new GPUSplatCodebookQuery(query).getCommandNodes(foreignGraph)).toThrow(
    'gpu-splat-codebook-query views must belong to the target graph'
  );
  const smallDevice = createNullWebGPUDevice();
  Object.defineProperty(smallDevice, 'limits', {
    value: {...smallDevice.limits, maxStorageBufferBindingSize: 256}
  });
  const small = makeGraphFixture(3, smallDevice);
  expect(() => new GPUSplatCodebookEncode(small.encode).getCommandNodes(small.graph)).toThrow(
    'gpu-splat-codebook-encode similarity search scratch binding needs 267 bytes in one binding'
  );
});

it('captures both port maps and bounds the packing and direct score lookup kernels', () => {
  const {graph, encode, query, words} = makeGraphFixture();
  const originalCodes = encode.output.codes;
  const originalIds = query.output.sourceIds;
  const originalComplete = query.output.status.complete;
  const encoder = new GPUSplatCodebookEncode(encode);
  const retrieval = new GPUSplatCodebookQuery(query);
  encode.output.codes = words('later-codes', 1);
  encode.featureCount = 3;
  query.output.sourceIds = words('later-ids', 1);
  query.output.status.complete = words('later-complete', 2);
  query.rowCount = 5;

  const encodeNodes = encoder.getCommandNodes(graph);
  const queryNodes = retrieval.getCommandNodes(graph);
  expect(encodeNodes).toHaveLength(encoder.estimatedCommandNodeCount);
  expect(queryNodes).toHaveLength(retrieval.estimatedCommandNodeCount);
  const boundViews = (nodeId: string) =>
    [...encodeNodes, ...queryNodes]
      .find(node => node.id === nodeId)
      ?.resources?.map(resource => 'buffer' in resource && resource.buffer);
  expect(boundViews('gpu-splat-codebook-encode-pack-codes')).toContain(originalCodes);
  expect(boundViews('gpu-splat-codebook-query-gather-scores')).toContain(originalIds);
  expect(boundViews('gpu-splat-codebook-query-publish-status')).toContain(originalComplete);

  const sources = getParsedKernelSources([...encodeNodes, ...queryNodes]);
  expect(sources.constantsById.get('gpu-splat-codebook-encode-validate-feature')).toMatchObject({
    FEATURE_COUNT: 2
  });
  expect(sources.get('gpu-splat-codebook-encode-pack-codes')).toContain(
    'lowCode | (highCode << 16u)'
  );
  expect(sources.get('gpu-splat-codebook-query-gather-scores')).toContain(
    'codebookScoresOffset + codeIndex'
  );
  expect(sources.get('gpu-splat-codebook-query-validate-query')).toContain('0x00800000u');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('refuses a certificate getter that deletes a declared loss view', () => {
  const {encode, query} = makeGraphFixture();
  const encodeInputStatus: NonNullable<GPUSplatCodebookEncodeProps['inputStatus']> = {
    get complete() {
      delete encodeInputStatus.candidateOverflow;
      return encode.inputStatus.complete;
    },
    candidateOverflow: encode.inputStatus.candidateOverflow
  };
  expect(() => new GPUSplatCodebookEncode({...encode, inputStatus: encodeInputStatus})).toThrow(
    'gpu-splat-codebook-encode inputStatus.candidateOverflow disappeared during capture'
  );

  const queryInputStatus: NonNullable<GPUSplatCodebookQueryProps['inputStatus']> = {
    get complete() {
      delete queryInputStatus.inputIncomplete;
      return query.inputStatus.complete;
    },
    inputIncomplete: query.inputStatus.inputIncomplete
  };
  expect(() => new GPUSplatCodebookQuery({...query, inputStatus: queryInputStatus})).toThrow(
    'gpu-splat-codebook-query inputStatus.inputIncomplete disappeared during capture'
  );
});

it('refuses a certificate getter that installs an inputIncomplete view', () => {
  const {encode, query} = makeGraphFixture();
  const encodeInputStatus: NonNullable<GPUSplatCodebookEncodeProps['inputStatus']> = {
    get complete() {
      encodeInputStatus.inputIncomplete = encode.inputStatus.inputIncomplete;
      return encode.inputStatus.complete;
    }
  };
  expect(() => new GPUSplatCodebookEncode({...encode, inputStatus: encodeInputStatus})).toThrow(
    'gpu-splat-codebook-encode inputStatus.inputIncomplete changed during capture'
  );

  const queryInputStatus: NonNullable<GPUSplatCodebookQueryProps['inputStatus']> = {
    get complete() {
      queryInputStatus.inputIncomplete = query.inputStatus.inputIncomplete;
      return query.inputStatus.complete;
    }
  };
  expect(() => new GPUSplatCodebookQuery({...query, inputStatus: queryInputStatus})).toThrow(
    'gpu-splat-codebook-query inputStatus.inputIncomplete changed during capture'
  );
});

it('refuses later loss-view replacements without rereading accessor-backed fields', () => {
  const {query, words} = makeGraphFixture();
  const replacement = words('replacement-loss', 1);
  let originalReads = 0;
  let replacementReads = 0;
  const inputStatus: NonNullable<GPUSplatCodebookQueryProps['inputStatus']> = {
    complete: query.inputStatus.complete,
    get inputIncomplete() {
      originalReads++;
      return query.inputStatus.inputIncomplete;
    },
    get approximation() {
      Object.defineProperty(inputStatus, 'inputIncomplete', {
        get() {
          replacementReads++;
          return replacement;
        }
      });
      return query.inputStatus.approximation;
    }
  };
  expect(() => new GPUSplatCodebookQuery({...query, inputStatus})).toThrow(
    'gpu-splat-codebook-query inputStatus.inputIncomplete changed during capture'
  );
  expect(originalReads).toBe(1);
  expect(replacementReads).toBe(0);
});

it('accepts cross-realm status records and validates their user-defined prototypes', () => {
  const {graph, encode, query} = makeGraphFixture();
  const complete = encode.inputStatus.complete;
  const inputIncomplete = encode.inputStatus.inputIncomplete;
  const status = runInNewContext('({complete, inputIncomplete})', {
    complete,
    inputIncomplete
  }) as NonNullable<GPUSplatCodebookEncodeProps['inputStatus']>;
  const encoder = new GPUSplatCodebookEncode({...encode, inputStatus: status});
  const retrieval = new GPUSplatCodebookQuery({...query, inputStatus: status});
  for (const contributor of [encoder, retrieval]) {
    const initializer = contributor
      .getCommandNodes(graph)
      .find(node => node.id === `${contributor.id}-initialize-status`);
    const buffers = initializer?.resources?.map(
      resource => 'buffer' in resource && resource.buffer
    );
    expect(buffers).toContain(complete);
    expect(buffers).toContain(inputIncomplete);
  }

  const unsupportedStatus = runInNewContext(
    'Object.assign(Object.create({overflow: inputIncomplete}), {complete})',
    {complete, inputIncomplete}
  ) as NonNullable<GPUSplatCodebookEncodeProps['inputStatus']>;
  expect(() => new GPUSplatCodebookEncode({...encode, inputStatus: unsupportedStatus})).toThrow(
    'gpu-splat-codebook-encode inputStatus.overflow is unsupported'
  );
});

it('declares private scratch and nested search beside caller-owned buffer names', () => {
  const {graph, encode} = makeGraphFixture();
  const features = graph.createDataView(
    graph.importBuffer({id: 'scene-match-ids', byteLength: 24, usage: Buffer.STORAGE}),
    {format: 'float32', length: 6}
  );
  const codebook = graph.createDataView(
    graph.importBuffer({
      id: 'scene-cosine-query-metadata-0',
      byteLength: 16,
      usage: Buffer.STORAGE
    }),
    {format: 'float32', length: 4}
  );
  const encoder = new GPUSplatCodebookEncode({...encode, id: 'scene', features, codebook});
  const nodes = encoder.getCommandNodes(graph);
  expect(nodes).toHaveLength(encoder.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toContain('scene-internal-cosine-initialize-query-tile-0');
});

it('declares status and live table validation for an empty scene', () => {
  const {graph, encode, query} = makeGraphFixture(0);
  const encodeNodes = new GPUSplatCodebookEncode(encode).getCommandNodes(graph);
  const queryNodes = new GPUSplatCodebookQuery({
    ...query,
    output: {...query.output, sourceIds: query.output.validity}
  }).getCommandNodes(graph);
  expect(encodeNodes.map(node => node.id)).toEqual([
    'gpu-splat-codebook-encode-initialize-status',
    'gpu-splat-codebook-encode-validate-codebook',
    'gpu-splat-codebook-encode-publish-status'
  ]);
  expect(queryNodes.map(node => node.id)).toEqual([
    'gpu-splat-codebook-query-initialize-status',
    'gpu-splat-codebook-query-validate-codebook',
    'gpu-splat-codebook-query-validate-query',
    'gpu-splat-codebook-query-publish-status'
  ]);
});
