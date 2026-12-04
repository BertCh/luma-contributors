// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUBinaryExtentAgreementParameterValues,
  getGPUObjectAgreementParameterValues,
  GPUBinaryExtentAgreement,
  GPUObjectAgreement,
  GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT,
  type GPUBinaryExtentAgreementProps,
  type GPUObjectAgreementProps
} from '../../../src/gpu-spatial-analysis/object-agreement/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BINARY_AGREEMENT_LABELS,
  computeBinaryExtentOracle,
  computeObjectAgreementOracle,
  OBJECT_AGREEMENT_CASES,
  OBJECT_AGREEMENT_SCENE
} from './object-agreement-oracle';

it.each(OBJECT_AGREEMENT_CASES)('checks the independent object oracle for $name', ({
  scene,
  counts,
  overlapSum,
  quality
}) => {
  const result = computeObjectAgreementOracle(scene, scene.prediction.length, 0.5);
  expect(result.counts).toEqual(counts);
  expect(result.metrics[0]).toBeCloseTo(overlapSum, 14);
  if (Number.isNaN(quality)) {
    expect(result.metrics[1]).toBeNaN();
  } else {
    expect(result.metrics[1]).toBeCloseTo(quality, 14);
  }
});

it('checks the mixed scene and the flip in binary cell orientation', () => {
  const mixed = computeObjectAgreementOracle(OBJECT_AGREEMENT_SCENE, 6, 0.5);
  expect(mixed.counts).toEqual([3, 3, 3]);
  expect(mixed.metrics[0]).toBeCloseTo(29 / 12, 14);
  expect(mixed.metrics[1]).toBeCloseTo(29 / 72, 14);
  const {reference, prediction, weights} = BINARY_AGREEMENT_LABELS;
  // The four weighted cells for class order [9, 4] are [2, 3; 1, 7].
  expect(computeBinaryExtentOracle(reference, prediction, 9, weights)).toEqual([1 / 3, 3 / 5]);
  expect(computeBinaryExtentOracle(reference, prediction, 4, weights)).toEqual([7 / 11, 5 / 4]);
  expect(computeBinaryExtentOracle([4], [9], 9)).toEqual([0, NaN]);
  expect(computeBinaryExtentOracle([4], [4], 9)).toEqual([NaN, NaN]);
});

function createFixture(capacity = 6) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let resourceCount = 0;
  function view<Format extends 'uint32' | 'uint32x3' | 'float32' | 'float32x2' | 'float32x3'>(
    format: Format,
    length = 1
  ) {
    return createTransientView(graph, `fixture-${++resourceCount}`, format, length);
  }
  const object: GPUObjectAgreementProps = {
    reconciliation: {
      prediction: {
        matchRows: view('uint32', capacity),
        metrics: view('float32x3', capacity),
        validity: view('uint32', capacity)
      },
      summary: {counts: view('uint32x3')},
      status: {complete: view('uint32')}
    },
    parameters: view('float32'),
    output: {
      counts: view('uint32x3'),
      metrics: view('float32x2'),
      status: {complete: view('uint32')}
    }
  };
  const binary: GPUBinaryExtentAgreementProps = {
    uint32Parameters: view('uint32'),
    agreement: {confusionMatrix: view('float32', 4), status: {complete: view('uint32')}},
    output: {metrics: view('float32x2'), status: {complete: view('uint32')}}
  };
  return {graph, view, object, binary};
}

it.each([
  -0.25,
  1.25,
  NaN,
  Infinity
])('refuses threshold %s with the parameter name and range', value => {
  expect(() =>
    getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold: value})
  ).toThrow('object-agreement intersectionOverUnionThreshold must be a finite number in [0, 1]');
});

it('packs the threshold as one float32 word', () => {
  for (const value of [0, 0.53, 1]) {
    expect(getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold: value})).toEqual(
      Float32Array.of(Math.fround(value))
    );
  }
});

it('packs the event class as one uint32 word and rejects invalid indices', () => {
  for (const positiveClassIndex of [0, 1]) {
    expect(getGPUBinaryExtentAgreementParameterValues({positiveClassIndex})).toEqual(
      Uint32Array.of(positiveClassIndex)
    );
  }
  for (const positiveClassIndex of [-1, 0.5, 2, NaN]) {
    expect(() => getGPUBinaryExtentAgreementParameterValues({positiveClassIndex})).toThrow(
      'binary-extent-agreement positiveClassIndex must be an integer in [0, 1]'
    );
  }
});

it('validates each object-agreement port with the contributor ID', () => {
  const {object, view} = createFixture();
  const {reconciliation, output} = object;
  const invalid = <Key extends keyof typeof reconciliation.prediction>(
    name: Key,
    value: unknown
  ) => ({
    ...object,
    reconciliation: {
      ...reconciliation,
      prediction: {...reconciliation.prediction, [name]: value}
    }
  });
  const cases: [GPUObjectAgreementProps, string][] = [
    [{...object, reconciliation: undefined!}, 'reconciliation must supply the result ports'],
    [
      {...object, reconciliation: {...reconciliation, prediction: undefined!}},
      'reconciliation.prediction must supply the feature ports'
    ],
    [
      {...object, reconciliation: {...reconciliation, summary: undefined!}},
      'reconciliation.summary must supply the global summary'
    ],
    [
      {...object, reconciliation: {...reconciliation, status: undefined!}},
      'reconciliation.status must supply the completeness certificate'
    ],
    [
      invalid('matchRows', view('float32', 6)),
      'reconciliation.prediction.matchRows must be packed'
    ],
    [
      invalid('matchRows', view('uint32', GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT + 1)),
      'reconciliation.prediction.matchRows.length must be an integer in [0, 16384]'
    ],
    [
      invalid('metrics', view('float32x3', 5)),
      'reconciliation.prediction.metrics must have 6 rows'
    ],
    [invalid('validity', view('uint32', 5)), 'reconciliation.prediction.validity must have 6 rows'],
    [
      {...object, reconciliation: {...reconciliation, summary: {counts: view('uint32x3', 2)}}},
      'reconciliation.summary.counts must have 1 rows'
    ],
    [
      {...object, reconciliation: {...reconciliation, status: {complete: view('uint32', 2)}}},
      'reconciliation.status.complete must have 1 rows'
    ],
    [{...object, parameters: view('float32', 2)}, 'parameters must have 1 rows'],
    [{...object, output: undefined!}, 'output must supply the caller-owned result views'],
    [
      {...object, output: {...output, status: undefined!}},
      'output.status must supply the caller-owned status view'
    ],
    [
      {...object, output: {...output, counts: view('uint32x3', 2)}},
      'output.counts must have 1 rows'
    ],
    [
      {...object, output: {...output, metrics: view('float32x2', 2)}},
      'output.metrics must have 1 rows'
    ],
    [
      {...object, output: {...output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {...object, output: {...output, counts: reconciliation.summary.counts}},
      'outputs must not share buffers with inputs'
    ],
    [
      {
        ...object,
        output: {
          ...output,
          status: {
            complete: output.status.complete,
            overflow: view('uint32')
          } as GPUObjectAgreementProps['output']['status']
        }
      },
      'output.status.overflow has no writer'
    ]
  ];
  for (const [props, message] of cases) {
    expect(() => new GPUObjectAgreement(props)).toThrow(`object-agreement ${message}`);
  }
});

it('validates the binary orientation, certificate, layout and output separation', () => {
  const {binary, view, graph} = createFixture();
  const {agreement, output} = binary;
  const alias = graph.createDataView(output.metrics.buffer, {format: 'uint32', length: 1});
  const cases: [GPUBinaryExtentAgreementProps, string][] = [
    [{...binary, uint32Parameters: view('uint32', 2)}, 'uint32Parameters must have 1 rows'],
    [{...binary, agreement: undefined!}, 'agreement must supply the binary confusion table'],
    [
      {...binary, agreement: {...agreement, status: undefined!}},
      'agreement.status must supply the completeness certificate'
    ],
    [
      {...binary, agreement: {...agreement, confusionMatrix: view('float32', 9)}},
      'agreement.confusionMatrix must have 4 rows'
    ],
    [
      {...binary, agreement: {...agreement, status: {complete: view('uint32', 2)}}},
      'agreement.status.complete must have 1 rows'
    ],
    [{...binary, output: undefined!}, 'output must supply the caller-owned result views'],
    [
      {...binary, output: {...output, status: undefined!}},
      'output.status must supply the caller-owned status view'
    ],
    [
      {...binary, output: {...output, metrics: view('float32x2', 2)}},
      'output.metrics must have 1 rows'
    ],
    [
      {...binary, output: {...output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [{...binary, output: {...output, status: {complete: alias}}}, 'aligned binding'],
    [
      {...binary, output: {...output, status: {complete: agreement.status.complete}}},
      'outputs must not share buffers with inputs'
    ],
    [
      {...binary, output: {...output, status: {complete: binary.uint32Parameters}}},
      'outputs must not share buffers with inputs'
    ],
    [
      {
        ...binary,
        output: {
          ...output,
          status: {
            complete: output.status.complete,
            invalidCount: view('uint32')
          } as GPUBinaryExtentAgreementProps['output']['status']
        }
      },
      'output.status.invalidCount has no writer'
    ]
  ];
  for (const [props, message] of cases) {
    const construct = () => new GPUBinaryExtentAgreement(props);
    expect(construct).toThrow(/^binary-extent-agreement /);
    expect(construct).toThrow(message);
  }
});

it.each([0, 6, 260])('keeps snapshots and bounds the command graph at capacity %i', capacity => {
  const {object, view, graph} = createFixture(capacity);
  const originalMatchRows = object.reconciliation.prediction.matchRows;
  const originalStatus = object.output.status.complete;
  const contributor = new GPUObjectAgreement(object);
  object.reconciliation.prediction.matchRows = view('uint32', capacity + 1);
  object.output.status.complete = view('uint32');
  expect(contributor.output.status.complete).toBe(originalStatus);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const score = sources.get('object-agreement-score-matches');
  if (capacity === 0) {
    expect(nodes).toHaveLength(1);
    expect(score).toBeUndefined();
  } else {
    expect(
      nodes[0].resources?.some(use => 'buffer' in use && use.buffer === originalMatchRows)
    ).toBe(true);
    expect(score).toContain('index * 3u + 2u');
    expect(score).toContain('intersectionOverUnion > threshold');
  }
  const publish = sources.get('object-agreement-publish');
  expect(publish).toContain('matched == verifiedCount');
  expectPublishSource(publish);
});

it('reads the binary event class from the captured GPU view and guards the lookup', () => {
  const {binary, graph, view} = createFixture();
  const originalParameters = binary.uint32Parameters;
  const contributor = new GPUBinaryExtentAgreement(binary);
  binary.uint32Parameters = view('uint32');
  const nodes = contributor.getCommandNodes(graph);
  expect(
    nodes[0].resources?.some(use => 'buffer' in use && use.buffer === originalParameters)
  ).toBe(true);
  const publish = getParsedKernelSources(nodes).get('binary-extent-agreement-publish');
  expect(publish).toContain('let positiveClassIndex = uint32Parameters[uint32ParametersOffset];');
  expect(publish).toContain('if (positiveClassIndex <= 1u');
  expectPublishSource(publish);
});

function expectPublishSource(source: string | undefined) {
  expect(source).toContain('fn getNaN() -> f32');
  expect(source).toContain('= getNaN();');
  expect(source).not.toContain('bitcast<f32>(0x7fc00000u)');
  expect(source).not.toContain('4294967296u');
  expect(source).toContain('if (index >= INVOCATION_COUNT)');
}

it('accepts end-of-buffer empty views and still checks their graph ownership', () => {
  const {graph, object, view} = createFixture(0);
  const {buffer} = view('uint32');
  const prediction = {
    matchRows: graph.createDataView(buffer, {format: 'uint32', length: 0, byteOffset: 4}),
    metrics: graph.createDataView(buffer, {format: 'float32x3', length: 0, byteOffset: 4}),
    validity: graph.createDataView(buffer, {format: 'uint32', length: 0, byteOffset: 4})
  };
  const reconciliation = {...object.reconciliation, prediction};
  expect(new GPUObjectAgreement({...object, reconciliation}).getCommandNodes(graph)).toHaveLength(
    1
  );

  const foreignGraph = new GPUCommandGraph(graph.device);
  const foreignValidity = createTransientView(foreignGraph, 'foreign-validity', 'uint32', 0);
  const foreign = {...reconciliation, prediction: {...prediction, validity: foreignValidity}};
  expect(() =>
    new GPUObjectAgreement({...object, reconciliation: foreign}).getCommandNodes(graph)
  ).toThrow('object-agreement views must belong to the target graph');
});

it.each([
  'count-totals',
  'overlap-total',
  'accepted-rows',
  'verified-rows',
  'accepted-overlaps'
])('retries occupied scratch ID for %s', suffix => {
  const {graph, object} = createFixture();
  const scratchId = `survey-internal-${suffix}`;
  createTransientView(graph, scratchId, 'uint32', 1);
  const contributor = new GPUObjectAgreement({...object, id: 'survey'});
  contributor.getCommandNodes(graph);
  expect(() => createTransientView(graph, `${scratchId}-1`, 'uint32', 1)).toThrow('already in use');
});
