// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUCertifiedDecisionParameterValues,
  MAXIMUM_CERTIFIED_DECISION_ROW_COUNT,
  type GPUCertifiedDecisionKind
} from '../../../src/analysis-core/certified-decision/certified-decision-parameters';
import {recheckCertifiedDecisionsOnCPU} from '../../../src/analysis-core/certified-decision/cpu-certified-decision';
import {
  GPUCertifiedDecision,
  type GPUCertifiedDecisionProps
} from '../../../src/analysis-core/certified-decision/gpu-certified-decision';
import {GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT} from '../../../src/analysis-core/contracts/spatial-context';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  DECISION_CASES,
  getEncodedGeometryReferenceDecision,
  getReferenceDecision,
  ORIENTATION_BINARY64_CANCELLATION,
  ORIENTATION_ENCODED_OVERFLOW,
  ORIENTATION_ROUNDING_REVERSAL
} from './certified-decision-oracle';
import {recheckFixtureOnCPU} from './certified-decision-test-utils';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const props: GPUCertifiedDecisionProps = {
    kind: 'threshold',
    parameters: createTransientView(graph, 'parameters', 'uint32', 12),
    output: {
      decisions: createTransientView(graph, 'decisions', 'sint32', 3),
      uncertain: {
        ids: createTransientView(graph, 'uncertain', 'uint32', 2),
        status: {
          count: scalar('count'),
          requiredCount: scalar('required-count'),
          overflow: scalar('overflow')
        }
      },
      status: {unresolvedCount: scalar('unresolved-count'), complete: scalar('complete')}
    }
  };
  return {device, graph, props};
}

it('validates compiled shape, capacity, each scalar layout, and both status schemas', ({
  onTestFinished
}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  const {output} = props;
  expect(
    () => new GPUCertifiedDecision({...props, kind: 'toString' as GPUCertifiedDecisionKind})
  ).toThrow('certified-decision kind must be orientation, incircle, or threshold');
  expect(
    () =>
      new GPUCertifiedDecision({...props, spatialContext: GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT})
  ).toThrow('certified-decision does not support longitude-latitude coordinates');
  const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 12);
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        parameters: wrongFormat as unknown as typeof props.parameters
      })
  ).toThrow('certified-decision parameters must be packed, uint32-aligned uint32 GPU data');
  const strided = graph.createDataView(props.parameters.buffer, {
    format: 'uint32',
    length: 4,
    byteStride: 8
  });
  expect(() => new GPUCertifiedDecision({...props, parameters: strided})).toThrow(
    'certified-decision parameters must be packed, uint32-aligned uint32 GPU data'
  );
  expect(() => new GPUCertifiedDecision({...props, kind: 'incircle'})).toThrow(
    'certified-decision parameters.length / 8 (incircle row count) must be an integer in [0, 4194304]'
  );
  const tooMany = createTransientView(
    graph,
    'too-many',
    'uint32',
    4 * (MAXIMUM_CERTIFIED_DECISION_ROW_COUNT + 1)
  );
  expect(() => new GPUCertifiedDecision({...props, parameters: tooMany})).toThrow(
    'certified-decision parameters.length / 4 (threshold row count) must be an integer in [0, 4194304]'
  );
  const short = createTransientView(graph, 'short', 'sint32', 2);
  expect(() => new GPUCertifiedDecision({...props, output: {...output, decisions: short}})).toThrow(
    'certified-decision output.decisions.length must be an integer in [3, 4194304]'
  );
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, decisions: wrongFormat as unknown as typeof output.decisions}
      })
  ).toThrow('certified-decision output.decisions must be packed, uint32-aligned sint32 GPU data');
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {
          ...output,
          uncertain: {
            ...output.uncertain,
            ids: wrongFormat as unknown as typeof output.uncertain.ids
          }
        }
      })
  ).toThrow(
    'certified-decision output.uncertain.ids must be packed, uint32-aligned uint32 GPU data'
  );
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, uncertain: {...output.uncertain, ids: tooMany}}
      })
  ).toThrow('certified-decision output.uncertain.ids.length must be an integer in [0, 4194304]');
  expect(
    () => new GPUCertifiedDecision({...props, output: undefined as unknown as typeof output})
  ).toThrow('certified-decision output must provide decisions, uncertain and status');
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, uncertain: undefined as unknown as typeof output.uncertain}
      })
  ).toThrow('certified-decision output.uncertain must provide ids and status');
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, status: undefined as unknown as typeof output.status}
      })
  ).toThrow('certified-decision output.status must provide unresolvedCount and complete');
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {
          ...output,
          uncertain: {
            ...output.uncertain,
            status: undefined as unknown as typeof output.uncertain.status
          }
        }
      })
  ).toThrow(
    'certified-decision output.uncertain.status must provide count, requiredCount and overflow'
  );
  const twoRows = createTransientView(graph, 'two-rows', 'uint32', 2);
  for (const key of ['count', 'requiredCount', 'overflow'] as const) {
    expect(
      () =>
        new GPUCertifiedDecision({
          ...props,
          output: {
            ...output,
            uncertain: {...output.uncertain, status: {...output.uncertain.status, [key]: twoRows}}
          }
        })
    ).toThrow(`certified-decision output.uncertain.status.${key} must have 1 rows`);
  }
  for (const key of ['unresolvedCount', 'complete'] as const) {
    expect(
      () =>
        new GPUCertifiedDecision({
          ...props,
          output: {...output, status: {...output.status, [key]: twoRows}}
        })
    ).toThrow(`certified-decision output.status.${key} must have 1 rows`);
  }
  const unsupportedStatus = {...output.status, approximation: twoRows};
  expect(
    () => new GPUCertifiedDecision({...props, output: {...output, status: unsupportedStatus}})
  ).toThrow('certified-decision output.status.approximation has no writer');
  const unsupportedCompaction = {...output.uncertain.status, candidateOverflow: twoRows};
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, uncertain: {...output.uncertain, status: unsupportedCompaction}}
      })
  ).toThrow('certified-decision output.uncertain.status.candidateOverflow has no writer');
});

it('refuses output aliasing and buffers without storage usage', ({onTestFinished}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  const {output} = props;
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, uncertain: {...output.uncertain, ids: props.parameters}}
      })
  ).toThrow(
    'certified-decision outputs must not share buffers with inputs: output.uncertain.ids conflicts with parameters'
  );
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        output: {...output, status: {...output.status, complete: output.uncertain.status.overflow}}
      })
  ).toThrow('logical byte ranges must not overlap');
  const copyOnlyBuffer = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 48,
    usage: Buffer.COPY_SRC
  });
  const copyOnly = graph.createDataView(copyOnlyBuffer, {format: 'uint32', length: 12});
  expect(() => new GPUCertifiedDecision({...props, parameters: copyOnly})).toThrow(
    'certified-decision parameters buffer usage must include Buffer.STORAGE'
  );
});

it('permits disjoint logical destinations from different dispatches to share an aligned prefix', ({
  onTestFinished
}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  const shared = graph.createTransientBuffer({id: 'shared', byteLength: 8, usage: Buffer.STORAGE});
  const decisions = graph.createDataView(shared, {format: 'sint32', length: 1});
  const complete = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 4});
  const parameters = graph.createDataView(props.parameters.buffer, {format: 'uint32', length: 4});
  const output = {...props.output, decisions, status: {...props.output.status, complete}};
  expect(() =>
    new GPUCertifiedDecision({...props, parameters, output}).getCommandNodes(graph)
  ).not.toThrow();

  const sharedFirstWord = graph.createDataView(shared, {format: 'uint32', length: 1});
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        parameters,
        output: {
          ...output,
          decisions: props.output.decisions,
          status: {...output.status, unresolvedCount: sharedFirstWord}
        }
      })
  ).toThrow('aligned binding byte ranges must not overlap');

  const emptyParameters = graph.createDataView(props.parameters.buffer, {
    format: 'uint32',
    length: 0,
    byteOffset: props.parameters.buffer.byteLength
  });
  expect(
    () =>
      new GPUCertifiedDecision({
        ...props,
        parameters: emptyParameters,
        output: {
          ...output,
          decisions: props.output.decisions,
          uncertain: {
            ...output.uncertain,
            status: {...output.uncertain.status, count: sharedFirstWord}
          }
        }
      })
  ).toThrow('aligned binding byte ranges must not overlap');
});

it('retains graph ownership checks for unbound end-of-buffer views', ({onTestFinished}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  const foreignGraph = new GPUCommandGraph(device);
  const backing = createTransientView(foreignGraph, 'foreign', 'uint32', 1);
  const ids = foreignGraph.createDataView(backing.buffer, {
    format: 'uint32',
    length: 0,
    byteOffset: 4
  });
  const producer = new GPUCertifiedDecision({
    ...props,
    output: {...props.output, uncertain: {...props.output.uncertain, ids}}
  });
  expect(() => producer.getCommandNodes(graph)).toThrow(
    'certified-decision views must belong to the target graph'
  );
});

it('snapshots topology and emits the bounded classification and status write', ({
  onTestFinished
}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  const originalStatus = props.output.uncertain.status.requiredCount;
  const contributor = new GPUCertifiedDecision(props);
  props.kind = 'incircle';
  props.output.uncertain.status.requiredCount = props.output.status.complete;
  expect(contributor.rowCount).toBe(3);
  expect(contributor.props.output.uncertain.status.requiredCount).toBe(originalStatus);
  const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
  const classify = sources.get('certified-decision-classify');
  expect(classify).toContain('parametersOffset + 4u * index');
  expect(classify).toContain('let decision = certifiedThresholdDecision(');
  expect(classify).toContain('decision == CERTIFIED_DECISION_UNCERTAIN');
  expect(sources.get('certified-decision-publish-status')).toContain(
    'complete[completeOffset] = select(0u, 1u, total == 0u)'
  );
});

it('includes the full packed scan hierarchy in its command estimate', ({onTestFinished}) => {
  const {device, graph, props} = createFixture();
  onTestFinished(() => device.destroy());
  // Declaring these transient views and nodes uses layout descriptors only.
  const rowCount = MAXIMUM_CERTIFIED_DECISION_ROW_COUNT;
  const producer = new GPUCertifiedDecision({
    ...props,
    kind: 'incircle',
    parameters: createTransientView(graph, 'maximum-parameters', 'uint32', 8 * rowCount),
    output: {
      ...props.output,
      decisions: createTransientView(graph, 'maximum-decisions', 'sint32', rowCount)
    }
  });
  expect(producer.getCommandNodes(graph).length).toBeLessThanOrEqual(
    producer.estimatedCommandNodeCount
  );
});

it('packs binary32 words without changing subview offsets, zeros or subnormal bits', () => {
  const values = Float32Array.of(99, -0, 1, 2 ** -149, 2, 99);
  const words = getGPUCertifiedDecisionParameterValues('threshold', values.subarray(1, 5));
  expect(words).toEqual(Uint32Array.of(0x80000000, 0x3f800000, 1, 0x40000000));
  values[1] = 1;
  expect(words[0]).toBe(0x3f800000);
  expect(() =>
    getGPUCertifiedDecisionParameterValues('orientation', values.subarray(1, 5))
  ).toThrow('certified-decision values.length / 6 (orientation row count) must be an integer');
  expect(() => getGPUCertifiedDecisionParameterValues('threshold', new Float64Array(4))).toThrow(
    'certified-decision values must be a Float32Array for threshold'
  );
});

it('marks inexact narrowing when the rounded orientation has the opposite sign', () => {
  const fixture = ORIENTATION_ROUNDING_REVERSAL;
  const padded = Float64Array.of(99, ...fixture.words, 99);
  const packed = getGPUCertifiedDecisionParameterValues('orientation', padded.subarray(1, 7));
  expect(packed).toEqual(
    Uint32Array.of(0, 0x3f800000, 0x3f800000, 0x7fc00000, 0x40000000, 0x7fc00000)
  );
  expect(getEncodedGeometryReferenceDecision('orientation', fixture)).toBe(1);
  expect(getReferenceDecision('orientation', fixture)).toBe(-1);
  expect(recheckFixtureOnCPU('orientation', fixture)).toBe(-1);
  expect(Array.from(padded.subarray(1, 7))).toEqual(fixture.words);
});

it('distinguishes binary32 overflow from the finite binary64 source', () => {
  const fixture = ORIENTATION_ENCODED_OVERFLOW;
  const packed = getGPUCertifiedDecisionParameterValues(
    'orientation',
    Float64Array.from(fixture.words)
  );
  expect(packed[5]).toBe(0x7fc00000);
  expect(getEncodedGeometryReferenceDecision('orientation', fixture)).toBe(2);
  expect(
    recheckFixtureOnCPU('orientation', {words: Array.from(Float32Array.from(fixture.words))})
  ).toBe(2);
  expect(getReferenceDecision('orientation', fixture)).toBe(1);
  expect(recheckFixtureOnCPU('orientation', fixture)).toBe(1);
});

it('uses exact CPU fallback when the binary64 orientation products round equal', () => {
  const fixture = ORIENTATION_BINARY64_CANCELLATION;
  const [firstX, firstY, secondX, secondY, thirdX, thirdY] = fixture.words;
  expect((secondX - firstX) * (thirdY - firstY) - (secondY - firstY) * (thirdX - firstX)).toBe(0);
  expect(getReferenceDecision('orientation', fixture)).toBe(-1);
  expect(recheckFixtureOnCPU('orientation', fixture)).toBe(-1);
});

it('matches analytic signs and the independent integer determinant for all CPU cases', () => {
  for (const kind of ['orientation', 'incircle', 'threshold'] as const) {
    for (const fixture of DECISION_CASES[kind]) {
      expect(getReferenceDecision(kind, fixture)).toBe(fixture.cpu);
      expect(recheckFixtureOnCPU(kind, fixture)).toBe(fixture.cpu);
    }
  }
});

it('rechecks only retained indices and distinguishes resolved ties, invalids, and missing IDs', () => {
  const visited: number[] = [];
  const output = recheckCertifiedDecisionsOnCPU(Uint32Array.of(1, 3, 4), 4, 8, row => {
    visited.push(row);
    return row === 1 ? 0 : row === 3 ? 2 : -1;
  });
  expect(visited).toEqual([1, 3, 4]);
  expect(output.decisions).toEqual(Int32Array.of(0, 2, -1));
  expect(output.status).toEqual({uncertainCount: 2, unresolvedCount: 2, complete: 0});
  expect(recheckCertifiedDecisionsOnCPU(Uint32Array.of(1), 1, 3, () => 0).status).toEqual({
    uncertainCount: 1,
    unresolvedCount: 0,
    complete: 1
  });
  expect(recheckCertifiedDecisionsOnCPU(new Uint32Array(0), 0, 0, () => 2).status).toEqual({
    uncertainCount: 0,
    unresolvedCount: 0,
    complete: 1
  });
  expect(() => recheckCertifiedDecisionsOnCPU(new Uint32Array(0), 0, -1, () => 2)).toThrow(
    'certified-decision rowCount must be an integer in [0, 4194304]'
  );
  expect(() => recheckCertifiedDecisionsOnCPU(Uint32Array.of(1, 2), 1, 3, () => 2)).toThrow(
    'certified-decision requiredCount must be an integer in [2, 3]'
  );
  expect(() => recheckCertifiedDecisionsOnCPU(Uint32Array.of(2, 1), 2, 3, () => 2)).toThrow(
    'certified-decision uncertainRows must be strictly increasing indices in [0, 3)'
  );
  expect(() => recheckCertifiedDecisionsOnCPU(Uint32Array.of(3), 1, 3, () => 2)).toThrow(
    'certified-decision uncertainRows must be strictly increasing indices in [0, 3)'
  );
});
