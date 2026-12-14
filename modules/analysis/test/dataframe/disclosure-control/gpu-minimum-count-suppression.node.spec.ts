// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getGPUMinimumCountSuppressionParameters,
  GPUMinimumCountSuppression,
  type GPUMinimumCountSuppressionProps
} from '../../../src/dataframe-analysis/disclosure-control/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {countAndMaskFixture, createDisclosureFixture} from './minimum-count-suppression-oracle';

function makeProps() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    byteStride = 4
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: name,
        byteLength: Math.max(1, length) * byteStride,
        usage: Buffer.STORAGE
      }),
      {format, length, byteStride}
    );
  const props: GPUMinimumCountSuppressionProps<'float32'> = {
    values: view('values', 'float32', 8),
    groupRows: view('groups', 'uint32', 18),
    personIds: view('people', 'uint32', 18),
    parameters: view('parameters', 'uint32', 1),
    mask: view('row-mask', 'uint32', 18),
    aggregateValidity: view('value-mask', 'uint32', 8),
    geometryMask: view('geometry-mask', 'uint32', 8),
    sourceStatus: {
      count: view('count', 'uint32', 1),
      complete: view('source-complete', 'uint32', 1),
      overflow: view('overflow', 'uint32', 1),
      candidateOverflow: view('candidate-overflow', 'uint32', 1),
      pairOverflow: view('pair-overflow', 'uint32', 1),
      sumOverflow: view('sum-overflow', 'uint32', 1)
    },
    output: {
      values: view('published', 'float32', 8),
      validity: view('validity', 'uint32', 8),
      rowStatus: view('row-status', 'uint32', 8),
      status: {
        complete: view('complete', 'uint32', 1),
        invalidCount: view('invalid-count', 'uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('counts people within each Arrow group and distinguishes the four publication states', () => {
  const fixture = createDisclosureFixture();
  const result = countAndMaskFixture(fixture, 2);
  expect(result.distinctCount).toEqual([1, 3, 2, 2, 2, 2, 0, 0]);
  expect(result.states).toEqual([
    'suppressed',
    'published',
    'published',
    'invalid',
    'absent',
    'invalid',
    'suppressed',
    'absent'
  ]);
  expect(result.values).toEqual([0, 3, 0, 0, 0, 0, 0, 0]);
  expect(result.complete).toBe(true);
  expect(result.invalidCount).toBe(0);
  expect(countAndMaskFixture(fixture, 3).states.slice(0, 3)).toEqual([
    'suppressed',
    'published',
    'suppressed'
  ]);
  expect(countAndMaskFixture(fixture, 4).states[1]).toBe('suppressed');
});

it('validates the packed threshold and scopes policy fields by contributor ID', () => {
  for (const threshold of [0, -1, 2.5, Infinity, 0x100000000]) {
    expect(() => getGPUMinimumCountSuppressionParameters(threshold)).toThrow(
      /^minimum-count-suppression minimumPersonCount .*1.*4294967295/
    );
  }
  expect(getGPUMinimumCountSuppressionParameters(0xffffffff).values[0]).toBe(0xffffffff);
  const settings = getGPUMinimumCountSuppressionParameters(2, 'public-flows');
  expect(Array.from(settings.values)).toEqual([2]);
  expect(settings.computationParameters).toEqual({
    'public-flows.countBasis': 'distinct-contributing-persons-per-group',
    'public-flows.minimumPersonCount': 2
  });
});

it('refuses unsupported construction layouts and aliased destinations by port name', () => {
  const {props, view} = makeProps();
  const output = props.output;
  const make = (changes: Partial<GPUMinimumCountSuppressionProps<'float32'>>) => () =>
    new GPUMinimumCountSuppression({...props, ...changes});
  expect(make({output: undefined})).toThrow(/^minimum-count-suppression output must supply/);
  expect(make({sourceStatus: null!})).toThrow(
    /^minimum-count-suppression sourceStatus must be a map/
  );
  const unsupportedValues = view('unsupported-values', 'float32x2', 8, 8);
  expect(make({values: unsupportedValues as unknown as GraphDataView<'float32'>})).toThrow(
    /^minimum-count-suppression values must be packed, uint32-aligned float32 or uint32 or uint32x2/
  );
  const oversized = 2 ** 24 + 1;
  expect(make({values: view('oversized-values', 'float32', oversized)})).toThrow(
    /^minimum-count-suppression values length must be an integer in \[0, 16777216\]/
  );
  expect(make({groupRows: view('oversized-groups', 'uint32', oversized)})).toThrow(
    /^minimum-count-suppression groupRows length must be an integer in \[0, 16777216\]/
  );
  const wrongFormat = view('incorrect', 'float32', 18) as unknown as GraphDataView<'uint32'>;
  expect(make({groupRows: wrongFormat})).toThrow(/^minimum-count-suppression groupRows .*uint32/);
  expect(make({groupRows: view('strided', 'uint32', 18, 8)})).toThrow(
    /^minimum-count-suppression groupRows .*packed/
  );
  for (const field of [
    'personIds',
    'mask',
    'aggregateValidity',
    'geometryMask',
    'parameters'
  ] as const) {
    const length = field === 'parameters' ? 2 : 3;
    expect(make({[field]: view(`short-${field}`, 'uint32', length)})).toThrow(
      new RegExp(`^minimum-count-suppression ${field} must have (1|8|18) rows`)
    );
  }
  expect(make({sourceStatus: {count: view('count-too-long', 'uint32', 2)}})).toThrow(
    /^minimum-count-suppression sourceStatus\.count must have 1 rows/
  );
  expect(make({output: {...output, status: undefined!}})).toThrow(
    /^minimum-count-suppression output\.status must supply/
  );
  expect(
    make({output: {...output, values: output.validity as unknown as GraphDataView<'float32'>}})
  ).toThrow(/^minimum-count-suppression output\.values .*float32/);
  for (const field of ['values', 'validity', 'rowStatus'] as const) {
    const short = {...output, [field]: view(`short-output-${field}`, output[field].format, 7)};
    expect(make({output: short})).toThrow(
      new RegExp(`^minimum-count-suppression output\\.${field} must have 8 rows`)
    );
  }
  expect(
    make({output: {...output, status: {...output.status, complete: output.validity}}})
  ).toThrow(/^minimum-count-suppression output\.status\.complete must have 1 rows/);
  expect(make({output: {...output, status: {...output.status, invalidCount: undefined!}}})).toThrow(
    /^minimum-count-suppression output\.status\.invalidCount must be one packed view/
  );
  const unsupportedStatus = {...output.status, requiredCount: view('unexpected', 'uint32', 1)};
  expect(make({output: {...output, status: unsupportedStatus}})).toThrow(
    /^minimum-count-suppression .*output\.status\.requiredCount/
  );
  expect(
    make({
      sourceOverflowPolicy: 'retain-exact-rows',
      sourceStatus: {
        count: props.sourceStatus?.count,
        overflow: props.sourceStatus?.overflow
      }
    })
  ).toThrow(/^minimum-count-suppression sourceOverflowPolicy retain-exact-rows requires/);
  expect(make({output: {...output, values: props.values}})).toThrow(
    /^minimum-count-suppression .*output\.values conflicts with values/
  );
  expect(make({output: {...output, validity: output.rowStatus}})).toThrow(
    /^minimum-count-suppression .*output\.(validity|rowStatus)/
  );
});

it('allows disjoint outputs across dispatches and rejects overlapping bindings within a dispatch', () => {
  const {graph, props} = makeProps();
  const words = graph.importBuffer({id: 'shared-output', byteLength: 64, usage: Buffer.STORAGE});
  const validity = graph.createDataView(words, {format: 'uint32', length: 8});
  const separateStatus = graph.createDataView(words, {format: 'uint32', length: 1, byteOffset: 32});
  const overlapStatus = graph.createDataView(words, {format: 'uint32', length: 1, byteOffset: 4});
  const sameDispatch = graph.createDataView(words, {format: 'uint32', length: 8, byteOffset: 32});
  const output = {...props.output, validity};
  expect(
    () =>
      new GPUMinimumCountSuppression({
        ...props,
        output: {...output, status: {...output.status, complete: overlapStatus}}
      })
  ).toThrow(/logical byte ranges must not overlap/);
  expect(
    () =>
      new GPUMinimumCountSuppression({
        ...props,
        output: {...output, rowStatus: sameDispatch}
      })
  ).toThrow(/aligned binding byte ranges must not overlap/);
  const contributor = new GPUMinimumCountSuppression({
    ...props,
    output: {...output, status: {...output.status, complete: separateStatus}}
  });
  expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
});

it('captures topology, bounds the emitted nodes and builds the maximum-binding shaders', () => {
  const {graph, props, view} = makeProps();
  const contributor = new GPUMinimumCountSuppression(props);
  props.values = view('replacement', 'float32', 1);
  props.output.rowStatus = view('replacement-status', 'uint32', 1);
  delete props.sourceStatus!.complete;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const shaders = getGPUCommandNodeKernelSources(nodes).filter(
    ({operation}) => operation === 'GPUMinimumCountSuppression'
  );
  const initialize = shaders.find(({id}) => id.endsWith('-initialize'))!;
  const count = shaders.find(({id}) => id.endsWith('-count-people'))!;
  const publish = shaders.find(({id}) => id.endsWith('-publish-values'))!;
  expect(initialize.constants['GROUP_COUNT']).toBe(8);
  expect(initialize.source).toContain('sourceComplete[sourceCompleteOffset] != 1u');
  expect(initialize.source).toContain('minimumPersonCount = parameters[parametersOffset]');
  expect(count.source).toContain('if (index > 0u)');
  expect(count.source).toContain('atomicAdd(&personCounts');
  expect(publish.constants['INVOCATION_COUNT']).toBe(8);
  expect(publish.source).toContain('aggregateValidity[aggregateValidityOffset + index]');
  expect(publish.source).toContain('fn isFiniteValueBits(bits: u32)');
  expect(publish.source).toContain('!isFiniteValueBits(sourceValues[inputWord])');
  for (const shader of [initialize, publish]) {
    const reflection = new WgslReflect(shader.source);
    expect(reflection.storage).toHaveLength(8);
  }
  const otherGraph = new GPUCommandGraph(graph.device);
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
    /^minimum-count-suppression views must belong to the target graph/
  );
});
