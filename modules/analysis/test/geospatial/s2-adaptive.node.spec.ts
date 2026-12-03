// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUAdaptiveS2PredicateOperation,
  GPUAdaptiveS2PredicateFilter,
  computeAdaptiveS2PredicatesOnCPU,
  createAdaptiveS2PredicateOperations,
  type AdaptiveS2PredicateOperationProps,
  type GPUAdaptiveS2PredicateFilterProps
} from '../../src/geospatial-analysis/s2-adaptive/index';
import {classifyAdaptiveS2PredicateRows} from '../../src/geospatial-analysis/s2-adaptive/cpu-s2-predicate';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';
import {getS2CrossingFixture, getS2OrientationFixture} from './s2-adaptive-reference';

const OPERATION_PROPS: AdaptiveS2PredicateOperationProps = {
  first: 'first',
  second: 'second',
  third: 'third',
  predicate: 'orientation',
  rowCount: 3,
  band: 'band',
  output: {
    relation: 'relation',
    validity: 'validity',
    status: {
      uncertainCount: 'uncertainCount',
      invalidCount: 'invalidCount'
    }
  }
};

for (const [predicate, makeFixture] of [
  ['orientation', getS2OrientationFixture],
  ['crossing', getS2CrossingFixture]
] as const) {
  it(`resolves ${predicate} from hand-derived spherical cases, including exact degeneracies`, () => {
    const fixture = makeFixture();
    const result = computeAdaptiveS2PredicatesOnCPU(predicate, fixture.inputs);
    expect([...result.relation]).toEqual(fixture.relation);
    expect([...result.validity]).toEqual(fixture.validity);
    expect([...result.status.uncertainCount]).toEqual([fixture.uncertainCount]);
    expect([...result.status.invalidCount]).toEqual([fixture.invalidCount]);
  });
}

it('validates packed filter props and emits a single guarded invocation per row', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = {
    predicate: 'orientation' as const,
    first: createTransientView(graph, 'first', 'float32x3', 3),
    second: createTransientView(graph, 'second', 'float32x3', 3),
    third: createTransientView(graph, 'third', 'float32x3', 3),
    output: createTransientView(graph, 'band', 'sint32', 3)
  };
  try {
    const wrongLength = createTransientView(graph, 'short', 'float32x3', 1);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32x3', 3);
    const shortOutput = createTransientView(graph, 'short-output', 'sint32', 1);
    const aliasedOutput = graph.createDataView(props.first.buffer, {format: 'sint32', length: 3});
    expect(
      () =>
        new GPUAdaptiveS2PredicateFilter({
          ...props,
          first: wrongFormat as unknown as GPUAdaptiveS2PredicateFilterProps['first']
        })
    ).toThrow(/^adaptive-s2-predicate-filter first must be packed, uint32-aligned float32x3/);
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, second: wrongLength})).toThrow(
      /^adaptive-s2-predicate-filter second must have 3 rows/
    );
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, output: shortOutput})).toThrow(
      /^adaptive-s2-predicate-filter output must have 3 rows/
    );
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, output: aliasedOutput})).toThrow(
      /^adaptive-s2-predicate-filter outputs must not share buffers with inputs: output conflicts with first/
    );
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, fourth: props.first})).toThrow(
      /^adaptive-s2-predicate-filter fourth is required only for crossing/
    );
    expect(
      () =>
        new GPUAdaptiveS2PredicateFilter({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'native'}
        })
    ).toThrow(
      /^adaptive-s2-predicate-filter spatialContext.coordinateSpace must be 'longitude-latitude'/
    );

    const fourth = createTransientView(graph, 'fourth', 'float32x3', 3);
    const replacement = createTransientView(graph, 'replacement', 'float32x3', 3);
    const captured = {...props, predicate: 'crossing' as const, fourth};
    const contributor = new GPUAdaptiveS2PredicateFilter(captured);
    captured.fourth = replacement;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const fourthResource = nodes[0].resources?.[3];
    expect(fourthResource && 'buffer' in fourthResource ? fourthResource.buffer : undefined).toBe(
      fourth
    );
    const [{source}] = getGPUCommandNodeKernelSources(nodes);
    expect(source).toContain('index >= INVOCATION_COUNT');
    expect(source).toContain('index * 3u');
    expect(source).toContain('vec4i(firstSide, -secondSide, -thirdSide, fourthSide)');
    expect(source).toContain('bitcast<vec3f>');
    expect(source).not.toMatch(/\b(?:for|while|loop)\b\s*[(\{]/);
  } finally {
    device.destroy();
  }
});

it('preflights the aligned binding size of an offset fourth direction view', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const backing = createTransientView(graph, 'fourth-backing', 'uint32', 10);
    const fourth = graph.createDataView(backing.buffer, {
      format: 'float32x3',
      length: 3,
      byteOffset: 4
    });
    const contributor = new GPUAdaptiveS2PredicateFilter({
      predicate: 'crossing',
      first: createTransientView(graph, 'first', 'float32x3', 3),
      second: createTransientView(graph, 'second', 'float32x3', 3),
      third: createTransientView(graph, 'third', 'float32x3', 3),
      fourth,
      output: createTransientView(graph, 'band', 'sint32', 3)
    });
    Object.assign(device.limits, {maxStorageBufferBindingSize: 40});
    expect(contributor.getCommandNodes(graph)).toHaveLength(1);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 36});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^adaptive-s2-predicate-filter fourth chunk 0 needs 40 bytes in one binding \(limit 36\)/
    );
  } finally {
    device.destroy();
  }
});

it('refuses invalid adaptive operation sizes, choices and output aliases', () => {
  const props = OPERATION_PROPS;
  expect(() => createAdaptiveS2PredicateOperations({...props, rowCount: 0})).toThrow(
    /^adaptive-s2-predicate rowCount must be an integer in \[1, 262144\]/
  );
  expect(() =>
    createAdaptiveS2PredicateOperations({...props, predicate: 'bad' as 'orientation'})
  ).toThrow(/^adaptive-s2-predicate predicate must be 'orientation' or 'crossing'/);
  expect(() => new CPUAdaptiveS2PredicateOperation({...props, predicate: 'crossing'})).toThrow(
    /^adaptive-s2-predicate fourth is required only for crossing/
  );
  expect(() => createAdaptiveS2PredicateOperations({...props, band: 'relation'})).toThrow(
    /^adaptive-s2-predicate outputs.relation must name a graph value/
  );
  expect(
    () =>
      new CPUAdaptiveS2PredicateOperation({
        ...props,
        output: {...props.output, relation: 'second'}
      })
  ).toThrow(/^adaptive-s2-predicate outputs.relation must name a graph value/);
  const unsupportedStatus = {...props.output.status, unresolvedCount: 'unresolvedCount'};
  expect(
    () =>
      new CPUAdaptiveS2PredicateOperation({
        ...props,
        output: {...props.output, status: unsupportedStatus}
      })
  ).toThrow(/^adaptive-s2-predicate output.status.unresolvedCount has no writer/);

  for (const field of ['uncertainCount', 'invalidCount'] as const) {
    const status: Partial<typeof props.output.status> = {...props.output.status};
    delete status[field];
    const incomplete = {
      ...props,
      output: {...props.output, status: status as typeof props.output.status}
    };
    const error = `adaptive-s2-predicate outputs.${field}.value must be a non-empty graph value name`;
    expect(() => new CPUAdaptiveS2PredicateOperation(incomplete)).toThrow(error);
    expect(() => createAdaptiveS2PredicateOperations(incomplete)).toThrow(error);
  }
  expect(
    () =>
      new CPUAdaptiveS2PredicateOperation({
        ...props,
        output: {...props.output, status: {} as typeof props.output.status}
      })
  ).toThrow(
    'adaptive-s2-predicate outputs.uncertainCount.value must be a non-empty graph value name'
  );
});

it('reads coordinates only for uncertain rows and uses the supplied GPU band in the resolver', async () => {
  const first = Float32Array.of(1, 0, 0, 1, 0, 0, 1, 0, 0);
  const second = Float32Array.of(0, 1, 0, 0, 1, 0, 0, 1, 0);
  const third = Float32Array.of(0, 0, 1, 1, 0, 2 ** -23, 0, 0, 1);
  // The first and last codes intentionally disagree with what recomputation would return.
  const band = Int32Array.of(-1, 2, 3);
  const indexedReads = {first: [] as number[], second: [] as number[], third: [] as number[]};
  const observe = (column: keyof typeof indexedReads, values: Float32Array) =>
    new Proxy(values, {
      get(array, key) {
        if (typeof key === 'string' && /^[0-9]+$/.test(key)) indexedReads[column].push(Number(key));
        return Reflect.get(array, key, array);
      }
    });
  const inputs = {
    first: observe('first', first),
    second: observe('second', second),
    third: observe('third', third)
  };
  const result = classifyAdaptiveS2PredicateRows('adaptive-s2-predicate', 3, inputs, band);
  expect(indexedReads).toEqual({first: [3, 4, 5], second: [3, 4, 5], third: [3, 4, 5]});
  expect([...result.relation]).toEqual([-1, 1, 0]);

  const [, resolver] = createAdaptiveS2PredicateOperations(OPERATION_PROPS);
  const vector = (
    format: GPUCPUVector['format'],
    values: Float32Array | Int32Array
  ): GPUCPUVector => ({
    format,
    length: 3,
    chunks: [{values, length: 3}],
    pack: () => values
  });
  const resolved = await resolver.execute({
    inputs: {
      first: vector('float32x3', first),
      second: vector('float32x3', second),
      third: vector('float32x3', third),
      band: vector('sint32', band)
    }
  });
  expect(resolved).toEqual({
    relation: Int32Array.of(-1, 1, 0),
    validity: Uint32Array.of(1, 1, 0),
    uncertainCount: Uint32Array.of(1),
    invalidCount: Uint32Array.of(1)
  });
});
