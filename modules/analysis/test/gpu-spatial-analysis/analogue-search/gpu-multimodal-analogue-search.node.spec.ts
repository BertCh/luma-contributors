// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUMultimodalAnalogueSearchParameterLength,
  getGPUMultimodalAnalogueSearchParameterValues,
  GPUMultimodalAnalogueSearch,
  type GPUMultimodalAnalogueSearchProps
} from '../../../src/gpu-spatial-analysis/analogue-search/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createCosinePrecisionCase,
  createEuclideanCase,
  createEuclideanUnderflowCase,
  createGeographicCase,
  createMultimodalCase,
  createRoundedTieCase,
  searchAnalogueReference
} from './analogue-search-reference';

function createPorts(graph: GPUCommandGraph) {
  let index = 0;
  const view = <Format extends 'float32' | 'uint32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `analogue-port-${index++}`, format, length);
  const props: GPUMultimodalAnalogueSearchProps = {
    id: 'analogue',
    values: view('float32', 15),
    blocks: [
      {columnCount: 1, metric: 'cosine'},
      {columnCount: 2, metric: 'euclidean'}
    ],
    queryIds: view('uint32', 2),
    blockMask: view('uint32', 10),
    mask: view('uint32', 5),
    regionMask: view('uint32', 10),
    positions: view('float32x2', 5),
    parameters: view('float32', 3),
    resultCapacity: 2,
    maximumPairCount: 10,
    output: {
      topIds: view('uint32', 4),
      distances: view('float32', 4),
      validity: view('uint32', 4),
      counts: view('uint32', 2),
      contributions: view('float32', 8),
      status: {complete: view('uint32', 1)}
    }
  };
  return {props, view};
}

it('validates every packed port, fixed shape, scan budget and writable status at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createPorts(graph);
    const refusal = (patch: Partial<GPUMultimodalAnalogueSearchProps>, message: RegExp) =>
      expect(() => new GPUMultimodalAnalogueSearch({...props, ...patch})).toThrow(message);
    expect(() => new GPUMultimodalAnalogueSearch(props)).not.toThrow();
    refusal({blocks: undefined as never}, /^analogue blocks must be an array/);
    refusal({blocks: []}, /^analogue blocks length must be an integer in \[1, 8\]/);
    refusal({blocks: Array(9).fill(props.blocks[0])}, /^analogue blocks length.*\[1, 8\]/);
    refusal({blocks: [null] as never}, /^analogue blocks\[0\] must be a block descriptor/);
    refusal(
      {blocks: [{columnCount: 0, metric: 'cosine'}]},
      /^analogue blocks\[0\].columnCount.*\[1, 256\]/
    );
    refusal(
      {blocks: [{columnCount: 1, metric: 'unknown'}] as never},
      /^analogue blocks\[0\].metric.*cosine.*euclidean/
    );
    refusal(
      {blocks: [{columnCount: 256, metric: 'cosine'}, ...props.blocks]},
      /^analogue total blocks columnCount must be at most 256/
    );
    refusal({values: view('uint32', 15) as never}, /^analogue values must be packed.*float32/);
    refusal({values: view('float32', 14)}, /^analogue values length.*multiple.*3/);
    refusal({values: view('float32', 3 * 65537)}, /^analogue values rowCount.*\[1, 65536\]/);
    refusal({queryIds: view('float32', 2) as never}, /^analogue queryIds must be packed.*uint32/);
    refusal({queryIds: view('uint32', 4097)}, /^analogue queryIds length.*\[1, 4096\]/);
    refusal({maximumPairCount: 0}, /^analogue maximumPairCount.*\[1, 1048576\]/);
    refusal(
      {maximumPairCount: 9},
      /^analogue values rowCount times queryIds length \(maximumPairCount\) must be at most 9/
    );
    refusal(
      {
        blocks: [{columnCount: 1, metric: 'cosine'}],
        values: view('float32', 257),
        queryIds: view('uint32', 4096),
        resultCapacity: 1,
        maximumPairCount: 1048576
      },
      /^analogue values rowCount times queryIds length \(maximumPairCount\) must be at most 1048576/
    );
    refusal(
      {
        blocks: [{columnCount: 256, metric: 'cosine'}],
        values: view('float32', 256 * 1024),
        queryIds: view('uint32', 257),
        maximumPairCount: 1024 * 257
      },
      /^analogue values rowCount times queryIds length times total columnCount must be at most 67108864/
    );
    refusal({resultCapacity: 6}, /^analogue resultCapacity.*\[1, 5\]/);
    refusal({blockMask: view('uint32', 9)}, /^analogue blockMask must have 10 rows/);
    refusal({mask: view('uint32', 4)}, /^analogue mask must have 5 rows/);
    refusal({regionMask: view('uint32', 9)}, /^analogue regionMask must have 10 rows/);
    refusal(
      {positions: view('float32', 5) as never},
      /^analogue positions must be packed.*float32x2/
    );
    refusal({positions: view('float32x2', 4)}, /^analogue positions must have 5 rows/);
    refusal({parameters: view('float32', 2)}, /^analogue parameters must have 3 rows/);
    refusal(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'rhumb'}},
      /^analogue.*longitude-latitude.*great-circle/
    );
    refusal(
      {
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          sphereRadius: 1e38
        }
      },
      /^analogue spatialContext.sphereRadius must be a finite number/
    );
    refusal({output: undefined as never}, /^analogue output must be a port map/);
    refusal(
      {output: {...props.output, status: undefined as never}},
      /^analogue output.status must declare complete/
    );
    for (const [name, replacement, length] of [
      ['topIds', view('uint32', 3), 4],
      ['distances', view('float32', 3), 4],
      ['validity', view('uint32', 3), 4],
      ['counts', view('uint32', 1), 2],
      ['contributions', view('float32', 7), 8]
    ] as const) {
      refusal(
        {output: {...props.output, [name]: replacement}},
        new RegExp(`^analogue output\\.${name} must have ${length} rows`)
      );
    }
    refusal(
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /^analogue output.status.complete must have 1 rows/
    );
    refusal(
      {
        output: {
          ...props.output,
          status: {...props.output.status, overflow: view('uint32', 1)} as never
        }
      },
      /^analogue .*output.status.overflow.*complete/
    );
    refusal(
      {output: {...props.output, counts: props.queryIds}},
      /^analogue outputs must not share buffers with inputs: output.counts conflicts with queryIds/
    );
    refusal(
      {output: {...props.output, validity: props.output.topIds}},
      /^analogue .*output.topIds.*output.validity.*must not overlap/
    );
    const shared = view('uint32', 72).buffer;
    refusal(
      {
        output: {
          ...props.output,
          topIds: graph.createDataView(shared, {format: 'uint32', length: 4}),
          contributions: graph.createDataView(shared, {
            format: 'float32',
            length: 8,
            byteOffset: 256
          })
        }
      },
      /^analogue output.contributions must not share a buffer with read-only output.topIds/
    );
  } finally {
    device.destroy();
  }
});

it('accepts logical packing across dispatches and refuses co-bound or duplicate writable imports', () => {
  const device = createNullWebGPUDevice();
  const backing = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createPorts(graph);
    const counts = importGraphBuffer(graph, 'first-count-import', backing, 'uint32', 2);
    const firstStatus = graph.createDataView(counts.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 8
    });
    const packed = {...props, output: {...props.output, counts, status: {complete: firstStatus}}};
    expect(() => new GPUMultimodalAnalogueSearch(packed).getCommandNodes(graph)).not.toThrow();

    const overlappingStatus = graph.createDataView(counts.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUMultimodalAnalogueSearch({
          ...packed,
          output: {...packed.output, status: {complete: overlappingStatus}}
        })
    ).toThrow(/analogue.*output.counts.*output.status.complete.*logical.*must not overlap/);

    const duplicate = importGraphBuffer(graph, 'second-count-import', backing, 'uint32', 1);
    const secondStatus = graph.createDataView(duplicate.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUMultimodalAnalogueSearch({
          ...packed,
          output: {...packed.output, status: {complete: secondStatus}}
        })
    ).toThrow(/analogue output.status.complete and output.counts must use one graph handle/);

    const shared = view('uint32', 8).buffer;
    expect(
      () =>
        new GPUMultimodalAnalogueSearch({
          ...props,
          output: {
            ...props.output,
            topIds: graph.createDataView(shared, {format: 'uint32', length: 4}),
            validity: graph.createDataView(shared, {format: 'uint32', length: 4, byteOffset: 16})
          }
        })
    ).toThrow(/analogue.*output.topIds.*output.validity.*aligned binding.*must not overlap/);
  } finally {
    backing.destroy();
    device.destroy();
  }
});

it('preflights optional storage bindings before a retry on the same graph and ID', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 7});
    const graph = new GPUCommandGraph(device);
    const {props} = createPorts(graph);
    expect(() => graph.add(new GPUMultimodalAnalogueSearch(props))).toThrow(
      /^analogue storage bindings per shader stage must be at most 7/
    );
    expect(() =>
      graph.add(
        new GPUMultimodalAnalogueSearch({
          ...props,
          regionMask: undefined
        })
      )
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs radius then weights, validates float32 parameters, and preserves spare destination words', () => {
  expect(getGPUMultimodalAnalogueSearchParameterLength(3)).toBe(4);
  const destination = new Float32Array([9, 9, 9, 9, 9]);
  expect(
    getGPUMultimodalAnalogueSearchParameterValues(
      {exclusionRadius: 2, weights: [3, 0, 1]},
      3,
      destination
    )
  ).toBe(destination);
  expect(Array.from(destination)).toEqual([2, 3, 0, 1, 9]);
  expect(Array.from(getGPUMultimodalAnalogueSearchParameterValues({}, 2))).toEqual([0, 1, 1]);
  expect(() => getGPUMultimodalAnalogueSearchParameterLength(0)).toThrow(
    /^GPUMultimodalAnalogueSearch blockCount/
  );
  expect(() => getGPUMultimodalAnalogueSearchParameterValues({}, 2, new Float32Array(2))).toThrow(
    /destination.*3 float32/
  );
  expect(() => getGPUMultimodalAnalogueSearchParameterValues({weights: [1]}, 2)).toThrow(
    /weights.*2 entries/
  );
  expect(() => getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: -1}, 1)).toThrow(
    /exclusionRadius.*finite/
  );
  expect(() => getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: 1e-45}, 1)).toThrow(
    /exclusionRadius.*normal float32/
  );
  for (const weight of [NaN, Infinity, -1, 1e100]) {
    expect(() => getGPUMultimodalAnalogueSearchParameterValues({weights: [weight]}, 1)).toThrow(
      /weights\[0\].*finite/
    );
  }
});

it('independently checks the reference with hand-derived population deviation, renormalization and ranking', () => {
  const input = createMultimodalCase();
  const {ids, counts, contributions, distances, validity, complete} = searchAnalogueReference(
    input,
    new Float32Array([1, 2, 1, 1])
  );
  const missing = 0xffffffff;
  expect(Array.from(ids)).toEqual([
    1,
    2,
    8,
    3,
    4,
    missing,
    8,
    3,
    1,
    7,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing
  ]);
  expect(Array.from(counts)).toEqual([5, 4, 0]);
  expect(Array.from(validity)).toEqual(Array.from(ids, id => Number(id !== missing)));
  expect(complete).toBe(1);
  // Complete rows in the numeric block contain five 0s and three 2s. Population variance
  // is 15/16, so a raw difference of 2 becomes 8/sqrt(15). Row 3 uses a quarter of it.
  expect(Array.from(contributions.slice(9, 12))).toEqual([
    0.5,
    expect.closeTo(2 / Math.sqrt(15), 14),
    0
  ]);
  expect(distances[3]).toBeCloseTo(0.5 + 2 / Math.sqrt(15), 14);
  expect(Array.from(contributions.slice(12, 15))).toEqual([2, NaN, NaN]);
  // A masked candidate can still be a query. In its pair with row 7, the missing embedding
  // leaves weights 1 and 1, so the numeric contribution doubles from a quarter to a half.
  expect(Array.from(contributions.slice(27, 30))).toEqual([
    NaN,
    expect.closeTo(4 / Math.sqrt(15), 14),
    0
  ]);
  expect(Array.from(distances.slice(12))).toEqual(Array(6).fill(NaN));
  expect(Array.from(searchAnalogueReference(input, new Float32Array([1, 0, 0, 0])).counts)).toEqual(
    [0, 0, 0]
  );
  expect(searchAnalogueReference(input, new Float32Array([1, -1, 1, 1])).complete).toBe(0);
});

it('independently checks the antimeridian, custom sphere radius and invalid latitude', () => {
  const input = createGeographicCase();
  const output = searchAnalogueReference(input, new Float32Array([20, 1]));
  // From 179.5 degrees, -179.75 is only 0.75 degrees away (13.09 units at radius 1000).
  expect(Array.from(output.ids)).toEqual([3, 2, 0xffffffff, 0xffffffff]);
  expect(Array.from(output.distances)).toEqual([0, 2, NaN, NaN]);
  const noRadius = searchAnalogueReference(input, new Float32Array([0, 1]));
  expect(Array.from(noRadius.ids)).toEqual([1, 3, 4, 2]);
});

it('checks that Euclidean distance uses both standardized columns and the population divisor', () => {
  const output = searchAnalogueReference(createEuclideanCase(), new Float32Array([0, 1]));
  // Each middle-to-endpoint difference is sqrt(3/2) after standardization.
  // Combining two such squared differences gives a Euclidean distance of sqrt(3).
  expect(Array.from(output.ids)).toEqual([1, 2]);
  expect(output.distances[0]).toBeCloseTo(Math.sqrt(3), 14);
  expect(output.distances[1]).toBeCloseTo(2 * Math.sqrt(3), 14);
  expect(output.contributions).toEqual(output.distances);
});

it('orders controlled ties by rounded score while retaining float64 distances', () => {
  const parameters = new Float32Array([0, 1, 2 ** -26]);
  const input = createRoundedTieCase();
  expect(Array.from(searchAnalogueReference(input, parameters).ids)).toEqual([1]);
  const both = searchAnalogueReference({...input, resultCapacity: 2}, parameters);
  expect(Array.from(both.ids)).toEqual([1, 2]);
  expect(both.distances[0]).toBe(2);
  expect(both.distances[1]).toBeLessThan(both.distances[0]);
  expect(both.distances[1]).toBeCloseTo(2 / (1 + 2 ** -26), 14);
  expect(Array.from(both.distances, Math.fround)).toEqual([2, 2]);
});

it('resolves near-parallel cosine distances and checks the oblique angle independently', () => {
  const output = searchAnalogueReference(createCosinePrecisionCase(), new Float32Array([0, 1]));
  expect(Array.from(output.ids)).toEqual([2, 1, 3]);
  expect(output.distances[0]).toBe(0);
  expect(output.distances[1] / 2 ** -55).toBeCloseTo(1, 14);
  expect(output.distances[2]).toBeCloseTo(0.4, 14);
});

it('keeps the true Euclidean winner and a nonzero standardized distance in the oracle', () => {
  const input = createEuclideanUnderflowCase();
  const parameters = new Float32Array([0, 1]);
  expect(Array.from(searchAnalogueReference(input, parameters).ids)).toEqual([2]);
  const both = searchAnalogueReference({...input, resultCapacity: 2}, parameters);
  expect(Array.from(both.ids)).toEqual([2, 1]);
  expect(both.distances[1] / ((2 ** -80 * 4) / Math.sqrt(3))).toBeCloseTo(1, 14);
});

it('snapshots nested layouts and declares bounded WGSL with no data-sized invocation loop', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createPorts(graph);
    const originalComplete = props.output.status.complete;
    const originalTopIds = props.output.topIds;
    const contributor = new GPUMultimodalAnalogueSearch(props);
    Object.assign(props.blocks[0], {columnCount: 200, metric: 'euclidean'});
    props.resultCapacity = 4;
    props.output.status.complete = view('uint32', 20);
    props.output.topIds = view('uint32', 40);
    const nodes = contributor.getCommandNodes(graph);
    const buffersFor = (stage: string) =>
      nodes
        .find(node => node.id === `analogue-${stage}`)
        ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
    const checkSnapshot = (stage: string, original: GraphDataView, replacement: GraphDataView) => {
      const buffers = buffersFor(stage);
      expect(buffers).toContain(original);
      expect(buffers).not.toContain(replacement);
    };
    for (const stage of ['check-parameters', 'filter-pairs', 'score-pairs']) {
      checkSnapshot(stage, originalComplete, props.output.status.complete);
    }
    for (const stage of ['publish-results', 'explain-results']) {
      checkSnapshot(stage, originalTopIds, props.output.topIds);
    }
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const publication = sources.find(kernel => kernel.id === 'analogue-publish-results');
    expect(publication?.source).toContain('const RESULT_CAPACITY: u32 = 2u;');
    expect(publication?.constants['INVOCATION_COUNT']).toBe(4);
    const score = sources.find(kernel => kernel.id === 'analogue-score-pairs')?.source;
    expect(score).toContain('const COLUMN_COUNT: u32 = 3u;');
    expect(score).toContain('const BLOCK_IS_COSINE = array<u32, 2>(1u, 0u)');
    expect(score).not.toMatch(/for[^\n]+(?:ROW_COUNT|QUERY_COUNT)/);
    expect(score).toContain('largestDifferenceBits < MINIMUM_NORMAL_SQUARE_ROOT_BITS');
    expect(score).toContain('atomicStore(&completeStatus[completeStatusOffset], 0u)');
    const filter = sources.find(kernel => kernel.id === 'analogue-filter-pairs')?.source;
    expect(filter).toBeDefined();
    expect(getStorageBindingCount(filter!)).toBe(8);
    for (const {id, source} of sources) {
      expect(() => new WgslReflect(source), id).not.toThrow();
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});
