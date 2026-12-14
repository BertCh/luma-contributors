// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphVectorFormat,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import type {MultimodalAnalogueSearchOperationProps} from '../../../src/gpu-spatial-analysis/analogue-search/analogue-search-operation-ports';
import {getGPUMultimodalAnalogueSearchParameterLength} from '../../../src/gpu-spatial-analysis/analogue-search/analogue-search-parameters';
import {
  computeMultimodalAnalogueSearchOnCPU,
  CPUMultimodalAnalogueSearchOperation,
  type CPUMultimodalAnalogueSearchInput,
  type CPUMultimodalAnalogueSearchResult
} from '../../../src/gpu-spatial-analysis/analogue-search/cpu-multimodal-analogue-search-operation';
import {GPUMultimodalAnalogueSearchOperation} from '../../../src/gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createEuclideanUnderflowCase,
  createGeographicCase,
  createGeographicUnitsCase,
  createMultimodalCase,
  createRoundedTieCase
} from './analogue-search-reference';
import {
  createSearchOperationProps,
  createWeightedAnalogueCase,
  expectSearchOutputs,
  getSearchOperationOracle,
  SEARCH_OUTPUT_NAMES
} from './analogue-search-operation-fixture';

const MISSING_ID = 0xffffffff;

function toNamedRows(result: CPUMultimodalAnalogueSearchResult) {
  return {
    [SEARCH_OUTPUT_NAMES.topIds]: result.topIds,
    [SEARCH_OUTPUT_NAMES.distances]: result.distances,
    [SEARCH_OUTPUT_NAMES.validity]: result.validity,
    [SEARCH_OUTPUT_NAMES.counts]: result.counts,
    [SEARCH_OUTPUT_NAMES.contributions]: result.contributions,
    [SEARCH_OUTPUT_NAMES.status.complete]: result.status.complete
  };
}

it('preflights dimensions, block and context descriptors, names and supported status for both graph forms', () => {
  const props = createSearchOperationProps(createWeightedAnalogueCase());
  const refusals: [Partial<MultimodalAnalogueSearchOperationProps>, RegExp][] = [
    [{blocks: undefined as never}, /^analogue-forms blocks must be an array/],
    [{blocks: []}, /^analogue-forms blocks length.*\[1,/],
    [{blocks: [null] as never}, /^analogue-forms blocks\[0\] must be a block descriptor/],
    [
      {blocks: [{columnCount: 0, metric: 'cosine'}]},
      /^analogue-forms blocks\[0\]\.columnCount.*\[1,/
    ],
    [
      {blocks: [{columnCount: 1, metric: 'unknown'}] as never},
      /^analogue-forms blocks\[0\]\.metric.*cosine.*euclidean/
    ],
    [{rowCount: 0}, /^analogue-forms rowCount.*\[1,/],
    [{queryCount: 1.5}, /^analogue-forms queryCount.*\[1,/],
    [{maximumPairCount: 0}, /^analogue-forms maximumPairCount.*\[1,/],
    [
      {maximumPairCount: 23},
      /^analogue-forms rowCount times queryCount \(maximumPairCount\) must be at most 23/
    ],
    [{resultCapacity: 9}, /^analogue-forms resultCapacity.*\[1, 8\]/],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'rhumb'}},
      /^analogue-forms spatialContext.*great-circle/
    ],
    [
      {
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          sphereRadius: 1e38
        }
      },
      /^analogue-forms spatialContext\.sphereRadius must be a finite number/
    ],
    [{positions: ''}, /^analogue-forms inputs\.positions must be a non-empty graph value name/],
    [{values: ''}, /^analogue-forms inputs\.values must be a non-empty graph value name/],
    [{output: undefined as never}, /^analogue-forms output must be a port map/],
    [
      {output: {...props.output, status: undefined as never}},
      /^analogue-forms output\.status must declare complete/
    ],
    [
      {output: {...props.output, status: {complete: ''}}},
      /^analogue-forms outputs\.complete\.value must be a non-empty graph value name/
    ],
    [
      {output: {...props.output, status: {...props.output.status, overflow: 'overflow'}} as never},
      /^analogue-forms output\.status\.overflow has no writer; supported fields: complete/
    ],
    [
      {output: {...props.output, topIds: props.queryIds}},
      /^analogue-forms outputs\.topIds must name a graph value.*no other port uses/
    ],
    [
      {output: {...props.output, validity: props.output.topIds}},
      /^analogue-forms outputs\.validity must name a graph value.*no other port uses/
    ]
  ];
  for (const Operation of [
    GPUMultimodalAnalogueSearchOperation,
    CPUMultimodalAnalogueSearchOperation
  ]) {
    expect(() => new Operation(props)).not.toThrow();
    for (const [patch, message] of refusals) {
      expect(() => new Operation({...props, ...patch})).toThrow(message);
    }
  }
  const gpu = new GPUMultimodalAnalogueSearchOperation(props);
  const cpu = new CPUMultimodalAnalogueSearchOperation(props);
  expect(gpu.contract.outputs).toEqual(cpu.contract.outputs);
  expect(gpu.outputs).toEqual({
    topIds: {value: SEARCH_OUTPUT_NAMES.topIds, format: 'uint32', length: 9},
    distances: {value: SEARCH_OUTPUT_NAMES.distances, format: 'float32', length: 9},
    validity: {value: SEARCH_OUTPUT_NAMES.validity, format: 'uint32', length: 9},
    counts: {value: SEARCH_OUTPUT_NAMES.counts, format: 'uint32', length: 3},
    contributions: {value: SEARCH_OUTPUT_NAMES.contributions, format: 'float32', length: 18},
    complete: {value: SEARCH_OUTPUT_NAMES.status.complete, format: 'uint32', length: 1}
  });
});

it('enforces the direct GPU work limits and admits CPU shapes outside those limits', () => {
  const props = createSearchOperationProps(createWeightedAnalogueCase());
  const shapes: [Partial<MultimodalAnalogueSearchOperationProps>, RegExp][] = [
    [
      {blocks: [{columnCount: 257, metric: 'cosine'}]},
      /^analogue-forms blocks\[0\]\.columnCount.*\[1, 256\]/
    ],
    [
      {
        blocks: [
          {columnCount: 256, metric: 'cosine'},
          {columnCount: 1, metric: 'cosine'}
        ]
      },
      /^analogue-forms total blocks columnCount must be at most 256/
    ],
    [{rowCount: 65537, maximumPairCount: 65537 * 3}, /^analogue-forms rowCount.*\[1, 65536\]/],
    [{queryCount: 4097, maximumPairCount: 4097 * 8}, /^analogue-forms queryCount.*\[1, 4096\]/],
    [{maximumPairCount: 1048577}, /^analogue-forms maximumPairCount.*\[1, 1048576\]/],
    [
      {
        rowCount: 1024,
        queryCount: 257,
        maximumPairCount: 1024 * 257,
        blocks: [{columnCount: 256, metric: 'cosine'}]
      },
      /^analogue-forms rowCount times queryCount times total columnCount must be at most 67108864/
    ],
    [
      {rowCount: 257, resultCapacity: 257, maximumPairCount: 257 * 3},
      /^analogue-forms resultCapacity.*\[1, 256\]/
    ]
  ];
  for (const [patch, message] of shapes) {
    expect(() => new GPUMultimodalAnalogueSearchOperation({...props, ...patch})).toThrow(message);
    expect(() => new CPUMultimodalAnalogueSearchOperation({...props, ...patch})).not.toThrow();
  }
  expect(
    () =>
      new CPUMultimodalAnalogueSearchOperation({
        ...props,
        rowCount: 0xffffffff,
        maximumPairCount: 0xffffffff * props.queryCount
      })
  ).toThrow(/^analogue-forms rowCount times total columnCount must be at most 4294967295/);
  expect(
    () =>
      new CPUMultimodalAnalogueSearchOperation({
        ...props,
        rowCount: 2,
        queryCount: 0xffffffff,
        resultCapacity: 1,
        maximumPairCount: 0xffffffff * 2
      })
  ).toThrow(
    /^analogue-forms queryCount times resultCapacity times blocks length must be at most 4294967295/
  );
});

it('scores and explains a ninth block on CPU with ten parameter words', () => {
  const values = new Float32Array(18).fill(1);
  values[17] = -1;
  const fixture = {
    values,
    blocks: Array.from({length: 9}, () => ({columnCount: 1, metric: 'cosine' as const})),
    queryIds: Uint32Array.of(0),
    resultCapacity: 1
  };
  const parameters = new Float32Array(10).fill(1);
  parameters[0] = 0;
  parameters[9] = 4;
  const props = createSearchOperationProps(fixture);
  const cpu = new CPUMultimodalAnalogueSearchOperation(props);
  expect(cpu.outputs[props.output.contributions].length).toBe(9);
  expect(() => new GPUMultimodalAnalogueSearchOperation(props)).toThrow(
    /^analogue-forms blocks length.*\[1, 8\]/
  );
  expect(() => getGPUMultimodalAnalogueSearchParameterLength(9)).toThrow(
    /^GPUMultimodalAnalogueSearch blockCount.*\[1, 8\]/
  );
  expect(() =>
    computeMultimodalAnalogueSearchOnCPU({...fixture, parameters: parameters.subarray(0, 9)}, props)
  ).toThrow(/^analogue-forms parameters must have 10 rows/);

  const result = computeMultimodalAnalogueSearchOnCPU({...fixture, parameters}, props);
  expectSearchOutputs(toNamedRows(result), getSearchOperationOracle(fixture, parameters), 2e-7);
  // Only the ninth block has a nonzero distance. Its weighted term is 2 * 4 / (8 + 4).
  expect([...result.topIds]).toEqual([1]);
  expect([...result.distances]).toEqual([Math.fround(2 / 3)]);
  expect([...result.contributions]).toEqual([0, 0, 0, 0, 0, 0, 0, 0, Math.fround(2 / 3)]);
});

it('rejects each mis-sized standalone CPU input, including scalar lanes of positions', () => {
  const fixture = createWeightedAnalogueCase();
  const props = createSearchOperationProps(fixture);
  const input = {...fixture, parameters: Float32Array.of(2, 3, 1)};
  const lengths: [keyof CPUMultimodalAnalogueSearchInput, number][] = [
    ['values', 32],
    ['queryIds', 3],
    ['blockMask', 16],
    ['mask', 8],
    ['regionMask', 24],
    ['positions', 16],
    ['parameters', 3]
  ];
  for (const [name, length] of lengths) {
    expect(() =>
      computeMultimodalAnalogueSearchOnCPU(
        {...input, [name]: input[name]!.subarray(0, length - 1)},
        props
      )
    ).toThrow(new RegExp(`^analogue-forms ${name} must have ${length} rows`));
  }
});

it('checks that resolved GPU input lengths agree with the declared dimensions', () => {
  const props = createSearchOperationProps(createWeightedAnalogueCase());
  const operation = new GPUMultimodalAnalogueSearchOperation(props);
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const shortValues = createTransientView(graph, 'short-values', 'float32', 28);
    const values = createTransientView(graph, 'values', 'float32', 32);
    const shortQueries = createTransientView(graph, 'short-queries', 'uint32', 2);
    const resolveView = (valueView: GraphDataView<'float32'>) => {
      const views: Record<string, GraphDataView> = {values: valueView, queryIds: shortQueries};
      return <Format extends GPUGraphVectorFormat>(port: string): GraphDataView<Format> =>
        views[port] as GraphDataView<Format>;
    };
    expect(() => operation.createContributor(resolveView(shortValues))).toThrow(
      /^analogue-forms values must have 32 rows/
    );
    expect(() => operation.createContributor(resolveView(values))).toThrow(
      /^analogue-forms queryIds must have 3 rows/
    );
  } finally {
    operation.destroy();
    device.destroy();
  }
});

it('matches independent enumeration and a hand calculation for masked weighted ranks and explanations', () => {
  const fixture = createWeightedAnalogueCase();
  const parameters = Float32Array.of(2, 3, 1);
  const input = {...fixture, parameters};
  const result = computeMultimodalAnalogueSearchOnCPU(input, createSearchOperationProps(fixture));
  expectSearchOutputs(toNamedRows(result), getSearchOperationOracle(fixture, parameters), 2e-7);
  expect([...result.topIds]).toEqual([
    4,
    1,
    2,
    3,
    MISSING_ID,
    MISSING_ID,
    MISSING_ID,
    MISSING_ID,
    MISSING_ID
  ]);
  expect([...result.counts]).toEqual([3, 1, 0]);
  // The seven complete indicator values have sum 16 and sum of squares 56.
  // The standardized difference for rows 1 and 2 is 2 / sqrt(56/7 - (16/7)^2).
  const indicatorTerm = 3.5 / Math.sqrt(136);
  expect(result.contributions[2]).toBe(0.75);
  expect(result.contributions[3]).toBe(Math.fround(indicatorTerm));
  expect(result.distances[1]).toBe(Math.fround(0.75 + indicatorTerm));
  expect([...result.contributions.slice(0, 2)]).toEqual([NaN, 0]);
  expect([...result.contributions.slice(6, 8)]).toEqual([2, NaN]);
});

it('enumerates zero embeddings and great-circle exclusions with default units', () => {
  const cases = [
    {fixture: createMultimodalCase(), parameters: Float32Array.of(1, 2, 1, 0)},
    {fixture: createGeographicUnitsCase('meters'), parameters: Float32Array.of(200, 1)},
    {fixture: createGeographicUnitsCase('kilometers'), parameters: Float32Array.of(200, 1)}
  ];
  for (const {fixture, parameters} of cases) {
    const result = computeMultimodalAnalogueSearchOnCPU(
      {...fixture, parameters},
      createSearchOperationProps(fixture)
    );
    expectSearchOutputs(toNamedRows(result), getSearchOperationOracle(fixture, parameters), 2e-7);
  }
});

it('excludes the 0.75 degree antimeridian pair only when the radius reaches its distance', () => {
  const fixture = createGeographicCase();
  const props = createSearchOperationProps(fixture);
  // Row 1 is about 13.09 km away on the 1,000 km sphere.
  for (const [radius, topIds, count] of [
    [10, [1, 3, 2, MISSING_ID], 3],
    [20, [3, 2, MISSING_ID, MISSING_ID], 2]
  ] as const) {
    const parameters = Float32Array.of(radius, 1);
    const result = computeMultimodalAnalogueSearchOnCPU({...fixture, parameters}, props);
    expectSearchOutputs(toNamedRows(result), getSearchOperationOracle(fixture, parameters), 2e-7);
    expect([...result.topIds]).toEqual(topIds);
    expect([...result.counts]).toEqual([count]);
    expect([...result.status.complete]).toEqual([1]);
  }
});

it('reduces each finite longitude before differencing unwrapped positions', () => {
  // 2^80 has remainder 256 modulo 360: the first two positions are the same place.
  // The third is one degree away, about 17.45 km at a 1,000 km sphere radius.
  const fixture = {
    ...createGeographicCase(),
    values: Float32Array.of(1, 1, 1),
    positions: Float32Array.of(2 ** 80, 0, -104, 0, -103, 0),
    resultCapacity: 2
  };
  const result = computeMultimodalAnalogueSearchOnCPU(
    {...fixture, parameters: Float32Array.of(10, 1)},
    createSearchOperationProps(fixture)
  );
  expect([...result.topIds]).toEqual([2, MISSING_ID]);
  expect([...result.counts]).toEqual([1]);
  expect([...result.status.complete]).toEqual([1]);
});

it('publishes complete empty results for zero shared weight and clears every slot for unusable controls', () => {
  const fixture = createWeightedAnalogueCase();
  const props = createSearchOperationProps(fixture);
  const noShared = new Uint32Array(fixture.blockMask!.length).fill(1);
  noShared[0] = 0;
  noShared[1] = 0;
  for (const [input, complete] of [
    [{...fixture, blockMask: noShared, parameters: Float32Array.of(2, 3, 1)}, 1],
    [{...fixture, parameters: Float32Array.of(0, 0, 0)}, 1],
    [{...fixture, positions: undefined, parameters: Float32Array.of(2, 3, 1)}, 0],
    [{...fixture, parameters: Float32Array.of(0, -1, 1)}, 0],
    [{...fixture, parameters: Float32Array.of(0, 2 ** -149, 1)}, 0],
    [{...fixture, parameters: Float32Array.of(0, 1, Infinity)}, 0]
  ] as const) {
    const result = computeMultimodalAnalogueSearchOnCPU(input, props);
    expect([...result.status.complete]).toEqual([complete]);
    expect([...result.counts]).toEqual([0, 0, 0]);
    expect(result.topIds.every(value => value === MISSING_ID)).toBe(true);
    expect(result.validity.every(value => value === 0)).toBe(true);
    expect(result.distances.every(Number.isNaN)).toBe(true);
    expect(result.contributions.every(Number.isNaN)).toBe(true);
  }
});

it('uses the published float32 score for ties and retains a positive float64 Euclidean norm', () => {
  const roundedTie = createRoundedTieCase();
  const tied = computeMultimodalAnalogueSearchOnCPU(
    {...roundedTie, parameters: Float32Array.of(0, 1, 2 ** -26)},
    createSearchOperationProps(roundedTie)
  );
  expect([...tied.topIds]).toEqual([1]);
  expect([...tied.distances]).toEqual([2]);

  const underflow = {...createEuclideanUnderflowCase(), resultCapacity: 2};
  const retained = computeMultimodalAnalogueSearchOnCPU(
    {...underflow, parameters: Float32Array.of(0, 1)},
    createSearchOperationProps(underflow)
  );
  expect([...retained.topIds]).toEqual([2, 1]);
  expect(retained.distances[0]).toBe(0);
  expect(retained.distances[1]).toBe(Math.fround((2 ** -80 * 4) / Math.sqrt(3)));
  expect([...retained.status.complete]).toEqual([1]);
});
