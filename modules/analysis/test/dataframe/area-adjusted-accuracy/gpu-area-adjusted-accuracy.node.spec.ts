// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUAreaAdjustedAccuracy,
  type GPUAreaAdjustedAccuracyOutput,
  type GPUAreaAdjustedAccuracyProps
} from '../../../src/dataframe-analysis/area-adjusted-accuracy/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeAreaAccuracyOracle,
  OLOFSSON_STRATA,
  type SamplePair,
  UNEQUAL_AREA_STRATA
} from './area-adjusted-accuracy-oracle';

it('recovers the published Olofsson area matrix, class areas and 95% intervals', () => {
  const actual = computeAreaAccuracyOracle(4, OLOFSSON_STRATA);
  // Table 9, transposed to the agreement convention. Published precision is four decimals.
  const publishedCells = [
    0.0176, 0, 0.0019, 0.004, 0, 0.011, 0, 0.002, 0.0013, 0.0016, 0.2967, 0.0179, 0.0011, 0.0024,
    0.0213, 0.6212
  ];
  publishedCells.forEach((value, position) => {
    expect(Math.abs(actual.areaProportions[position] - value)).toBeLessThanOrEqual(0.00005);
  });
  for (const [classIndex, published] of [
    [21158, 6158],
    [11686, 3756],
    [285770, 15510],
    [581386, 16282]
  ].entries()) {
    const [area, standardError, lower, upper] = actual.classAreas.slice(
      classIndex * 4,
      classIndex * 4 + 4
    );
    const [center, halfWidth] = published;
    expect(Math.abs(area - center)).toBeLessThan(0.51);
    expect(Math.abs(1.96 * standardError - halfWidth)).toBeLessThan(0.51);
    expect(Math.abs(lower - (center - halfWidth))).toBeLessThan(1.01);
    expect(Math.abs(upper - (center + halfWidth))).toBeLessThan(1.01);
  }
  expect(
    actual.classAreas
      .filter((_, position) => position % 4 === 0)
      .reduce((total, area) => total + area, 0)
  ).toBeCloseTo(900_000, 8);
  expect(actual.overallAccuracy[0]).toBeCloseTo(0.95, 2);
  expect(1.96 * actual.overallAccuracy[1]).toBeCloseTo(0.02, 2);
});

it('agrees with hand weights and the variance of a single reference or agreement indicator', () => {
  const actual = computeAreaAccuracyOracle(2, UNEQUAL_AREA_STRATA);
  [13, 13, 4, 18].forEach((count, position) => {
    expect(actual.areaProportions[position]).toBeCloseTo(count / 48, 14);
  });
  expect(actual.classProportions[0]).toBeCloseTo(13 / 24, 14);
  expect(actual.classProportions[4]).toBeCloseTo(11 / 24, 14);
  expect(actual.classAreas[0]).toBeCloseTo((100 * 13) / 24, 12);
  expect(actual.classAreas[4]).toBeCloseTo((100 * 11) / 24, 12);
  expect(actual.overallAccuracy[0]).toBeCloseTo(31 / 48, 14);
  const classError = Math.sqrt(31) / 24;
  const accuracyError = Math.sqrt(97) / 48;
  expect(actual.classProportions[1]).toBeCloseTo(classError, 14);
  expect(actual.classProportions[2]).toBeCloseTo(13 / 24 - 1.96 * classError, 14);
  expect(actual.classAreas[3]).toBeCloseTo(100 * (13 / 24 + 1.96 * classError), 12);
  expect(actual.overallAccuracy[1]).toBeCloseTo(accuracyError, 14);
  expect(actual.overallAccuracy[2]).toBeCloseTo(31 / 48 - 1.96 * accuracyError, 14);
});

it('enumerates the unequal-area sampling distribution and checks the mean reported variance', () => {
  const [large, small] = UNEQUAL_AREA_STRATA;
  const centers = [13 / 24, 31 / 48];
  const samplingVariances = [0, 0];
  const estimatedVariances = [0, 0];
  const estimateSums = [0, 0];
  let sampleCount = 0;
  for (const largeSample of enumerateDraws(large.observations)) {
    for (const smallSample of enumerateDraws(small.observations)) {
      const result = computeAreaAccuracyOracle(2, [
        {...large, observations: largeSample},
        {...small, observations: smallSample}
      ]);
      const estimates = [result.classProportions, result.overallAccuracy];
      for (const [metricIndex, estimate] of estimates.entries()) {
        estimateSums[metricIndex] += estimate[0];
        samplingVariances[metricIndex] += (estimate[0] - centers[metricIndex]) ** 2;
        estimatedVariances[metricIndex] += estimate[1] ** 2;
      }
      sampleCount++;
    }
  }
  expect(sampleCount).toBe(4 ** 4 * 3 ** 3);
  for (const [metricIndex, expectedVariance] of [
    9 / 256 + 1 / 216,
    27 / 1024 + 1 / 216
  ].entries()) {
    expect(estimateSums[metricIndex] / sampleCount).toBeCloseTo(centers[metricIndex], 12);
    expect(samplingVariances[metricIndex] / sampleCount).toBeCloseTo(expectedVariance, 12);
    expect(estimatedVariances[metricIndex] / sampleCount).toBeCloseTo(expectedVariance, 12);
  }
});

function* enumerateDraws(
  population: readonly SamplePair[],
  draw: readonly SamplePair[] = []
): Generator<readonly SamplePair[]> {
  if (draw.length === population.length) {
    yield draw;
    return;
  }
  for (const pair of population) yield* enumerateDraws(population, [...draw, pair]);
}

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let identifier = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `test-area-view-${identifier++}`, format, length);
  const output: GPUAreaAdjustedAccuracyOutput = {
    areaProportions: view('float32', 4),
    classProportions: view('float32x4', 2),
    classAreas: view('float32x4', 2),
    overallAccuracy: view('float32x4', 1),
    validity: view('uint32', 1),
    status: {
      complete: view('uint32', 1),
      invalidCount: view('uint32', 1),
      inputIncomplete: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
  const classOrder = [17, 4];
  const props = {
    id: 'area-test',
    mappedAreas: view('float32', 2),
    strata: [
      {
        classOrder,
        confusionMatrix: view('float32', 4),
        status: {
          complete: view('uint32', 1),
          invalidCount: view('uint32', 1),
          validCount: view('uint32', 1)
        }
      },
      {
        classOrder,
        confusionMatrix: view('uint32', 4)
      }
    ],
    output
  } satisfies GPUAreaAdjustedAccuracyProps;
  return {graph, props, classOrder, view};
}

type Fixture = ReturnType<typeof createFixture>;

const refusals: readonly [string, (fixture: Fixture) => GPUAreaAdjustedAccuracyProps, string][] = [
  [
    'missing strata',
    ({props}) => ({...props, strata: undefined}) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata must be an array'
  ],
  [
    'no strata',
    ({props}) => ({...props, strata: []}),
    'strata.length must be an integer in [1, 64]'
  ],
  [
    'too many strata',
    ({props}) => ({...props, strata: Array(65).fill(props.strata[0])}),
    'strata.length must be an integer in [1, 64]'
  ],
  [
    'a missing stratum',
    ({props}) => ({...props, strata: Array(1)}),
    'strata[0] must supply one stratum object'
  ],
  [
    'a primitive stratum',
    ({props}) => ({...props, strata: [1]}) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0] must supply one stratum object'
  ],
  [
    'a null stratum',
    ({props}) => ({...props, strata: [null]}) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0] must supply one stratum object'
  ],
  [
    'missing class order',
    ({props}) =>
      ({
        ...props,
        strata: [{...props.strata[0], classOrder: undefined}]
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0].classOrder must be an array'
  ],
  [
    'zero classes',
    ({props}) => ({...props, strata: [{...props.strata[0], classOrder: []}]}),
    'strata[0].classOrder.length must be an integer in [1, 64]'
  ],
  [
    'too many classes',
    ({props}) => ({...props, strata: [{...props.strata[0], classOrder: Array(65).fill(4)}]}),
    'strata[0].classOrder.length must be an integer in [1, 64]'
  ],
  [
    'duplicate classes',
    ({props}) => ({...props, strata: [{...props.strata[0], classOrder: [17, 17]}]}),
    'strata[0].classOrder[1] must be a unique class label'
  ],
  [
    'a missing-label sentinel as class',
    ({props}) => ({
      ...props,
      strata: [{...props.strata[0], classOrder: [17, 0xffffffff]}]
    }),
    'strata[0].classOrder[1] must be an integer in [-2147483648, 4294967294]'
  ],
  [
    'reordered labels',
    ({props}) => ({
      ...props,
      strata: [props.strata[0], {...props.strata[1], classOrder: [4, 17]}]
    }),
    'strata[1].classOrder must match strata[0].classOrder exactly'
  ],
  [
    'a short matrix',
    ({props, view}) => ({
      ...props,
      strata: [{...props.strata[0], confusionMatrix: view('uint32', 3)}]
    }),
    'strata[0].confusionMatrix must have 4 rows'
  ],
  [
    'vector counts',
    ({props, view}) =>
      ({
        ...props,
        strata: [{...props.strata[0], confusionMatrix: view('float32x4', 4)}]
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0].confusionMatrix must be packed, uint32-aligned float32 or uint32 GPU data'
  ],
  [
    'nonrecord stratum evidence',
    ({props}) =>
      ({
        ...props,
        strata: [{...props.strata[0], status: null}]
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0].status must be an object of agreement evidence views'
  ],
  [
    'wrong evidence format',
    ({props, view}) =>
      ({
        ...props,
        strata: [{...props.strata[0], status: {complete: view('float32', 1)}}]
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'strata[0].status.complete must be packed, uint32-aligned uint32 GPU data'
  ],
  [
    'nonscalar evidence',
    ({props, view}) => ({
      ...props,
      strata: [{...props.strata[0], status: {validCount: view('uint32', 2)}}]
    }),
    'strata[0].status.validCount must have 1 rows'
  ],
  [
    'short mapped areas',
    ({props, view}) => ({...props, mappedAreas: view('float32', 1)}),
    'mappedAreas must have 2 rows'
  ],
  [
    'wrong mapped area format',
    ({props, view}) =>
      ({
        ...props,
        mappedAreas: view('uint32', 2)
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'mappedAreas must be packed, uint32-aligned float32 GPU data'
  ],
  [
    'missing output',
    ({props}) =>
      ({
        ...props,
        output: undefined
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output must supply the caller-owned result views as an object'
  ],
  [
    'primitive output',
    ({props}) =>
      ({
        ...props,
        output: 'result'
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output must supply the caller-owned result views as an object'
  ],
  [
    'null output',
    ({props}) =>
      ({
        ...props,
        output: null
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output must supply the caller-owned result views as an object'
  ],
  [
    'missing output status',
    ({props}) =>
      ({
        ...props,
        output: {...props.output, status: undefined}
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output.status must supply the caller-owned status views as an object'
  ],
  [
    'primitive output status',
    ({props}) =>
      ({
        ...props,
        output: {...props.output, status: true}
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output.status must supply the caller-owned status views as an object'
  ],
  [
    'null output status',
    ({props}) =>
      ({
        ...props,
        output: {...props.output, status: null}
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output.status must supply the caller-owned status views as an object'
  ],
  [
    'short class output',
    ({props, view}) => ({
      ...props,
      output: {...props.output, classAreas: view('float32x4', 1)}
    }),
    'output.classAreas must have 2 rows'
  ],
  [
    'scalar class output',
    ({props, view}) =>
      ({
        ...props,
        output: {...props.output, classAreas: view('float32', 2)}
      }) as unknown as GPUAreaAdjustedAccuracyProps,
    'output.classAreas must be packed, uint32-aligned float32x4 GPU data'
  ],
  [
    'short status output',
    ({props, view}) => ({
      ...props,
      output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}
    }),
    'output.status.complete must have 1 rows'
  ],
  [
    'unsupported status',
    ({props, view}) => ({
      ...props,
      output: {...props.output, status: {...props.output.status, overflow: view('uint32', 1)}}
    }),
    'output.status.overflow'
  ],
  [
    'aliasing an output',
    ({props}) => ({
      ...props,
      output: {...props.output, classAreas: props.output.classProportions}
    }),
    'output.classProportions chunk 0 and output.classAreas chunk 0 logical byte ranges must not overlap'
  ],
  [
    'aliasing an input',
    ({props}) =>
      ({
        ...props,
        output: {...props.output, areaProportions: props.strata[0].confusionMatrix}
      }) as GPUAreaAdjustedAccuracyProps,
    'outputs must not share buffers with inputs: output.areaProportions conflicts with strata[0].confusionMatrix'
  ]
];

it.each(refusals)('refuses %s at construction', (_name, change, message) => {
  expect(() => new GPUAreaAdjustedAccuracy(change(createFixture()))).toThrow(
    `area-test ${message}`
  );
});

it.each([
  {name: 'reverses the two labels', iteratorLabels: [4, 17]},
  {name: 'yields 65 labels', iteratorLabels: Array.from({length: 65}, (_, index) => index)}
])('uses the indexed class order when the iterator $name', ({iteratorLabels}) => {
  const {props} = createFixture();
  const classOrder = [17, 4];
  classOrder[Symbol.iterator] = () => iteratorLabels[Symbol.iterator]();
  const contributor = new GPUAreaAdjustedAccuracy({
    ...props,
    strata: [{...props.strata[0], classOrder}, props.strata[1]]
  });
  expect(contributor.classOrder).toEqual([17, 4]);
});

it('refuses disjoint class outputs whose aligned bindings overlap in one dispatch', () => {
  const {graph, props, view} = createFixture();
  const {buffer} = view('float32x4', 4);
  const classProportions = graph.createDataView(buffer, {
    format: 'float32x4',
    byteOffset: 0,
    length: 2
  });
  const classAreas = graph.createDataView(buffer, {format: 'float32x4', byteOffset: 32, length: 2});
  expect(
    () =>
      new GPUAreaAdjustedAccuracy({
        ...props,
        output: {...props.output, classProportions, classAreas}
      })
  ).toThrow(
    'area-test output.classProportions chunk 0 and output.classAreas chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('refuses disjoint status outputs whose aligned bindings overlap in one dispatch', () => {
  const {graph, props, view} = createFixture();
  const {buffer} = view('uint32', 2);
  const complete = graph.createDataView(buffer, {format: 'uint32', byteOffset: 0, length: 1});
  const invalidCount = graph.createDataView(buffer, {format: 'uint32', byteOffset: 4, length: 1});
  expect(
    () =>
      new GPUAreaAdjustedAccuracy({
        ...props,
        output: {...props.output, status: {...props.output.status, complete, invalidCount}}
      })
  ).toThrow(
    'area-test output.status.complete chunk 0 and output.status.invalidCount chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('snapshots class order, stratum ports and status views and emits the declared passes', () => {
  const {graph, props, classOrder, view} = createFixture();
  const originalComplete = props.strata[0].status?.complete;
  const originalAreas = props.output.classAreas;
  const contributor = new GPUAreaAdjustedAccuracy(props);
  classOrder.reverse();
  props.strata[0].status!.complete = view('uint32', 2);
  props.strata.pop();
  props.output.classAreas = view('float32x4', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.classOrder).toEqual([17, 4]);
  expect(Object.isFrozen(contributor.classOrder)).toBe(true);
  expect(contributor.output.classAreas).toBe(originalAreas);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(7);
  expect(nodes[0].resources?.some(use => 'buffer' in use && use.buffer === originalComplete)).toBe(
    true
  );
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations).toHaveLength(nodes.length);
  expect(sources.get('area-test-ingest-0')).toContain('countValue != floor(countValue)');
  expect(sources.get('area-test-ingest-1')).toContain('return min(inputCounts');
  expect(sources.get('area-test-publish-estimates')).toContain('sampleCount - countValue');
});
