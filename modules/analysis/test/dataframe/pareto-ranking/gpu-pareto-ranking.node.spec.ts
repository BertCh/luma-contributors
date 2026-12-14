// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  computeParetoRankingOnCPU,
  CPUParetoRankingOperation,
  GPUParetoRanking,
  type GPUParetoRankingProps,
  type GPUParetoRankingSettings,
  GPU_PARETO_RANKING_MAXIMUM_ITERATIONS,
  GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT,
  getGPUParetoRankingParameterValues
} from '../../../src/dataframe-analysis/pareto-ranking/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {useCPUExecutorTestHooks} from '../../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  CANCELLATION_TIE,
  computeParetoRankingOracle,
  createCrowdingFixture,
  MISSING_ROW,
  NINE_OBJECTIVES,
  PARAMETER_REPLAY,
  SINGLE_OBJECTIVE,
  SUBNORMAL_CHAIN,
  THREE_FRONTS,
  WIDE_WEIGHT_RANGE
} from './pareto-ranking-oracle';

function createFixture(rowCount = 9, objectiveCount = 2, weightVectorCount = 5) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `pareto-view-${sequence++}`, format, length);
  const props: GPUParetoRankingProps = {
    objectiveCount,
    weightVectorCount,
    objectives: view('float32', rowCount * objectiveCount),
    parameters: view('float32', (weightVectorCount + 1) * objectiveCount),
    mask: view('uint32', rowCount),
    output: {
      rank: view('uint32', rowCount),
      crowdingDistance: view('float32', rowCount),
      dominanceCount: view('uint32', rowCount),
      validity: view('uint32', rowCount),
      bestRows: view('uint32', weightVectorCount),
      bestFraction: view('float32', rowCount),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

type Fixture = ReturnType<typeof createFixture>;

const invalidShapes: readonly [string, (fixture: Fixture) => void, string][] = [
  [
    'zero objectives',
    ({props}) => {
      props.objectiveCount = 0;
    },
    'objectiveCount must be an integer in [1, 16]'
  ],
  [
    'too many objectives',
    ({props}) => {
      props.objectiveCount = 17;
    },
    'objectiveCount must be an integer in [1, 16]'
  ],
  [
    'no vectors',
    ({props}) => {
      props.weightVectorCount = 0;
    },
    'weightVectorCount must be an integer in [1, 64]'
  ],
  [
    'too many vectors',
    ({props}) => {
      props.weightVectorCount = 65;
    },
    'weightVectorCount must be an integer in [1, 64]'
  ],
  [
    'partial row',
    ({props, view}) => {
      props.objectives = view('float32', 17);
    },
    'objectives length must be a multiple of objectiveCount'
  ],
  [
    'too many rows',
    ({props, view}) => {
      props.objectives = view('float32', 2050);
    },
    'rowCount (objectives rows) must be an integer in [1, 1024]'
  ],
  [
    'no rows',
    ({props, graph}) => {
      props.objectives = graph.createDataView(props.objectives.buffer, {
        format: 'float32',
        length: 0
      });
    },
    'rowCount (objectives rows) must be an integer in [1, 1024]'
  ],
  [
    'negative budget',
    ({props}) => {
      props.maximumIterations = -1;
    },
    'maximumIterations must be an integer in [0, 1024]'
  ],
  [
    'fractional budget',
    ({props}) => {
      props.maximumIterations = 1.5;
    },
    'maximumIterations must be an integer in [0, 1024]'
  ],
  [
    'excessive budget',
    ({props}) => {
      props.maximumIterations = 1025;
    },
    'maximumIterations must be an integer in [0, 1024]'
  ],
  [
    'wrong objective format',
    ({props, view}) => {
      props.objectives = view('uint32', 18) as unknown as GraphDataView<'float32'>;
    },
    'objectives must be packed, uint32-aligned float32 GPU data'
  ],
  [
    'wrong parameter length',
    ({props, view}) => {
      props.parameters = view('float32', 11);
    },
    'parameters must have 12 rows'
  ],
  [
    'wrong mask length',
    ({props, view}) => {
      props.mask = view('uint32', 8);
    },
    'mask must have 9 rows'
  ],
  [
    'missing output',
    ({props}) => {
      Reflect.deleteProperty(props, 'output');
    },
    'output must contain the result views'
  ],
  [
    'missing status',
    ({props}) => {
      Reflect.deleteProperty(props.output, 'status');
    },
    'output.status must contain the status views'
  ],
  [
    'unsupported status',
    ({props, view}) => {
      Object.assign(props.output.status, {complete: view('uint32', 1)});
    },
    'output.status.complete has no writer'
  ],
  [
    'input/output alias',
    ({props}) => {
      props.output.validity = props.mask!;
    },
    'outputs must not share buffers with inputs'
  ],
  [
    'output/output alias',
    ({props}) => {
      props.output.rank = props.output.validity;
    },
    'output.rank chunk 0'
  ]
];

it.each(invalidShapes)('refuses %s during construction', (_, modify, expected) => {
  const fixture = createFixture();
  try {
    modify(fixture);
    expect(() => new GPUParetoRanking(fixture.props)).toThrow(`GPUParetoRanking ${expected}`);
  } finally {
    fixture.device.destroy();
  }
});

it('validates every writable port and every exact length', () => {
  const {device, props, view} = createFixture();
  try {
    const {status, ...rowOutputs} = props.output;
    for (const [name, original] of Object.entries(rowOutputs)) {
      const wrongLength = view(original.format, original.length + 1);
      const wrongFormat = view(
        original.format === 'float32' ? 'uint32' : 'float32',
        original.length
      );
      expect(
        () => new GPUParetoRanking({...props, output: {...props.output, [name]: wrongLength}})
      ).toThrow(`GPUParetoRanking output.${name} must have ${original.length} rows`);
      expect(
        () => new GPUParetoRanking({...props, output: {...props.output, [name]: wrongFormat}})
      ).toThrow(
        `GPUParetoRanking output.${name} must be packed, uint32-aligned ${original.format} GPU data`
      );
    }
    for (const name of Object.keys(status)) {
      const output = {...props.output, status: {...status, [name]: view('uint32', 2)}};
      expect(() => new GPUParetoRanking({...props, output})).toThrow(
        `GPUParetoRanking output.status.${name} must have 1 rows`
      );
    }
  } finally {
    device.destroy();
  }
});

it('packs direction codes and retains original float32 weight magnitudes', () => {
  expect(
    Array.from(
      getGPUParetoRankingParameterValues({
        directions: ['minimize', 'maximize'],
        weights: [
          [2, 1],
          [0, 0],
          [0.125, 0.25]
        ]
      })
    )
  ).toEqual([1, -1, 2, 1, 0, 0, 0.125, 0.25]);
  expect(Array.from(getGPUParetoRankingParameterValues(WIDE_WEIGHT_RANGE.settings))).toEqual([
    -1,
    -1,
    2 ** 120,
    2 ** -80
  ]);
});

const invalidSettings: readonly [GPUParetoRankingSettings, string][] = [
  [{directions: [], weights: [[]]}, 'directions length must be an integer in [1, 16]'],
  [{directions: ['minimize'], weights: []}, 'weights length must be an integer in [1, 64]'],
  [
    {directions: ['greater' as 'minimize'], weights: [[1]]},
    'directions[0] must be minimize or maximize'
  ],
  [{directions: ['minimize'], weights: [[1, 2]]}, 'weights[0] must have 1 values'],
  [
    {directions: ['minimize'], weights: [[-1]]},
    'weights[0][0] must be finite and nonnegative in float32'
  ],
  [
    {directions: ['minimize'], weights: [[Infinity]]},
    'weights[0][0] must be finite and nonnegative in float32'
  ],
  [
    {directions: ['minimize'], weights: [[1e40]]},
    'weights[0][0] must be finite and nonnegative in float32'
  ]
];

it.each(invalidSettings)('rejects malformed parameter settings %#', (settings, message) => {
  expect(() => getGPUParetoRankingParameterValues(settings)).toThrow(`GPUParetoRanking ${message}`);
});

it('matches a hand-computed three-front solution with direction, tie and masking checks', () => {
  const result = computeParetoRankingOracle(THREE_FRONTS, 9);
  expect(result.rank).toEqual([0, 0, 0, 0, 1, 1, 2, MISSING_ROW, MISSING_ROW]);
  expect(result.dominanceCount).toEqual([0, 0, 0, 0, 3, 1, 6, 0, 0]);
  expect(result.validity).toEqual([1, 1, 1, 1, 1, 1, 1, 0, 0]);
  expect(result.crowdingDistance).toEqual([
    Infinity,
    1.1,
    Infinity,
    0.9,
    Infinity,
    Infinity,
    Infinity,
    NaN,
    NaN
  ]);
  expect(result.bestRows).toEqual([0, 2, 2, 0, 0]);
  expect(result.bestFraction).toEqual([0.6, 0, 0.4, 0, 0, 0, 0, 0, 0]);
  expect(result.status).toEqual({
    iterationCount: 3,
    converged: 1,
    iterationLimitReached: 0,
    unresolvedCount: 0,
    invalidCount: 2
  });
});

it('reports excluded and unresolved rows separately while retaining all weighted winners', () => {
  const partial = computeParetoRankingOracle(THREE_FRONTS, 1);
  expect(partial.rank).toEqual([
    0,
    0,
    0,
    0,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW
  ]);
  expect(partial.status).toEqual({
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 1,
    unresolvedCount: 3,
    invalidCount: 2
  });
  expect(partial.bestRows).toEqual([0, 2, 2, 0, 0]);
});

it('keeps signed-zero duplicates in one single-objective rank and treats constant fronts as documented', () => {
  const result = computeParetoRankingOracle(SINGLE_OBJECTIVE, 9);
  expect(result.rank).toEqual([1, 0, 0, 1, 0, 2, MISSING_ROW, MISSING_ROW, MISSING_ROW]);
  expect(result.dominanceCount).toEqual([3, 0, 0, 3, 0, 5, 0, 0, 0]);
  expect(result.crowdingDistance).toEqual([Infinity, 0, 0, Infinity, 0, Infinity, NaN, NaN, NaN]);
  expect(result.bestRows).toEqual([1, 0]);
});

it('snapshots properties and emits masked workgroup tiles, stable sorts, exact score tournaments, and fully GPU-gated rounds', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const originalRank = props.output.rank;
    props.maximumIterations = 2;
    const contributor = new GPUParetoRanking(props);
    props.maximumIterations = 8;
    props.objectiveCount = 7;
    props.output.rank = view('uint32', 1);
    props.output.status.converged = view('uint32', 3);
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.find(node => node.id.endsWith('-initialize-rows'))?.resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: originalRank})])
    );
    expect(sources.get('GPUParetoRanking-initialize-rows')).toContain('OBJECTIVE_COUNT: u32 = 2u');
    expect(sources.get('GPUParetoRanking-count-dominance')).toContain('workgroupBarrier()');
    expect(sources.get('GPUParetoRanking-count-dominance')).toContain('var<workgroup> firstTile');
    const roundNodes = nodes.filter(node =>
      /mark-front|remove-front|finish-front|front-size/.test(node.id)
    );
    expect(roundNodes).toHaveLength(8);
    for (const node of roundNodes) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    expect(nodes.some(node => node.id.includes('-sort-front-'))).toBe(true);
    expect(sources.get('GPUParetoRanking-score-weight-vectors')).toContain(
      'var accumulator: array<u32, 18>'
    );
    expect(sources.get('GPUParetoRanking-find-best-rows')).toContain('return min(first, second);');
    expect(sources.get('GPUParetoRanking-finish-front-0')).toContain(
      'removalDispatch[removalDispatchOffset] = 0u'
    );
    expect(sources.get('GPUParetoRanking-finish-front-0')).toContain('if (remainingRows == 0u)');
    const finishes = roundNodes.filter(node => node.id.includes('finish-front'));
    expect(finishes[0].condition).not.toMatchObject({
      buffer: (finishes[1].condition as {buffer: unknown}).buffer
    });
  } finally {
    device.destroy();
  }
});

it('bounds the node estimate at the largest accepted configuration', () => {
  const {device, graph, props} = createFixture(
    GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT,
    GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT,
    GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
  );
  try {
    const contributor = new GPUParetoRanking({
      ...props,
      maximumIterations: GPU_PARETO_RANKING_MAXIMUM_ITERATIONS
    });
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('refuses oversized scratch bindings before declaring work', () => {
  const {device, graph, props} = createFixture();
  try {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 100}
    });
    expect(() => new GPUParetoRanking(props).getCommandNodes(graph)).toThrow(
      'GPUParetoRanking weighted score keys needs 3240 bytes in one binding (limit 100)'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  ['dominanceCount', 'validity', 'uint32'],
  ['rank', 'validity', 'uint32'],
  ['crowdingDistance', 'rank', 'float32']
] as const)('refuses aligned shared-buffer %s and %s ports', (writable, readOnly, format) => {
  const {device, graph, props} = createFixture(2);
  try {
    const buffer = graph.createTransientBuffer({
      id: 'aligned-outputs',
      byteLength: 264,
      usage: Buffer.STORAGE
    });
    const first = graph.createDataView(buffer, {format: 'uint32', length: 2, byteOffset: 0});
    const second = graph.createDataView(buffer, {format, length: 2, byteOffset: 256});
    Object.assign(props.output, {[readOnly]: first, [writable]: second});
    expect(() => new GPUParetoRanking(props)).toThrow(
      `GPUParetoRanking output.${writable} must not share a buffer with read-only output.${readOnly} in one dispatch`
    );
  } finally {
    device.destroy();
  }
});

it('allows disjoint aligned subviews when the co-bound outputs are both writable', () => {
  const {device, graph, props} = createFixture(2);
  try {
    const buffer = graph.createTransientBuffer({
      id: 'aligned-writes',
      byteLength: 264,
      usage: Buffer.STORAGE
    });
    props.output.rank = graph.createDataView(buffer, {format: 'uint32', length: 2, byteOffset: 0});
    props.output.dominanceCount = graph.createDataView(buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 256
    });
    expect(() => new GPUParetoRanking(props)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  'different graph',
  'without STORAGE'
] as const)('rejects a late status destination %s before staging resources and can retry on the same graph', invalidKind => {
  const {device, graph, props} = createFixture();
  try {
    const correct = props.output.status.invalidCount;
    const incorrect =
      invalidKind === 'different graph'
        ? createTransientView(new GPUCommandGraph(device), 'foreign-status', 'uint32', 1)
        : graph.createDataView(
            graph.createTransientBuffer({
              id: 'non-storage-status',
              byteLength: 4,
              usage: Buffer.COPY_DST
            }),
            {format: 'uint32', length: 1}
          );
    const attempt = (invalidCount: GraphDataView<'uint32'>) =>
      graph.add(
        new GPUParetoRanking({
          ...props,
          output: {...props.output, status: {...props.output.status, invalidCount}}
        })
      );
    expect(() => attempt(incorrect)).toThrow(
      invalidKind === 'different graph'
        ? /GPUParetoRanking.*graph/
        : 'GPUParetoRanking output.status.invalidCount chunk 0 buffer usage must include Buffer.STORAGE'
    );
    expect(() => attempt(correct)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('rejects a status destination installed by a supported getter during capture', () => {
  const {device, props, view} = createFixture();
  try {
    const status = props.output.status;
    const original = status.iterationCount;
    Object.defineProperty(status, 'iterationCount', {
      get() {
        Object.assign(status, {complete: view('uint32', 1)});
        return original;
      }
    });
    expect(() => new GPUParetoRanking(props)).toThrow(
      'GPUParetoRanking output.status.complete was added or removed while output.status was being read'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  ['three fronts', THREE_FRONTS, 9],
  ['zero budget', THREE_FRONTS, 0],
  ['one objective', SINGLE_OBJECTIVE, 9],
  ['wide weight range', WIDE_WEIGHT_RANGE, 2],
  ['cancellation tie', CANCELLATION_TIE, 2],
  ['subnormal chain', SUBNORMAL_CHAIN, 2],
  ['nine objectives', NINE_OBJECTIVES, 2],
  ...PARAMETER_REPLAY.map(
    (frame, index) => [`raw parameter replay frame ${index}`, frame, 2] as const
  )
] as const)('matches the independent oracle and literal expectations for %s', (_, fixture, maximumIterations) => {
  const expected = computeParetoRankingOracle(fixture, maximumIterations);
  if (fixture.expected) expect(expected).toMatchObject(fixture.expected);
  const {status, ...outputs} = computeParetoRankingOnCPU(
    {
      ...fixture,
      parameters: fixture.rawParameters ?? getGPUParetoRankingParameterValues(fixture.settings)
    },
    {
      objectiveCount: fixture.settings.directions.length,
      weightVectorCount: fixture.settings.weights.length,
      maximumIterations
    }
  );
  expect(
    Object.fromEntries(Object.entries(outputs).map(([name, values]) => [name, Array.from(values)]))
  ).toEqual({
    ...Object.fromEntries(Object.entries(expected).filter(([name]) => name !== 'status')),
    crowdingDistance: expected.crowdingDistance.map(Math.fround),
    bestFraction: expected.bestFraction.map(Math.fround)
  });
  for (const [name, value] of Object.entries(status)) {
    expect(Array.from(value)).toEqual([expected.status[name as keyof typeof expected.status]]);
  }
});

it('executes the emitted exact score kernel for cancellation, exponent extremes and carry chains', () => {
  const maximumFloat = Math.fround(3.4028234663852886e38);
  const extremeTotal = (16n * (2n ** 24n - 1n) ** 2n) << 506n;
  for (const [fixture, sums] of [
    [WIDE_WEIGHT_RANGE, [0n, 1n << 318n]],
    [CANCELLATION_TIE, [1n << 298n, 1n << 298n]],
    [
      {
        objectives: Float32Array.of(
          ...Array<number>(16).fill(maximumFloat),
          ...Array<number>(16).fill(-maximumFloat)
        ),
        settings: {
          directions: Array<'maximize'>(16).fill('maximize'),
          weights: [Array<number>(16).fill(maximumFloat)]
        }
      },
      [extremeTotal, -extremeTotal]
    ]
  ] as const) {
    const {device, graph, props} = createFixture(2, fixture.settings.directions.length, 1);
    try {
      const nodes = new GPUParetoRanking(props).getCommandNodes(graph);
      const score = nodes.find(node => node.id.endsWith('-score-weight-vectors'))!;
      const scoreView = score.resources?.find(resource => resource.usage === 'storage-read-write');
      if (!scoreView || !('buffer' in scoreView) || !(scoreView.buffer instanceof GraphDataView)) {
        throw new Error('The Pareto score kernel must declare one writable score view');
      }
      const memory = createCPUGraphMemory();
      memory.write(props.objectives, fixture.objectives);
      memory.write(props.parameters, getGPUParetoRankingParameterValues(fixture.settings));
      memory.write(props.mask!, Uint32Array.of(1, 1));
      executeCommandNodesOnCPU(
        nodes.filter(
          node =>
            node.id.endsWith('-initialize-state') ||
            node.id.endsWith('-initialize-rows') ||
            node === score
        ),
        memory
      );
      const words = memory.readUint32(scoreView.buffer);
      for (const [row, expected] of sums.entries()) {
        const rowWords = words.subarray(row * 18, (row + 1) * 18);
        rowWords[17] ^= 0x80000000;
        const decoded = BigInt.asIntN(
          576,
          rowWords.reduceRight((total, word) => (total << 32n) | BigInt(word), 0n)
        );
        expect(decoded).toBe(expected);
      }
    } finally {
      device.destroy();
    }
  }
});

describe('crowding kernels with CPU sorting', () => {
  useCPUExecutorTestHooks();

  it('reports a tiny underflow-prone total and preserves ordinary crowding words on replay', () => {
    const {device, graph, props} = createFixture(5, 16, 1);
    try {
      const nodes = new GPUParetoRanking({...props, maximumIterations: 1}).getCommandNodes(graph);
      const publication = nodes.findIndex(node => node.id.endsWith('-publish-crowding'));
      const crowdingNodes = nodes
        .slice(0, publication + 1)
        // No row dominates another in these fixtures, so the pair pass adds zero to every count.
        .filter(node => !node.id.endsWith('-count-dominance'));
      const memory = createCPUGraphMemory();
      const ordinary = createCrowdingFixture(2);
      const underflow = createCrowdingFixture(2 ** -126);
      const mixed = createCrowdingFixture(2 ** -126);
      // Two ordinary gaps in the last objectives contribute 1/8 each to the middle row.
      for (const objective of [14, 15]) {
        mixed.objectives[16 + objective] = -2;
        mixed.objectives[3 * 16 + objective] = 2;
      }
      const exactTotal = computeParetoRankingOracle(underflow, 1).crowdingDistance[2];
      expect(new Uint32Array(Float32Array.of(exactTotal).buffer)[0]).toBe(0x00800000);
      memory.write(props.parameters, getGPUParetoRankingParameterValues(ordinary.settings));
      memory.write(props.mask!, Uint32Array.of(1, 1, 1, 1, 1));
      for (const [fixture, middleWord] of [
        [ordinary, 0x40000000],
        [underflow, 0x7fc00000],
        [mixed, 0x3e800000],
        [ordinary, 0x40000000]
      ] as const) {
        memory.write(props.objectives, fixture.objectives);
        executeCommandNodesOnCPU(crowdingNodes, memory);
        expect(memory.readUint32(props.output.crowdingDistance)).toEqual(
          Uint32Array.of(0x7f800000, 0x41000000, middleWord, 0x41000000, 0x7f800000)
        );
      }
    } finally {
      device.destroy();
    }
  });
});

it('executes zero workgroups in every round stage after an early stop, including on replay', () => {
  const {device, graph, props} = createFixture(4, 1, 1);
  try {
    const nodes = new GPUParetoRanking({...props, maximumIterations: 4}).getCommandNodes(graph);
    // All supplied rows are identical. The initial pair pass would add zero to every
    // count, which lets the interpreter exercise the gates without a workgroup barrier.
    const roundNodes = nodes
      .slice(
        0,
        nodes.findIndex(node => node.id.endsWith('-initialize-crowding'))
      )
      .filter(node => !node.id.endsWith('-count-dominance'));
    const memory = createCPUGraphMemory();
    memory.write(props.objectives, Float32Array.of(1, 1, 1, 1));
    memory.write(props.parameters, Float32Array.of(1, 1));
    for (const [mask, workInFirstRound] of [
      [Uint32Array.of(1, 1, 1, 1), 1],
      [new Uint32Array(4), 0],
      [Uint32Array.of(1, 1, 1, 1), 1]
    ] as const) {
      memory.write(props.mask!, mask);
      memory.workgroupCounts.clear();
      executeCommandNodesOnCPU(roundNodes, memory);
      for (const stage of ['mark-front', 'front-size', 'remove-front', 'finish-front']) {
        expect(memory.workgroupCounts.get(`GPUParetoRanking-${stage}-0`)).toBe(workInFirstRound);
        for (let round = 1; round < 4; round++) {
          expect(memory.workgroupCounts.get(`GPUParetoRanking-${stage}-${round}`)).toBe(0);
        }
      }
    }
  } finally {
    device.destroy();
  }
});

it('publishes exact scores and named status through the CPU graph operation', async () => {
  const device = createNullWebGPUDevice();
  const fixture = CANCELLATION_TIE;
  const output = {
    rank: 'rank',
    dominanceCount: 'dominanceCount',
    validity: 'validity',
    crowdingDistance: 'crowdingDistance',
    bestRows: 'bestRows',
    bestFraction: 'bestFraction',
    status: {
      iterationCount: 'iterationCount',
      converged: 'converged',
      iterationLimitReached: 'iterationLimitReached',
      unresolvedCount: 'unresolvedCount',
      invalidCount: 'invalidCount'
    }
  };
  const {status, ...rowOutputs} = output;
  try {
    const result = await runOperationGraph(device, {
      inputs: {
        objectives: {format: 'float32', values: fixture.objectives},
        parameters: {
          format: 'float32',
          values: getGPUParetoRankingParameterValues(fixture.settings)
        }
      },
      outputs: [...Object.values(rowOutputs), ...Object.values(status)],
      operations: [
        new CPUParetoRankingOperation({
          rowCount: 2,
          objectiveCount: 3,
          weightVectorCount: 1,
          maximumIterations: 0,
          objectives: 'objectives',
          parameters: 'parameters',
          output
        })
      ]
    });
    expect(result['bestRows']).toEqual(Uint32Array.of(0));
    expect(result['bestFraction']).toEqual(Float32Array.of(1, 0));
    expect(result['rank']).toEqual(Uint32Array.of(MISSING_ROW, MISSING_ROW));
    expect(result['iterationCount']).toEqual(Uint32Array.of(0));
    expect(result['converged']).toEqual(Uint32Array.of(0));
    expect(result['iterationLimitReached']).toEqual(Uint32Array.of(1));
    expect(result['unresolvedCount']).toEqual(Uint32Array.of(2));
    expect(result['invalidCount']).toEqual(Uint32Array.of(0));
  } finally {
    device.destroy();
  }
});
