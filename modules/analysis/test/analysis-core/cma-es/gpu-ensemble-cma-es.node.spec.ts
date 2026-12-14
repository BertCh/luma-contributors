// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {CPUEnsembleCMAESBatchOperation} from '../../../src/analysis-core/cma-es/cpu-ensemble-cma-es-batch-operation';
import {computeEnsembleCMAESOnCPU} from '../../../src/analysis-core/cma-es/cpu-ensemble-cma-es';
import type {GPUEnsembleCMAESOptions} from '../../../src/analysis-core/cma-es/ensemble-cma-es-parameters';
import {
  GPUEnsembleCMAES,
  type GPUEnsembleCMAESProps
} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es';
import {GPUEnsembleCMAESBatchOperation} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es-batch-operation';
import {
  GPUEnsembleCMAESBatch,
  type GPUEnsembleCMAESModel
} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es-batch';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  SENTINEL,
  createSearchFixture,
  createSearchOutput,
  getLossModel
} from './ensemble-cma-es-fixture';
import {
  getAffineCovariance,
  getFirstCMAESDistribution,
  getRosenbrockLoss,
  getSphereLoss
} from './ensemble-cma-es-oracle';

const OPTIONS: GPUEnsembleCMAESOptions = {
  initialParameters: [0, 0],
  initialStepSize: 1,
  populationSize: 4,
  maximumIterations: 2,
  seed: 37
};

function createNoOp<Parameters>(_graph: GPUCommandGraph<Parameters>) {
  return {
    type: 'compute',
    id: 'noop',
    compile: () => ({encode: () => {}})
  } satisfies GPUCommandGraphComputeNode<Parameters>;
}

const INVALID_PROPS: readonly [Partial<GPUEnsembleCMAESProps>, string][] = [
  [{initialParameters: []}, 'initialParameters.length must be an integer in [1, 100]'],
  [
    {initialParameters: Array<number>(101).fill(0)},
    'initialParameters.length must be an integer in [1, 100]'
  ],
  [{initialParameters: [0, 1e50]}, 'initialParameters[1] must be a finite number'],
  [{initialStepSize: 0}, 'initialStepSize must be a finite number'],
  [{initialStepSize: 1e-80}, 'initialStepSize must be a finite number'],
  [{initialStepSize: Infinity}, 'initialStepSize must be a finite number'],
  [{populationSize: 1}, 'populationSize must be an integer in [2, 256]'],
  [{populationSize: 257}, 'populationSize must be an integer in [2, 256]'],
  [{maximumIterations: -1}, 'maximumIterations must be an integer in [0, 4096]'],
  [{maximumIterations: 4097}, 'maximumIterations must be an integer in [0, 4096]'],
  [{seed: 0x100000000}, 'seed must be an integer in [0, 4294967295]'],
  [
    {strategy: 'random' as GPUEnsembleCMAESOptions['strategy']},
    'strategy must be cma-es or particle-swarm'
  ],
  [{targetScore: Infinity}, 'targetScore must be finite when supplied'],
  [{device: undefined}, 'device must be WebGPU'],
  [{batch: undefined}, 'batch must supply parameters, seed and scores'],
  [{output: undefined}, 'output must supply parameters and score'],
  [{addModelNodes: undefined}, 'addModelNodes must supply a GPU model adapter'],
  [{maximumModelCommandNodes: 0}, 'maximumModelCommandNodes must be an integer'],
  [{maximumModelCommandNodes: 32767}, 'estimated command node count must be at most 32768'],
  [
    {output: {parameters: new Float32Array(1), score: new Float32Array(1)}},
    'output.parameters must be a Float32Array of at least 2 elements'
  ],
  [
    {output: {parameters: new Float32Array(2), score: new Float32Array(2)}},
    'output.score must be a Float32Array of exactly one element'
  ]
];

it.each(INVALID_PROPS)('refuses invalid construction options %j', (invalid, message) => {
  const fixture = createSearchFixture(createNullWebGPUDevice(), [0, 0], 4);
  try {
    expect(() => new GPUEnsembleCMAES({...fixture.props, ...invalid})).toThrow(
      `ensemble-cma-es ${message}`
    );
  } finally {
    fixture.destroy();
  }
});

it('refuses aliased, undersized, missing and wrongly flagged borrowed buffers', () => {
  const device = createNullWebGPUDevice();
  const fixture = createSearchFixture(device, [0, 0], 4);
  const storage = device.createBuffer({byteLength: 32, usage: Buffer.STORAGE});
  const {batch} = fixture.props;
  try {
    expect(
      () => new GPUEnsembleCMAES({...fixture.props, batch: {...batch, parameters: batch.seed}})
    ).toThrow('ensemble-cma-es batch.parameters must hold at least 32 bytes');
    expect(
      () => new GPUEnsembleCMAES({...fixture.props, batch: {...batch, seed: storage}})
    ).toThrow('ensemble-cma-es batch.seed must have STORAGE and COPY_DST usage');
    expect(
      () => new GPUEnsembleCMAES({...fixture.props, batch: {...batch, scores: storage}})
    ).toThrow('ensemble-cma-es batch.scores must have STORAGE and COPY_SRC usage');
    expect(
      () => new GPUEnsembleCMAES({...fixture.props, batch: {...batch, seed: batch.parameters}})
    ).toThrow(
      'ensemble-cma-es batch.parameters, batch.seed and batch.scores must use distinct buffers'
    );
    const shared = new Float32Array(2);
    expect(
      () =>
        new GPUEnsembleCMAES({
          ...fixture.props,
          output: {parameters: shared, score: shared.subarray(1)}
        })
    ).toThrow('ensemble-cma-es output.parameters and output.score must be disjoint');
    storage.destroy();
    expect(
      () => new GPUEnsembleCMAES({...fixture.props, batch: {...batch, seed: storage}})
    ).toThrow('ensemble-cma-es batch.seed must be a live buffer on device');
  } finally {
    storage.destroy();
    fixture.destroy();
  }
});

it('requires a bounded adapter write to scores and keeps the seed and parameters read-only', () => {
  const device = createNullWebGPUDevice();
  const fixture = createSearchFixture(device, [0, 0], 4);
  const adapters: readonly [GPUEnsembleCMAESModel, string][] = [
    [() => null as unknown as readonly [], 'addModelNodes must return an array of nodes'],
    [() => [], 'addModelNodes command count must be an integer in [1, 1]'],
    [
      ({graph}) => [createNoOp(graph), createNoOp(graph)],
      'addModelNodes command count must be an integer in [1, 1]'
    ],
    [
      ({graph}) => {
        const node = createNoOp(graph);
        return [{...node, type: 'render'} as unknown as typeof node];
      },
      'addModelNodes must return compute or copy nodes'
    ],
    [({graph}) => [createNoOp(graph)], 'addModelNodes must declare a write to scores'],
    [
      ({graph, seed}) => [
        {...createNoOp(graph), resources: [{buffer: seed, usage: 'storage-write'}]}
      ],
      'addModelNodes must treat parameters and seed as read-only'
    ],
    [
      ({graph, parameters, scores}) => {
        const noOp = createNoOp(graph);
        graph.add({
          ...noOp,
          id: 'hidden-write',
          resources: [{buffer: parameters, usage: 'storage-write'}]
        });
        return [{...noOp, resources: [{buffer: scores, usage: 'storage-write'}]}];
      },
      'addModelNodes must return nodes without scheduling or compiling the graph'
    ]
  ];
  try {
    for (const [addModelNodes, message] of adapters) {
      const optimizer = new GPUEnsembleCMAES({...fixture.props, addModelNodes});
      expect(() => optimizer.getCommandNodes(new GPUCommandGraph(device))).toThrow(
        `ensemble-cma-es ${message}`
      );
      optimizer.destroy();
    }
    const optimizer = new GPUEnsembleCMAES(fixture.props);
    expect(() => optimizer.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
      'ensemble-cma-es graph must use the optimizer device'
    );
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 16});
    expect(() => optimizer.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'ensemble-cma-es batch.parameters needs 32 bytes in one binding (limit 16)'
    );
    optimizer.destroy();
  } finally {
    fixture.destroy();
  }
});

it('preflights an offset batch binding before invoking its model adapter', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 32});
  const graph = new GPUCommandGraph<{frame: number}>(device);
  const parameterBuffer = graph.createTransientBuffer({
    id: 'parameters',
    byteLength: 48,
    usage: Buffer.STORAGE
  });
  const seedBuffer = graph.createTransientBuffer({
    id: 'seed',
    byteLength: 4,
    usage: Buffer.STORAGE
  });
  const scoreBuffer = graph.createTransientBuffer({
    id: 'scores',
    byteLength: 16,
    usage: Buffer.STORAGE
  });
  const batch = new GPUEnsembleCMAESBatch({
    parameterCount: 2,
    populationSize: 4,
    parameters: graph.createDataView(parameterBuffer, {
      format: 'float32',
      length: 8,
      byteOffset: 16
    }),
    seed: graph.createDataView(seedBuffer, {format: 'uint32', length: 1}),
    scores: graph.createDataView(scoreBuffer, {format: 'float32', length: 4}),
    maximumModelCommandNodes: 1,
    addModelNodes: () => {
      throw new Error('batch storage preflight must run before adapter declaration');
    }
  });
  expect(() => graph.add(batch)).toThrow(
    'ensemble-cma-es parameters chunk 0 needs 48 bytes in one binding (limit 32)'
  );
});

it('snapshots dimensions and declares one bounded score clear before one forward batch', () => {
  const device = createNullWebGPUDevice();
  const initialParameters = [0, 0];
  const fixture = createSearchFixture(device, initialParameters, 4);
  const props = {...fixture.props, maximumIterations: 4096};
  const optimizer = new GPUEnsembleCMAES(props);
  try {
    initialParameters.push(0);
    props.populationSize = 32;
    props.addModelNodes = () => [];
    const nodes = optimizer.getCommandNodes(new GPUCommandGraph(device));
    expect(optimizer.estimatedCommandNodeCount).toBe(3);
    expect(nodes).toHaveLength(2);
    const [clear, model] = nodes;
    expect(clear.id).toBe('ensemble-cma-es-clear-scores');
    expect(clear.type === 'compute' && clear.kernel?.source).toContain('0x7fc00000u');
    expect(clear.workload?.writeByteLength).toBe(16);
    expect(model.type === 'compute' && model.kernel?.source).toContain('index * 2u');
  } finally {
    optimizer.destroy();
    fixture.destroy();
  }
});

it('captures returned nodes and resource uses before the caller mutates them', () => {
  const device = createNullWebGPUDevice();
  const fixture = createSearchFixture(device, [0, 0], 4);
  let mutate = () => {};
  const optimizer = new GPUEnsembleCMAES({
    ...fixture.props,
    addModelNodes: ({graph, parameters, scores}) => {
      const resource = {buffer: scores, usage: 'storage-write' as const};
      const node = {
        ...createNoOp(graph),
        id: 'captured-model',
        resources: [resource]
      };
      mutate = () => {
        resource.buffer = parameters;
        node.id = 'mutated-model';
        node.resources?.splice(0);
      };
      return [node];
    }
  });
  try {
    const nodes = optimizer.getCommandNodes(new GPUCommandGraph(device));
    mutate();
    expect(nodes[1].id).toBe('captured-model');
    expect(nodes[1].resources).toHaveLength(1);
    expect(nodes[1].resources?.[0]).toMatchObject({
      buffer: {buffer: {id: 'ensemble-cma-es-scores'}}
    });
  } finally {
    optimizer.destroy();
    fixture.destroy();
  }
});

it('validates the same named ports for both batch operations', () => {
  const props = {
    parameterCount: 2,
    populationSize: 4,
    maximumModelCommandNodes: 1,
    parameters: 'candidates',
    seed: 'seed',
    scores: 'losses',
    addModelNodes: getLossModel('scores[scoresOffset + index] = 1.0;'),
    evaluateModel: () => {}
  };
  for (const Operation of [GPUEnsembleCMAESBatchOperation, CPUEnsembleCMAESBatchOperation]) {
    expect(() => new Operation({...props, scores: 'candidates'})).toThrow(
      'ensemble-cma-es outputs.scores must name a graph value ("candidates") that no other port uses'
    );
  }
  expect(() => new CPUEnsembleCMAESBatchOperation({...props, evaluateModel: undefined})).toThrow(
    'ensemble-cma-es evaluateModel must supply a CPU model adapter'
  );
  expect(() => new GPUEnsembleCMAESBatchOperation({...props, addModelNodes: undefined})).toThrow(
    'ensemble-cma-es addModelNodes must supply a GPU model adapter'
  );
});

it('checks the independent objectives at hand-computable points', () => {
  expect(getSphereLoss([2, -1, 0.5])).toBe(0);
  expect(getSphereLoss([4, 2, 1.5])).toBe(14);
  expect(getRosenbrockLoss([1, 1])).toBe(0);
  expect(getRosenbrockLoss([-1, 1])).toBe(4);
  expect(getRosenbrockLoss([0, 1])).toBe(101);
});

it('recovers the first adapted CMA covariance and scale from the next seeded population', () => {
  function getPopulations(adapt: boolean) {
    const populations: number[][] = [];
    const output = createSearchOutput(2);
    const status = computeEnsembleCMAESOnCPU(
      OPTIONS,
      ({parameters, scores, iterationIndex}) => {
        populations.push(Array.from(parameters));
        if (iterationIndex === 0) {
          scores.set([adapt ? -1 : NaN, -Infinity, -2, Infinity]);
        }
      },
      output
    );
    expect(status).toMatchObject({iterationCount: 2, invalidCount: adapt ? 6 : 7, validity: 1});
    expect(Array.from(output.parameters)).toEqual([...populations[0].slice(4, 6), SENTINEL]);
    expect(output.score[0]).toBe(-2);
    return populations;
  }

  const [first, adapted] = getPopulations(true);
  const [repeated, unchanged] = getPopulations(false);
  expect(first).toEqual(repeated);
  expect(getPopulations(true)[1]).toEqual(adapted);
  const distribution = getFirstCMAESDistribution(first.slice(4, 6), first.slice(0, 2));
  const covariance = getAffineCovariance(unchanged, adapted, distribution.mean);
  covariance.forEach((value, index) => {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - distribution.covariance[index])).toBeLessThan(2e-6);
  });
});

it('retains the first tied candidate, counts failed scores and detects the target on the last batch', () => {
  const output = createSearchOutput(2);
  let expected: number[] = [];
  const status = computeEnsembleCMAESOnCPU(
    {...OPTIONS, targetScore: -1},
    context => {
      const {parameters, scores, iterationIndex} = context;
      if (iterationIndex === 1) expected = Array.from(parameters.slice(2, 4));
      scores.set([NaN, 1 - 2 * iterationIndex, 1 - 2 * iterationIndex, -Infinity]);
    },
    output
  );
  expect(status).toEqual({
    validity: 1,
    iterationCount: 2,
    converged: 1,
    iterationLimitReached: 0,
    invalidCount: 4,
    numericalFailure: 0,
    approximation: 1
  });
  expect(output.score[0]).toBe(-1);
  expect(Array.from(output.parameters)).toEqual([...expected, SENTINEL]);
});

it('publishes NaN for zero budget and for all failures without touching output tails', () => {
  for (const maximumIterations of [0, 2]) {
    const output = createSearchOutput(2);
    let calls = 0;
    expect(
      computeEnsembleCMAESOnCPU({...OPTIONS, maximumIterations}, () => calls++, output)
    ).toEqual({
      validity: 0,
      iterationCount: maximumIterations,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 4 * maximumIterations,
      numericalFailure: 0,
      approximation: 1
    });
    expect(calls).toBe(maximumIterations);
    expect(Array.from(output.parameters)).toEqual([NaN, NaN, SENTINEL]);
    expect(output.score[0]).toBeNaN();
  }
  expect(() => computeEnsembleCMAESOnCPU(OPTIONS, null as never, createSearchOutput(2))).toThrow(
    'ensemble-cma-es evaluateModel must supply a CPU model adapter'
  );
});

it('skips GPU declaration entirely on a zero budget', async () => {
  const fixture = createSearchFixture(createNullWebGPUDevice(), [0, 0], 4);
  const optimizer = new GPUEnsembleCMAES({
    ...fixture.props,
    maximumIterations: 0,
    addModelNodes: () => {
      throw new Error('unexpected model declaration');
    }
  });
  try {
    expect(await optimizer.run()).toMatchObject({
      validity: 0,
      iterationCount: 0,
      iterationLimitReached: 1
    });
    expect(Array.from(fixture.props.output.parameters)).toEqual([NaN, NaN, SENTINEL]);
    expect(fixture.props.output.score[0]).toBeNaN();
    optimizer.destroy();
    await expect(optimizer.run()).rejects.toThrow('ensemble-cma-es optimizer must be live');
  } finally {
    optimizer.destroy();
    fixture.destroy();
  }
});

it('steers the swarm toward a finite global best and keeps its incumbent after a failed batch', () => {
  function getPopulations(hasBest: boolean) {
    const populations: number[][] = [];
    const output = createSearchOutput(2);
    const status = computeEnsembleCMAESOnCPU(
      {...OPTIONS, strategy: 'particle-swarm'},
      context => {
        populations.push(Array.from(context.parameters));
        if (hasBest && context.iterationIndex === 0) {
          context.scores.set([-Infinity, -1, NaN, NaN]);
        }
      },
      output
    );
    if (hasBest) {
      expect(status).toMatchObject({validity: 1, invalidCount: 7, iterationLimitReached: 1});
      expect(Array.from(output.parameters)).toEqual([...populations[0].slice(2, 4), SENTINEL]);
      expect(output.score[0]).toBe(-1);
    }
    return populations;
  }

  const [initial, steered] = getPopulations(true);
  const [repeated, coasted] = getPopulations(false);
  expect(initial).toEqual(repeated);
  expect(steered.slice(2, 4)).toEqual(coasted.slice(2, 4));
  expect(steered).not.toEqual(coasted);
  steered.forEach((position, index) => {
    const attraction = initial[2 + (index % 2)] - initial[index];
    const socialDisplacement = position - coasted[index];
    expect(attraction * socialDisplacement).toBeGreaterThanOrEqual(-1e-7);
    // The social increment's magnitude is bounded by chi * 2.05 < 1.5 times the attraction.
    expect(Math.abs(socialDisplacement)).toBeLessThanOrEqual(1.5 * Math.abs(attraction) + 2e-7);
  });
});

it.each([
  [
    'cma-es',
    [
      -2.40596581, 1.01372564, -1.02783024, 0.64391237, -1.26013517, 1.60471714, -0.52508825,
      0.9694711
    ]
  ],
  [
    'particle-swarm',
    [
      -0.53521311, -1.17159009, -0.34475708, -0.70683205, -0.37326416, -0.56736851, -1.61251509,
      -1.10685039
    ]
  ]
] as const)('matches the independently pinned third %s population', (strategy, expected) => {
  // The CMA fixture uses the closed-form 2x2 SPD inverse square root and analytic eigenvectors.
  // The swarm fixture uses exact Philox products and the scalar Clerc–Kennedy motion equation.
  let third: number[] = [];
  computeEnsembleCMAESOnCPU(
    {...OPTIONS, strategy, maximumIterations: 3},
    context => {
      const {parameters, scores, iterationIndex} = context;
      if (iterationIndex === 2) third = Array.from(parameters);
      if (strategy === 'cma-es') {
        if (iterationIndex === 0) scores.set([-1, -Infinity, -2, Infinity]);
        if (iterationIndex === 1) scores.set([3, 1, 2, 4]);
      } else if (iterationIndex === 0) {
        // Particle 2 carries this personal best through the failed second generation.
        scores.set([-Infinity, -1, 2, NaN]);
      }
    },
    createSearchOutput(2)
  );
  expect(third).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Math.abs(third[index] - value)).toBeLessThan(2e-6);
  }
});

it('scores and publishes the actual uploaded rows when tiny latent steps collapse in float32', () => {
  const output = createSearchOutput(1);
  const status = computeEnsembleCMAESOnCPU(
    {
      ...OPTIONS,
      initialParameters: [1],
      initialStepSize: 1e-9,
      maximumIterations: 3
    },
    ({parameters, scores}) => {
      expect(Array.from(parameters)).toEqual([1, 1, 1, 1]);
      scores.fill(parameters[0] ** 2);
    },
    output
  );
  expect(status).toMatchObject({validity: 1, iterationCount: 3, invalidCount: 0});
  expect(Array.from(output.parameters)).toEqual([1, SENTINEL]);
  expect(output.score[0]).toBe(1);
});

it('rejects a delayed CPU writer before it can affect published scores', async () => {
  const output = createSearchOutput(2);
  let calls = 0;
  expect(() =>
    computeEnsembleCMAESOnCPU(
      OPTIONS,
      async ({scores}) => {
        calls++;
        await Promise.resolve();
        scores.fill(0);
      },
      output
    )
  ).toThrow('ensemble-cma-es evaluateModel must complete synchronously');
  await Promise.resolve();
  expect(calls).toBe(1);
  expect(Array.from(output.parameters)).toEqual([SENTINEL, SENTINEL, SENTINEL]);
  expect(output.score[0]).toBe(SENTINEL);
});

it('reports numerical failure before submitting a population with overflowing float32 coordinates', () => {
  // At seed 37 the first two swarm offsets are about -0.244 and -0.855 times the step.
  // With center -3e38 the first row is finite and the second overflows float32.
  const output = createSearchOutput(1);
  const status = computeEnsembleCMAESOnCPU(
    {
      ...OPTIONS,
      initialParameters: [-3e38],
      initialStepSize: 1e38,
      strategy: 'particle-swarm'
    },
    () => {
      throw new Error('overflowing population must not reach the model');
    },
    output
  );
  expect(status).toMatchObject({
    validity: 0,
    iterationCount: 0,
    invalidCount: 0,
    numericalFailure: 1,
    iterationLimitReached: 0
  });
  expect(output.score[0]).toBeNaN();
});
