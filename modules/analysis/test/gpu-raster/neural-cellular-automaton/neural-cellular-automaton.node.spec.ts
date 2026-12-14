// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type ComputePass, type ComputePipeline, type Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralCellularAutomaton,
  type GPUNeuralCellularAutomatonProps
} from '../../../src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton';
import {
  getGPUNeuralCellularAutomatonNetworkLayout,
  getGPUNeuralCellularAutomatonParameterValues,
  type GPUNeuralCellularAutomatonParameterOptions
} from '../../../src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters';
import {
  auditKernelCase,
  formatKernelAuditFindings,
  getKernelAuditResultFailures
} from '../../analysis-core/kernel-audit/kernel-audit-runner';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {NEURAL_CELLULAR_AUTOMATON_AUDIT_CASE} from './neural-cellular-automaton-kernel-audit';
import {
  makeBiasModel,
  makeIdentityFeatureModel,
  makeNotebookUpdateFixture,
  perceiveReference,
  referenceUpdatesCell,
  stepReference
} from './neural-cellular-automaton-reference';

const ID = 'neural-cellular-automaton';

function stubComputePipelines(device: Device) {
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: () => ({hash: '', destroy() {}}) as unknown as ComputePipeline
  });
}

function setup(width = 5, height = 3, hiddenWidth = 4) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewIndex = 0;
  const view = <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number,
    byteStride = 4
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: `view-${viewIndex++}`,
        byteLength: length * byteStride,
        usage: Buffer.STORAGE
      }),
      {format, length, byteStride}
    );
  const props: GPUNeuralCellularAutomatonProps = {
    grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    state: view('float32', width * height * 3),
    generation: view('uint32', 1),
    channelCount: 3,
    hiddenWidth,
    maximumSteps: 3,
    modelParameters: view('float32', 13 * hiddenWidth + 3),
    parameters: view('uint32', 5),
    output: {status: {iterationCount: view('uint32', 1), complete: view('uint32', 1)}}
  };
  return {device, graph, props, view};
}

it('refuses out-of-range shapes and budgets with the contributor ID and limit', () => {
  const {device, props} = setup();
  try {
    const cases: [Partial<GPUNeuralCellularAutomatonProps>, string][] = [
      [{grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers'],
      [
        {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
        'grid affine must be six finite values'
      ],
      [{channelCount: 0}, 'channelCount must be an integer in [1, 32]'],
      [{channelCount: 33}, 'channelCount must be an integer in [1, 32]'],
      [{hiddenWidth: 257}, 'hiddenWidth must be an integer in [1, 256]'],
      [{maximumSteps: 0}, 'maximumSteps must be an integer in [1, 64]'],
      [{maximumSteps: 65}, 'maximumSteps must be an integer in [1, 64]'],
      [
        {
          grid: {...props.grid, width: 512, height: 512},
          channelCount: 32,
          hiddenWidth: 256,
          maximumSteps: 64
        },
        'grid, channelCount, hiddenWidth and maximumSteps multiply-accumulate count must be at most 5000000000'
      ],
      [
        {
          grid: {...props.grid, width: 1024, height: 512},
          channelCount: 1,
          hiddenWidth: 1,
          maximumSteps: 64
        },
        'grid, channelCount, hiddenWidth and maximumSteps scratchByteLength must be at most 268435456'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPUNeuralCellularAutomaton({...props, ...overrides})).toThrow(
        `${ID} ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('refuses malformed, transient and aliased ports and verifies graph ownership and device preflight', () => {
  const {device, graph, props, view} = setup();
  try {
    const cases: [Partial<GPUNeuralCellularAutomatonProps>, string][] = [
      [{state: view('float32', 44)}, 'state must have 45 rows'],
      [
        {state: view('uint32', 45) as never},
        'state must be packed, uint32-aligned float32 GPU data'
      ],
      [{state: view('float32', 45, 8)}, 'state must be packed'],
      [{generation: view('uint32', 2)}, 'generation must have 1 rows'],
      [{parameters: view('uint32', 4)}, 'parameters must have 5 rows'],
      [{modelParameters: view('float32', 54)}, 'modelParameters must have 55 rows'],
      [{output: undefined as never}, 'output.status must supply iterationCount and complete'],
      [
        {output: {status: {...props.output.status, converged: view('uint32', 1)}} as never},
        'output.status.converged has no writer; supported fields: iterationCount, complete'
      ],
      [
        {output: {status: {...props.output.status, complete: undefined as never}}},
        'output.status.complete must be one packed view'
      ],
      [
        {output: {status: {...props.output.status, iterationCount: view('uint32', 2)}}},
        'output.status.iterationCount must have 1 rows'
      ],
      [
        {generation: createTransientView(graph, 'transient-generation', 'uint32', 1)},
        'generation must use imported persistent storage'
      ],
      [
        {state: createTransientView(graph, 'transient-state', 'float32', 45)},
        'state must use imported persistent storage'
      ],
      [{output: {status: {...props.output.status, complete: props.generation}}}, 'aligned binding'],
      [
        {
          parameters: graph.createDataView(props.generation.buffer, {
            format: 'uint32',
            length: 1
          }),
          generation: graph.createDataView(props.parameters.buffer, {
            format: 'uint32',
            length: 1
          })
        },
        'parameters must have 5 rows'
      ],
      [
        {
          generation: graph.createDataView(props.parameters.buffer, {
            format: 'uint32',
            length: 1
          })
        },
        'outputs must not share buffers with inputs: generation conflicts with parameters'
      ]
    ];
    for (const [overrides, message] of cases) {
      const construct = () => new GPUNeuralCellularAutomaton({...props, ...overrides});
      expect(construct).toThrow(message);
      expect(construct).toThrow(/^neural-cellular-automaton /);
    }
    const contributor = new GPUNeuralCellularAutomaton(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      `${ID} views must belong to the target graph`
    );
    Object.assign(device.limits, {maxStorageBufferBindingSize: 500});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /neural-cellular-automaton.*perception.*540/
    );
    Object.assign(device.limits, {
      maxStorageBufferBindingSize: 134217728,
      maxStorageBuffersPerShaderStage: 7
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${ID} maxStorageBuffersPerShaderStage must be an integer in [8, 4294967295]`
    );
  } finally {
    device.destroy();
  }
});

it('packs replay controls and resolves alpha names against a snapshotted channel layout', () => {
  const channelNames = ['alpha', 'blue'];
  const namedLayout = getGPUNeuralCellularAutomatonNetworkLayout(channelNames);
  channelNames[0] = 'changed';
  expect(namedLayout.channelNames).toEqual(['alpha', 'blue']);
  for (const names of [
    ['red', 'red'],
    ['red', ' ']
  ]) {
    expect(() => getGPUNeuralCellularAutomatonNetworkLayout(names)).toThrow(
      `${ID} channelNames must contain one unique nonempty name per channel`
    );
  }
  const cases: [Partial<GPUNeuralCellularAutomatonParameterOptions>, string][] = [
    [{stepCount: 65}, 'stepCount must be an integer in [0, 64]'],
    [{seed: 2 ** 32}, 'seed must be an integer in [0, 4294967295]'],
    [{updateProbability: Infinity}, 'updateProbability must be a finite number in [0, 1]'],
    [{updateProbability: -Number.MIN_VALUE}, 'updateProbability must be a finite number in [0, 1]'],
    [{aliveThreshold: NaN}, 'aliveThreshold must be a finite number in [0, 1]'],
    [{alphaChannel: 2}, 'alphaChannel must be an integer in [0, 1]'],
    [{alphaChannel: 'missing'}, 'alphaChannel must match one of layout.channelNames']
  ];
  for (const [overrides, message] of cases) {
    expect(() =>
      getGPUNeuralCellularAutomatonParameterValues(namedLayout, {stepCount: 2, ...overrides})
    ).toThrow(`${ID} ${message}`);
  }
  expect(getGPUNeuralCellularAutomatonParameterValues(namedLayout, {stepCount: 2})).toEqual(
    Uint32Array.of(2, 0, 2 ** 23, 0x3dcccccd, 0)
  );
  expect(
    getGPUNeuralCellularAutomatonParameterValues(namedLayout, {
      stepCount: 0,
      seed: 47,
      updateProbability: 2 ** -30,
      aliveThreshold: 1,
      alphaChannel: 'blue'
    })
  ).toEqual(Uint32Array.of(0, 47, 1, 0x3f800000, 1));
  const layout = getGPUNeuralCellularAutomatonNetworkLayout(16);
  expect(
    layout.layers.map(({inputWidth, width, weightOffset, biasOffset, activation}) => [
      inputWidth,
      width,
      weightOffset,
      biasOffset,
      activation
    ])
  ).toEqual([
    [48, 128, 0, 6144, 'relu'],
    [128, 16, 6272, 8320, 'identity']
  ]);
  expect(layout.parameterCount).toBe(8336);
  expect(getGPUNeuralCellularAutomatonParameterValues(layout, {stepCount: 1})[4]).toBe(3);
});

it('rejects inherited and non-enumerable status destinations without a writer', () => {
  const {device, props, view} = setup();
  try {
    const invalidCount = view('uint32', 1);
    const inheritedStatus = Object.assign(Object.create({invalidCount}), props.output.status);
    const nonEnumerableStatus = Object.defineProperty({...props.output.status}, 'invalidCount', {
      value: invalidCount
    });
    for (const status of [inheritedStatus, nonEnumerableStatus]) {
      expect(() => new GPUNeuralCellularAutomaton({...props, output: {status}})).toThrow(
        `${ID} output.status.invalidCount has no writer; supported fields: iterationCount, complete`
      );
    }
  } finally {
    device.destroy();
  }
});

it('reads a getter-backed status map once and publishes to the validated views', () => {
  const {device, graph, props, view} = setup();
  try {
    const status = props.output.status;
    const supplied = Object.create({iterationCount: status.iterationCount});
    Object.defineProperty(supplied, 'complete', {value: status.complete});
    const replacement = {
      iterationCount: view('uint32', 1),
      complete: view('uint32', 1),
      converged: view('uint32', 1)
    };
    let reads = 0;
    const contributor = new GPUNeuralCellularAutomaton({
      ...props,
      output: {
        get status() {
          return ++reads === 1 ? supplied : replacement;
        }
      }
    });
    const publication = contributor
      .getCommandNodes(graph)
      .find(node => node.id === `${ID}-publish`);
    const boundViews = publication?.resources?.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(reads).toBe(1);
    expect(boundViews).toContain(status.iterationCount);
    expect(boundViews).toContain(status.complete);
    expect(boundViews).not.toContain(replacement.complete);
    expect(boundViews).not.toContain(replacement.iterationCount);
  } finally {
    device.destroy();
  }
});

it('parses the shaders and gates each step, including its advance and commit', () => {
  const {device, graph, props} = setup();
  try {
    const contributor = new GPUNeuralCellularAutomaton(props);
    // Compile-time props and nested maps are snapshotted.
    props.grid.width = 1;
    props.output.status.complete = props.generation;
    props.maximumSteps = 1;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(42);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.condition === undefined).map(node => node.id)).toEqual([
      `${ID}-clear-dispatch`,
      `${ID}-initialize`,
      `${ID}-publish`
    ]);
    const parsed = getParsedKernelSources(nodes);
    expect(parsed.get(`${ID}-clear-dispatch`)).toContain(
      'evenDispatch[evenDispatchOffset + index] = 0u'
    );
    expect(parsed.get(`${ID}-clear-dispatch`)).toContain(
      'oddDispatch[oddDispatchOffset + index] = 0u'
    );
    expect(parsed.get(`${ID}-initialize`)).toContain('if (valid && requestedSteps > 0u)');
    expect(parsed.get(`${ID}-step-0-candidate`)).toContain(
      'generation[generationOffset] + committedSteps'
    );
    expect(parsed.get(`${ID}-step-0-candidate`)).toBe(parsed.get(`${ID}-step-2-candidate`));
    const advanceSource = parsed.get(`${ID}-step-0-advance`);
    expect(advanceSource).toBe(parsed.get(`${ID}-step-2-advance`));
    expect(advanceSource).toContain('if (committedSteps < runState[runStateOffset])');
    expect(parsed.get(`${ID}-step-0-commit`)).toContain('previouslyAlive');
    expect(Math.max(...[...parsed.values()].map(getStorageBindingCount))).toBe(8);
    const advances = nodes.filter(node => node.id.endsWith('-advance'));
    const commits = nodes.filter(node => node.id.endsWith('-commit'));
    for (const [step, advance] of advances.entries()) {
      const stepNodes = nodes.filter(node => node.id.startsWith(`${ID}-step-${step}-`));
      expect(stepNodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(13);
      expect(
        stepNodes.filter(node => node.workload?.operation === 'GPUConvolution.direct')
      ).toHaveLength(2);
      expect(stepNodes.filter(node => node.workload?.operation === 'GPUMatMul')).toHaveLength(2);
      const advanceCondition = advance.condition;
      const commitCondition = commits[step].condition;
      expect(advanceCondition?.source).toBe('gpu');
      expect(commitCondition?.source).toBe('gpu');
      if (advanceCondition?.source !== 'gpu' || commitCondition?.source !== 'gpu') continue;
      expect(advanceCondition.buffer).not.toBe(commitCondition.buffer);
      expect(advance.resources).toContainEqual({
        buffer: expect.objectContaining({buffer: commitCondition.buffer}),
        usage: 'storage-read-write'
      });
    }
    expect(advances.map(node => node.condition)).toEqual([
      expect.objectContaining({byteOffset: 144}),
      expect.objectContaining({byteOffset: 144}),
      expect.objectContaining({byteOffset: 300})
    ]);
    stubComputePipelines(device);
    graph.add(nodes);
    const compiled = graph.compile();
    try {
      const {nodeOrder} = compiled.stats;
      expect(nodeOrder.at(-1)).toBe(`${ID}-publish`);
      for (const [step, commit] of commits.entries()) {
        expect(nodeOrder.indexOf(advances[step].id)).toBeLessThan(nodeOrder.indexOf(commit.id));
        if (step + 1 < commits.length) {
          expect(nodeOrder.indexOf(commit.id)).toBeLessThan(
            nodeOrder.indexOf(`${ID}-step-${step + 1}-pack-planes`)
          );
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('executes only requested rounds and leaves later slots off after a failure', () => {
  const {device, graph, props} = setup();
  try {
    recordWGSLKernelNodes(graph);
    const nodes = new GPUNeuralCellularAutomaton({...props, maximumSteps: 5}).getCommandNodes(
      graph
    );
    // Only the schedule shaders execute here. Supply the dense network's certificate before
    // each scheduled advance and inspect the actual indirect words for all step nodes.
    const memory = new Map<GraphDataView['buffer'], Float32Array | Uint32Array>();
    const getMemory = (view: GraphDataView) => {
      const existing = memory.get(view.buffer);
      if (existing) return existing;
      const ViewArray = view.format === 'float32' ? Float32Array : Uint32Array;
      const values = new ViewArray(view.length);
      memory.set(view.buffer, values);
      return values;
    };
    const runKernel = (id: string) => {
      const record = getWGSLKernelNodeRecord(graph, id)!;
      const bindings = Object.fromEntries(
        record.bindings.map(({view}, index) => [index, getMemory(view)])
      );
      // The interpreter needs all three workgroup dimensions and has no phony assignments.
      const source = record.source
        .replace(/@workgroup_size\((\d+)\)/, '@workgroup_size($1, 1, 1)')
        .replace(/^\s*_ = [^;]+;$/gm, '');
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        record.entryPoint,
        [...record.workgroups],
        {0: bindings},
        {constants: record.constants}
      );
    };
    const advance = getWGSLKernelNodeRecord(graph, `${ID}-step-0-advance`)!;
    const certificate = getMemory(
      advance.bindings.find(({name}) => name === 'networkComplete')!.view
    );
    const run = (requestedSteps: number, failingStep = -1) => {
      getMemory(props.parameters).set(
        getGPUNeuralCellularAutomatonParameterValues(
          getGPUNeuralCellularAutomatonNetworkLayout(3),
          {
            stepCount: requestedSteps
          }
        )
      );
      runKernel(`${ID}-clear-dispatch`);
      runKernel(`${ID}-initialize`);
      const dispatched = [];
      let advances = 0;
      for (const node of nodes.slice(2, -1)) {
        const condition = node.condition;
        if (condition?.source !== 'gpu') throw new Error(`${node.id} has no indirect dispatch`);
        const schedule = memory.get(condition.buffer)!;
        const word = (condition.byteOffset ?? 0) / 4;
        if (schedule[word] === 0) continue;
        dispatched.push(node.id);
        if (node.id.endsWith('-advance')) {
          certificate[0] = Number(advances++ !== failingStep);
          runKernel(node.id);
        }
      }
      return dispatched;
    };
    const stepNodes = (step: number) =>
      nodes.filter(node => node.id.startsWith(`${ID}-step-${step}-`)).map(node => node.id);
    expect(run(5)).toEqual(nodes.slice(2, -1).map(node => node.id));
    expect(run(0)).toEqual([]);
    expect(run(5, 1)).toEqual([...stepNodes(0), ...stepNodes(1).slice(0, -1)]);
    expect(run(1)).toEqual(stepNodes(0));
  } finally {
    device.destroy();
  }
});

it('matches the armed indirect dispatch dimensions to each underlying kernel encoder', () => {
  const {device, graph, props} = setup(97, 5, 33);
  try {
    device.limits.maxComputeWorkgroupsPerDimension = 6;
    const nodes = new GPUNeuralCellularAutomaton({...props, maximumSteps: 1}).getCommandNodes(
      graph
    );
    const shaders = getParsedKernelSources(nodes);
    stubComputePipelines(device);
    for (const node of nodes) {
      if (node.type !== 'compute' || node.condition?.source !== 'gpu') continue;
      const executable = node.compile({device});
      const dispatches: number[][] = [];
      try {
        executable.encode({
          computePass: {
            setPipeline() {},
            setBindings() {},
            dispatch(x: number, y: number, z: number) {
              dispatches.push([x, y, z]);
            }
          } as unknown as ComputePass,
          getBuffer: () => ({}) as Buffer
        } as unknown as Parameters<typeof executable.encode>[0]);
      } finally {
        executable.destroy?.();
      }
      const shader = shaders.get(`${ID}-clear-dispatch`)!;
      const assignments = new Map(
        Array.from(
          shader.matchAll(/dispatch\[dispatchOffset \+ (\d+)u\] = ([1-9]\d*)u;/g),
          ([, address, count]) => [Number(address), Number(count)]
        )
      );
      const wordOffset = (node.condition.byteOffset ?? 0) / 4;
      expect(dispatches, node.id).toEqual([
        [
          assignments.get(wordOffset),
          assignments.get(wordOffset + 1),
          assignments.get(wordOffset + 2)
        ]
      ]);
      if (node.workload?.operation === 'GPUConvolution.direct') {
        expect(dispatches[0][1], node.id).toBeGreaterThan(1);
      }
    }
  } finally {
    device.destroy();
  }
});

it('audits the graph at maximal channels, hidden width and step capacity', () => {
  const result = auditKernelCase(NEURAL_CELLULAR_AUTOMATON_AUDIT_CASE);
  const failures = getKernelAuditResultFailures(result);
  expect(failures, formatKernelAuditFindings(failures)).toEqual([]);
  expect(result.nodeCount).toBe(835);
});

it('gets exact signed Sobel responses, zero padding and identity on independent channels', () => {
  const state = Float32Array.of(1, -3, 2, -3, 4, -3, 8, -3, 16, -3, 32, -3);
  const features = perceiveReference(state, 3, 2, 2);
  expect(features.slice(0, 6)).toEqual(Float32Array.of(1, 20 / 8, 32 / 8, -3, -9 / 8, -9 / 8));
  expect(features.slice(6, 12)).toEqual(Float32Array.of(2, 30 / 8, 72 / 8, -3, 0, -12 / 8));
  expect(features.slice(24, 30)).toEqual(Float32Array.of(16, 51 / 8, -9 / 8, -3, 0, 12 / 8));
});

it('matches the independent notebook update fixture', () => {
  const {initial, options, expected} = makeNotebookUpdateFixture();
  expect(stepReference(initial, options)).toEqual(expected);
});

it('rejects an overflowing hidden preactivation before applying ReLU', () => {
  const initial = Float32Array.of(2, 1);
  expect(
    stepReference(initial, {
      width: 1,
      height: 1,
      channelCount: 2,
      alphaChannel: 1,
      hiddenWidth: 1,
      updateProbability: 1,
      stepCount: 1,
      modelParameters: makeIdentityFeatureModel(-3e38)
    })
  ).toEqual({state: initial, generation: 0, iterationCount: 0, complete: 0});
});

it('uses a strict alpha threshold and requires both pre-update and post-update liveness', () => {
  const options = {
    width: 5,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    updateProbability: 1,
    stepCount: 1,
    modelParameters: makeBiasModel([2, 1])
  };
  const initial = Float32Array.of(4, 1, 9, 0, 8, 0, 6, 0, 7, 0);
  expect(stepReference(initial, options).state).toEqual(
    Float32Array.of(6, 2, 11, 1, 0, 0, 0, 0, 0, 0)
  );
  expect(stepReference(initial, {...options, stepCount: 2}).state).toEqual(
    Float32Array.of(8, 3, 13, 2, 2, 1, 0, 0, 0, 0)
  );
  expect(
    stepReference(initial, {...options, modelParameters: makeBiasModel([2, -1])}).state
  ).toEqual(new Float32Array(10));
  const equality = Float32Array.of(4, 0.5);
  expect(stepReference(equality, {...options, width: 1, aliveThreshold: 0.5}).state).toEqual(
    Float32Array.of(0, 0)
  );
});

it('pins the RNG mask across generation wrap and at both probability endpoints', () => {
  const mask = (generation: number, probability: number) =>
    Array.from({length: 12}, (_, cell) =>
      Number(referenceUpdatesCell(cell, generation, 47, probability))
    );
  expect(mask(0xffffffff, 0.5)).toEqual([0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1]);
  expect(mask(0, 0.5)).toEqual([0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1]);
  expect(mask(0, 0)).toEqual(Array(12).fill(0));
  expect(mask(0, 1)).toEqual(Array(12).fill(1));
});
