// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {computeEnsembleCMAESOnCPU} from '../../../src/analysis-core/cma-es/cpu-ensemble-cma-es';
import {CPUEnsembleCMAESBatchOperation} from '../../../src/analysis-core/cma-es/cpu-ensemble-cma-es-batch-operation';
import {GPUEnsembleCMAES} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es';
import {
  GPUEnsembleCMAESBatchOperation,
  type EnsembleCMAESBatchOperationProps
} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es-batch-operation';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createOutputBuffer, readFloat32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  SENTINEL,
  createSearchFixture,
  createSearchOutput,
  getLossModel
} from './ensemble-cma-es-fixture';
import {SPHERE_MINIMUM, getRosenbrockLoss, getSphereLoss} from './ensemble-cma-es-oracle';

const SPHERE_SHADER = /* wgsl */ `
  let horizontal = parameters[base] - 2.0;
  let vertical = parameters[base + 1u] + 1.0;
  let depth = parameters[base + 2u] - 0.5;
  scores[scoresOffset + index] = horizontal * horizontal + vertical * vertical + depth * depth;`;

const ROSENBROCK_SHADER = /* wgsl */ `
  let horizontal = parameters[base];
  let vertical = parameters[base + 1u];
  let intercept = 1.0 - horizontal;
  let residual = vertical - horizontal * horizontal;
  scores[scoresOffset + index] = intercept * intercept + 100.0 * residual * residual;`;

const OBJECTIVES = [
  {
    name: 'CMA-ES on a shifted three-dimensional sphere',
    strategy: 'cma-es',
    initial: [-2, 3, -3],
    optimum: SPHERE_MINIMUM,
    populationSize: 16,
    maximumIterations: 110,
    initialStepSize: 1.6,
    targetScore: 1e-5,
    coordinateTolerance: 0.0032,
    loss: getSphereLoss,
    shader: SPHERE_SHADER
  },
  {
    name: 'CMA-ES in the curved Rosenbrock valley',
    strategy: 'cma-es',
    initial: [-1.2, 1],
    optimum: [1, 1],
    populationSize: 20,
    maximumIterations: 175,
    initialStepSize: 0.6,
    targetScore: 2.5e-4,
    coordinateTolerance: 0.034,
    loss: getRosenbrockLoss,
    shader: ROSENBROCK_SHADER
  },
  {
    name: 'particle swarm on the shifted sphere',
    strategy: 'particle-swarm',
    initial: [1, 0, -0.5],
    optimum: SPHERE_MINIMUM,
    populationSize: 32,
    maximumIterations: 120,
    initialStepSize: 1.6,
    targetScore: 1e-5,
    coordinateTolerance: 0.0032,
    loss: getSphereLoss,
    shader: SPHERE_SHADER
  }
] as const;

function observeGenerationReads(device: Device) {
  const records: {offset?: number; length?: number; bytes: Uint8Array}[] = [];
  const restoreReads: (() => void)[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id === 'ensemble-cma-es-readback') {
      const readAsync = buffer.readAsync.bind(buffer);
      const reads = vi.spyOn(buffer, 'readAsync').mockImplementation(async (offset, length) => {
        const bytes = await readAsync(offset, length);
        records.push({offset, length, bytes});
        return bytes;
      });
      restoreReads.push(() => reads.mockRestore());
    }
    return buffer;
  });
  return {
    records,
    restore: () => {
      allocation.mockRestore();
      for (const restore of restoreReads) restore();
    }
  };
}

it.each(OBJECTIVES)('optimizes $name with a batched GPU objective', async objective => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSearchFixture(device, objective.initial, objective.populationSize);
  const props = {
    ...fixture.props,
    strategy: objective.strategy,
    initialStepSize: objective.initialStepSize,
    maximumIterations: objective.maximumIterations,
    targetScore: objective.targetScore,
    addModelNodes: getLossModel(objective.shader)
  };
  const optimizer = new GPUEnsembleCMAES(props);
  const cpuOutput = createSearchOutput(objective.initial.length);
  const readback = observeGenerationReads(device);

  try {
    const cpuStatus = computeEnsembleCMAESOnCPU(
      props,
      context => {
        const {parameters, scores, parameterCount, populationSize} = context;
        for (let candidate = 0; candidate < populationSize; candidate++) {
          const offset = candidate * parameterCount;
          scores[candidate] = objective.loss(parameters.subarray(offset, offset + parameterCount));
        }
      },
      cpuOutput
    );
    const gpuStatus = await optimizer.run();
    for (const status of [cpuStatus, gpuStatus]) {
      expect(status).toMatchObject({
        validity: 1,
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: 0,
        numericalFailure: 0,
        approximation: 1
      });
      expect(status.iterationCount).toBeGreaterThan(1);
      expect(status.iterationCount).toBeLessThanOrEqual(objective.maximumIterations);
    }
    expect(readback.records.map(({offset, length}) => [offset, length])).toEqual(
      Array.from({length: gpuStatus.iterationCount}, () => [0, 4 * (objective.populationSize + 1)])
    );
    for (const output of [cpuOutput, props.output]) {
      for (const [coordinate, optimum] of objective.optimum.entries()) {
        expect(Math.abs(output.parameters[coordinate] - optimum)).toBeLessThanOrEqual(
          objective.coordinateTolerance
        );
      }
      expect(output.parameters[objective.initial.length]).toBe(SENTINEL);
      expect(output.score[0]).toBeGreaterThanOrEqual(0);
      expect(output.score[0]).toBeLessThanOrEqual(objective.targetScore);
      expect(Math.abs(output.score[0] - objective.loss(output.parameters))).toBeLessThan(2e-7);
    }
  } finally {
    readback.restore();
    optimizer.destroy();
    fixture.destroy();
  }
}, 60_000);

it('compares all returned scores to an independent objective on the actual uploaded rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSearchFixture(device, [-1.2, 1], 4);
  const {batch} = fixture.props;
  const optimizer = new GPUEnsembleCMAES({
    ...fixture.props,
    maximumIterations: 1,
    addModelNodes: getLossModel(ROSENBROCK_SHADER)
  });
  const readback = observeGenerationReads(device);
  const uploaded: Float32Array[] = [];
  const write = batch.parameters.write.bind(batch.parameters);
  const uploads = vi.spyOn(batch.parameters, 'write').mockImplementation((data, offset) => {
    if (data instanceof Float32Array) uploaded.push(data.slice());
    write(data, offset);
  });
  try {
    expect(await optimizer.run()).toMatchObject({iterationCount: 1, validity: 1, invalidCount: 0});
    expect(uploaded).toHaveLength(1);
    expect(readback.records).toHaveLength(1);
    const {bytes} = readback.records[0];
    const scores = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
    for (const [lane, score] of scores.entries()) {
      const expected = getRosenbrockLoss(uploaded[0].subarray(lane * 2, lane * 2 + 2));
      // Covers float32 operation rounding and fused multiply-add in the forward model.
      expect(Math.abs(score - expected)).toBeLessThanOrEqual(3e-6 * Math.max(1, expected));
    }
  } finally {
    uploads.mockRestore();
    readback.restore();
    optimizer.destroy();
    fixture.destroy();
  }
});

it('replays the full common seeds and clears rows that become unwritten within a run', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSearchFixture(device, [0, 0], 4);
  let declarations = 0;
  const props = fixture.props;
  // Random123 Philox-4x32-10 with key (37,0) and counters (0,0/1,32771,0x4649544d).
  // These fixed words were derived using full-width unsigned products.
  const firstSeed = 0x5c8f7a5b;
  const secondSeed = 0xa84c14a4;
  const optimizer = new GPUEnsembleCMAES({
    ...props,
    addModelNodes: context => {
      declarations++;
      return getLossModel(`let seedWord = seed[seedOffset];
        let writableParity = select(0u, 1u, seedWord == ${firstSeed}u);
        if ((index & 1u) == writableParity) {
          let seedHalf = select(seedWord >> 16u, seedWord & 0xffffu, index < 2u);
          scores[scoresOffset + index] = f32(seedHalf);
        }`)(context);
    }
  });
  const readback = observeGenerationReads(device);
  try {
    props.batch.scores.write(new Float32Array(5).fill(SENTINEL));
    const run = optimizer.run();
    const concurrent = expect(optimizer.run()).rejects.toThrow(
      'ensemble-cma-es run requires exclusive use'
    );
    const [firstStatus] = await Promise.all([run, concurrent]);
    expect(firstStatus).toMatchObject({
      iterationCount: 2,
      invalidCount: 4,
      iterationLimitReached: 1
    });
    const winningRow = props.output.parameters.slice();
    expect(props.output.score[0]).toBe(5284);
    expect(await optimizer.run()).toEqual(firstStatus);
    expect(props.output.parameters).toEqual(winningRow);
    expect(declarations).toBe(1);
    expect(readback.records.map(({offset, length}) => [offset, length])).toEqual([
      [0, 20],
      [0, 20],
      [0, 20],
      [0, 20]
    ]);
    const expectedScores = [
      [NaN, 31323, NaN, 23695],
      [5284, NaN, 43084, NaN]
    ];
    const expectedSeeds = [firstSeed, secondSeed, firstSeed, secondSeed];
    readback.records.forEach(({bytes}, generation) => {
      const scores = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
      const marker = new Uint32Array(bytes.buffer, bytes.byteOffset + 16, 1)[0];
      const parity = generation % 2 === 0 ? 1 : 0;
      expect(Array.from(scores)).toEqual(expectedScores[generation % 2]);
      expect((scores[parity] + 65536 * scores[parity + 2]) >>> 0).toBe(expectedSeeds[generation]);
      expect(marker).toBe(generation + 1);
    });
    expect(await readFloat32(props.batch.scores)).toEqual([5284, NaN, 43084, NaN, SENTINEL]);
  } finally {
    readback.restore();
    optimizer.destroy();
    fixture.destroy();
  }
});

it('rejects a discarded command buffer with plausible scores and a stale completion word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSearchFixture(device, [0, 0], 4);
  let invalidDispatch = true;
  const optimizer = new GPUEnsembleCMAES({
    ...fixture.props,
    targetScore: 0,
    addModelNodes: context => {
      const [node] = getLossModel('scores[scoresOffset + index] = 0.0;')(context);
      if (node.type !== 'compute') throw new Error('expected a compute node');
      return [
        {
          ...node,
          compileAsync: undefined,
          compile: compileContext => {
            const executable = node.compile(compileContext);
            const encode: typeof executable.encode = encodeContext => {
              executable.encode(encodeContext);
              if (invalidDispatch) {
                encodeContext.computePass.dispatch(
                  device.limits.maxComputeWorkgroupsPerDimension + 1
                );
              }
            };
            return {...executable, encode};
          }
        }
      ];
    }
  });
  // Capture ordinary WebGPU validation in one outer scope so luma.gl's debug handlers do not log it.
  const push = vi.spyOn(device, 'pushErrorScope').mockImplementation(() => {});
  const pop = vi.spyOn(device, 'popErrorScope').mockImplementation(async () => {});
  const webgpu = device.handle;
  async function expectRejectedGeneration() {
    webgpu.pushErrorScope('validation');
    try {
      await expect(optimizer.run()).rejects.toThrow(
        'ensemble-cma-es generation 1 did not complete on the GPU'
      );
    } finally {
      expect(await webgpu.popErrorScope()).not.toBeNull();
    }
  }
  try {
    fixture.props.batch.scores.write(Float32Array.of(0, 0, 0, 0));
    await expectRejectedGeneration();
    expect(fixture.props.output.score[0]).toBe(SENTINEL);
    expect(Array.from(fixture.props.output.parameters)).toEqual([SENTINEL, SENTINEL, SENTINEL]);
    invalidDispatch = false;
    expect(await optimizer.run()).toMatchObject({validity: 1, converged: 1, iterationCount: 1});
    const winningRow = fixture.props.output.parameters.slice();
    invalidDispatch = true;
    await expectRejectedGeneration();
    expect(fixture.props.output.parameters).toEqual(winningRow);
    expect(fixture.props.output.score[0]).toBe(0);
  } finally {
    pop.mockRestore();
    push.mockRestore();
    optimizer.destroy();
    fixture.destroy();
  }
});

it('encodes a parameter producer and score consumer around the optimizer batch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSearchFixture(device, [0, 0], 4);
  const destination = createOutputBuffer(device, 4);
  const graph = new GPUCommandGraph(device);
  const {batch} = fixture.props;
  const parameters = importGraphBuffer(
    graph,
    'existing-parameters',
    batch.parameters,
    'float32',
    8
  );
  const scores = importGraphBuffer(graph, 'existing-scores', batch.scores, 'float32', 4);
  const output = importGraphBuffer(graph, 'score-consumer-output', destination, 'float32', 4);
  const optimizer = new GPUEnsembleCMAES({
    ...fixture.props,
    addModelNodes: getLossModel(
      'scores[scoresOffset + index] = 2.0 * parameters[base] + parameters[base + 1u];'
    )
  });
  try {
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'produce-parameters',
        operation: 'test-batch-chain',
        invocationCount: 8,
        bindings: [{name: 'parameters', view: parameters, type: 'f32', access: 'read_write'}],
        body: 'parameters[parametersOffset + index] = f32(index + 1u);'
      })
    );
    graph.add(optimizer);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'consume-scores',
        operation: 'test-batch-chain',
        invocationCount: 4,
        bindings: [
          {name: 'scores', view: scores, type: 'f32', access: 'read'},
          {name: 'output', view: output, type: 'f32', access: 'read_write'}
        ],
        body: 'output[outputOffset + index] = scores[scoresOffset + index] + 10.0;'
      })
    );
    const compiled = await graph.compileAsync();
    try {
      submitGraph(device, compiled);
      expect(await readFloat32(destination)).toEqual([14, 20, 26, 32]);
    } finally {
      compiled.destroy();
    }
  } finally {
    optimizer.destroy();
    destination.destroy();
    fixture.destroy();
  }
});

it.each([0, 1])('substitutes the CPU and GPU forward-batch operations at seed %d', async seed => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: EnsembleCMAESBatchOperationProps = {
    parameterCount: 2,
    populationSize: 4,
    maximumModelCommandNodes: 1,
    parameters: 'candidates',
    seed: 'modelSeed',
    scores: 'losses',
    addModelNodes: getLossModel(`if (index == 2u && seed[seedOffset] == 1u) { return; }
      ${ROSENBROCK_SHADER}`),
    evaluateModel: ({parameters, scores, parameterCount, populationSize, seed: modelSeed}) => {
      for (let lane = 0; lane < populationSize; lane++) {
        if (lane === 2 && modelSeed === 1) continue;
        const offset = lane * parameterCount;
        scores[lane] = getRosenbrockLoss(parameters.subarray(offset, offset + parameterCount));
      }
    }
  };
  const inputs = {
    candidates: {format: 'float32', values: Float32Array.of(1, 1, -1, 1, 0, 1, 2, 4)},
    modelSeed: {format: 'uint32', values: Uint32Array.of(seed)}
  } as const;
  for (const operation of [
    new GPUEnsembleCMAESBatchOperation(props),
    new CPUEnsembleCMAESBatchOperation(props)
  ]) {
    const output = await runOperationGraph(device, {
      inputs,
      operations: [operation],
      outputs: ['losses']
    });
    expect(output['losses']).toEqual(Float32Array.of(0, 4, seed === 1 ? NaN : 101, 1));
  }
});
