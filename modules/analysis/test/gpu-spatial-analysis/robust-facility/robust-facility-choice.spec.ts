// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURobustFacilityChoice,
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT,
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT
} from '../../../src/gpu-spatial-analysis/robust-facility/index';
import {
  createInputBuffer,
  createOutputBuffer,
  getGPUCommandNodeKernelSources,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BOUNDARY_ALPHA,
  BOUNDARY_COSTS,
  CANCELLATION_COSTS,
  computeRobustFacilityChoiceReference,
  DISTINCT_WINNERS_COSTS,
  FRACTIONAL_TAIL_ALPHA,
  ROUNDED_TIE_COSTS,
  WORST_SCENARIO_COSTS
} from './robust-facility-reference';

type RobustFacilityResult = ReturnType<typeof computeRobustFacilityChoiceReference>;

function expectMatchesReference(
  actual: RobustFacilityResult,
  expected: RobustFacilityResult
): void {
  expect(actual.complete).toBe(expected.complete);
  expect(actual.invalidCount).toBe(expected.invalidCount);
  for (const name of [
    'scenarioMinimum',
    'regrets',
    'maximumRegret',
    'conditionalValueAtRisk',
    'expectedCost'
  ] as const) {
    expect(actual[name]).toEqual(expected[name]);
  }
  const scores = [actual.maximumRegret, actual.conditionalValueAtRisk, actual.expectedCost];
  const selected =
    actual.complete === 1
      ? scores.map(column => column.indexOf(Math.min(...column)))
      : [0xffffffff, 0xffffffff, 0xffffffff];
  expect(actual.selectedDecisions).toEqual(selected);
}

type Frame = {
  costs: readonly (readonly number[])[];
  alpha: number;
  costsComplete?: number;
  expectedSelection?: readonly number[];
};

async function compareFrames(
  device: Device,
  frames: readonly Frame[],
  useCertificate: boolean
): Promise<void> {
  const decisionCount = frames[0].costs.length;
  const scenarioCount = frames[0].costs[0].length;
  const cellCount = decisionCount * scenarioCount;
  const graph = new GPUCommandGraph(device, {id: 'robust-facility-headless'});
  const buffers: Buffer[] = [];
  const makeOutput = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;

  try {
    const source = createInputBuffer(device, new Float32Array(cellCount));
    const parameterBuffer = createInputBuffer(device, Float32Array.of(NaN, 0));
    const certificate = createInputBuffer(device, Uint32Array.of(1));
    buffers.push(source, parameterBuffer, certificate);
    const initialCosts = importGraphBuffer(graph, 'initial-costs', source, 'float32');
    const parameterStorage = importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32');
    const parameters = graph.createDataView(parameterStorage.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    const costs = createTransientView(graph, 'produced-costs', 'float32', cellCount);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'produce-scenario-costs',
        operation: 'RobustFacilityTestCostProducer',
        invocationCount: cellCount,
        bindings: [
          {...getWGSLKernelBinding('initialCosts', initialCosts), type: 'u32'},
          {...getWGSLKernelBinding('costs', costs, 'read_write'), type: 'u32'}
        ],
        body: 'costs[costsOffset + index] = initialCosts[initialCostsOffset + index];'
      })
    );
    const scenarioMinimum = makeOutput('scenario-minimum', 'float32', scenarioCount);
    const regrets = makeOutput('regrets', 'float32', cellCount);
    const maximumRegret = makeOutput('maximum-regret', 'float32', decisionCount);
    const conditionalValueAtRisk = makeOutput('tail-risk', 'float32', decisionCount);
    const expectedCost = makeOutput('expected-cost', 'float32', decisionCount);
    const selectionStorage = makeOutput('selected-decisions', 'uint32', 5);
    const selectedDecisions = graph.createDataView(selectionStorage.view.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 4
    });
    const complete = makeOutput('complete', 'uint32', 1);
    const invalidCount = makeOutput('invalid-count', 'uint32', 1);
    selectionStorage.buffer.write(Uint32Array.of(91, 91, 91, 91, 91));
    graph.add(
      new GPURobustFacilityChoice({
        costs,
        parameters,
        costsComplete: useCertificate
          ? importGraphBuffer(graph, 'certificate', certificate, 'uint32')
          : undefined,
        decisionCount,
        scenarioCount,
        output: {
          scenarioMinimum: scenarioMinimum.view,
          regrets: regrets.view,
          maximumRegret: maximumRegret.view,
          conditionalValueAtRisk: conditionalValueAtRisk.view,
          expectedCost: expectedCost.view,
          selectedDecisions,
          status: {complete: complete.view, invalidCount: invalidCount.view}
        }
      })
    );

    compiled = graph.compile();
    for (const frame of frames) {
      source.write(Float32Array.from(frame.costs.flat()));
      parameterBuffer.write(Float32Array.of(NaN, frame.alpha));
      certificate.write(Uint32Array.of(frame.costsComplete ?? 1));
      submitGraph(device, compiled);
      const selections = await readUint32(selectionStorage.buffer);
      expect([selections[0], selections[4]]).toEqual([91, 91]);
      const actual = {
        scenarioMinimum: await readFloat32(scenarioMinimum.buffer),
        regrets: await readFloat32(regrets.buffer),
        maximumRegret: await readFloat32(maximumRegret.buffer),
        conditionalValueAtRisk: await readFloat32(conditionalValueAtRisk.buffer),
        expectedCost: await readFloat32(expectedCost.buffer),
        selectedDecisions: selections.slice(1, 4),
        complete: (await readUint32(complete.buffer))[0],
        invalidCount: (await readUint32(invalidCount.buffer))[0]
      };
      const expected = computeRobustFacilityChoiceReference(
        frame.costs,
        Math.fround(frame.alpha),
        frame.costsComplete
      );
      expectMatchesReference(actual, expected);
      if (frame.expectedSelection) {
        expect(actual.selectedDecisions).toEqual(frame.expectedSelection);
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

describe('GPU robust facility choice', () => {
  it('compares every output for three distinct winners and rewrites all results on replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const costs = DISTINCT_WINNERS_COSTS;
    const newCosts = [costs[2], costs[0], costs[1]].map(row =>
      row.map((cost, scenario) => cost + scenario - 1)
    );
    await compareFrames(
      device,
      [
        {costs, alpha: FRACTIONAL_TAIL_ALPHA, expectedSelection: [0, 2, 1]},
        {costs: [[NaN, 2, 14, Infinity], costs[1], [-1, -Infinity, 10, 2 ** 119]], alpha: 0.5},
        {costs: newCosts, alpha: FRACTIONAL_TAIL_ALPHA, expectedSelection: [1, 0, 2]},
        {costs, alpha: 0},
        {costs, alpha: 0.5, costsComplete: 0},
        {costs, alpha: 0.5, costsComplete: 2},
        {costs, alpha: 1},
        {costs, alpha: NaN},
        {costs, alpha: 0.875}
      ],
      true
    );
  });

  it('uses the packed alpha before rounding a fractional tail near an integer', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    await compareFrames(
      device,
      [{costs: BOUNDARY_COSTS, alpha: BOUNDARY_ALPHA, expectedSelection: [0, 0, 0]}],
      true
    );
  });

  it('preserves signed cancellation in the mean and CVaR and compares rounded ties', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    await compareFrames(
      device,
      [
        {costs: CANCELLATION_COSTS, alpha: 0, expectedSelection: [0, 1, 1]},
        {
          costs: [[2 ** 118, 1, 0, -(2 ** 118)], CANCELLATION_COSTS[1]],
          alpha: 0,
          expectedSelection: [0, 1, 1]
        }
      ],
      true
    );
    await compareFrames(
      device,
      [
        {costs: ROUNDED_TIE_COSTS, alpha: 0, expectedSelection: [1, 0, 0]},
        {costs: WORST_SCENARIO_COSTS, alpha: 0.5, expectedSelection: [0, 1, 0]},
        {
          costs: [
            [2 ** 118, -(2 ** 118)],
            [0.125, 0.125]
          ],
          alpha: 2 ** -118,
          expectedSelection: [0, 1, 0]
        }
      ],
      true
    );
  });

  it('rejects raw subnormal costs and normalizes subnormal results to positive zero', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const smallestNormal = 2 ** -126;
    const smallestSubnormal = 2 ** -149;
    await compareFrames(
      device,
      [
        {
          costs: [[smallestSubnormal], [0]],
          alpha: 0,
          expectedSelection: [0xffffffff, 0xffffffff, 0xffffffff]
        },
        {
          costs: [[smallestNormal + smallestSubnormal], [smallestNormal]],
          alpha: 0,
          expectedSelection: [0, 1, 1]
        }
      ],
      false
    );
    await compareFrames(
      device,
      [
        {
          costs: [
            [smallestNormal + 4 * smallestSubnormal, -smallestNormal],
            [0, 0]
          ],
          alpha: 0,
          expectedSelection: [1, 0, 0]
        }
      ],
      false
    );
  });

  it('keeps the first decision on ties with a padded sort and a fractional cutoff', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const costs = [
      [-7, 6, 6, 2, 2],
      [-7, 6, 6, 2, 2],
      [8, 8, -6, 0, -1]
    ];
    await compareFrames(device, [{costs, alpha: 0.5}], false);
  });

  it('handles an ensemble singleton and the fixed 256-scenario numeric bound', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    await compareFrames(device, [{costs: [[-9]], alpha: 0.75}], false);
    const bound = 2 ** 118;
    const lowerCosts = Array<number>(256).fill(-bound);
    lowerCosts[255] = bound;
    const costs = [Array<number>(256).fill(bound), lowerCosts];
    await compareFrames(device, [{costs, alpha: 1 - 2 ** -24}], true);
  });

  it('finds a winner past the first 256 decisions in scenario and objective reductions', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const costs = Array.from({length: 257}, (_, decision) =>
      decision === 256 ? [-6, -4, -2] : [2, 4, 6]
    );
    await compareFrames(device, [{costs, alpha: 0.25}], true);
  });

  it('compiles the maximum-shape WGSL with native WebGPU', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const gpuDevice = device.handle as GPUDevice;
    const decisionCount = GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT;
    const scenarioCount = GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT;
    const graph = new GPUCommandGraph(device, {id: 'maximum-robust-facility-compile'});
    const cellCount = decisionCount * scenarioCount;
    const contributor = new GPURobustFacilityChoice({
      decisionCount,
      scenarioCount,
      costs: createTransientView(graph, 'costs', 'float32', cellCount),
      parameters: createTransientView(graph, 'alpha', 'float32', 1),
      costsComplete: createTransientView(graph, 'certificate', 'uint32', 1),
      output: {
        scenarioMinimum: createTransientView(graph, 'scenario-minimum', 'float32', scenarioCount),
        regrets: createTransientView(graph, 'regrets', 'float32', cellCount),
        maximumRegret: createTransientView(graph, 'maximum-regret', 'float32', decisionCount),
        conditionalValueAtRisk: createTransientView(graph, 'tail-risk', 'float32', decisionCount),
        expectedCost: createTransientView(graph, 'expected-cost', 'float32', decisionCount),
        selectedDecisions: createTransientView(graph, 'selection', 'uint32', 3),
        status: {
          complete: createTransientView(graph, 'complete', 'uint32', 1),
          invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
        }
      }
    });
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    const sort = kernels.find(kernel => kernel.id.endsWith('scenario-sort-bitonic-local-256'));
    expect(sort?.source.match(/\bSortSegment\(/g)).toHaveLength(decisionCount);
    expect(kernels).toHaveLength(contributor.estimatedCommandNodeCount);
    for (const kernel of kernels) {
      const module = gpuDevice.createShaderModule({label: kernel.id, code: kernel.source});
      const compilation = await module.getCompilationInfo();
      const errors = compilation.messages
        .filter(message => message.type === 'error')
        .map(message => message.message);
      expect(errors, kernel.id).toEqual([]);
      await gpuDevice.createComputePipelineAsync({
        label: kernel.id,
        layout: 'auto',
        compute: {module, entryPoint: kernel.entryPoint, constants: kernel.constants}
      });
    }
  });
});
