// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CPUWaveEquationOperation,
  GPUWaveEquationOperation,
  getStableTimeStep,
  getWaveEquationParameterValues,
  type WaveEquationOperationProps,
  type WaveGridDescriptor,
  type WaveSimulationParameters
} from '@luma-contributors/acoustics/wave-simulation';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {
  runOperationGraph,
  type OperationGraphInput
} from '../../../analysis/test/utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';

type WaveScenario = {
  name: string;
  dimensions?: 1 | 2;
  boundary?: WaveSimulationParameters['boundary'];
  stiffness?: number;
  hasMask?: boolean;
  rawNegativeDamping?: boolean;
  zeroState?: boolean;
};

const scenarios: WaveScenario[] = [
  {name: 'fixed'},
  {name: 'free', boundary: 'free'},
  {name: 'absorbing mask', boundary: 'absorbing', hasMask: true},
  {name: 'stiff string', dimensions: 1, stiffness: 0.2},
  {name: 'stiff membrane', stiffness: 0.2},
  {name: 'free stiff membrane with mask', boundary: 'free', stiffness: 0.2, hasMask: true},
  {name: 'raw negative damping', rawNegativeDamping: true},
  {name: 'zero state', zeroState: true}
];

test.each(scenarios)('wave equation operations agree for $name', async ({
  name,
  dimensions = 2,
  boundary = 'fixed',
  stiffness = 0,
  hasMask,
  rawNegativeDamping,
  zeroState
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const spatial: Omit<WaveGridDescriptor, 'timeStep'> = {
    dimensions,
    cellCountX: 32,
    cellCountY: dimensions === 1 ? 1 : 24,
    cellSize: 0.02,
    waveSpeed: 50
  };
  const simulation = {stiffness, damping: 0, boundary};
  const props: WaveEquationOperationProps = {
    current: 'current',
    previous: 'previous',
    parameters: 'parameters',
    mask: hasMask ? 'mask' : undefined,
    output: {current: 'nextCurrent', previous: 'nextPrevious'},
    grid: {...spatial, timeStep: getStableTimeStep(spatial, simulation)},
    simulation,
    stepCount: dimensions === 1 ? 20 : 40
  };
  const cellCount = spatial.cellCountX * spatial.cellCountY;
  const current = new Float32Array(cellCount);
  const previous = new Float32Array(cellCount);
  if (!zeroState) {
    current[5] = 0.125;
    previous[5] = 0.1;
  }
  const parameters = getWaveEquationParameterValues({
    damping: rawNegativeDamping ? 0 : 3,
    timeStep: props.grid.timeStep,
    sourceX: 9.25,
    sourceY: 12.5,
    sourceRadius: 3.5,
    sourceAmplitude: zeroState ? 0 : 0.75
  });
  const inputs: Record<string, OperationGraphInput> = {
    current: {format: 'float32', values: current},
    previous: {format: 'float32', values: previous},
    parameters: {
      format: 'float32',
      values: parameters
    }
  };
  if (hasMask) {
    const mask = new Uint32Array(cellCount).fill(1);
    for (let y = 5; y < 18; y++) mask[y * spatial.cellCountX + 11] = 0;
    inputs['mask'] = {format: 'uint32', values: mask};
  }
  const outputs = ['nextCurrent', 'nextPrevious'];
  const gpuParameters = rawNegativeDamping
    ? Float32Array.of(-1 / props.grid.timeStep, ...parameters.subarray(1))
    : parameters;
  const gpu = await runOperationGraph(device, {
    inputs: {...inputs, parameters: {format: 'float32', values: gpuParameters}},
    operations: [new GPUWaveEquationOperation(props)],
    outputs
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    operations: [new CPUWaveEquationOperation(props)],
    outputs
  });
  const maximumMagnitude = Math.max(...outputs.flatMap(name => Array.from(cpu[name], Math.abs)));
  expect(Number.isFinite(maximumMagnitude)).toBe(true);
  if (!zeroState) expect(maximumMagnitude).toBeGreaterThan(0);
  let maximumError = 0;
  for (const name of outputs) {
    expect(gpu[name].length).toBe(cellCount);
    expect(cpu[name].length).toBe(cellCount);
    for (let index = 0; index < cellCount; index++) {
      const actual = gpu[name][index];
      const expected = cpu[name][index];
      expect(Number.isFinite(actual) && Number.isFinite(expected)).toBe(true);
      if (zeroState || (hasMask && inputs['mask'].values[index] === 0)) {
        expect(Math.abs(actual)).toBe(0);
        expect(Math.abs(expected)).toBe(0);
      }
      maximumError = Math.max(maximumError, Math.abs(actual - expected));
    }
  }
  const relativeError = zeroState ? maximumError : maximumError / maximumMagnitude;
  console.log({scenario: name, maximumError, maximumMagnitude, relativeError});
  // 1e-4 allows float32 roundoff across the steps and rejects using fixed ghosts for free edges
  // or mask cells, or omitting the y-axis terms from either pass of the stiff stencil.
  expect(maximumError).toBeLessThanOrEqual(1e-4 * maximumMagnitude);
});
