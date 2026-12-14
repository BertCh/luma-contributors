// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CPUWaveEquationOperation,
  getStableTimeStep,
  getWaveEquation3DParameterValues,
  getWaveEquation3DMaterialAdmittanceValues,
  getWaveEquationParameterValues,
  GPUWaveEquation1D,
  GPUWaveEquation2D,
  GPUWaveEquationOperation,
  WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION,
  WAVE_EQUATION_PARAMETER_LENGTH,
  WaveEquation3DSimulator,
  type GPUWaveEquation2DProps,
  type WaveEquationOperationProps
} from '@luma-contributors/acoustics/wave-simulation';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../analysis/test/utils/mixed-execution-test-utils';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = {
    id: 'wave-shape',
    grid: {
      dimensions: 2,
      cellCountX: 7,
      cellCountY: 5,
      cellSize: 0.1,
      waveSpeed: 10,
      timeStep: 0.001
    },
    simulation: {boundary: 'fixed', stiffness: 0.001, damping: 0},
    stepCount: 4,
    parameters: createTransientView(graph, 'parameters', 'float32', 8),
    mask: createTransientView(graph, 'mask', 'uint32', 35),
    output: {
      current: createTransientView(graph, 'current', 'float32', 35),
      previous: createTransientView(graph, 'previous', 'float32', 35)
    }
  } satisfies GPUWaveEquation2DProps;
  return {device, graph, props};
}

test.each([
  NaN,
  Infinity,
  -0.5,
  -0.25,
  3e38
])('rejects wave damping %s at contributor construction', damping => {
  const {device, props} = createFixture();
  try {
    const simulation = {...props.simulation, damping, stiffness: 0};
    const grid = {...props.grid, timeStep: 2, cellSize: 100};
    expect(() => new GPUWaveEquation2D({...props, grid, simulation})).toThrow(RangeError);
    expect(
      () =>
        new GPUWaveEquation1D({
          ...props,
          grid: {...grid, dimensions: 1, cellCountX: 35, cellCountY: 1},
          simulation
        })
    ).toThrow(RangeError);
  } finally {
    device.destroy();
  }
});

const VOLUME_GRID = {
  cellCountX: 2,
  cellCountY: 2,
  cellCountZ: 2,
  cellSize: 100,
  waveSpeed: 10,
  timeStep: 2,
  origin: [0, 0, 0] as const
};

test.each([
  NaN,
  Infinity,
  -0.5,
  3e38
])('rejects damping %s at CPU volume simulator construction', damping => {
  expect(() => new WaveEquation3DSimulator({grid: VOLUME_GRID, damping})).toThrow(RangeError);
});

test.each([
  NaN,
  Infinity,
  -1000,
  -1,
  1e39,
  3e38
])('rejects damping %s before updating either packed parameter layout', damping => {
  const target = new Float32Array(8).fill(42);
  const settings = {damping, timeStep: 2};
  expect(() => getWaveEquationParameterValues(settings, target)).toThrow(RangeError);
  expect(() => getWaveEquation3DParameterValues(settings, target)).toThrow(RangeError);
  expect(target).toEqual(new Float32Array(8).fill(42));
});

test.each([
  NaN,
  Infinity,
  -1,
  1e39
])('rejects 3D face and material admittance %s before changing the target', admittance => {
  const target = new Float32Array(8).fill(42);
  const faceAdmittances = [0, 1, 0, admittance, 0, 0] as const;
  expect(() => getWaveEquation3DParameterValues({faceAdmittances}, target)).toThrow(RangeError);
  expect(() => getWaveEquation3DMaterialAdmittanceValues([0, 1, admittance], target)).toThrow(
    RangeError
  );
  expect(target).toEqual(new Float32Array(8).fill(42));
});

test('packs positive centred damping and validates repeated material updates in place', () => {
  // d = 2 has velocity amplification (1 − d)/(1 + d) = −1/3, inside the unit circle.
  expect(getWaveEquationParameterValues({damping: 4, timeStep: 0.5})[0]).toBe(4);
  expect(getWaveEquation3DParameterValues({damping: 4, timeStep: 0.5})[0]).toBe(4);
  const target = Float32Array.of(0, 0.25, 1, 42);
  expect(getWaveEquation3DMaterialAdmittanceValues([0, 0.5, 2], target)).toBe(target);
  expect(target).toEqual(Float32Array.of(0, 0.5, 2, 0));
});

test('snapshots the topology and graph port identities before declaration', () => {
  const {device, graph, props} = createFixture();
  try {
    const contributor = new GPUWaveEquation2D(props);
    props.grid.cellCountX = 11;
    props.stepCount = 6;
    props.simulation.stiffness = 0;
    props.mask = createTransientView(graph, 'replacement-mask', 'uint32', 1);
    props.output.current = createTransientView(graph, 'replacement-current', 'float32', 1);
    createTransientView(graph, 'wave-shape-internal-laplacian', 'float32', 35);
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.estimatedCommandNodeCount).toBe(9);
    expect(nodes).toHaveLength(9);
    expect(nodes.filter(node => node.id.includes('laplacian'))).toHaveLength(4);
    expect(nodes.every(node => node.id.startsWith('wave-shape-'))).toBe(true);
    const kernels = getParsedKernelSources(nodes);
    const updates = kernels.configurations.filter(({source}) =>
      source.includes('stencil_laplacian')
    );
    expect(updates).toHaveLength(4);
    for (const {source} of updates) {
      expect(source).not.toContain('stencil_field');
    }
    for (const {source, constants} of kernels.configurations) {
      expect(source).toContain('const WIDTH: u32 = 7u;');
      expect(constants['INVOCATION_COUNT']).toBe(35);
    }
  } finally {
    device.destroy();
  }
});

test('checks Courant stability, packed views, and the even step budget without a GPU', () => {
  const {device, graph, props} = createFixture();
  try {
    const {grid, output} = props;
    expect(() => new GPUWaveEquation2D({...props, grid: {...grid, timeStep: 1}})).toThrow(
      /^wave-shape.*timeStep.*limit/
    );
    expect(() => new GPUWaveEquation2D({...props, stepCount: 3})).toThrow(
      /^wave-shape.*stepCount.*even/
    );
    expect(
      () =>
        new GPUWaveEquation2D({
          ...props,
          stepCount: WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION + 2
        })
    ).toThrow(/^wave-shape.*stepCount/);
    expect(
      () =>
        new GPUWaveEquation2D({
          ...props,
          output: {...output, previous: output.current}
        })
    ).toThrow(/^wave-shape.*output.current.*output.previous/);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 35);
    expect(
      () =>
        new GPUWaveEquation2D({
          ...props,
          parameters: wrongFormat as unknown as GraphDataView<'float32'>
        })
    ).toThrow(/^wave-shape.*parameters.*float32/);
    expect(() => new GPUWaveEquation2D({...props, initialState: output})).toThrow(
      /^wave-shape.*output.current.*initialState.current/
    );
    const current = createTransientView(graph, 'initial-current', 'float32', 35);
    const previous = createTransientView(graph, 'initial-previous', 'float32', 35);
    const contributor = new GPUWaveEquation2D({
      ...props,
      simulation: {...props.simulation, stiffness: 0},
      initialState: {current, previous}
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.estimatedCommandNodeCount).toBe(6);
    expect(nodes).toHaveLength(6);
    expect(nodes[0].id).toBe('wave-shape-initialize');
    expect(getParsedKernelSources(nodes).configurations.length).toBeGreaterThan(0);
  } finally {
    device.destroy();
  }
});

test('declares a stiff 1D absorbing stencil with no vertical neighbours', () => {
  const {device, graph, props} = createFixture();
  try {
    const contributor = new GPUWaveEquation1D({
      ...props,
      grid: {...props.grid, dimensions: 1, cellCountX: 35, cellCountY: 1},
      simulation: {...props.simulation, boundary: 'absorbing'},
      stepCount: 2
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(5);
    const kernels = getParsedKernelSources(nodes);
    for (const {source} of kernels.configurations) {
      expect(source).not.toContain('let top');
    }
    expect(kernels.configurations.some(({source}) => source.includes('damping += 0.5'))).toBe(true);
  } finally {
    device.destroy();
  }
});

test.each([
  {cellCountX: 1_765, cellCountY: 882, stepCount: 64, dispatchX: 6_081, dispatchY: 1},
  {cellCountX: 4_096, cellCountY: 4_096, stepCount: 2, dispatchX: 65_535, dispatchY: 2}
])('declares a $cellCountX by $cellCountY grid within WebGPU dispatch limits', ({
  cellCountX,
  cellCountY,
  stepCount,
  dispatchX,
  dispatchY
}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const cellCount = cellCountX * cellCountY;
    const spatialGrid = {
      dimensions: 2,
      cellCountX,
      cellCountY,
      cellSize: 0.017,
      waveSpeed: 343
    } as const;
    const simulation = {boundary: 'free', stiffness: 0, damping: 0} as const;
    const contributor = new GPUWaveEquation2D({
      grid: {...spatialGrid, timeStep: getStableTimeStep(spatialGrid, simulation)},
      simulation,
      stepCount,
      parameters: createTransientView(
        graph,
        'parameters',
        'float32',
        WAVE_EQUATION_PARAMETER_LENGTH
      ),
      output: {
        current: createTransientView(graph, 'current', 'float32', cellCount),
        previous: createTransientView(graph, 'previous', 'float32', cellCount)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(stepCount + 1);
    const {configurations} = getParsedKernelSources([nodes[0], nodes.at(-1)]);
    expect(configurations).toHaveLength(2);
    for (const {source, constants} of configurations) {
      // The builder uses 256 lanes, a 65,535-workgroup axis limit and a padded tail.
      expect(constants['INVOCATION_COUNT']).toBe(cellCount);
      expect(constants['WGSL_KERNEL_DISPATCH_X']).toBe(dispatchX);
      expect(constants['WGSL_KERNEL_DISPATCH_Y']).toBe(dispatchY);
      expect(source).toContain('if (index >= INVOCATION_COUNT)');
    }
  } finally {
    device.destroy();
  }
});

test('both operation forms validate graph names and topology at construction', () => {
  const props: WaveEquationOperationProps = {
    id: 'wave-operation',
    grid: {
      dimensions: 1,
      cellCountX: 5,
      cellCountY: 1,
      cellSize: 0.1,
      waveSpeed: 10,
      timeStep: 0.001
    },
    simulation: {boundary: 'free', stiffness: 0, damping: 0},
    current: 'current',
    previous: 'previous',
    parameters: 'parameters',
    output: {current: 'nextCurrent', previous: 'nextPrevious'},
    stepCount: 2
  };
  for (const Operation of [CPUWaveEquationOperation, GPUWaveEquationOperation]) {
    expect(new Operation(props).id).toBe('wave-operation');
    expect(() => new Operation({...props, stepCount: 3})).toThrow(/^wave-operation.*stepCount/);
    expect(() => new Operation({...props, output: {...props.output, current: 'current'}})).toThrow(
      /^wave-operation.*output.*current/
    );
  }
});

test('the CPU operation reads and publishes both named levels through the mixed executor', async () => {
  const device = createNullWebGPUDevice();
  try {
    const state = new Float32Array(3);
    const operation = new CPUWaveEquationOperation({
      grid: {dimensions: 1, cellCountX: 3, cellCountY: 1, cellSize: 1, waveSpeed: 1, timeStep: 0.5},
      simulation: {boundary: 'fixed', stiffness: 0, damping: 0},
      current: 'initial',
      previous: 'initial',
      parameters: 'settings',
      output: {current: 'after', previous: 'before'},
      stepCount: 2
    });
    const output = await runOperationGraph(device, {
      inputs: {
        initial: {format: 'float32', values: state},
        settings: {
          format: 'float32',
          values: getWaveEquationParameterValues({
            damping: 0,
            sourceX: 1,
            sourceRadius: 2,
            sourceAmplitude: 2
          })
        }
      },
      operations: [operation],
      outputs: ['after', 'before']
    });
    // Applying the recurrence by hand to the strike [1, 2, 1] gives exact binary fractions.
    expect([...output['after']]).toEqual([2.875, 4.25, 2.875]);
    expect([...output['before']]).toEqual([2, 3.5, 2]);
  } finally {
    device.destroy();
  }
});
