// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {createTransientView, GPUCommandGraph, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUSinkhornDivergenceOperation,
  type SinkhornDivergenceOperationProps
} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence-operation';
import {createOperationTestViewGetter} from '../../utils/statistics-dynamics-operation-test-utils';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence';
import {CPUSinkhornDivergenceOperation} from '../../../src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation';
import {getGPUSinkhornDivergenceParameterValues} from '../../../src/gpu-spatial-analysis/optimal-transport/sinkhorn-divergence-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

/**
 * A status object whose only field is a prototype getter for `converged`. The read counter and
 * replacement setter live outside the status object: any other status field, even an inherited
 * accessor, is an unsupported writable destination and is rejected (contract section 9).
 */
function createConvergenceDestination<Destination>(initial: Destination) {
  let destination = initial;
  let readCount = 0;
  const status: {readonly converged: Destination} = Object.create({
    get converged() {
      readCount++;
      return destination;
    }
  });
  return {
    status,
    setDestination(replacement: Destination) {
      destination = replacement;
    },
    getReadCount: () => readCount
  };
}

const GETTER_GRID: SinkhornDivergenceOperationProps['grid'] = {
  width: 1,
  height: 1,
  pixelInterpretation: 'area',
  affine: [1, 0, 0, 0, 1, 0]
};

function createInheritedGrid() {
  const dimensions = {
    ...GETTER_GRID,
    affine: [...GETTER_GRID.affine] as [number, number, number, number, number, number]
  };
  const reads = {
    width: vi.fn(() => dimensions.width),
    height: vi.fn(() => dimensions.height),
    affine: vi.fn(() => dimensions.affine)
  };
  const grid: SinkhornDivergenceOperationProps['grid'] = Object.create({
    get width() {
      return reads.width();
    },
    get height() {
      return reads.height();
    },
    get affine() {
      return reads.affine();
    },
    pixelInterpretation: GETTER_GRID.pixelInterpretation
  });
  return {grid, dimensions, reads};
}

it('direct Sinkhorn binds prototype getters and keeps graph-owned defaults', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const convergence = createTransientView(graph, 'done', 'uint32', 1);
    const divergence = createTransientView(graph, 'divergence', 'float32', 1);
    const status = createConvergenceDestination(convergence);
    const {grid, dimensions, reads} = createInheritedGrid();
    const solver = new GPUSinkhornDivergence({
      grid,
      source: createTransientView(graph, 'source', 'float32', 1),
      target: createTransientView(graph, 'target', 'float32', 1),
      parameters: createTransientView(graph, 'parameters', 'float32', 6),
      maximumIterations: 1,
      output: {
        get divergence() {
          return divergence;
        },
        status: status.status
      }
    });
    dimensions.width = 0;
    status.setDestination(createTransientView(graph, 'replacement', 'uint32', 1));
    graph.add(solver);
    expect(solver.output.divergence).toBe(divergence);
    expect(solver.output.status?.converged).toBe(convergence);
    expect(solver.output.status?.iterationLimitReached?.length).toBe(1);
    expect(solver.output.marginalError?.length).toBe(1);
    expect(solver.props.grid).toMatchObject(GETTER_GRID);
    for (const read of Object.values(reads)) expect(read).toHaveBeenCalledOnce();
    expect(status.getReadCount()).toBe(1);
  } finally {
    device.destroy();
  }
});

it('named GPU Sinkhorn declares and binds the captured convergence name', () => {
  const status = createConvergenceDestination('done');
  const {grid, dimensions, reads} = createInheritedGrid();
  const operation = new GPUSinkhornDivergenceOperation({
    grid,
    source: 'source',
    target: 'target',
    parameters: 'parameters',
    maximumIterations: 1,
    output: {
      get divergence() {
        return 'divergence';
      },
      status: status.status
    }
  });
  dimensions.height = 0;
  status.setDestination('replacement');
  expect(operation.outputs['converged']).toEqual({value: 'done', format: 'uint32', length: 1});
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const getView = createOperationTestViewGetter(graph, {
      source: {format: 'float32', length: 1},
      target: {format: 'float32', length: 1},
      parameters: {format: 'float32', length: 6},
      divergence: {format: 'float32', length: 1},
      converged: {format: 'uint32', length: 1}
    });
    const solver = operation.createContributor(getView) as GPUSinkhornDivergence;
    graph.add(solver);
    expect(solver.output.status?.converged).toBe(getView('converged', 'uint32'));
    expect(solver.output.status?.iterationCount?.length).toBe(1);
    expect(solver.props.grid).toMatchObject(GETTER_GRID);
    for (const read of Object.values(reads)) expect(read).toHaveBeenCalledOnce();
    expect(status.getReadCount()).toBe(1);
  } finally {
    device.destroy();
  }
});

it('named CPU Sinkhorn declares and publishes the captured convergence name', async () => {
  const status = createConvergenceDestination('done');
  const {grid, dimensions, reads} = createInheritedGrid();
  const operation = new CPUSinkhornDivergenceOperation({
    grid,
    source: 'source',
    target: 'target',
    parameters: 'parameters',
    maximumIterations: 1,
    output: {divergence: 'divergence', status: status.status}
  });
  dimensions.affine[0] = NaN;
  status.setDestination('replacement');
  expect(Object.keys(operation.outputs)).toEqual(['divergence', 'done']);
  const vector = (values: Float32Array): GPUCPUVector => ({
    format: 'float32',
    length: values.length,
    chunks: [{values, length: values.length}],
    pack: () => values
  });
  const result = await operation.execute({
    inputs: {
      source: vector(Float32Array.of(1)),
      target: vector(Float32Array.of(1)),
      parameters: vector(
        getGPUSinkhornDivergenceParameterValues({cellWidth: 1, cellHeight: 1, epsilon: 1})
      )
    }
  });
  expect(result).toEqual({divergence: Float32Array.of(0), done: Uint32Array.of(1)});
  for (const read of Object.values(reads)) expect(read).toHaveBeenCalledOnce();
  expect(status.getReadCount()).toBe(1);
});

it('exposes default stopping destinations and rejects float32 schedules that cannot advance', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = (name: string, length: number) =>
      createTransientView(graph, name, 'float32', length);
    const solver = new GPUSinkhornDivergence({
      id: 'transport',
      grid: {width: 2, height: 1, pixelInterpretation: 'area', affine: [1, 0, 0, 0, 1, 0]},
      source: view('source', 2),
      target: view('target', 2),
      parameters: view('parameters', 6),
      maximumIterations: 1,
      output: {divergence: view('divergence', 1)}
    });
    const settings = {cellWidth: 1, cellHeight: 1, epsilon: 1, epsilonStart: 2};
    for (const scalingFactor of [undefined, 1 - 2 ** -26]) {
      expect(() => solver.getParameterValues({...settings, scalingFactor})).toThrow(
        /transport.*scalingFactor/
      );
    }
    expect(solver.getParameterValues({...settings, scalingFactor: 0.5})[5]).toBe(0.5);
    graph.add(solver);
    expect(solver.output.status?.converged?.length).toBe(1);
    expect(solver.output.status?.iterationLimitReached?.length).toBe(1);
    expect(solver.output.marginalError?.length).toBe(1);
  } finally {
    device.destroy();
  }
});

it('validates radius spellings at named operation construction and captures them', () => {
  const props: SinkhornDivergenceOperationProps = {
    id: 'transport',
    grid: {width: 2, height: 1, pixelInterpretation: 'area', affine: [1, 0, 0, 0, 1, 0]},
    source: 'source',
    target: 'target',
    parameters: 'parameters',
    output: {divergence: 'divergence'},
    transportRadius: 1
  };
  const operation = new GPUSinkhornDivergenceOperation(props);
  props.transportRadius = 0;
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const getView = createOperationTestViewGetter(graph, {
      source: {format: 'float32', length: 2},
      target: {format: 'float32', length: 2},
      parameters: {format: 'float32', length: 6},
      divergence: {format: 'float32', length: 1}
    });
    expect((operation.createContributor(getView) as GPUSinkhornDivergence).transportRadius).toBe(1);
  } finally {
    device.destroy();
  }
});
