// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spyOnGraphEntries} from '../../../../../test/utils/graph-entry-spy';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {expect, it, vi} from 'vitest';
import {addNetworkLocationAllocationAdapter} from '../../../src/gpu-spatial-analysis/location-allocation/network-location-allocation-adapter';
import {computeLocationAllocationOnCPU} from '../../../src/gpu-spatial-analysis/location-allocation/cpu-location-allocation-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function createReviewProps(graph: GPUCommandGraph, facilityAxis: 'rows' | 'columns' = 'columns') {
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integers = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  return {
    id: 'review-allocation',
    facilityAxis,
    trips: 'demand-to-facility' as const,
    matrix: {
      values: floats('review-costs', 6),
      rowCount: facilityAxis === 'rows' ? 2 : 3,
      columnCount: facilityAxis === 'rows' ? 3 : 2,
      startsPerRow: 1,
      startNodes: integers('review-starts', facilityAxis === 'rows' ? 2 : 3),
      targetNodes: integers('review-targets', facilityAxis === 'rows' ? 3 : 2),
      direction:
        facilityAxis === 'rows' ? ('target-to-start' as const) : ('start-to-target' as const),
      converged: integers('review-converged', 1),
      sourceComplete: integers('review-source', 1)
    },
    operation: 'maximum-coverage' as const,
    coverageDistance: floats('review-coverage', 1),
    maximumSwapIterations: 0,
    maximumFacilityCount: 1,
    output: {
      selectedFacilities: integers('review-selected', 2),
      assignments: integers('review-assignments', 3),
      objective: floats('review-objective', 1),
      status: integers('review-status', 7)
    }
  };
}

it.each([
  'rows',
  'columns'
] as const)('adds %s with source completeness through the real graph path', facilityAxis => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const compute = vi.spyOn(graph, 'addComputePass');
  try {
    const props = createReviewProps(graph, facilityAxis);
    const {contributor} = addNetworkLocationAllocationAdapter(graph, props);
    const combined = compute.mock.calls.find(
      ([node]) => node.id === 'review-allocation-combine-costs-complete'
    )?.[0];
    expect(combined).toBeDefined();
    if (!combined) throw new Error('Missing combined evidence node');
    const memory = createCPUGraphMemory();
    memory.write(props.matrix.converged, Uint32Array.of(1));
    for (const complete of [0, 1]) {
      memory.write(props.matrix.sourceComplete, Uint32Array.of(complete));
      executeCommandNodesOnCPU([combined], memory);
      expect(memory.readUint32(contributor.props.costsComplete!)[0]).toBe(complete);
    }
  } finally {
    device.destroy();
  }
});

it('uses a prototype sourceComplete getter to clear the published completion word', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const compute = vi.spyOn(graph, 'addComputePass');
  try {
    const props = createReviewProps(graph);
    const {sourceComplete, ...matrixFields} = props.matrix;
    const readSourceComplete = vi.fn(() => sourceComplete);
    class Matrix {
      get sourceComplete() {
        return readSourceComplete();
      }
    }
    const matrix = Object.assign(new Matrix(), matrixFields);
    const {contributor} = addNetworkLocationAllocationAdapter(graph, {...props, matrix});
    // Observe each declared pass once, whether added directly or through a contributor.
    const completionNodes = compute.mock.calls
      .map(([node]) => node)
      .filter(node => node.id.endsWith('-costs-complete'));
    expect(completionNodes.map(node => node.id)).toEqual([
      'review-allocation-combine-costs-complete',
      'review-allocation-costs-complete'
    ]);
    expect(readSourceComplete).toHaveBeenCalledTimes(1);

    const memory = createCPUGraphMemory();
    memory.write(matrix.converged, Uint32Array.of(1));
    memory.write(props.coverageDistance, Float32Array.of(1));
    for (const complete of [0, 1]) {
      memory.write(sourceComplete, Uint32Array.of(complete));
      memory.write(props.output.status, Uint32Array.of(1, 0, 1, 0, 0, 0, 0));
      executeCommandNodesOnCPU(completionNodes, memory);
      expect(memory.readUint32(contributor.props.costsComplete!)[0]).toBe(complete);
      expect(memory.readUint32(props.output.status)[2]).toBe(complete);
    }
  } finally {
    device.destroy();
  }
});

it.each([
  'demandWeights',
  'coverageDistance',
  'matrix.values',
  'matrix.startNodes',
  'matrix.startRows',
  'matrix.targetNodes',
  'matrix.converged',
  'matrix.sourceComplete',
  'matrix.costLimit',
  'output.objective'
] as const)('rejects assignmentNodes overlapping %s before changing the graph', inputName => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph);
    const storage = createTransientView(graph, 'shared-storage', 'float32', 6);
    const word = graph.createDataView(storage.buffer, {format: 'float32', length: 1});
    const weights = graph.createDataView(storage.buffer, {format: 'float32', length: 3});
    const identity = graph.createDataView(storage.buffer, {format: 'uint32', length: 3});
    const targetNodes = graph.createDataView(storage.buffer, {format: 'uint32', length: 2});
    const statusWord = graph.createDataView(storage.buffer, {format: 'uint32', length: 1});
    const overlaps = {
      demandWeights: {demandWeights: weights},
      coverageDistance: {coverageDistance: word},
      'matrix.values': {matrix: {...props.matrix, values: storage}},
      'matrix.startNodes': {matrix: {...props.matrix, startNodes: identity}},
      'matrix.startRows': {matrix: {...props.matrix, startRows: identity}},
      'matrix.targetNodes': {matrix: {...props.matrix, targetNodes}},
      'matrix.converged': {matrix: {...props.matrix, converged: statusWord}},
      'matrix.sourceComplete': {matrix: {...props.matrix, sourceComplete: statusWord}},
      'matrix.costLimit': {matrix: {...props.matrix, costLimit: word}},
      'output.objective': {output: {...props.output, objective: word}}
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const add = spyOnGraphEntries(graph);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        ...overlaps[inputName],
        assignmentNodes: identity
      })
    ).toThrow(/assignmentNodes.*overlap/);
    expect(allocate).not.toHaveBeenCalled();
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('rejects an allocation output overlapping an unused matrix identity axis', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'rows');
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        output: {...props.output, assignments: props.matrix.targetNodes}
      })
    ).toThrow(/output\.assignments.*matrix\.targetNodes.*overlap/);
  } finally {
    device.destroy();
  }
});

it('protects a dormant facility matrix axis through a second wrapper of the same storage', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const storage = {byteLength: 24, usage: Buffer.STORAGE};
  const axis = device.createBuffer(storage);
  const destination = device.createBuffer(storage);
  try {
    const nativeHandle = {};
    Object.defineProperty(axis, 'handle', {value: nativeHandle});
    Object.defineProperty(destination, 'handle', {value: nativeHandle});
    const props = createReviewProps(graph, 'rows');
    const targetNodes = graph.createDataView(graph.importBuffer({id: 'axis', ...storage}, axis), {
      format: 'uint32',
      length: 3
    });
    const outputBuffer = graph.importBuffer({id: 'destination', ...storage}, destination);
    const assign = (byteOffset: number) =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        matrix: {...props.matrix, targetNodes},
        output: {
          ...props.output,
          assignments: graph.createDataView(outputBuffer, {format: 'uint32', length: 3, byteOffset})
        }
      });
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => assign(8)).toThrow(/matrix\.targetNodes.*output\.assignments.*overlap/);
    expect(allocate).not.toHaveBeenCalled();
    expect(() => assign(12)).not.toThrow();
  } finally {
    destination.destroy();
    axis.destroy();
    device.destroy();
  }
});

it('accepts disjoint packed fields accessed in separate dispatches', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const addComputePass = graph.addComputePass.bind(graph);
  // Keep resource uses and scheduling intact while compiling without GPU pipelines.
  vi.spyOn(graph, 'addComputePass').mockImplementation(node =>
    addComputePass({...node, compile: () => ({encode: () => {}})})
  );
  try {
    const props = createReviewProps(graph);
    const storage = createTransientView(graph, 'packed-storage', 'float32', 7);
    const demandWeights = graph.createDataView(storage.buffer, {format: 'float32', length: 3});
    const assignmentNodes = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 12
    });
    const sourceComplete = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 24
    });
    addNetworkLocationAllocationAdapter(graph, {
      ...props,
      matrix: {...props.matrix, sourceComplete},
      demandWeights,
      assignmentNodes
    });
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it('rejects co-bound read and write views on the same buffer even with disjoint ranges', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph);
    const storage = createTransientView(graph, 'packed-assignments', 'uint32', 67);
    const assignments = graph.createDataView(storage.buffer, {format: 'uint32', length: 3});
    const assignmentNodes = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 256
    });
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        output: {...props.output, assignments},
        assignmentNodes
      })
    ).toThrow(/assignmentNodes conflicts with output\.assignments/);
  } finally {
    device.destroy();
  }
});

it.each([
  'demandWeights',
  'output.status',
  'matrix.targetNodes'
] as const)('can retry on the same graph after rejecting foreign %s on the facility-row route', foreignField => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const foreignGraph = new GPUCommandGraph(device);
  try {
    const props = {
      ...createReviewProps(graph, 'rows'),
      demandWeights: createTransientView(graph, 'demand-weights', 'float32', 3)
    };
    const invalid = {
      ...props,
      demandWeights:
        foreignField === 'demandWeights'
          ? createTransientView(foreignGraph, 'foreign-weights', 'float32', 3)
          : props.demandWeights,
      matrix: {
        ...props.matrix,
        targetNodes:
          foreignField === 'matrix.targetNodes'
            ? createTransientView(foreignGraph, 'foreign-targets', 'uint32', 3)
            : props.matrix.targetNodes
      },
      output: {
        ...props.output,
        status:
          foreignField === 'output.status'
            ? createTransientView(foreignGraph, 'foreign-status', 'uint32', 7)
            : props.output.status
      }
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const add = spyOnGraphEntries(graph);
    expect(() => addNetworkLocationAllocationAdapter(graph, invalid)).toThrow(/target graph/);
    const allocationsAfterRejection = allocate.mock.calls.length;
    const additionsAfterRejection = add.mock.calls.length;
    expect(() => addNetworkLocationAllocationAdapter(graph, props)).not.toThrow();
    expect(allocationsAfterRejection).toBe(0);
    expect(additionsAfterRejection).toBe(0);
  } finally {
    device.destroy();
  }
});

it('can retry a rejected facility-row output shape without leaked adapter scratch', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'rows');
    const shortAssignments = createTransientView(graph, 'short-assignments', 'uint32', 2);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        matrix: {...props.matrix, sourceComplete: undefined},
        output: {...props.output, assignments: shortAssignments}
      })
    ).toThrow(/assignments/);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        matrix: {...props.matrix, sourceComplete: undefined}
      })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  'demandWeights',
  'matrix.sourceComplete',
  'output.status',
  'assignmentNodes'
] as const)('rejects same-graph %s without STORAGE before adding nodes or scratch', field => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'rows');
    const buffer = graph.importBuffer({id: 'copy-only', byteLength: 28, usage: Buffer.COPY_DST});
    const invalid = {
      demandWeights: {
        demandWeights: graph.createDataView(buffer, {format: 'float32', length: 3})
      },
      'matrix.sourceComplete': {
        matrix: {
          ...props.matrix,
          sourceComplete: graph.createDataView(buffer, {format: 'uint32', length: 1})
        }
      },
      'output.status': {
        output: {
          ...props.output,
          status: graph.createDataView(buffer, {format: 'uint32', length: 7})
        }
      },
      assignmentNodes: {
        assignmentNodes: graph.createDataView(buffer, {format: 'uint32', length: 3})
      }
    };
    const demandWeights = createTransientView(graph, 'demand-weights', 'float32', 3);
    const assignmentNodes = createTransientView(graph, 'assignment-nodes', 'uint32', 3);
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const add = spyOnGraphEntries(graph);
    const valid = {...props, demandWeights, assignmentNodes};
    expect(() => addNetworkLocationAllocationAdapter(graph, {...valid, ...invalid[field]})).toThrow(
      `review-allocation ${field} chunk 0 buffer usage must include Buffer.STORAGE`
    );
    const allocationsAfterRejection = allocate.mock.calls.length;
    const additionsAfterRejection = add.mock.calls.length;
    expect(() => addNetworkLocationAllocationAdapter(graph, valid)).not.toThrow();
    expect(allocationsAfterRejection).toBe(0);
    expect(additionsAfterRejection).toBe(0);
  } finally {
    device.destroy();
  }
});

it('accepts copy-only node-label maps that no dispatch binds', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'columns');
    const buffer = graph.importBuffer({
      id: 'copy-only-labels',
      byteLength: 512,
      usage: Buffer.COPY_SRC | Buffer.COPY_DST
    });
    const startNodes = graph.createDataView(buffer, {format: 'uint32', length: 3});
    const targetNodes = graph.createDataView(buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 256
    });
    // Without assignmentNodes neither label map is bound.
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        id: 'unbound-labels',
        matrix: {...props.matrix, startNodes, targetNodes}
      })
    ).not.toThrow();
    // With assignmentNodes and facilities in columns, only targetNodes is bound.
    const storageTargets = createTransientView(graph, 'storage-targets', 'uint32', 2);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        id: 'bound-targets',
        matrix: {...props.matrix, startNodes, targetNodes: storageTargets},
        assignmentNodes: createTransientView(graph, 'mapped-nodes', 'uint32', 3)
      })
    ).not.toThrow();
    // The facility-node map that the mapping pass reads must still be bindable storage.
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        id: 'copy-only-targets',
        matrix: {...props.matrix, targetNodes},
        assignmentNodes: createTransientView(graph, 'mapped-nodes-2', 'uint32', 3)
      })
    ).toThrow(
      'copy-only-targets matrix.targetNodes chunk 0 buffer usage must include Buffer.STORAGE'
    );
  } finally {
    device.destroy();
  }
});

it('can retry when the supplied matrix dimensions exceed the device demand limit', () => {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxStorageBufferBindingSize: 32});
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'rows');
    const matrix = {
      ...props.matrix,
      values: createTransientView(graph, 'smaller-costs', 'float32', 4),
      columnCount: 2,
      targetNodes: createTransientView(graph, 'smaller-targets', 'uint32', 2)
    };
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const add = spyOnGraphEntries(graph);
    expect(() => addNetworkLocationAllocationAdapter(graph, props)).toThrow(/demand rows/);
    const allocationsAfterRejection = allocate.mock.calls.length;
    const additionsAfterRejection = add.mock.calls.length;
    expect(() => addNetworkLocationAllocationAdapter(graph, {...props, matrix})).not.toThrow();
    expect(allocationsAfterRejection).toBe(0);
    expect(additionsAfterRejection).toBe(0);
  } finally {
    device.destroy();
  }
});

it('rejects an unknown allocation operation even when a coverage view is supplied', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        matrix: {...props.matrix, sourceComplete: undefined},
        operation: 'typo' as 'maximum-coverage'
      })
    ).toThrow(/operation.*p-median.*maximum-coverage.*set-covering/);
  } finally {
    device.destroy();
  }
});

it('pins the directed demand-major expectation independently of square-matrix shape', () => {
  // Facility 0: 3+1=4; facility 1: 10+1=11. An unlabelled transpose gives 13 versus 2.
  const options = {
    facilityCount: 2,
    demandCount: 2,
    maximumFacilityCount: 1,
    maximumSwapIterations: 0,
    operation: 'p-median' as const
  };
  expect(
    Array.from(
      computeLocationAllocationOnCPU({costs: Float32Array.of(3, 10, 1, 1)}, options).objective
    )
  ).toEqual([4]);
  expect(
    Array.from(
      computeLocationAllocationOnCPU({costs: Float32Array.of(3, 1, 10, 1)}, options).objective
    )
  ).toEqual([2]);
});

it.each([
  'rows',
  'columns'
] as const)('preserves labelled %s, trips, target mapping and matrix evidence', facilityAxis => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const add = spyOnGraphEntries(graph);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integers = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  try {
    const matrix = {
      values: floats('costs', 4),
      rowCount: 2,
      columnCount: 2,
      startNodes: integers('starts', 2),
      targetNodes: integers('targets', 2),
      startsPerRow: 1,
      direction:
        facilityAxis === 'columns' ? ('start-to-target' as const) : ('target-to-start' as const),
      converged: integers('converged', 1),
      costLimit: floats('horizon', 1)
    };
    const props = {
      matrix,
      facilityAxis,
      trips: 'demand-to-facility' as const,
      maximumFacilityCount: 1,
      maximumSwapIterations: 0,
      operation: 'p-median' as const,
      assignmentNodes: integers('assignment-nodes', 2),
      output: {
        selectedFacilities: integers('selected', 2),
        assignments: integers('assignments', 2),
        objective: floats('objective', 1),
        status: integers('status', 7)
      }
    };
    const result = addNetworkLocationAllocationAdapter(graph, props);
    expect(result.facilityNodes).toBe(
      facilityAxis === 'columns' ? matrix.targetNodes : matrix.startNodes
    );
    expect(result.contributor.props.costsComplete).toBe(matrix.converged);
    expect(result.contributor.props.costLimit).toBe(matrix.costLimit);
    expect(add.mock.calls.some(([node]) => node instanceof GPUTranspose)).toBe(
      facilityAxis === 'rows'
    );
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {...props, trips: 'facility-to-demand'})
    ).toThrow(/trips must match/);
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        matrix: {...matrix, converged: undefined}
      })
    ).toThrow(/converged is required/);
  } finally {
    device.destroy();
  }
});

it('accepts a copy-only coverageDistance that p-median never binds', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createReviewProps(graph, 'columns');
    const buffer = graph.importBuffer({
      id: 'copy-only-coverage',
      byteLength: 4,
      usage: Buffer.COPY_SRC | Buffer.COPY_DST
    });
    const coverageDistance = graph.createDataView(buffer, {format: 'float32', length: 1});
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        id: 'p-median-coverage',
        operation: 'p-median',
        coverageDistance
      })
    ).not.toThrow();
    expect(() =>
      addNetworkLocationAllocationAdapter(graph, {
        ...props,
        id: 'coverage-copy-only',
        coverageDistance
      })
    ).toThrow(
      'coverage-copy-only coverageDistance chunk 0 buffer usage must include Buffer.STORAGE'
    );
  } finally {
    device.destroy();
  }
});
