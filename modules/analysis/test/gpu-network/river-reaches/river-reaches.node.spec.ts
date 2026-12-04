// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPURiverReachesProps} from '../../../src/gpu-network/river-reaches/index';
import {GPURiverReaches} from '../../../src/gpu-network/river-reaches/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CATCHMENT_CELL_COUNT,
  NETWORKX_CATCHMENT,
  computeReferenceCSR,
  createCatchment,
  extractCatchmentReaches,
  getDownstreamDistances
} from './river-reaches-reference';

function createProps(graph: GPUCommandGraph, reachCapacity = 5): GPURiverReachesProps {
  const unsignedView = (name: string, length = 1) =>
    createTransientView(graph, name, 'uint32', length);
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  return {
    id: 'test-reaches',
    cellCount: CATCHMENT_CELL_COUNT,
    reaches: {
      sourceCells: unsignedView('sources', reachCapacity),
      targetCells: unsignedView('targets', reachCapacity),
      lengths: floatView('lengths', reachCapacity),
      reachCount: unsignedView('reach-count'),
      unresolvedCount: unsignedView('unresolved'),
      status: {overflow: unsignedView('input-overflow')}
    },
    output: {
      topology: {
        offsets: unsignedView('offsets', 7),
        neighbors: unsignedView('neighbors', 4),
        weights: floatView('weights', 4)
      },
      nodes: {
        cellIds: unsignedView('cell-ids', 6),
        status: {
          count: unsignedView('node-count'),
          requiredCount: unsignedView('required-node-count'),
          overflow: unsignedView('node-overflow')
        }
      },
      reachIds: unsignedView('reach-ids', 4),
      status: {
        count: unsignedView('count'),
        requiredCount: unsignedView('required-count'),
        overflow: unsignedView('overflow'),
        candidateOverflow: unsignedView('candidate-overflow'),
        unresolvedCount: unsignedView('output-unresolved'),
        invalidCount: unsignedView('invalid'),
        complete: unsignedView('complete')
      }
    }
  };
}

it('derives D8 profiles, directed adjacency and downstream lengths for the original catchment', () => {
  const {directions, streams} = createCatchment();
  const reaches = extractCatchmentReaches(directions, streams);
  expect(reaches).toEqual(NETWORKX_CATCHMENT.weightedReaches);
  const network = computeReferenceCSR(reaches, {
    cellCount: CATCHMENT_CELL_COUNT,
    reachCount: 3,
    nodeCapacity: 6,
    edgeCapacity: 5
  });
  expect(network).toEqual({
    cellIds: [9, 18, 24, 39],
    offsets: [0, 1, 2, 3, 3, 3, 3],
    neighbors: [2, 2, 3],
    weights: [9, 5, 11],
    reachIds: [0, 1, 2],
    invalidCount: 0,
    requiredNodeCount: 4,
    requiredCount: 3
  });
  expect(
    network.cellIds.map((cell, row) => [
      cell,
      network.neighbors
        .slice(network.offsets[row], network.offsets[row + 1])
        .map(neighbor => network.cellIds[neighbor])
    ])
  ).toEqual(NETWORKX_CATCHMENT.adjacency);
  for (const [cell, distances] of NETWORKX_CATCHMENT.distances) {
    expect([...getDownstreamDistances(reaches, cell)]).toEqual(distances);
  }
});

it('treats steps off the east and west edges as outside the D8 grid', () => {
  const directions = new Uint32Array(CATCHMENT_CELL_COUNT);
  const streams = new Uint32Array(CATCHMENT_CELL_COUNT);
  directions[6] = 1;
  directions[14] = 16;
  for (const cell of [6, 7, 13, 14]) streams[cell] = 1;
  expect(extractCatchmentReaches(directions, streams)).toEqual([]);
});

it('derives a stable bounded CSR in source order and excludes malformed live rows', () => {
  expect(
    computeReferenceCSR(
      [
        [30, 40, 2],
        [10, 30, 9],
        [10, 20, 4],
        [10, 30, 5],
        [20, 10, -1],
        [1, 0xffffffff, 1],
        [0, 1, 1]
      ],
      {cellCount: 50, reachCount: 6, nodeCapacity: 3, edgeCapacity: 2}
    )
  ).toEqual({
    cellIds: [10, 20, 30],
    offsets: [0, 2, 2, 2],
    neighbors: [2, 1],
    weights: [9, 4],
    reachIds: [1, 2],
    requiredCount: 3,
    requiredNodeCount: 4,
    invalidCount: 2
  });
});

it('refuses malformed records, misaligned shapes, and unsupported writable status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const check = (changes: Partial<GPURiverReachesProps>, message: string) =>
      expect(() => new GPURiverReaches({...props, ...changes})).toThrow(`test-reaches ${message}`);
    for (const cellCount of [0, 1.5, 0xffffffff]) {
      check({cellCount}, 'cellCount must be an integer in [1, 4294967294]');
    }
    check({reaches: undefined as never}, 'reaches must be an object');
    check({reaches: {...props.reaches, status: null as never}}, 'reaches.status must be an object');
    check({output: undefined as never}, 'output must be an object');
    check(
      {output: {...props.output, topology: null as never}},
      'output.topology must be an object'
    );
    check({output: {...props.output, nodes: null as never}}, 'output.nodes must be an object');
    check({output: {...props.output, status: null as never}}, 'output.status must be an object');
    check(
      {
        output: {...props.output, nodes: {...props.output.nodes, status: null as never}}
      },
      'output.nodes.status must be an object'
    );
    check({attributes: null as never}, 'attributes must be an object');
    check(
      {output: {...props.output, attributes: null as never}},
      'output.attributes must be an object'
    );
    check({attributes: {slope: null as never}}, 'attributes.slope must be an object');
    check(
      {
        reaches: {...props.reaches, targetCells: props.output.reachIds}
      },
      'reaches.targetCells must have at least 5 rows'
    );
    check(
      {
        reaches: {...props.reaches, lengths: props.output.topology.weights}
      },
      'reaches.lengths must have at least 5 rows'
    );
    check(
      {
        reaches: {...props.reaches, lengths: props.reaches.sourceCells as never}
      },
      'reaches.lengths must be packed, uint32-aligned float32 GPU data'
    );
    check(
      {
        reaches: {...props.reaches, reachCount: props.reaches.sourceCells}
      },
      'reaches.reachCount must have 1 rows'
    );
    check(
      {
        reaches: {
          ...props.reaches,
          status: {...props.reaches.status, complete: props.reaches.sourceCells}
        }
      },
      'reaches.status.complete must have 1 rows'
    );
    check(
      {
        reaches: {
          ...props.reaches,
          status: {...props.reaches.status, complete: props.reaches.lengths as never}
        }
      },
      'reaches.status.complete must be packed, uint32-aligned uint32 GPU data'
    );
    check(
      {
        output: {
          ...props.output,
          topology: {...props.output.topology, offsets: props.output.reachIds}
        }
      },
      'output.topology.offsets must have 7 rows'
    );
    check(
      {
        output: {
          ...props.output,
          topology: {...props.output.topology, weights: props.reaches.lengths}
        }
      },
      'output.topology.weights must have 4 rows'
    );
    check(
      {
        output: {...props.output, reachIds: props.reaches.sourceCells}
      },
      'output.reachIds must have 4 rows'
    );
    check(
      {
        output: {...props.output, status: {...props.output.status, complete: props.output.reachIds}}
      },
      'output.status.complete must have 1 rows'
    );
    for (const {status, path, replace} of [
      {
        status: props.output.status,
        path: 'output.status',
        replace: (status: typeof props.output.status) => ({...props.output, status})
      },
      {
        status: props.output.nodes.status,
        path: 'output.nodes.status',
        replace: (status: typeof props.output.nodes.status) => ({
          ...props.output,
          nodes: {...props.output.nodes, status}
        })
      }
    ]) {
      const extraStatus = Object.assign(
        Object.create({converged: props.reaches.reachCount}),
        status
      );
      check({output: replace(extraStatus)}, `${path}.converged has no writer`);
    }
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.reaches.reachCount}
        }
      },
      'output.status.complete must use a separate buffer'
    );
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.count}
        }
      },
      'output.status.complete must use a separate buffer'
    );
    const foreign = new GPUCommandGraph(device);
    check(
      {
        output: {
          ...props.output,
          reachIds: createTransientView(foreign, 'foreign-result', 'uint32', 4)
        }
      },
      'reaches, attributes and output views must belong to one graph'
    );
  } finally {
    device.destroy();
  }
});

it('checks logical capacities and endpoint scratch limits without allocating GPU buffers', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    Object.defineProperty(device.limits, 'maxBufferSize', {value: 0x400000000, configurable: true});
    const props = createProps(graph);
    const excessReaches = createTransientView(graph, 'too-many-reaches', 'uint32', 0x40000001);
    const excessNodes = createTransientView(graph, 'too-many-nodes', 'uint32', 0xfffffffe);
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          reaches: {...props.reaches, sourceCells: excessReaches}
        })
    ).toThrow('test-reaches reaches.sourceCells.length must be an integer in [0, 1073741824]');
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output: {...props.output, nodes: {...props.output.nodes, cellIds: excessNodes}}
        })
    ).toThrow('test-reaches output.nodes.cellIds.length must be an integer in [0, 4294967293]');
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output: {...props.output, topology: {...props.output.topology, neighbors: excessReaches}}
        })
    ).toThrow(
      'test-reaches output.topology.neighbors.length must be an integer in [0, 1073741824]'
    );

    const producer = new GPURiverReaches(props);
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
      value: 32,
      configurable: true
    });
    expect(() => producer.getCommandNodes(graph)).toThrow(
      'test-reaches endpoint scratch (2 × reaches.sourceCells.length) needs 40 bytes in one binding (limit 32)'
    );
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 64});
    Object.defineProperty(device.limits, 'maxBufferSize', {value: 32});
    expect(() => producer.getCommandNodes(graph)).toThrow(
      'test-reaches endpoint scratch (2 × reaches.sourceCells.length) byte length must be at most 32'
    );
  } finally {
    device.destroy();
  }
});

it('preflights the private padding row and binds companion views at the reach capacity', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 3);
    props.reaches.targetCells = createTransientView(graph, 'spare-targets', 'uint32', 9);
    props.reaches.lengths = createTransientView(graph, 'spare-lengths', 'float32', 9);
    const producer = new GPURiverReaches(props);
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
      value: 28,
      configurable: true
    });
    expect(() => producer.getCommandNodes(graph)).toThrow(
      'test-reaches CSR offset scratch (output.nodes.cellIds.length + 2) needs 32 bytes in one binding (limit 28)'
    );
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 32});
    const commands = producer.getCommandNodes(graph);
    const prepare = commands.find(command => command.id === 'test-reaches-prepare-endpoints');
    for (const view of [props.reaches.targetCells, props.reaches.lengths]) {
      expect(
        prepare?.resources?.some(
          resource =>
            'buffer' in resource &&
            'length' in resource.buffer &&
            resource.buffer.buffer === view.buffer &&
            resource.buffer.length === 3
        )
      ).toBe(true);
    }
  } finally {
    device.destroy();
  }
});

it('checks attribute pairing, indexing, format and lengths before declaration', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const slope = createTransientView(graph, 'output-slope', 'float32', 4);
    const values = createTransientView(graph, 'slope-input', 'float32', CATCHMENT_CELL_COUNT);
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          attributes: {slope: {values, indexBy: 'source-cell'}}
        })
    ).toThrow(
      'test-reaches output.attributes.slope must be supplied exactly when attributes.slope is supplied'
    );
    const output = {...props.output, attributes: {slope}};
    expect(() => new GPURiverReaches({...props, output})).toThrow(
      'test-reaches output.attributes.slope must be supplied'
    );
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output,
          attributes: {slope: {values, indexBy: 'node' as never}}
        })
    ).toThrow('test-reaches attributes.slope.indexBy must be reach or source-cell or target-cell');
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output,
          attributes: {slope: {values: props.reaches.sourceCells as never, indexBy: 'reach'}}
        })
    ).toThrow(
      'test-reaches attributes.slope.values must be packed, uint32-aligned float32 GPU data'
    );
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output,
          attributes: {slope: {values, indexBy: 'reach'}}
        })
    ).toThrow('test-reaches attributes.slope.values must have 5 rows');
    expect(
      () =>
        new GPURiverReaches({
          ...props,
          output: {
            ...output,
            attributes: {slope: createTransientView(graph, 'short-slope', 'float32', 2)}
          },
          attributes: {slope: {values, indexBy: 'source-cell'}}
        })
    ).toThrow('test-reaches output.attributes.slope must have 4 rows');
  } finally {
    device.destroy();
  }
});

it('captures nested ports and declares bounded primitive passes on both sort paths', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const reachCapacity of [0, 5, 270]) {
      const graph = new GPUCommandGraph(device);
      const props = createProps(graph, reachCapacity);
      const values = createTransientView(graph, 'live-slope', 'float32', CATCHMENT_CELL_COUNT);
      props.attributes = {slope: {values, indexBy: 'source-cell'}};
      props.output.attributes = {slope: createTransientView(graph, 'gathered-slope', 'float32', 4)};
      const inputOverflow = props.reaches.status.overflow;
      const inputComplete = createTransientView(graph, 'input-complete', 'uint32', 1);
      props.reaches.status.complete = inputComplete;
      const offsets = props.output.topology.offsets;
      const complete = props.output.status.complete;
      const producer = new GPURiverReaches(props);
      props.cellCount = 1;
      props.reaches.status.overflow = props.reaches.reachCount;
      props.reaches.status.complete = props.reaches.unresolvedCount;
      props.output.topology.offsets = props.output.reachIds;
      props.output.status.complete = props.output.status.count;
      props.attributes.slope!.indexBy = 'reach';
      const nodes = producer.getCommandNodes(graph);
      const identifiers = nodes.map(node => node.id);
      const bufferUses = (suffix: string) =>
        nodes
          .find(node => node.id === `test-reaches-${suffix}`)
          ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : [])) ?? [];
      expect(bufferUses('publish-input-status')).toContain(inputOverflow);
      expect(bufferUses('publish-csr-status')).toContain(offsets);
      expect(bufferUses('publish-completeness')).toContain(complete);
      expect(bufferUses('publish-completeness')).toContain(inputComplete);
      expect(bufferUses('publish-completeness')).not.toContain(props.reaches.unresolvedCount);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      expect(identifiers).toContain('test-reaches-publish-csr-status');
      if (reachCapacity === 0) {
        expect(identifiers).toContain('test-reaches-clear-offsets');
      } else {
        expect(identifiers).toContain('test-reaches-csr-offsets-0-0');
        const privateOffsets = bufferUses('csr-offsets-0-0').find(
          use => 'length' in use && use.buffer.id === 'test-reaches-internal-csr-offsets'
        );
        expect(privateOffsets).toMatchObject({length: offsets.length + 1});
        expect(bufferUses('publish-offsets')).toContain(privateOffsets);
        expect(bufferUses('publish-offsets')).toContain(offsets);
        expect(identifiers.indexOf('test-reaches-gather-slope')).toBeGreaterThan(
          identifiers.indexOf('test-reaches-csr-offsets-0-0')
        );
      }
      if (reachCapacity === 5) {
        const shaders = getParsedKernelSources(nodes);
        expect(shaders.get('test-reaches-prepare-endpoints')).toContain('const NO_CELL = 49u;');
        expect(shaders.get('test-reaches-prepare-endpoints')).toMatch(/lengthWords: array<u32>/);
        expect(shaders.get('test-reaches-prepare-endpoints')).toContain('lengthWord & 0x80000000u');
        expect(shaders.get('test-reaches-gather-slope')).toContain('cells[cellsOffset + reachRow]');
        for (const {source} of shaders.getConfigurations('test-reaches-publish-completeness')) {
          expect(getStorageBindingCount(source)).toBe(6);
        }
      }
    }
  } finally {
    device.destroy();
  }
});
