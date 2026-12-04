// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/index';
import {
  GPUCellWeights,
  type GPUCellWeightsProps,
  type GPUCellWeightsStatus
} from '../../../src/gpu-spatial-analysis/cell-weights/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BORDER_CELLS,
  computeCellWeightsOracle,
  getLowWordFixture,
  getPolygonRookRows,
  MISSING_BRIDGE_CELLS,
  PENTAGON_CELL,
  RADIUS_BOUNDARY_CELLS,
  RADIX_FIRST_DUPLICATE_CELLS,
  SHUFFLED_PENTAGON_DISK
} from './cell-weights-oracle';

function createProps(rowCount = 4, capacity = 12) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const status = {
    count: createTransientView(graph, 'count', 'uint32', 1),
    requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
    overflow: createTransientView(graph, 'overflow', 'uint32', 1),
    invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1),
    complete: createTransientView(graph, 'complete', 'uint32', 1)
  };
  const props: GPUCellWeightsProps = {
    id: 'h3-csr',
    cells: createTransientView(graph, 'cells', 'uint32x2', rowCount),
    output: {
      offsets: createTransientView(graph, 'offsets', 'uint32', rowCount + 1),
      neighbors: createTransientView(graph, 'neighbors', 'uint32', capacity),
      weights: createTransientView(graph, 'weights', 'float32', capacity),
      costs: createTransientView(graph, 'costs', 'float32', capacity),
      status
    }
  };
  return {graph, props};
}

it('validates options, H3 layouts and CSR bounds at construction', () => {
  const {graph, props} = createProps();
  const {output} = props;
  const refuser = (override: Partial<GPUCellWeightsProps>, message: RegExp) =>
    expect(() => new GPUCellWeights({...props, ...override})).toThrow(message);
  for (const radius of [-1, 1.5, 9]) {
    refuser({radius}, /^h3-csr radius must be an integer in \[0, 8\]/);
  }
  refuser({includeSelf: 'false' as never}, /^h3-csr includeSelf must be a boolean/);
  refuser({normalization: 'double' as never}, /^h3-csr normalization must be binary or row/);
  refuser({duplicatePolicy: 'last' as never}, /^h3-csr duplicatePolicy must be exclude or first/);
  refuser(
    {cells: output.offsets as never},
    /^h3-csr cells must be packed, uint32-aligned uint32x2/
  );
  refuser(
    {cells: createTransientView(graph, 'empty', 'uint32x2', 0)},
    /^h3-csr cells.length must be an integer in \[1,/
  );
  refuser(
    {radius: 8, cells: createTransientView(graph, 'large', 'uint32x2', 77315)},
    /^h3-csr cells.length must be an integer in \[1, 77314\]/
  );
  refuser({output: undefined as never}, /^h3-csr output must contain caller-owned CSR views/);
  refuser(
    {output: {...output, status: undefined as never}},
    /^h3-csr output.status must contain the five scalar views/
  );
  refuser(
    {output: {...output, offsets: output.neighbors}},
    /^h3-csr output.offsets must have 5 rows/
  );
  refuser(
    {output: {...output, neighbors: output.weights as never}},
    /^h3-csr output.neighbors must be packed, uint32-aligned uint32/
  );
  refuser(
    {output: {...output, neighbors: createTransientView(graph, 'large-csr', 'uint32', 33554433)}},
    /^h3-csr output.neighbors.length must be an integer in \[1, 33554432\]/
  );
  refuser(
    {output: {...output, neighbors: createTransientView(graph, 'zero-slots', 'uint32', 0)}},
    /^h3-csr output.neighbors.length must be an integer in \[1, 33554432\]/
  );
  refuser(
    {output: {...output, weights: output.neighbors as never}},
    /^h3-csr output.weights must be packed, uint32-aligned float32/
  );
  refuser(
    {output: {...output, costs: output.neighbors as never}},
    /^h3-csr output.costs must be packed, uint32-aligned float32/
  );
  const short = createTransientView(graph, 'short', 'float32', 11);
  refuser({output: {...output, weights: short}}, /^h3-csr output.weights must have 12 rows/);
  refuser({output: {...output, costs: short}}, /^h3-csr output.costs must have 12 rows/);
  refuser(
    {output: {...output, costs: output.weights}},
    /^h3-csr output.costs must use a buffer distinct from output.weights/
  );
  const inputAlias = graph.createDataView(props.cells.buffer, {format: 'uint32', length: 5});
  refuser(
    {output: {...output, offsets: inputAlias}},
    /^h3-csr output.offsets must use a buffer distinct from cells/
  );
  for (const field of Object.keys(output.status) as (keyof GPUCellWeightsStatus)[]) {
    refuser(
      {output: {...output, status: {...output.status, [field]: output.offsets}}},
      new RegExp(`^h3-csr output\\.status\\.${field} must have 1 rows`)
    );
  }
  refuser(
    {
      output: {
        ...output,
        status: {
          ...output.status,
          candidateOverflow: output.status.overflow
        } as GPUCellWeightsStatus
      }
    },
    /^h3-csr output.status.candidateOverflow/
  );
});

it('captures shape and policy while sharing the CSR views with the network handoff', () => {
  const {graph, props} = createProps();
  props.radius = 2;
  props.includeSelf = true;
  props.normalization = 'row';
  const producer = new GPUCellWeights(props);
  const offsets = props.output.offsets;
  const complete = props.output.status.complete;
  props.radius = 0;
  props.includeSelf = false;
  props.output.offsets = props.output.neighbors;
  props.output.status.complete = props.output.status.overflow;
  expect(producer.outputWeights.offsets).toBe(offsets);
  expect(producer.outputWeights.status?.complete).toBe(complete);
  expect(producer.networkTopology.offsets).toBe(offsets);
  expect(producer.networkTopology.neighbors).toBe(producer.outputWeights.neighbors);
  expect(producer.networkTopology.weights).toBe(props.output.costs);
  expect(producer.networkTopology.status.complete).toBe(complete);
  expect(producer.outputWeights.information).toMatchObject({
    hasSelfWeights: true,
    transform: 'row'
  });

  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const matchSource = sources.get('h3-csr-match-rows') ?? '';
  expect(matchSource).toContain('const DISK_STRIDE: u32 = 19u');
  expect(matchSource).toContain('const INCLUDE_SELF: bool = true');
  expect(matchSource).toContain('lowerBoundSortedCells(0u, ROW_COUNT, key)');
  expect(sources.get('h3-csr-emit')).toContain('1.0 / f32(degree)');
});

it('keeps the radix route within its declared budget and uses the published gather', () => {
  const {graph, props} = createProps(513, 1);
  const producer = new GPUCellWeights(props);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.some(node => node.id.includes('radix'))).toBe(true);
  expect(
    nodes.some(
      node => node.workload?.operation === 'GPUGather' && node.id.startsWith('h3-csr-gather-keys')
    )
  ).toBe(true);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
});

it('refuses seven storage bindings before allocation and permits a retry with eight', () => {
  const {graph, props} = createProps();
  const producer = new GPUCellWeights(props);
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  const limits = graph.device.limits;
  try {
    Object.assign(limits, {maxStorageBuffersPerShaderStage: 7});
    expect(() => producer.getCommandNodes(graph)).toThrow(
      /^h3-csr device maxStorageBuffersPerShaderStage must be at least 8, received 7/
    );
    expect(allocate).not.toHaveBeenCalled();
    Object.assign(limits, {maxStorageBuffersPerShaderStage: 8});
    expect(producer.getCommandNodes(graph).length).toBeGreaterThan(0);
  } finally {
    Object.assign(limits, {maxStorageBuffersPerShaderStage: 8});
    allocate.mockRestore();
  }
});

it('requires reachability to publish the supplied topology certificate', () => {
  const {graph, props} = createProps();
  const producer = new GPUCellWeights(props);
  const costs = createTransientView(graph, 'route-costs', 'float32', 4);
  const startNodes = createTransientView(graph, 'route-starts', 'uint32', 1);
  const inputIncomplete = createTransientView(graph, 'route-input-incomplete', 'uint32', 1);
  const routeProps = {
    id: 'cell-route',
    topology: producer.networkTopology,
    startNodes,
    output: {costs}
  };
  expect(() => new GPUNetworkReachability(routeProps)).toThrow(
    /^cell-route output.status.inputIncomplete is required/
  );
  expect(
    () =>
      new GPUNetworkReachability({
        ...routeProps,
        topology: {
          ...routeProps.topology,
          status: {overflow: props.output.status.overflow} as never
        },
        output: {costs, status: {inputIncomplete}}
      })
  ).toThrow(/^cell-route topology.status.complete is required/);
  const reachability = new GPUNetworkReachability({
    ...routeProps,
    output: {costs, status: {inputIncomplete}}
  });
  expect(reachability.props.topology.status?.complete).toBe(props.output.status.complete);
  expect(reachability.props.output.status?.inputIncomplete).toBe(inputIncomplete);
});

it('matches hand-counted border adjacency, polygon Rook, and full-grid paths through missing cells', () => {
  const border = computeCellWeightsOracle(BORDER_CELLS, 8, {normalization: 'row'});
  expect(border).toEqual({
    offsets: [0, 1, 1, 3, 4],
    neighbors: [2, 0, 3, 2],
    weights: [1, 0.5, 0.5, 1],
    costs: [1, 1, 1, 1],
    status: {count: 4, requiredCount: 4, overflow: 0, invalidCount: 0, complete: 1}
  });
  for (const cells of [BORDER_CELLS, SHUFFLED_PENTAGON_DISK]) {
    const disk = computeCellWeightsOracle(cells, 40);
    expect(getPolygonRookRows(cells)).toEqual(
      cells.map((_, row) => disk.neighbors.slice(disk.offsets[row], disk.offsets[row + 1]))
    );
  }
  const full = computeCellWeightsOracle(SHUFFLED_PENTAGON_DISK, 40);
  expect(full.offsets[3] - full.offsets[2]).toBe(5);
  expect(full.offsets[2] - full.offsets[1]).toBe(0);
  expect(computeCellWeightsOracle(MISSING_BRIDGE_CELLS, 10).neighbors).toEqual([]);
  expect(computeCellWeightsOracle(MISSING_BRIDGE_CELLS, 10, {radius: 2}).neighbors).toEqual([2, 0]);
  expect(computeCellWeightsOracle(BORDER_CELLS, 10, {radius: 0}).neighbors).toEqual([]);
  const lowWordFixture = getLowWordFixture();
  expect(lowWordFixture).toHaveLength(6);
  expect(new Set(lowWordFixture.map(cell => BigInt(`0x${cell}`) >> 32n)).size).toBe(1);
  const radiusEight = computeCellWeightsOracle(RADIUS_BOUNDARY_CELLS, 6, {radius: 8});
  expect(radiusEight.offsets).toEqual([0, 1, 3, 4]);
  expect(radiusEight.neighbors).toEqual([1, 0, 2, 1]);
});

it('canonicalizes hexadecimal IDs and retains original duplicate rows', () => {
  const spellings = [PENTAGON_CELL, PENTAGON_CELL.toUpperCase()];
  expect(computeCellWeightsOracle(spellings, 2, {includeSelf: true})).toEqual({
    offsets: [0, 0, 0],
    neighbors: [],
    weights: [],
    costs: [],
    status: {count: 0, requiredCount: 0, overflow: 0, invalidCount: 2, complete: 0}
  });
  const radix = computeCellWeightsOracle(RADIX_FIRST_DUPLICATE_CELLS, 4, {
    duplicatePolicy: 'first'
  });
  expect(radix.neighbors).toEqual([1, 0]);
  expect(radix.offsets.slice(512)).toEqual([2, 2]);
});

it('has explicit expectations for duplicate policies, self slots and partial rows', () => {
  const cells = [PENTAGON_CELL, BORDER_CELLS[0], PENTAGON_CELL, '0'];
  expect(computeCellWeightsOracle(cells, 6)).toEqual({
    offsets: [0, 0, 0, 0, 0],
    neighbors: [],
    weights: [],
    costs: [],
    status: {count: 0, requiredCount: 0, overflow: 0, invalidCount: 3, complete: 0}
  });
  expect(
    computeCellWeightsOracle(cells, 3, {
      duplicatePolicy: 'first',
      includeSelf: true,
      normalization: 'row'
    })
  ).toEqual({
    offsets: [0, 2, 3, 3, 3],
    neighbors: [0, 1, 0],
    weights: [0.5, 0.5, 1],
    costs: [1, 1, 1],
    status: {count: 3, requiredCount: 4, overflow: 1, invalidCount: 2, complete: 0}
  });
});
