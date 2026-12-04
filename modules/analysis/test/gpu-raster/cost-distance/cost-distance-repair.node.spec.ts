// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPUCostDistanceRepair} from '../../../src/raster-analysis/cost-distance/cost-distance-repair-parameters';
import {computeCostDistanceOnCPU} from '../../../src/raster-analysis/cost-distance/cpu-cost-distance-operation';
import {
  getGPUCostDistanceParameterValues,
  GPUCostDistance,
  type GPUCostDistanceOutput,
  type GPUCostDistanceProps
} from '../../../src/raster-analysis/cost-distance/gpu-cost-distance';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createLegacyPredecessorFixtures,
  createRepairFixtures,
  solveRepairSurface
} from './cost-distance-repair-reference';

const CELL_COUNT = 35;

function createProps(graph: GPUCommandGraph) {
  return {
    id: 'repair-test',
    grid: makeGPURasterMetadata({width: 35, height: 1}),
    friction: {
      id: 'friction',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'friction', 'float32', CELL_COUNT)
      }
    },
    parameters: createTransientView(graph, 'settings', 'float32', 8),
    sources: createTransientView(graph, 'sources', 'uint32', 1),
    maximumIterations: 8,
    repair: {
      previousCosts: createTransientView(graph, 'previous-costs', 'float32', CELL_COUNT),
      previousConverged: createTransientView(graph, 'previous-converged', 'uint32', 1),
      editBounds: createTransientView(graph, 'edit-bounds', 'uint32', 4)
    },
    output: {
      costs: createTransientView(graph, 'costs', 'float32', CELL_COUNT),
      backLinks: createTransientView(graph, 'back-links', 'uint32', CELL_COUNT),
      status: {converged: createTransientView(graph, 'converged', 'uint32', 1)}
    }
  } satisfies GPUCostDistanceProps;
}

it('derives gate, detour, and disconnected plateau answers independently of repair', () => {
  const [gate, corridor, increase, plateau] = createRepairFixtures();
  const oldGate = solveRepairSurface(gate.before);
  const openGate = solveRepairSurface(gate.after);
  expect(oldGate.costs.slice(15, 18)).toEqual([45, Infinity, Infinity]);
  expect(openGate.costs).toEqual(Array.from({length: 35}, (_, cell) => 3 * cell));
  expect(openGate.backLinks).toEqual([0, ...new Array<number>(34).fill(16)]);

  const blocked = solveRepairSurface(corridor.after);
  expect(solveRepairSurface(corridor.before).costs[9]).toBe(12);
  expect(blocked.costs[7]).toBe(Infinity);
  expect(blocked.costs[9]).toBe(16);
  // SW, W and NW all attain 16. SW has the smallest of their direction codes.
  expect(blocked.backLinks[9]).toBe(8);
  const raised = solveRepairSurface(increase.after);
  expect(raised.costs[7]).toBe(30);
  expect(raised.costs[9]).toBe(16);
  expect(raised.backLinks[9]).toBe(8);

  expect(solveRepairSurface(plateau.before).costs).toEqual(new Array<number>(7).fill(0));
  expect(solveRepairSurface(plateau.after)).toEqual({
    costs: [0, 0, 0, Infinity, Infinity, Infinity, Infinity],
    backLinks: [0, 16, 16, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff]
  });

  const multiCell = createRepairFixtures().find(fixture => fixture.bounds[2] === 2)!;
  expect(solveRepairSurface(multiCell.before).costs.slice(14, 18)).toEqual([60, 57, 54, 51]);
  expect(solveRepairSurface(multiCell.after).costs.slice(14, 18)).toEqual([78, 72, 60, 51]);
});

for (const {name, after, seedCosts} of createLegacyPredecessorFixtures()) {
  it(`retains the legacy CPU west back-link for ${name}`, () => {
    // Exact paths keep both seed roots. The published tie tolerance also accepts the west move.
    expect(solveRepairSurface(after)).toEqual({costs: seedCosts, backLinks: [0, 0]});
    const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: 1});
    const cpu = computeCostDistanceOnCPU(
      {
        friction: {id: 'friction', format: 'float32', values: after.friction},
        parameters: getGPUCostDistanceParameterValues({}, grid),
        sources: Uint32Array.of(0, 1),
        sourceCosts: Float32Array.from(seedCosts)
      },
      {grid}
    );
    expect(Array.from(cpu.costs)).toEqual(seedCosts);
    expect(Array.from(cpu.backLinks)).toEqual([0, 16]);
  });
}

it('captures declared getters and rejects a writable status without a writer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const {costs, backLinks, status} = props.output;
    const inheritedOutput: GPUCostDistanceOutput = Object.assign(
      Object.create({
        get backLinks() {
          return backLinks;
        }
      }),
      {
        costs,
        status: Object.create({
          get converged() {
            return status.converged;
          }
        })
      }
    );
    const ordinary = new GPUCostDistance(
      Object.assign(Object.create(props), {repair: undefined, output: inheritedOutput})
    );
    expect(ordinary.props.sources).toBe(props.sources);
    expect(ordinary.props.output.backLinks).toBe(backLinks);
    expect(ordinary.props.output.status?.converged).toBe(status.converged);
    expect(ordinary.getCommandNodes(graph).map(node => node.id)).toContain(
      'repair-test-back-links'
    );

    const unsupportedStatus = {complete: status.converged, converged: status.converged};
    for (const repair of [undefined, props.repair]) {
      expect(
        () => new GPUCostDistance({...props, repair, output: {costs, status: unsupportedStatus}})
      ).toThrow(/^repair-test output\.status\.complete has no writer.*converged/);
    }
  } finally {
    device.destroy();
  }
});

it('refuses malformed repair views, unsafe storage, and simultaneous continuation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const create = (repair: Partial<GPUCostDistanceRepair>) =>
      new GPUCostDistance({...props, repair: {...props.repair, ...repair}});
    expect(() => create({previousCosts: undefined})).toThrow(
      /^repair-test repair\.previousCosts must be one packed view/
    );
    expect(() => create({previousCosts: props.repair.editBounds as never})).toThrow(
      /^repair-test repair\.previousCosts must be packed/
    );
    expect(() => create({previousCosts: props.parameters})).toThrow(
      /^repair-test repair\.previousCosts must have 35 rows/
    );
    expect(() => create({previousConverged: props.parameters as never})).toThrow(
      /^repair-test repair\.previousConverged must be packed/
    );
    expect(() => create({previousConverged: props.repair.editBounds})).toThrow(
      /^repair-test repair\.previousConverged must have 1 rows/
    );
    expect(() => create({editBounds: props.parameters as never})).toThrow(
      /^repair-test repair\.editBounds must be packed/
    );
    expect(() => create({editBounds: props.repair.previousConverged})).toThrow(
      /^repair-test repair\.editBounds must have 4 rows/
    );
    expect(() => create({previousCosts: props.output.costs})).toThrow(
      /^repair-test repair\.previousCosts must use a separate buffer from output\.costs/
    );
    const costBuffer = props.output.costs.buffer;
    const sharedBounds = graph.createDataView(costBuffer, {format: 'uint32', length: 4});
    const sharedCertificate = graph.createDataView(costBuffer, {format: 'uint32', length: 1});
    expect(() => create({editBounds: sharedBounds})).toThrow(
      /^repair-test repair\.editBounds must use a separate buffer from output\.costs/
    );
    expect(() => create({previousConverged: sharedCertificate})).toThrow(
      /^repair-test repair\.previousConverged must use a separate buffer from output\.costs/
    );
    expect(() => create({previousConverged: props.output.status.converged})).toThrow(
      /^repair-test output\.status\.converged .* logical byte ranges must not overlap/
    );
    expect(
      () =>
        new GPUCostDistance({
          ...props,
          continuation: {state: props.repair.editBounds, values: props.repair.previousCosts}
        })
    ).toThrow(/^repair-test repair requires continuation to be absent/);
  } finally {
    device.destroy();
  }
});

it('snapshots repair bindings and emits bounded invalidation ahead of ordinary relaxation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const originalBounds = props.repair.editBounds;
    const originalStatus = props.output.status.converged;
    const repair = new GPUCostDistance(props);
    props.repair.editBounds = props.repair.previousConverged;
    props.output.status.converged = props.repair.previousConverged;
    props.grid.width = 1;
    expect(repair.props.repair?.editBounds).toBe(originalBounds);
    expect(repair.props.output.status?.converged).toBe(originalStatus);
    const nodes = repair.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(repair.estimatedCommandNodeCount);
    const ids = nodes.map(node => node.id);
    const expectedOrder = [
      'repair-test-invalidate-seed',
      'repair-test-invalidate-relax-gate-0',
      'repair-test-invalidate-relax-7',
      'repair-test-invalidate-relax-gate-4',
      'repair-test-initialize',
      'repair-test-relax-0',
      'repair-test-relax-7',
      'repair-test-tie-prepare',
      'repair-test-tie-roots',
      'repair-test-back-links'
    ];
    let previousPosition = -1;
    for (const id of expectedOrder) {
      const position = ids.indexOf(id);
      expect(position, id).toBeGreaterThanOrEqual(0);
      expect(position, id).toBeGreaterThan(previousPosition);
      previousPosition = position;
    }
    const rounds = nodes.filter(node => /^repair-test-invalidate-relax-\d+$/.test(node.id));
    expect(rounds).toHaveLength(8);
    for (const node of rounds) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const sources = getParsedKernelSources(nodes);
    expect(sources.getConfigurations('repair-test-initialize')[0].source).toContain(
      'vec2<u32>(35u, 1u)'
    );
    expect(sources.getConfigurations('repair-test-invalidate-relax-0')[0].source).toContain(
      'neighbor <= center'
    );

    const coldGraph = new GPUCommandGraph(device);
    const cold = new GPUCostDistance({...createProps(coldGraph), repair: undefined});
    const coldNodes = cold.getCommandNodes(coldGraph);
    expect(coldNodes.some(node => node.id.includes('invalidate'))).toBe(false);
    expect(
      getParsedKernelSources(coldNodes).getConfigurations('repair-test-initialize')[0].source
    ).toContain('costs[costsOffset + index] = 0x7f800000u;');
  } finally {
    device.destroy();
  }
});
