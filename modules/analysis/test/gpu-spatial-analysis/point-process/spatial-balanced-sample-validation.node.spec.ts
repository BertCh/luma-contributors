// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/api';
import {GPUSpatialBalancedSample} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([
  1, 256, 257
])('selects from the upstream permutation without rank scratch (%i rows)', rows => {
  const device = createNullWebGPUDevice();
  try {
    for (const route of ['direct', 'strata', 'tickets', 'weighted-strata'] as const) {
      const graph = new GPUCommandGraph(device);
      const allocations = vi.spyOn(graph, 'createTransientBuffer');
      const hasStrata = route === 'strata' || route === 'weighted-strata';
      const hasTickets = route === 'tickets' || route === 'weighted-strata';
      const nodes = new GPUSpatialBalancedSample({
        id: 'sample',
        positions: createTransientView(graph, 'positions', 'float32x2', rows),
        frameIds: createTransientView(graph, 'frame-ids', 'uint32', rows),
        strata: hasStrata ? createTransientView(graph, 'strata', 'uint32', rows) : undefined,
        inclusionTickets: hasTickets
          ? createTransientView(graph, 'tickets', 'uint32', rows)
          : undefined,
        allocations: [{stratumId: 0, sampleCount: 1}],
        bounds: [0, 0, 1, 1],
        seed: 1,
        output: {
          frameIds: createTransientView(graph, 'selected', 'uint32', 1),
          status: createTransientView(graph, 'status', 'uint32', 2),
          inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 1),
          designWeights: createTransientView(graph, 'weights', 'float32', 1)
        }
      }).getCommandNodes(graph);
      const ids = nodes.map(node => node.id);
      const resources = allocations.mock.calls.map(([descriptor]) => descriptor.id);
      for (const suffix of ['ranks', 'sorted-ranks', 'ticket-values', 'segment-flags']) {
        expect(resources).not.toContain(`sample-${suffix}`);
      }
      allocations.mockRestore();
      expect(ids).toContain('sample-row-indices');
      expect(ids.some(id => id.startsWith('sample-order-pass-0-sort'))).toBe(true);
      expect(ids.some(id => id.startsWith('sample-order-pass-0-gather'))).toBe(false);
      expect(ids.some(id => id.startsWith('sample-order-pass-1-gather'))).toBe(hasStrata);
      expect(ids).not.toContain('sample-sorted-tickets');
      expect(ids.some(id => id.startsWith('sample-rank'))).toBe(false);
      expect(nodes.find(node => node.id === 'sample-select-0')?.workload).toMatchObject({
        operation: 'GPUSpatialBalancedSample',
        variant: 'circular-systematic',
        maximumInvocationCount: 1,
        readByteLength: rows * 4 * (2 + Number(hasStrata) + Number(hasTickets))
      });
    }
  } finally {
    device.destroy();
  }
});

it('rejects aliasing between sampling status and later-published frame IDs', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const shared = createTransientView(graph, 'shared-output', 'uint32', 2);
  expect(
    () =>
      new GPUSpatialBalancedSample({
        positions: createTransientView(graph, 'positions', 'float32x2', 4),
        frameIds: createTransientView(graph, 'frame-ids', 'uint32', 4),
        allocations: [{stratumId: 0, sampleCount: 2}],
        bounds: [0, 0, 1, 1],
        seed: 1,
        output: {
          frameIds: shared,
          status: shared,
          inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 2),
          designWeights: createTransientView(graph, 'weights', 'float32', 2)
        }
      })
  ).toThrow();
});

it('DEF-14 balanced sampling accepts resident-only seed and keeps its source explicit', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = {
    positions: createTransientView(graph, 'resident-positions', 'float32x2', 2),
    frameIds: createTransientView(graph, 'resident-frame', 'uint32', 2),
    allocations: [{stratumId: 0, sampleCount: 1}],
    bounds: [0, 0, 1, 1] as const,
    parameters: createTransientView(graph, 'resident-parameters', 'uint32', 2),
    output: {
      frameIds: createTransientView(graph, 'resident-result', 'uint32', 1),
      inclusionProbabilities: createTransientView(graph, 'resident-probability', 'float32', 1),
      designWeights: createTransientView(graph, 'resident-weight', 'float32', 1),
      status: createTransientView(graph, 'resident-status', 'uint32', 2)
    }
  };
  for (const seed of [undefined, 3, 9]) {
    const sample = new GPUSpatialBalancedSample({
      ...props,
      seed,
      id: `resident-seed-${seed ?? 'view'}`
    });
    expect(() => sample.getCommandNodes(graph)).not.toThrow();
    expect(sample.provenance.effectiveSeedSource).toBe('resident-parameters');
    expect([...sample.getReplayParameters(Uint32Array.of(17, 0))]).toEqual([17, 0]);
    expect(() => sample.getReplayParameters()).toThrow(/parameters/);
  }
  expect(() => new GPUSpatialBalancedSample({...props, parameters: undefined})).toThrow(/seed/);
});
