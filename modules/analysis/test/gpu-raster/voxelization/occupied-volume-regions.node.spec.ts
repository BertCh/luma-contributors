// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUVolumeVoxelization,
  type GPUOccupiedVolumeRegionsOutput
} from '../../../src/raster-analysis/voxelization/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('validates and snapshots the optional region ports and bounds the delegated passes', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const words = (id: string, length = 1) => createTransientView(graph, id, 'uint32', length);
    const density = words('density', 8);
    const regions: GPUOccupiedVolumeRegionsOutput = {
      labels: words('labels', 8),
      validity: words('validity', 8),
      voxelCounts: words('counts', 4),
      minimumCoordinates: createTransientView(graph, 'minimum', 'uint32x3', 4),
      maximumCoordinates: createTransientView(graph, 'maximum', 'uint32x3', 4),
      status: {converged: words('converged'), overflow: words('overflow')},
      maximumIterations: 2
    };
    const grid = {
      dimensions: [2, 2, 2] as const,
      parameters: createTransientView(graph, 'placement', 'float32', 4)
    };
    const positions = createTransientView(graph, 'points', 'float32x3', 2);
    const output = {
      occupancy: words('occupancy'),
      density,
      status: {
        invalidCount: words('invalid'),
        candidateOverflow: words('candidate'),
        complete: words('complete')
      }
    };
    const declare = (requested?: GPUOccupiedVolumeRegionsOutput) =>
      new GPUVolumeVoxelization({
        grid,
        input: {kind: 'points', positions},
        output: {...output, regions: requested}
      });
    expect(() => declare({...regions, labels: density})).toThrow(/share buffers/);
    expect(() => declare({...regions, validity: regions.labels})).toThrow(/separate buffer/);
    expect(() => declare({...regions, maximumIterations: 65})).toThrow(/regions.maximumIterations/);
    expect(() => declare({...regions, connectivity: 7 as 6})).toThrow(/regions.connectivity/);
    expect(() => declare({...regions, validity: words('short', 7)})).toThrow(/regions.validity/);
    expect(() => declare({...regions, voxelCounts: words('different-count', 2)})).toThrow(
      /regions.minimumCoordinates/
    );
    expect(() =>
      declare({
        ...regions,
        status: {...regions.status, overflow: output.status.complete}
      })
    ).toThrow(/share buffers/);
    const contributor = declare(regions);
    regions.status.overflow = output.status.complete;
    regions.maximumIterations = 64;
    regions.labels = density;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('regions-labels-hook'))).toHaveLength(2);
    expect(nodes.at(-1)?.id).toContain('regions-measure-finalize');
    expect(declare().estimatedCommandNodeCount).toBe(7);
  } finally {
    graph.destroy();
    device.destroy();
  }
});
