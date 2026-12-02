// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUAlternativeRoutes,
  type GPUAlternativeRoutesProps
} from '../../../src/gpu-network/alternative-routes/gpu-alternative-routes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('lowers direct alternative routes with the constructed route count and bindings', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const uintView = (name: string, length: number) =>
      createTransientView(graph, name, 'uint32', length);
    const floatView = (name: string, length: number) =>
      createTransientView(graph, name, 'float32', length);
    const neighbors = uintView('neighbors', 2);
    const sources = uintView('sources', 1);
    const costs = floatView('costs', 1);
    const topology = {
      offsets: uintView('offsets', 3),
      neighbors,
      weights: floatView('weights', 2)
    };
    const output = {
      vertices: uintView('vertices', 2),
      edges: uintView('edges', 2),
      lengths: uintView('lengths', 1),
      costs,
      counts: uintView('counts', 1),
      complete: uintView('complete', 1)
    };
    const props = Object.create({
      topology,
      sources,
      targets: uintView('targets', 1),
      routeCount: 1,
      maximumFrontierSize: 4,
      output
    } satisfies GPUAlternativeRoutesProps) as GPUAlternativeRoutesProps;
    const contributor = new GPUAlternativeRoutes(props);
    props.routeCount = 2;
    props.sources = uintView('replacement-sources', 1);
    topology.neighbors = uintView('replacement-neighbors', 2);
    output.costs = floatView('replacement-costs', 2);

    expect(contributor.getCommandNodes(graph)).toHaveLength(3);
    const queries = getWGSLKernelNodeRecord(graph, 'alternative-routes-queries');
    const search = getWGSLKernelNodeRecord(graph, 'alternative-routes-search');
    const publish = getWGSLKernelNodeRecord(graph, 'alternative-routes-publish');
    expect(queries?.bindings.find(binding => binding.name === 'sources')?.view).toBe(sources);
    expect(search?.bindings.find(binding => binding.name === 'neighbors')?.view).toBe(neighbors);
    expect(publish?.bindings.find(binding => binding.name === 'costs')?.view).toBe(costs);
    expect(publish?.source).toContain('const ROUTE_COUNT: u32 = 1u');
  } finally {
    device.destroy();
  }
});
