// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUKShortestPaths,
  type GPUKShortestPathsOutput
} from '../../../src/gpu-network/k-shortest-paths/gpu-k-shortest-paths';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {setupKShortestPaths} from './k-shortest-paths-test-utils';

it('uses the constructed Yen schedule and direct output bindings after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const options = {
      device,
      routeCount: 1,
      queryCount: 1,
      nodeCount: 2,
      maximumIterations: 1,
      maximumPathLength: 2,
      candidateCapacity: 1
    };
    const baseline = setupKShortestPaths(options);
    const expectedNodeCount = baseline.contributor.getCommandNodes(baseline.graph).length;
    const {graph, props} = setupKShortestPaths(options);
    recordWGSLKernelNodes(graph);
    const status = Object.create(props.output.status) as GPUKShortestPathsOutput['status'];
    const output = Object.create({...props.output, status}) as GPUKShortestPathsOutput;
    const routeProps = {...props, output};
    const {costs} = output;
    const {converged} = status;
    const {offsets} = props.topology;
    const {targets} = props;
    const contributor = new GPUKShortestPaths(routeProps);
    routeProps.routeCount = 2;
    routeProps.targets = createTransientView(graph, 'replacement-targets', 'uint32', 1);
    props.topology.offsets = createTransientView(graph, 'replacement-offsets', 'uint32', 3);
    output.costs = createTransientView(graph, 'replacement-costs', 'float32', 2);
    status.converged = createTransientView(graph, 'replacement-converged', 'uint32', 1);

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(expectedNodeCount);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.endsWith('-starts')).map(node => node.id)).toEqual([
      'k-shortest-paths-0-starts'
    ]);
    const initialize = getWGSLKernelNodeRecord(graph, 'k-shortest-paths-initialize');
    const expandOffsets = getWGSLKernelNodeRecord(graph, 'k-shortest-paths-offsets');
    const metadata = getWGSLKernelNodeRecord(graph, 'k-shortest-paths-metadata');
    const publishStatus = getWGSLKernelNodeRecord(graph, 'k-shortest-paths-status');
    expect(initialize?.bindings.find(binding => binding.name === 'targets')?.view).toBe(targets);
    expect(expandOffsets?.bindings.find(binding => binding.name === 'offsets')?.view).toBe(offsets);
    expect(metadata?.bindings.find(binding => binding.name === 'costs')?.view).toBe(costs);
    expect(publishStatus?.bindings.find(binding => binding.name === 'converged')?.view).toBe(
      converged
    );
  } finally {
    device.destroy();
  }
});
