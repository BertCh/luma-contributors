// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {GPUKernelFlowSmoothing} from '../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {GPUMapMatchedEdgeVolumes} from '../../src/gpu-network/flow-aggregation/gpu-map-matched-edge-volumes';
import {GPUKShortestPaths} from '../../src/gpu-network/k-shortest-paths/gpu-k-shortest-paths';
import {GPUNetworkAnalyticsColumns} from '../../src/gpu-network/network-analysis/gpu-network-analytics-columns';
import {createCentralityContinuationGraphs} from '../../src/gpu-network/network-centrality/network-centrality-continuation';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {createOracleContext} from './adjacency-matrix/network-output-oracle-test-utils';
import {setupKShortestPaths} from './k-shortest-paths/k-shortest-paths-test-utils';

function checkStatusFields<Status extends object>(
  fields: Status,
  supportedField: keyof Status & string,
  unsupportedField: string,
  extraView: GraphDataView<'uint32'>,
  path: string,
  construct: (status: Status) => void
) {
  const {[supportedField]: view, ...otherFields} = fields;
  const readSupported = vi.fn(() => view);
  const readUnsupported = vi.fn(() => extraView);
  class SupportedStatus {
    get [supportedField]() {
      return readSupported();
    }
  }
  class UnsupportedStatus extends SupportedStatus {}
  Object.defineProperty(UnsupportedStatus.prototype, unsupportedField, {get: readUnsupported});

  const extra = {[unsupportedField]: extraView};
  const message = `${path}.${unsupportedField} has no writer; supported fields:`;
  for (const status of [
    {...fields, ...extra},
    Object.assign(Object.create(extra), fields),
    Object.defineProperty({...fields}, unsupportedField, {value: extraView})
  ]) {
    expect(() => construct(status)).toThrow(message);
  }
  expect(readUnsupported).not.toHaveBeenCalled();
  expect(readSupported).not.toHaveBeenCalled();

  construct(Object.assign(new SupportedStatus(), otherFields) as Status);
  expect(readSupported).toHaveBeenCalledTimes(1);
  // Lead rule of 2026-12-02 (round 5): an unsupported accessor is ignored without being read, as
  // at bed78b077; getter-installed destinations are the roadmap row "Accessor-mutating callers".
  construct(Object.assign(new UnsupportedStatus(), otherFields) as Status);
  expect(readUnsupported).not.toHaveBeenCalled();
  expect(readSupported).toHaveBeenCalledTimes(2);
  construct(Object.assign(Object.create(null), fields));
  construct(Object.assign(runInNewContext('({})'), fields));
  construct({...fields, [unsupportedField]: undefined});
  construct(Object.assign(Object.create({[unsupportedField]: undefined}), fields));
}

it('validates GPUKShortestPaths output.status before capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const {graph, props} = setupKShortestPaths({
      device,
      routeCount: 1,
      queryCount: 1,
      nodeCount: 2,
      maximumPathLength: 2,
      maximumIterations: 1,
      candidateCapacity: 1
    });
    checkStatusFields(
      props.output.status,
      'converged',
      'complete',
      createTransientView(graph, 'complete', 'uint32', 1),
      'k-shortest-paths output.status',
      status => {
        const contributor = new GPUKShortestPaths({...props, output: {...props.output, status}});
        expect(contributor.props.output.status.converged).toBe(props.output.status.converged);
      }
    );
  } finally {
    device.destroy();
  }
});

it('validates GPUNetworkAnalyticsColumns components.status before capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
    const topology = {offsets: view('offsets', 3), neighbors: view('neighbors', 2)};
    const reverseTopology = {
      offsets: view('reverse-offsets', 3),
      neighbors: view('reverse-neighbors', 2)
    };
    const labels = view('labels', 2);
    const converged = view('converged');
    checkStatusFields(
      {converged},
      'converged',
      'complete',
      view('complete'),
      'network-analytics-columns components.status',
      status => {
        const contributor = new GPUNetworkAnalyticsColumns({
          topology,
          reverseTopology,
          components: {output: labels, maximumIterations: 1, status}
        });
        expect(contributor.props.components?.status?.converged).toBe(converged);
      }
    );
  } finally {
    device.destroy();
  }
});

it('validates continuation output.status before building the schedule', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  try {
    const {graph, input, output} = context;
    const topology = {
      offsets: input('offsets', 'uint32', [0, 1, 1]),
      neighbors: input('neighbors', 'uint32', [1]),
      weights: input('weights', 'float32', [1])
    };
    const pivotNodes = input('pivots', 'uint32', [0]);
    const closeness = output('closeness', 'float32');
    const converged = output('converged', 'uint32');
    checkStatusFields(
      {converged},
      'converged',
      'complete',
      output('complete', 'uint32'),
      'network-centrality-continuation output.status',
      status => {
        createCentralityContinuationGraphs(graph, {
          topology,
          pivotNodes,
          roundsPerStep: 1,
          output: {closeness, status}
        }).destroy();
      }
    );
  } finally {
    context.destroy();
    device.destroy();
  }
});

it('validates GPUKernelFlowSmoothing output.status before capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const props = {
      positions: createTransientView(graph, 'positions', 'float32x2', 1),
      locationWeights: createTransientView(graph, 'location-weights', 'float32', 1),
      flows: {kind: 'matrix' as const, matrix: createTransientView(graph, 'matrix', 'float32', 1)},
      parameters: createTransientView(graph, 'parameters', 'float32', 4)
    };
    const smoothed = createTransientView(graph, 'smoothed', 'float32', 1);
    checkStatusFields(
      {complete},
      'complete',
      'overflow',
      createTransientView(graph, 'overflow', 'uint32', 1),
      'kernel-flow-smoothing output.status',
      status => {
        const contributor = new GPUKernelFlowSmoothing({...props, output: {smoothed, status}});
        expect(contributor.props.output.status?.complete).toBe(complete);
      }
    );
  } finally {
    device.destroy();
  }
});

it('validates traversal, volume, and transition status before GPUMapMatchedEdgeVolumes captures them', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
    const complete = view('complete');
    const traversedEdges = {
      edges: view('edges', 2),
      counts: view('counts'),
      status: {candidateOverflow: view('traversal-loss')}
    };
    const transitions = {
      ids: view('ids'),
      status: {
        count: view('transition-count'),
        overflow: view('transition-overflow'),
        candidateOverflow: view('transition-loss')
      }
    };
    const output = {
      edgeVolumes: view('volumes', 2),
      status: {candidateOverflow: view('volume-loss')},
      transitions
    };
    const props = {
      traversedEdges,
      trackCount: 1,
      traversedEdgeCapacity: 2,
      edgeCount: 2,
      transitionPairCapacity: 4,
      output
    };
    checkStatusFields(
      traversedEdges.status,
      'candidateOverflow',
      'complete',
      complete,
      'map-matched-edge-volumes traversedEdges.status',
      status => {
        const contributor = new GPUMapMatchedEdgeVolumes({
          ...props,
          traversedEdges: {...traversedEdges, status}
        });
        expect(contributor.props.traversedEdges.status?.candidateOverflow).toBe(
          traversedEdges.status.candidateOverflow
        );
      }
    );
    checkStatusFields(
      output.status,
      'candidateOverflow',
      'complete',
      complete,
      'map-matched-edge-volumes output.status',
      status => {
        const contributor = new GPUMapMatchedEdgeVolumes({...props, output: {...output, status}});
        expect(contributor.props.output.status.candidateOverflow).toBe(
          output.status.candidateOverflow
        );
      }
    );
    checkStatusFields(
      transitions.status,
      'candidateOverflow',
      'complete',
      complete,
      'map-matched-edge-volumes output.transitions.status',
      status => {
        const contributor = new GPUMapMatchedEdgeVolumes({
          ...props,
          output: {...output, transitions: {...transitions, status}}
        });
        expect(contributor.props.output.transitions?.status.candidateOverflow).toBe(
          transitions.status.candidateOverflow
        );
      }
    );
  } finally {
    device.destroy();
  }
});
