// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkTimeRoutingOperation} from '../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {GPUNetworkAudit} from '../../../src/gpu-network/network-audit/index';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/index';
import {
  prepareOvertureTransportationExtract,
  prepareOvertureTransportationRouting
} from '../../../src/gpu-network/transportation-extract/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  INTERIOR_CONNECTORS,
  INTERIOR_ROUTES,
  INTERIOR_SEGMENTS,
  ROUTES,
  fixtureProps
} from './overture-transportation-reference';

function runRestrictedRoute(
  device: Device,
  routing: ReturnType<typeof prepareOvertureTransportationRouting>,
  source: number,
  destination: number
) {
  return runOperationGraph(device, {
    inputs: {
      vertices: {format: routing.formats.stateVertices, values: routing.stateVertices},
      transitions: {format: routing.formats.transitions, values: routing.transitions},
      costs: {format: routing.formats.costs, values: routing.costs},
      endpoints: {
        format: 'uint32',
        values: new Uint32Array([routing.initialStates[source], destination])
      },
      departure: {format: 'float32', values: new Float32Array([0])}
    },
    operations: [
      new GPUNetworkTimeRoutingOperation({
        stateCount: routing.stateCount,
        transitionCount: routing.transitionCount,
        stateVertices: 'vertices',
        transitions: 'transitions',
        costs: 'costs',
        endpoints: 'endpoints',
        departure: 'departure',
        output: {
          arrivals: 'arrivals',
          predecessorTransitions: 'predecessors',
          summary: 'summary',
          status: {converged: 'converged', invalidCount: 'invalidCount'}
        }
      })
    ],
    outputs: ['arrivals', 'predecessors', 'summary', 'converged', 'invalidCount']
  });
}

it('routes a fixed Overture CSR on GPU without inventing a connection between co-located IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extract = prepareOvertureTransportationExtract(fixtureProps());
  const {offsets, neighbors, weights} = extract.topology;
  const nodeCount = extract.nodeIds.length;
  const graph = new GPUCommandGraph(device, {id: 'overture-csr'});
  const offsetBuffer = createInputBuffer(device, offsets);
  const neighborBuffer = createInputBuffer(device, neighbors);
  const weightBuffer = createInputBuffer(device, weights);
  const startNodes = Uint32Array.from(
    ROUTES,
    (route, lane) => lane * nodeCount + extract.nodeIds.indexOf(route.from)
  );
  const startsBuffer = createInputBuffer(device, startNodes);
  const costBuffer = createOutputBuffer(device, ROUTES.length * nodeCount);
  const convergenceBuffer = createOutputBuffer(device, 1);

  try {
    graph.add(
      new GPUNetworkReachability({
        topology: {
          offsets: importGraphBuffer(graph, 'offsets', offsetBuffer, 'uint32', offsets.length),
          neighbors: importGraphBuffer(
            graph,
            'neighbors',
            neighborBuffer,
            'uint32',
            neighbors.length
          ),
          weights: importGraphBuffer(graph, 'weights', weightBuffer, 'float32', weights.length)
        },
        startNodes: importGraphBuffer(graph, 'starts', startsBuffer, 'uint32', startNodes.length),
        laneCount: ROUTES.length,
        maximumIterations: 12,
        localIterations: 1,
        output: {
          costs: importGraphBuffer(
            graph,
            'out-costs',
            costBuffer,
            'float32',
            ROUTES.length * nodeCount
          ),
          status: {converged: importGraphBuffer(graph, 'converged', convergenceBuffer, 'uint32', 1)}
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readUint32(convergenceBuffer)).toEqual([1]);
      const costs = await readFloat32(costBuffer);
      ROUTES.forEach((route, lane) => {
        const actual = costs[lane * nodeCount + extract.nodeIds.indexOf(route.to)];
        if (route.unrestricted === Infinity) expect(actual).toBe(Infinity);
        else expect(Math.abs(actual - route.unrestricted)).toBeLessThan(0.0001);
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      offsetBuffer,
      neighborBuffer,
      weightBuffer,
      startsBuffer,
      costBuffer,
      convergenceBuffer
    ]) {
      buffer.destroy();
    }
  }
});

it('routes the same extract through GPU restriction states with turn-dependent parallel edge choice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extract = prepareOvertureTransportationExtract(fixtureProps());
  const routing = prepareOvertureTransportationRouting(extract);
  expect(routing.status.complete).toBe(1);
  for (const route of ROUTES) {
    const from = extract.nodeIds.indexOf(route.from);
    const to = extract.nodeIds.indexOf(route.to);
    const output = await runRestrictedRoute(device, routing, from, to);
    expect(Array.from(output['converged'])).toEqual([1]);
    expect(Array.from(output['invalidCount'])).toEqual([0]);
    const arrivalState = output['summary'][2];
    if (route.restricted === Infinity) {
      expect(arrivalState).toBe(0xffffffff);
      continue;
    }
    expect(routing.stateVertices[arrivalState]).toBe(to);
    expect(Math.abs(output['arrivals'][arrivalState] - route.restricted)).toBeLessThan(0.0001);
    const lastTransition = output['predecessors'][arrivalState];
    expect(extract.edges[routing.originalEdges[lastTransition]].segmentId).toBe(
      'terminal' in route ? route.terminal : undefined
    );
    if (route.from === 'A') {
      let state = arrivalState;
      const chosenSegments: string[] = [];
      for (
        let step = 0;
        step < routing.stateCount && state !== routing.initialStates[from];
        step++
      ) {
        const transition = output['predecessors'][state];
        chosenSegments.unshift(extract.edges[routing.originalEdges[transition]].segmentId);
        state = routing.transitions[2 * transition];
      }
      expect(state).toBe(routing.initialStates[from]);
      expect(chosenSegments).toEqual(
        route.to === 'D' ? ['parallel', 'via', 'via', 'exit'] : ['parallel', 'detour']
      );
    }
  }
});

it('routes both sides of the interior junction with the backward-only prohibition on GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extract = prepareOvertureTransportationExtract(
    fixtureProps(INTERIOR_SEGMENTS, INTERIOR_CONNECTORS)
  );
  const routing = prepareOvertureTransportationRouting(extract);
  for (const route of INTERIOR_ROUTES) {
    const from = extract.nodeIds.indexOf(route.from);
    const to = extract.nodeIds.indexOf(route.to);
    const output = await runRestrictedRoute(device, routing, from, to);
    expect(Array.from(output['converged'])).toEqual([1]);
    const terminal = output['summary'][2];
    expect(terminal).toBeLessThan(routing.stateCount);
    expect(routing.stateVertices[terminal]).toBe(to);
    expect(
      Math.abs(output['arrivals'][terminal] - route.restricted),
      route.from + ' → ' + route.to
    ).toBeLessThan(0.0001);
    const finalEdge = routing.originalEdges[output['predecessors'][terminal]];
    expect(extract.edges[finalEdge].segmentId).toBe(route.from === 'A' ? 'branch' : 'bypass');
  }
});

it('audits Overture pieces using the published physical-edge columns', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const {
    network: {nodeCount, edges},
    edgeDirections,
    edgeGroups
  } = prepareOvertureTransportationExtract(fixtureProps()).auditInput;
  const resources: {destroy(): void}[] = [];
  function upload<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, values);
    resources.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  }
  function allocate<Format extends GPUVectorFormat>(
    name: string,
    format: Format,
    length = 1,
    components = 1
  ) {
    const buffer = createOutputBuffer(device, length * components);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  try {
    const capacity = nodeCount + edges.fromNodes.length;
    const invalid = allocate('invalid-count', 'uint32');
    const complete = allocate('complete', 'uint32');
    const status = (name: string) => allocate(name, 'uint32').view;
    graph.add(
      new GPUNetworkAudit({
        network: {
          nodeCount,
          edges: {
            fromNodes: upload('from', 'uint32', edges.fromNodes),
            toNodes: upload('to', 'uint32', edges.toNodes),
            lengths: upload('lengths', 'float32', edges.lengths)
          }
        },
        edgeDirections: upload('directions', 'uint32', edgeDirections),
        edgeGroups: upload('groups', 'uint32', edgeGroups),
        output: {
          ids: allocate('ids', 'uint32', capacity).view,
          issueFlags: allocate('issues', 'uint32', capacity).view,
          relatedRows: allocate('related', 'uint32', capacity).view,
          degrees: allocate('degrees', 'uint32x3', capacity, 3).view,
          status: {
            count: status('count'),
            requiredCount: status('required-count'),
            overflow: status('overflow'),
            complete: complete.view,
            converged: status('converged'),
            iterationCount: status('iterations'),
            iterationLimitReached: status('iteration-limit'),
            invalidCount: invalid.view,
            inputIncomplete: status('input-incomplete')
          }
        }
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    submitGraph(device, compiled);
    expect(await readUint32(invalid.buffer)).toEqual([0]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
});
