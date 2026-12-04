// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '../../../src/analysis-core/ensemble-fold/ensemble-fold-parameters';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPULinkClosureCriticality,
  type GPULinkClosureCriticalityProps
} from '../../../src/gpu-network/link-criticality/index';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {createOutputBuffer, readFloat32} from '../../utils/gpu-contributor-test-utils';
import fixture from './link-closure-fixture.json';
import type {LinkClosureNetwork} from './link-closure-reference';

export const ADDITIONAL_LINK_CLOSURE_CASES = fixture.additionalCases.map(network => ({
  ...network,
  edges: network.edges.map(edge => edge.map(Number))
}));

export const ROUNDING_NETWORK: LinkClosureNetwork = {
  nodeCount: 6,
  edges: [
    [0, 1, 1],
    [1, 2, 2 ** -24],
    [2, 3, 2 ** -24],
    [4, 5, 1]
  ],
  origins: [0],
  destinations: [3],
  demand: [1]
};

export function createLinkClosureFixture(
  device: Device,
  network: LinkClosureNetwork = fixture,
  candidateEdges = fixture.closures.map(({edgeRow}) => edgeRow)
) {
  const owned: Buffer[] = [];
  const allocate = (length = 1) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return buffer;
  };
  const upload = (values: Uint32Array | Float32Array) => {
    const buffer = allocate(values.length);
    buffer.write(values);
    return buffer;
  };
  const destroy = () => {
    for (const buffer of owned.splice(0).reverse()) buffer.destroy();
  };

  try {
    const offsets = new Uint32Array(network.nodeCount + 1);
    for (const [source] of network.edges) offsets[source + 1]++;
    for (let node = 0; node < network.nodeCount; node++) offsets[node + 1] += offsets[node];
    const pairCount = network.origins.length * network.destinations.length;
    const originalWeights = Float32Array.from(network.edges, edge => edge[2]);
    // The fixture's edge rows are already grouped by CSR source, preserving the checked identities.
    const topology = {
      nodeCount: network.nodeCount,
      edgeCount: network.edges.length,
      offsets: upload(offsets),
      neighbors: upload(Uint32Array.from(network.edges, edge => edge[1])),
      weights: upload(originalWeights)
    };
    const candidates = candidateEdges.map(edgeRow => ({
      edgeRow: upload(Uint32Array.of(edgeRow)),
      output: {
        costs: allocate(pairCount),
        reachableDemandDelta: upload(Float32Array.of(-99, -99)),
        finiteCostDelta: upload(Float32Array.of(-99, -99)),
        newlyDisconnectedPairs: upload(Uint32Array.of(99, 99)),
        status: {
          complete: allocate(),
          inputIncomplete: allocate(),
          converged: allocate(),
          iterationLimitReached: allocate(),
          invalidCount: allocate()
        }
      }
    }));
    const configuration = {
      cellCount: 1,
      maximumIterations: candidates.length,
      binCount: 8,
      thresholdCount: 0
    };
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    const props = {
      device,
      seed: upload(Uint32Array.of(0)),
      topology,
      originCount: network.origins.length,
      targetCount: network.destinations.length,
      origins: upload(Uint32Array.from(network.origins)),
      destinations: upload(Uint32Array.from(network.destinations)),
      demand: upload(Float32Array.from(network.demand)),
      baseline: {costs: allocate(pairCount), complete: allocate()},
      candidates,
      maximumIterations: 8,
      localIterations: 1,
      fold: {
        binCount: configuration.binCount,
        thresholdCount: configuration.thresholdCount,
        parameters: upload(
          getGPUEnsembleFoldParameterValues(configuration, {
            histogramRange: [-8, 16],
            momentUnitExponent: 0
          })
        ),
        state: {
          moments: allocate(lengths.moments),
          histogram: allocate(lengths.histogram),
          control: allocate(lengths.control),
          parameters: allocate(lengths.parameters)
        }
      },
      summary: {
        validCount: allocate(),
        validity: allocate(),
        minimum: allocate(),
        maximum: allocate(),
        mean: allocate(),
        variance: allocate(),
        standardDeviation: allocate(),
        status: {
          iterationCount: allocate(),
          iterationLimitReached: allocate(),
          complete: allocate(),
          approximation: allocate()
        }
      }
    } satisfies GPULinkClosureCriticalityProps;

    async function submitBaseline(): Promise<number[]> {
      // Match the scenario's passability rules and route on the same device. Each relaxation
      // rounds there before the next edge is visited, including on the precision-boundary case.
      const weights = upload(
        Float32Array.from(originalWeights, weight =>
          Number.isFinite(weight) && weight >= 0 && weight <= 2 ** 80 ? Math.abs(weight) : -1
        )
      );
      const graph = new GPUCommandGraph(device, {id: 'link-closure-baseline'});
      graph.add(
        new GPUNetworkCostMatrix({
          id: 'baseline-routing',
          topology: {
            offsets: importGraphBuffer(graph, 'offsets', topology.offsets, 'uint32'),
            neighbors: importGraphBuffer(graph, 'neighbors', topology.neighbors, 'uint32'),
            weights: importGraphBuffer(graph, 'weights', weights, 'float32')
          },
          startNodes: importGraphBuffer(graph, 'origins', props.origins, 'uint32'),
          targetNodes: importGraphBuffer(graph, 'destinations', props.destinations, 'uint32'),
          laneCount: props.originCount,
          maximumIterations: props.maximumIterations,
          localIterations: props.localIterations,
          output: {
            costs: importGraphBuffer(graph, 'baseline-costs', props.baseline.costs, 'float32'),
            status: {
              converged: importGraphBuffer(
                graph,
                'baseline-complete',
                props.baseline.complete,
                'uint32'
              )
            }
          }
        })
      );
      const compiled = graph.compile();
      try {
        const encoder = device.createCommandEncoder();
        try {
          compiled.encode(encoder, {parameters: undefined});
          device.submit(encoder.finish());
          return await readFloat32(props.baseline.costs);
        } finally {
          encoder.destroy();
        }
      } finally {
        compiled.destroy();
      }
    }

    return {props, submitBaseline, originalWeights, destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Own the fixture before constructing the contributor that borrows its buffers. */
export async function withLinkClosureContributor(
  fixture: ReturnType<typeof createLinkClosureFixture>,
  run: (contributor: GPULinkClosureCriticality) => void | Promise<void>,
  options?: Pick<GPULinkClosureCriticalityProps, 'maximumIterations'>
): Promise<void> {
  try {
    const contributor = new GPULinkClosureCriticality(
      options ? {...fixture.props, ...options} : fixture.props
    );
    try {
      await run(contributor);
    } finally {
      contributor.destroy();
    }
  } finally {
    fixture.destroy();
  }
}
