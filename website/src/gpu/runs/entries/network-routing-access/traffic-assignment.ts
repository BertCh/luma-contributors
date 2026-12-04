// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUTrafficAssignment} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {findNearestSegment} from '../../pick';
import {parameters} from './traffic-assignment.parameters';

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'maximumPathLength'],
  caption: 'Brighter arcs carry more trips. Parallel arcs are spread apart in CSR slot order.',
  createInputs: ({world}) => {
    // The headless diamond fixture, with parallel and reverse arcs separated for picking.
    const scale = (coordinate: number, index: number) =>
      coordinate * (index % 2 === 0 ? world.width : 1);
    return {
      offsets: Uint32Array.of(0, 5, 7, 9, 10, 10),
      neighbors: Uint32Array.of(1, 1, 1, 2, 3, 3, 2, 3, 1, 0),
      weights: Float32Array.of(4, 1, 1, 1, 4, 1, 0, 1, 0, 3),
      originNodes: Uint32Array.of(0, 2, 3),
      origins: Uint32Array.of(0, 1, 0, 0, 1, 2, 0, 2),
      destinations: Uint32Array.of(3, 3, 4, 3, 2, 0, 1, 4),
      flows: Float32Array.of(2.5, 2, 6, 1.25, 3, 4, 0.5, 0),
      nodes: Float32Array.from([0.13, 0.5, 0.49, 0.83, 0.49, 0.17, 0.85, 0.5, 0.88, 0.84], scale),
      segments: Float32Array.from(
        [
          [0.13, 0.57, 0.44, 0.85],
          [0.16, 0.54, 0.46, 0.81],
          [0.19, 0.51, 0.47, 0.76],
          [0.13, 0.5, 0.49, 0.17],
          [0.13, 0.52, 0.85, 0.52],
          [0.49, 0.83, 0.85, 0.5],
          [0.47, 0.8, 0.47, 0.2],
          [0.49, 0.17, 0.85, 0.5],
          [0.51, 0.2, 0.51, 0.8],
          [0.85, 0.47, 0.13, 0.47]
        ].flat(),
        scale
      )
    };
  },
  build(builder, inputs, values) {
    const edgeVolumes = builder.allocate('edge-volumes', 'float32', inputs.neighbors.length);
    const totalLoadedDemand = builder.allocate('loaded-demand', 'float32', 1);
    const unreachableDemand = builder.allocate('unreachable-demand', 'float32', 1);
    const unresolvedDemand = builder.allocate('unresolved-demand', 'float32', 1);
    builder.graph.add(
      new GPUTrafficAssignment({
        topology: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('weights', 'float32', inputs.weights).view
        },
        originNodes: builder.upload('origin-nodes', 'uint32', inputs.originNodes).view,
        origins: builder.upload('origins', 'uint32', inputs.origins).view,
        destinations: builder.upload('destinations', 'uint32', inputs.destinations).view,
        flows: builder.upload('flows', 'float32', inputs.flows).view,
        maximumIterations: values.maximumIterations,
        maximumTieIterations: 6,
        localIterations: 1,
        maximumPathLength: values.maximumPathLength,
        output: {
          edgeVolumes: edgeVolumes.view,
          totalLoadedDemand: totalLoadedDemand.view,
          unreachableDemand: unreachableDemand.view,
          unresolvedDemand: unresolvedDemand.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view,
            numericalOverflow: builder.allocate('numerical-overflow', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        nodes: builder.upload('display-nodes', 'float32x2', inputs.nodes),
        segments: builder.upload('display-arcs', 'float32x4', inputs.segments),
        edgeVolumes,
        totalLoadedDemand,
        unreachableDemand,
        unresolvedDemand
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect arc volume',
    rest: [0.31, 0.325],
    resolve(pointer, {inputs, outputs, peek}) {
      const hit = findNearestSegment(inputs.segments, pointer.x, pointer.y);
      if (!hit) return {};
      const offset = hit.index * 4;
      const volume = peek(outputs.edgeVolumes)?.[hit.index];
      const loaded = peek(outputs.totalLoadedDemand)?.[0];
      const unreachable = peek(outputs.unreachableDemand)?.[0];
      const unresolved = peek(outputs.unresolvedDemand)?.[0];
      return {
        glyphs: [
          {
            shape: 'arrow',
            from: [inputs.segments[offset], inputs.segments[offset + 1]],
            to: [inputs.segments[offset + 2], inputs.segments[offset + 3]]
          }
        ],
        spotlight: null,
        readout:
          volume === undefined ||
          loaded === undefined ||
          unreachable === undefined ||
          unresolved === undefined
            ? 'Reading assignment'
            : `Arc ${hit.index} volume ${volume} · ${loaded} loaded · ${unreachable} unreachable · ${unresolved} unresolved`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'lines', segments: outputs.segments, context: true, radius: 1.5},
    {
      layer: 'lines',
      segments: outputs.segments,
      segmentValues: outputs.edgeVolumes,
      ramp: 'sequential',
      range: [0, 6],
      fade: true,
      radius: 4
    },
    {layer: 'dots', positions: outputs.nodes, radius: 3}
  ]
});
