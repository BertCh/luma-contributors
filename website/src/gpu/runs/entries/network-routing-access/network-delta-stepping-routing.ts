// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE,
  GPUNetworkDeltaSteppingRouting,
  GPUNetworkTraversalAdapter,
  getGPUNetworkDeltaSteppingRoutingParameterValues
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './network-delta-stepping-routing.parameters';

// The headless light-bucket reopening fixture, with one isolated node for display.
const OFFSETS = Uint32Array.of(0, 2, 4, 5, 6, 6, 6, 6);
const NEIGHBORS = Uint32Array.of(1, 2, 3, 5, 1, 4);
const WEIGHTS = Float32Array.of(1.5, 0.5, 5, 0, 0.5, 0);
const EDGE_PARENTS = Uint32Array.of(0, 0, 1, 1, 2, 3);
const SOURCES = Uint32Array.of(0, 3);
const NODE_POSITIONS = [
  0.07, 0.52, 0.24, 0.69, 0.15, 0.35, 0.33, 0.54, 0.43, 0.44, 0.38, 0.8, 0.26, 0.16
];
const NODE_COUNT = OFFSETS.length - 1;
const NO_PREDECESSOR = 0xffffffff;
const STATUS_LABELS = ['complete', 'invalid', 'iteration limit', 'bucket overflow'];

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption:
    'Two sources on the same synthetic directed graph. Color shows cost from each source. Probe a node to trace its path.',
  createInputs({world}) {
    const positions = Float32Array.from([...NODE_POSITIONS, ...NODE_POSITIONS], (value, index) =>
      index % 2 === 0 ? (value + (index >= NODE_POSITIONS.length ? 0.5 : 0)) * world.width : value
    );
    const edges = Uint32Array.from(
      Array.from(SOURCES).flatMap((_, sourceRow) =>
        Array.from(NEIGHBORS).flatMap((destination, slot) => [
          sourceRow * NODE_COUNT + EDGE_PARENTS[slot],
          sourceRow * NODE_COUNT + destination
        ])
      )
    );
    const sourcePositions = Float32Array.from(
      Array.from(SOURCES).flatMap((source, row) => {
        const offset = 2 * (row * NODE_COUNT + source);
        return [positions[offset], positions[offset + 1]];
      })
    );
    return {positions, edges, sourcePositions, index: createPointIndex(positions), picked: -1};
  },
  build(builder, inputs, values) {
    const topology = new GPUNetworkTraversalAdapter({
      kind: 'csr',
      topology: {
        offsets: builder.upload('offsets', 'uint32', OFFSETS).view,
        neighbors: builder.upload('neighbors', 'uint32', NEIGHBORS).view,
        weights: builder.upload('weights', 'float32', WEIGHTS).view
      }
    });
    builder.graph.add(topology);
    const sources = builder.upload('sources', 'uint32', SOURCES);
    const delta = builder.allocate('delta', 'float32', 1);
    const rowCount = NODE_COUNT * SOURCES.length;
    const costs = builder.allocate('costs', 'float32', rowCount);
    const predecessorEdges = builder.allocate('predecessor-edges', 'uint32', rowCount);
    const routingStatus = builder.allocate('routing-status', 'uint32', SOURCES.length);
    builder.graph.add(
      new GPUNetworkDeltaSteppingRouting({
        topology,
        sources: sources.view,
        parameters: delta.view,
        bucketCount: 4,
        maximumIterations: values.maximumIterations,
        output: {
          costs: costs.view,
          predecessorEdges: predecessorEdges.view,
          routingStatus: routingStatus.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges: builder.upload('edges', 'uint32x2', inputs.edges),
        sourcePositions: builder.upload('source-positions', 'float32x2', inputs.sourcePositions),
        costs,
        predecessorEdges,
        routingStatus
      },
      update: current =>
        delta.write(getGPUNetworkDeltaSteppingRoutingParameterValues(current.delta))
    };
  },
  draw: ({outputs, theme}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {layer: 'dots', context: true, positions: outputs.positions, radius: 3},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.costs,
      ramp: 'sequential',
      range: [0, 6],
      radius: 8
    },
    {layer: 'dots', positions: outputs.sourcePositions, radius: 3, color: [...theme.ink, 1]}
  ],
  interaction: {
    kind: 'probe',
    hint: 'trace a route',
    rest: [0.43, 0.56],
    resolve(pointer, {inputs, outputs, peek}) {
      const {index, positions} = inputs;
      const picked = chooseSticky(index, pointer.x, pointer.y, inputs.picked);
      inputs.picked = picked;
      const sourceRow = Math.floor(picked / NODE_COUNT);
      const rowOffset = sourceRow * NODE_COUNT;
      const source = SOURCES[sourceRow];
      const costs = peek(outputs.costs);
      const predecessors = peek(outputs.predecessorEdges);
      const status = peek(outputs.routingStatus)?.[sourceRow];
      const cost = costs?.[picked];
      const complete = status === GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE.complete;
      const glyphs: RunGlyph[] = [
        {shape: 'crosshair', at: [positions[2 * picked], positions[2 * picked + 1]]}
      ];
      const points: number[] = [];
      let node = picked - rowOffset;
      for (let hop = 0; hop < NODE_COUNT; hop++) {
        const offset = 2 * (rowOffset + node);
        points.unshift(positions[offset], positions[offset + 1]);
        if (node === source) {
          if (points.length > 2) glyphs.unshift({shape: 'polyline', points, dashed: !complete});
          break;
        }
        const slot = predecessors?.[rowOffset + node] ?? NO_PREDECESSOR;
        if (slot === NO_PREDECESSOR || NEIGHBORS[slot] !== node) break;
        node = EDGE_PARENTS[slot];
      }
      let readout = 'Reading cost';
      if (cost !== undefined && status !== undefined) {
        if (Number.isFinite(cost)) {
          readout = complete ? `Cost ${cost}` : `Cost ${cost} · ${STATUS_LABELS[status]}`;
        } else {
          readout = complete ? 'Unreachable' : `No label · ${STATUS_LABELS[status]}`;
        }
      }
      return {glyphs, readout, spotlight: null};
    }
  }
});
