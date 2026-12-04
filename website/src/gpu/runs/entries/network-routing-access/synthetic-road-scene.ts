// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSyntheticRoadScene,
  GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH,
  getGPUSyntheticRoadSceneParameterValues,
  getGPUSyntheticRoadSceneShape
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './synthetic-road-scene.parameters';

// The headless fixture's track IDs (including a repeated ID) on a smaller grid.
const COLUMNS = 9;
const ROWS = 7;
const STEPS_PER_TRACK = 23;
const ROAD_SPACING = 8.3;

export default defineOperationRun({
  parameters,
  caption: 'Seeded streets, clean and noisy fixes, and the first demand row’s endpoints.',
  createInputs({world, seed}) {
    const width = (COLUMNS - 1) * ROAD_SPACING;
    const height = (ROWS - 1) * ROAD_SPACING;
    const scale = 0.82 * Math.min(world.width / width, world.height / height);
    return {
      seed,
      trackIds: Uint32Array.of(0xffffffff, 7, 7, 12345),
      scale,
      left: (world.width - scale * width) / 2,
      bottom: (world.height - scale * height) / 2
    };
  },
  build(builder, {seed, trackIds}) {
    const {nodeCount, edgeCount, pointCount, traversedEdgeCount} = getGPUSyntheticRoadSceneShape(
      COLUMNS,
      ROWS,
      trackIds.length,
      STEPS_PER_TRACK
    );
    const settings = builder.allocate(
      'settings',
      'uint32',
      GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH
    );
    const offsets = builder.allocate('offsets', 'uint32', nodeCount + 1);
    const neighbors = builder.allocate('neighbors', 'uint32', edgeCount);
    const nodes = builder.allocate('nodes', 'float32x2', nodeCount);
    const positions = builder.allocate('positions', 'float32x2', pointCount);
    const cleanPositions = builder.allocate('clean-positions', 'float32x2', pointCount);
    const origins = builder.allocate('demand-origins', 'uint32', trackIds.length);
    const destinations = builder.allocate('demand-destinations', 'uint32', trackIds.length);

    builder.graph.add(
      new GPUSyntheticRoadScene({
        columns: COLUMNS,
        rows: ROWS,
        stepsPerTrack: STEPS_PER_TRACK,
        trackIds: builder.upload('track-ids', 'uint32', trackIds).view,
        parameters: settings.view,
        output: {
          topology: {
            offsets: offsets.view,
            neighbors: neighbors.view,
            weights: builder.allocate('weights', 'float32', edgeCount).view,
            nodePositions: nodes.view
          },
          positions: positions.view,
          cleanPositions: cleanPositions.view,
          timestamps: builder.allocate('timestamps', 'float32', pointCount).view,
          trackOffsets: builder.allocate('track-offsets', 'uint32', trackIds.length + 1).view,
          odPairs: builder.allocate('od-pairs', 'uint32x2', trackIds.length).view,
          demand: {
            originNodes: builder.allocate('origin-nodes', 'uint32', nodeCount).view,
            origins: origins.view,
            destinations: destinations.view,
            flows: builder.allocate('demand-flows', 'float32', trackIds.length).view
          },
          traversedEdges: {
            edges: builder.allocate('traversed-edges', 'uint32', traversedEdgeCount).view,
            counts: builder.allocate('traversed-counts', 'uint32', trackIds.length).view
          },
          edgeVolumes: builder.allocate('edge-volumes', 'uint32', edgeCount).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );

    return {
      outputs: {offsets, neighbors, nodes, positions, cleanPositions, origins, destinations},
      update: ({scenario, observationNoiseFraction}) =>
        settings.write(
          getGPUSyntheticRoadSceneParameterValues({
            seed,
            scenario,
            roadSpacing: ROAD_SPACING,
            timeStepSeconds: 0.7,
            observationNoiseFraction
          })
        )
    };
  },
  async afterRun({inputs: {scale, left, bottom}, outputs, read, upload}) {
    const [
      offsetBytes,
      neighborBytes,
      nodeBytes,
      positionBytes,
      cleanBytes,
      originBytes,
      destinationBytes
    ] = await Promise.all([
      read(outputs.offsets),
      read(outputs.neighbors),
      read(outputs.nodes),
      read(outputs.positions),
      read(outputs.cleanPositions),
      read(outputs.origins),
      read(outputs.destinations)
    ]);
    const offsets = new Uint32Array(
      offsetBytes.buffer,
      offsetBytes.byteOffset,
      offsetBytes.byteLength / Uint32Array.BYTES_PER_ELEMENT
    );
    const neighbors = new Uint32Array(
      neighborBytes.buffer,
      neighborBytes.byteOffset,
      neighborBytes.byteLength / Uint32Array.BYTES_PER_ELEMENT
    );
    const edges: number[] = [];
    for (let node = 0; node + 1 < offsets.length; node++) {
      for (let edge = offsets[node]; edge < offsets[node + 1]; edge++) {
        const neighbor = neighbors[edge];
        // The CSR has both directions. Draw each physical road once.
        if (node < neighbor) edges.push(node, neighbor);
      }
    }
    const fitPositions = (bytes: Uint8Array) => {
      const positions = new Float32Array(
        bytes.buffer,
        bytes.byteOffset,
        bytes.byteLength / Float32Array.BYTES_PER_ELEMENT
      );
      return positions.map((coordinate, index) => coordinate * scale + (index % 2 ? bottom : left));
    };
    const fittedNodes = fitPositions(nodeBytes);
    const origin = new Uint32Array(originBytes.buffer, originBytes.byteOffset, 1)[0];
    const destination = new Uint32Array(destinationBytes.buffer, destinationBytes.byteOffset, 1)[0];
    const terminals = Float32Array.of(
      fittedNodes[2 * origin],
      fittedNodes[2 * origin + 1],
      fittedNodes[2 * destination],
      fittedNodes[2 * destination + 1]
    );
    return {
      terminals: upload('display-terminals', 'float32x2', terminals),
      edges: upload('display-edges', 'uint32x2', Uint32Array.from(edges)),
      nodes: upload('display-nodes', 'float32x2', fittedNodes),
      clean: upload('display-clean', 'float32x2', fitPositions(cleanBytes)),
      observed: upload('display-observed', 'float32x2', fitPositions(positionBytes))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change scene and noise',
    x: 'scenario',
    y: 'observationNoiseFraction',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Scenario ${values.scenario} · noise ${Math.round(100 * values.observationNoiseFraction)}%`
    })
  }),
  draw: ({extra, theme}) =>
    extra
      ? [
          {
            layer: 'segments',
            nodes: extra.nodes,
            edges: extra.edges,
            color: [...theme.muted, 0.65]
          },
          {layer: 'dots', positions: extra.clean, radius: 2.8, color: [...theme.categories[0], 1]},
          {
            layer: 'dots',
            positions: extra.observed,
            radius: 1.9,
            color: [...theme.categories[1], 1]
          },
          {
            layer: 'dots',
            positions: extra.terminals,
            radius: 4.2,
            color: [...theme.categories[2], 1]
          }
        ]
      : []
});
