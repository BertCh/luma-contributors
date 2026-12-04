// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURiverReaches} from '@luma-contributors/analysis/gpu-network';
import {GPUTerrainStreamNetwork} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun, type RunLayer} from '../../define-run';
import type {Point, RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './river-reaches.parameters';

const GRID = {
  width: 7,
  height: 7,
  affine: [3, 0, 0, 0, -4, 0],
  pixelInterpretation: 'area'
} as const;
const CELL_COUNT = GRID.width * GRID.height;
const REACH_CAPACITY = 3;
// The headless fixture's two tributaries join at cell 24 and leave at cell 39.
const CHANNEL_STEPS = [
  [9, 16, 4],
  [16, 24, 2],
  [18, 24, 8],
  [24, 31, 4],
  [31, 38, 4],
  [38, 39, 1]
];

export default defineOperationRun({
  parameters,
  rebuildOn: ['nodeCapacity', 'edgeCapacity'],
  caption: 'Colored links show retained CSR edges over the original synthetic D8 channels.',
  createInputs({world}) {
    const directions = new Uint32Array(CELL_COUNT);
    const streams = new Uint32Array(CELL_COUNT);
    const bounds = [0, 0, world.width, world.height] as const;
    const cellCenter = (cell: number) =>
      getRasterCellCenter(
        GRID.width,
        GRID.height,
        bounds,
        cell % GRID.width,
        Math.floor(cell / GRID.width)
      );
    const contextSegments: number[] = [];
    for (const [source, target, direction] of CHANNEL_STEPS) {
      directions[source] = direction;
      streams[source] = streams[target] = 1;
      contextSegments.push(...cellCenter(source), ...cellCenter(target));
    }
    return {
      directions,
      streams,
      cellCenter,
      contextSegments: Float32Array.from(contextSegments),
      selectedCell: -1
    };
  },
  build(builder, inputs, {nodeCapacity, edgeCapacity}) {
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1);
    const reaches = {
      sourceCells: builder.allocate('source-cells', 'uint32', REACH_CAPACITY).view,
      targetCells: builder.allocate('target-cells', 'uint32', REACH_CAPACITY).view,
      lengths: builder.allocate('lengths', 'float32', REACH_CAPACITY).view,
      vertexOffsets: builder.allocate('vertex-offsets', 'uint32', REACH_CAPACITY + 1).view,
      positions: builder.allocate('reach-positions', 'float32x2', 20).view,
      reachCount: scalar('reach-count').view,
      vertexCount: scalar('vertex-count').view,
      unresolvedCount: scalar('terrain-unresolved-count').view,
      status: {overflow: scalar('terrain-overflow').view}
    };
    builder.graph.add(
      new GPUTerrainStreamNetwork({
        grid: GRID,
        flowDirections: builder.upload('d8-directions', 'uint32', inputs.directions).view,
        streams: builder.upload('stream-mask', 'uint32', inputs.streams).view,
        output: reaches
      })
    );
    const offsets = builder.allocate('offsets', 'uint32', nodeCapacity + 1);
    const cellIds = builder.allocate('cell-ids', 'uint32', nodeCapacity);
    const neighbors = builder.allocate('neighbors', 'uint32', edgeCapacity);
    const weights = builder.allocate('weights', 'float32', edgeCapacity);
    const reachIds = builder.allocate('reach-ids', 'uint32', edgeCapacity);
    const nodeCount = scalar('node-count');
    const complete = scalar('complete');
    builder.graph.add(
      new GPURiverReaches({
        cellCount: CELL_COUNT,
        reaches,
        output: {
          topology: {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view},
          nodes: {
            cellIds: cellIds.view,
            status: {
              count: nodeCount.view,
              requiredCount: scalar('required-node-count').view,
              overflow: scalar('node-overflow').view
            }
          },
          reachIds: reachIds.view,
          status: {
            count: scalar('edge-count').view,
            requiredCount: scalar('required-edge-count').view,
            overflow: scalar('edge-overflow').view,
            candidateOverflow: scalar('candidate-overflow').view,
            unresolvedCount: scalar('unresolved-count').view,
            invalidCount: scalar('invalid-count').view,
            complete: complete.view
          }
        }
      })
    );
    const context = builder.upload('d8-channels', 'float32x4', inputs.contextSegments);
    return {
      outputs: {context, offsets, cellIds, neighbors, weights, reachIds, nodeCount, complete}
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const readWords = async (source: typeof outputs.offsets) => {
      const bytes = await read(source);
      return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    const [offsets, cells, neighbors, reachIds, nodeCount, complete, weightBytes] =
      await Promise.all([
        readWords(outputs.offsets),
        readWords(outputs.cellIds),
        readWords(outputs.neighbors),
        readWords(outputs.reachIds),
        readWords(outputs.nodeCount),
        readWords(outputs.complete),
        read(outputs.weights)
      ]);
    const weights = new Float32Array(
      weightBytes.buffer,
      weightBytes.byteOffset,
      weightBytes.byteLength / 4
    );
    const cellIds = cells.subarray(0, nodeCount[0]);
    const centers = Array.from(cellIds, inputs.cellCenter);
    if (centers.length === 0) return undefined;
    const positions = Float32Array.from(centers.flat());
    // Expand live CSR slots into pairs solely for the indexed line layer.
    const edgeCount = offsets[cellIds.length];
    const edges = new Uint32Array(edgeCount * 2);
    for (let node = 0; node < cellIds.length; node++) {
      for (let slot = offsets[node]; slot < offsets[node + 1]; slot++) {
        edges.set([node, neighbors[slot]], slot * 2);
      }
    }
    const nodes = upload('csr-node-centers', 'float32x2', positions);
    const links: RunLayer[] =
      edgeCount > 0
        ? [
            {
              layer: 'segments',
              nodes,
              edges: upload('csr-links', 'uint32x2', edges),
              segmentValues: upload('csr-lengths', 'float32', weights.subarray(0, edgeCount)),
              range: [4, 12],
              radius: 3
            }
          ]
        : [];
    return {
      links,
      nodes,
      cellIds,
      centers,
      offsets,
      neighbors,
      weights,
      reachIds,
      index: createPointIndex(positions),
      incomplete: complete[0] !== 1
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect outgoing reaches',
    rest: [2.5 / GRID.width, 1.5 / GRID.height],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      if (!extra) return {};
      const {cellIds, centers, offsets, neighbors, weights, reachIds, index, incomplete} = extra;
      const node = chooseSticky(index, pointer.x, pointer.y, cellIds.indexOf(inputs.selectedCell));
      inputs.selectedCell = cellIds[node];
      const position: Point = centers[node];
      const first = offsets[node];
      const end = offsets[node + 1];
      const glyphs: RunGlyph[] = [{shape: 'dot', at: position}];
      for (let slot = first; slot < end; slot++) {
        glyphs.push({shape: 'arrow', from: position, to: centers[neighbors[slot]]});
      }
      const result =
        first === end
          ? `cell ${cellIds[node]} · 0 outgoing`
          : `${cellIds[node]}→${cellIds[neighbors[first]]} · reach ${reachIds[first]} · ${weights[first].toFixed(0)} units`;
      return {glyphs, readout: `${result}${incomplete ? ' · clipped' : ''}`};
    }
  },
  draw: ({outputs, extra}): RunLayer[] => [
    {layer: 'lines', context: true, segments: outputs.context, radius: 1.8},
    ...(extra ? [...extra.links, {layer: 'dots' as const, positions: extra.nodes, radius: 4}] : [])
  ]
});
