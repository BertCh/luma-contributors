// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterSkeletonNetwork,
  getGPURasterSkeletonNetworkParameterValues,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {findNearestOnPolyline, type SegmentHit} from '../../pick';
import {parameters} from './raster-skeleton-network.parameters';
import {drawRaster} from './support/bands';
import {readFloat32, readUint32} from './support/labels';

const COLUMNS = 24;
const ROWS = 21;
const NODE_CAPACITY = 32;
const EDGE_CAPACITY = 32;
const VERTEX_CAPACITY = 128;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  buildCache: 3,
  caption: 'Short branches peel away in rounds. The isolated loop survives pruning.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: 1,
      origin: [0, ROWS]
    });
    const mask = new Uint32Array(COLUMNS * ROWS);
    // The headless pruning cascade and diamond cycle, translated onto one grid.
    for (let column = 12; column <= 19; column++) mask[10 * COLUMNS + column] = 1;
    for (let row = 8; row <= 12; row++) mask[row * COLUMNS + 12] = 1;
    for (let row = 2; row <= 18; row++) mask[row * COLUMNS + 19] = 1;
    for (let row = 6; row <= 14; row++) {
      const halfWidth = 4 - Math.abs(row - 10);
      mask[row * COLUMNS + 5 - halfWidth] = 1;
      mask[row * COLUMNS + 5 + halfWidth] = 1;
    }
    return {
      grid,
      mask,
      columns: COLUMNS,
      rows: ROWS,
      scaleX: world.width / COLUMNS,
      scaleY: world.height / ROWS
    };
  },
  build(builder, {grid, mask}, values) {
    const source = builder.upload('mask', 'uint32', mask);
    const packed = builder.upload(
      'parameters',
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid})
    );
    const positions = builder.allocate('positions', 'float32x2', NODE_CAPACITY);
    const vertices = builder.allocate('vertices', 'float32x2', VERTEX_CAPACITY);
    const offsets = builder.allocate('polyline-offsets', 'uint32', EDGE_CAPACITY + 1);
    const lengths = builder.allocate('lengths', 'float32', EDGE_CAPACITY);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1);
    const nodeCount = scalar('node-count');
    const edgeCount = scalar('edge-count');
    builder.graph.add(
      new GPURasterSkeletonNetwork({
        grid,
        input: {id: 'mask', format: 'uint32', storage: {kind: 'buffer', values: source.view}},
        parameters: packed.view,
        maximumIterations: values.maximumIterations,
        maximumThinningIterations: 4,
        output: {
          nodes: {
            positions: positions.view,
            status: {
              count: nodeCount.view,
              requiredCount: scalar('required-node-count').view,
              overflow: scalar('node-overflow').view
            }
          },
          edges: {
            endpoints: builder.allocate('endpoints', 'uint32x2', EDGE_CAPACITY).view,
            polylineOffsets: offsets.view,
            vertices: vertices.view,
            lengths: lengths.view,
            sourceFeatureRows: builder.allocate('source-feature-rows', 'uint32', EDGE_CAPACITY)
              .view,
            endAttachmentCells: builder.allocate('end-attachment-cells', 'uint32', EDGE_CAPACITY)
              .view,
            status: {
              count: edgeCount.view,
              requiredCount: scalar('required-edge-count').view,
              overflow: scalar('edge-overflow').view,
              vertexCount: scalar('vertex-count').view,
              requiredVertexCount: scalar('required-vertex-count').view
            }
          },
          status: {
            complete: scalar('complete').view,
            converged: scalar('converged').view,
            iterationCount: scalar('iteration-count').view,
            iterationLimitReached: scalar('iteration-limit-reached').view,
            approximation: scalar('approximation').view
          }
        }
      })
    );
    return {
      outputs: {source, positions, vertices, offsets, lengths, nodeCount, edgeCount},
      update: current =>
        packed.write(
          getGPURasterSkeletonNetworkParameterValues({
            grid,
            minimumSpurLength: current.minimumSpurLength
          })
        )
    };
  },
  async afterRun({inputs: {scaleX, scaleY}, outputs, upload}) {
    const [positions, vertices, offsets, nodeCount, edgeCount] = await Promise.all([
      readFloat32(outputs.positions),
      readFloat32(outputs.vertices),
      readUint32(outputs.offsets),
      readUint32(outputs.nodeCount),
      readUint32(outputs.edgeCount)
    ]);
    // Repack the GPU's live polyline prefixes for the lines layer and map grid units to the canvas.
    const segments = new Float32Array(Math.max(1, offsets[edgeCount[0]] - edgeCount[0]) * 4);
    let segmentCount = 0;
    for (let edge = 0; edge < edgeCount[0]; edge++) {
      for (let vertex = offsets[edge]; vertex + 1 < offsets[edge + 1]; vertex++) {
        segments.set(
          [
            vertices[2 * vertex] * scaleX,
            vertices[2 * vertex + 1] * scaleY,
            vertices[2 * vertex + 2] * scaleX,
            vertices[2 * vertex + 3] * scaleY
          ],
          4 * segmentCount++
        );
      }
    }
    const nodes = positions
      .subarray(0, 2 * nodeCount[0])
      .map((value, index) => value * (index % 2 === 0 ? scaleX : scaleY));
    return {
      segments: upload('display-segments', 'float32x4', segments),
      segmentCount,
      nodes: upload('display-nodes', 'float32x2', nodes.length ? nodes : new Float32Array(2)),
      nodeCount: nodeCount[0]
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an edge',
    rest: [0.23, 0.32],
    resolve(pointer, {inputs: {scaleX, scaleY}, outputs, peek}) {
      const edgeCount = peek(outputs.edgeCount)?.[0] ?? 0;
      const offsets = peek(outputs.offsets);
      const vertices = peek(outputs.vertices);
      const lengths = peek(outputs.lengths);
      if (!offsets || !vertices || !lengths) return {readout: 'Tracing the mask'};
      let best: SegmentHit | null = null;
      let selected = -1;
      for (let edge = 0; edge < edgeCount; edge++) {
        const start = offsets[edge];
        const hit = findNearestOnPolyline(
          vertices,
          pointer.x / scaleX,
          pointer.y / scaleY,
          start,
          offsets[edge + 1] - start
        );
        if (hit && (!best || hit.distance < best.distance)) {
          best = hit;
          selected = edge;
        }
      }
      if (!best) return {readout: 'No live edges'};
      const points = vertices.subarray(2 * offsets[selected], 2 * offsets[selected + 1]);
      return {
        glyphs: [
          {
            shape: 'polyline',
            points: Array.from(
              points,
              (value, index) => value * (index % 2 === 0 ? scaleX : scaleY)
            )
          },
          {shape: 'dot', at: [best.point[0] * scaleX, best.point[1] * scaleY]}
        ],
        readout: `Edge ${selected + 1} · ${lengths[selected].toFixed(1)} cell widths`
      };
    }
  },
  draw: ({inputs, outputs, extra, theme}) => [
    drawRaster(inputs, outputs.source, {
      context: true,
      ramp: 'sequential',
      range: [0, 1],
      fade: true,
      alpha: 0.55
    }),
    ...(extra
      ? [
          {
            layer: 'lines' as const,
            segments: extra.segments,
            count: extra.segmentCount,
            radius: 7.5,
            color: [...theme.categories[0], 1] as const
          },
          {layer: 'dots' as const, positions: extra.nodes, count: extra.nodeCount, radius: 10}
        ]
      : [])
  ]
});
