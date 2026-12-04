// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addRoadExtractionRecipe,
  getGPURoadEndpointStitchingCapacity,
  getGPURoadExtractionThresholdValues,
  getGPURasterSkeletonNetworkParameterValues,
  GPURoadEndpointStitching,
  type GPURoadEndpointStitchingTile
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {formatNumber, type RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './road-endpoint-stitching.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 20;
const ROWS = 16;
const SEAM_COLUMN = 10;
const GRID = {
  width: COLUMNS,
  height: ROWS,
  affine: [1, 0, 0, 0, -1, ROWS] as const,
  pixelInterpretation: 'area' as const
};

function addRoadTile(
  builder: RunBuilder,
  probabilities: Float32Array,
  minimumColumn: number
): GPURoadEndpointStitchingTile {
  const prefix = `tile-${minimumColumn}`;
  const allocate = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => builder.allocate(`${prefix}-${name}`, format, length).view;
  const word = (name: string) => allocate(name, 'uint32', 1);
  const counts = (name: string) => ({
    count: word(`${name}-count`),
    requiredCount: word(`${name}-required`),
    overflow: word(`${name}-overflow`)
  });
  const grid = {...GRID, width: SEAM_COLUMN, affine: [1, 0, minimumColumn, 0, -1, ROWS] as const};
  const values = new Float32Array(grid.width * ROWS);
  for (let row = 0; row < ROWS; row++) {
    const start = row * COLUMNS + minimumColumn;
    values.set(probabilities.subarray(start, start + grid.width), row * grid.width);
  }
  const nodeCapacity = 16;
  const edgeCapacity = 24;
  const vertexCapacity = 96;
  const {outputs} = addRoadExtractionRecipe(builder.graph, {
    id: prefix,
    grid,
    input: {
      id: `${prefix}-probability`,
      format: 'float32',
      storage: {kind: 'buffer', values: builder.upload(`${prefix}-source`, 'float32', values).view}
    },
    thresholds: builder.upload(
      `${prefix}-thresholds`,
      'float32',
      getGPURoadExtractionThresholdValues({lowThreshold: 0.4, highThreshold: 0.75})
    ).view,
    parameters: builder.upload(
      `${prefix}-parameters`,
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid})
    ).view,
    closingRadius: 0,
    maximumHysteresisIterations: 2,
    maximumThinningIterations: 8,
    maximumIterations: 0,
    output: {
      skeleton: {
        nodes: {positions: allocate('nodes', 'float32x2', nodeCapacity), status: counts('nodes')},
        edges: {
          endpoints: allocate('endpoints', 'uint32x2', edgeCapacity),
          lengths: allocate('lengths', 'float32', edgeCapacity),
          polylineOffsets: allocate('polyline-offsets', 'uint32', edgeCapacity + 1),
          vertices: allocate('vertices', 'float32x2', vertexCapacity),
          sourceFeatureRows: allocate('sources', 'uint32', edgeCapacity),
          endAttachmentCells: allocate('attachments', 'uint32', edgeCapacity),
          status: {
            ...counts('edges'),
            vertexCount: word('vertex-count'),
            requiredVertexCount: word('required-vertices')
          }
        },
        status: {
          complete: word('skeleton-complete'),
          approximation: word('skeleton-approximation'),
          converged: word('skeleton-converged'),
          iterationCount: word('skeleton-rounds'),
          iterationLimitReached: word('skeleton-limit')
        }
      },
      csrStorage: {
        offsets: allocate('csr-offsets', 'uint32', nodeCapacity + 1),
        neighbors: allocate('csr-neighbors', 'uint32', 2 * edgeCapacity),
        weights: allocate('csr-weights', 'float32', 2 * edgeCapacity)
      },
      noding: {
        positions: allocate('noding-positions', 'float32x2', vertexCapacity + 2 * edgeCapacity),
        lineOffsets: allocate('noding-offsets', 'uint32', edgeCapacity + 1)
      },
      status: {count: word('arc-count'), complete: word('complete'), overflow: word('overflow')}
    }
  });
  return {pixelBounds: [minimumColumn, 0, minimumColumn + grid.width, ROWS], network: outputs};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  buildCache: 5,
  caption:
    'A synthetic road meets a tile seam at a T-junction. Lines connect the stitched routing nodes.',
  createInputs({world}) {
    const probabilities = new Float32Array(COLUMNS * ROWS);
    // Adapt the interior T-junction fixture and add a short spur on the right tile.
    for (let row = 2; row <= 13; row++) probabilities[row * COLUMNS + SEAM_COLUMN - 1] = 1;
    for (let column = SEAM_COLUMN; column <= 17; column++) probabilities[7 * COLUMNS + column] = 1;
    for (let row = 8; row <= 10; row++) probabilities[row * COLUMNS + 14] = 1;
    return {probabilities, world, columns: COLUMNS, rows: ROWS};
  },
  build(builder, {probabilities, world}, {maximumIterations}) {
    const tiles = [0, SEAM_COLUMN].map(column => addRoadTile(builder, probabilities, column));
    const {nodeCapacity, edgeCapacity} = getGPURoadEndpointStitchingCapacity(GRID, tiles);
    const {allocate, upload} = builder;
    const word = (name: string) => allocate(name, 'uint32', 1);
    const positions = allocate('positions', 'float32x2', nodeCapacity);
    const offsets = allocate('offsets', 'uint32', nodeCapacity + 1);
    const neighbors = allocate('neighbors', 'uint32', 2 * edgeCapacity);
    const weights = allocate('weights', 'float32', 2 * edgeCapacity);
    const nodeCount = word('node-count');
    const complete = word('complete');
    const packed = allocate(
      'parameters',
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid: GRID}).length
    );
    builder.graph.add(
      new GPURoadEndpointStitching({
        grid: GRID,
        tiles,
        maximumIterations,
        maximumThinningIterations: 8,
        parameters: packed.view,
        output: {
          topology: {
            nodePositions: positions.view,
            offsets: offsets.view,
            neighbors: neighbors.view,
            weights: weights.view
          },
          nodes: {status: {count: nodeCount.view}},
          pieces: {status: {count: word('piece-count').view}},
          status: {
            count: word('arc-count').view,
            complete: complete.view,
            overflow: word('overflow').view,
            inputIncomplete: word('input-incomplete').view,
            uncertainCount: word('uncertain-count').view,
            approximation: word('approximation').view,
            converged: word('converged').view,
            iterationLimitReached: word('iteration-limit-reached').view
          }
        }
      })
    );
    const source = upload('source', 'float32', probabilities);
    const seamX = (world.width * SEAM_COLUMN) / COLUMNS;
    const seam = upload('seam', 'float32x4', Float32Array.of(seamX, 0, seamX, world.height));
    return {
      outputs: {source, seam, positions, offsets, neighbors, weights, nodeCount, complete},
      update: ({minimumSpurLength}) =>
        packed.write(getGPURasterSkeletonNetworkParameterValues({grid: GRID, minimumSpurLength}))
    };
  },
  async afterRun({inputs: {world}, outputs, read, upload}) {
    const [positionBytes, offsetBytes, neighborBytes, weightBytes, nodeBytes, completeBytes] =
      await Promise.all([
        read(outputs.positions),
        read(outputs.offsets),
        read(outputs.neighbors),
        read(outputs.weights),
        read(outputs.nodeCount),
        read(outputs.complete)
      ]);
    const asWords = (bytes: Uint8Array) =>
      new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const count = asWords(nodeBytes)[0];
    const offsets = asWords(offsetBytes);
    const neighbors = asWords(neighborBytes);
    const weights = new Float32Array(weightBytes.buffer, weightBytes.byteOffset, offsets[count]);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      2 * count
    ).map(
      (value, index) => value * (index % 2 === 0 ? world.width / COLUMNS : world.height / ROWS)
    );
    const point = (node: number): [number, number] => [
      positions[2 * node],
      positions[2 * node + 1]
    ];
    // Render one chord per pair from the live directed CSR. The probe reads every outgoing arc.
    const coordinates: number[] = [];
    for (let node = 0; node < count; node++) {
      for (let arc = offsets[node]; arc < offsets[node + 1]; arc++) {
        const target = neighbors[arc];
        if (target > node) coordinates.push(...point(node), ...point(target));
      }
    }
    return {
      segments: upload(
        'segments',
        'float32x4',
        coordinates.length ? Float32Array.from(coordinates) : new Float32Array(4)
      ),
      nodes: upload('nodes', 'float32x2', positions.length ? positions : new Float32Array(2)),
      count,
      segmentCount: coordinates.length / 4,
      point,
      index: count > 0 ? createPointIndex(positions) : null,
      offsets,
      neighbors,
      weights,
      complete: asWords(completeBytes)[0],
      selected: -1
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe road junctions',
    rest: [0.475, 0.469],
    resolveAfterRun: true,
    resolve(pointer, {extra}) {
      if (!extra) return {readout: 'Stitching roads'};
      const node = extra.index
        ? chooseSticky(extra.index, pointer.x, pointer.y, extra.selected)
        : -1;
      if (node < 0) return {readout: 'No live nodes'};
      extra.selected = node;
      const point = extra.point(node);
      const start = extra.offsets[node];
      const end = extra.offsets[node + 1];
      const glyphs: RunGlyph[] = [{shape: 'dot', at: point}];
      let shortest = Infinity;
      for (let arc = start; arc < end; arc++) {
        const target = extra.neighbors[arc];
        if (target !== node) glyphs.push({shape: 'line', from: point, to: extra.point(target)});
        shortest = Math.min(shortest, extra.weights[arc]);
      }
      const cost = Number.isFinite(shortest) ? ` · min ${formatNumber(shortest, 1)} cells` : '';
      return {glyphs, readout: `${end - start} arcs${cost}${extra.complete ? '' : ' · partial'}`};
    }
  },
  draw: ({inputs, outputs, extra, theme}) => [
    drawRaster(inputs, outputs.source, {context: true, range: [0, 1], fade: true, alpha: 0.55}),
    {layer: 'lines', context: true, segments: outputs.seam, color: [...theme.ink, 0.35]},
    ...(extra
      ? [
          {
            layer: 'lines' as const,
            segments: extra.segments,
            count: extra.segmentCount,
            radius: 2.1
          },
          {layer: 'dots' as const, positions: extra.nodes, count: extra.count, radius: 4}
        ]
      : [])
  ]
});
