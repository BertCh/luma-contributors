// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUStreetParcelExtraction} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import type {Point} from '../../interaction';
import {findNearestSegment} from '../../pick';
import {triangulatePolygon} from '../geometry-processing/shared/triangulation';
import {parameters} from './street-parcel-extraction.parameters';

// Adapt the headless rectangular-block fixture: a shared street, a dead end, duplicate
// directions and a disconnected block. Every street piece is a two-vertex polyline.
const NODES: readonly Point[] = [
  [0.1, 0.25],
  [0.29, 0.25],
  [0.49, 0.25],
  [0.49, 0.82],
  [0.29, 0.82],
  [0.1, 0.82],
  [0.19, 0.64],
  [0.19, 0.47],
  [0.62, 0.19],
  [0.9, 0.19],
  [0.9, 0.66],
  [0.62, 0.66]
];
const STREETS: readonly (readonly [number, number])[] = [
  [0, 1],
  [2, 1],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 0],
  [1, 4],
  [4, 6],
  [6, 7],
  [1, 0],
  [0, 1],
  [8, 9],
  [9, 10],
  [10, 11],
  [11, 8]
];

export default defineOperationRun({
  parameters,
  caption: 'A synthetic noded network with three blocks, a dead end and duplicate edges.',
  createInputs({world}) {
    const nodes = NODES.map(([x, y]): Point => [Math.fround(x * world.width), Math.fround(y)]);
    const segments = Float32Array.from(
      STREETS.flatMap(([from, to]) => [...nodes[from], ...nodes[to]])
    );
    const lengths = Float32Array.from(STREETS, ([from, to]) =>
      Math.hypot(nodes[to][0] - nodes[from][0], nodes[to][1] - nodes[from][1])
    );
    const adjacency = nodes.map(() => [] as {neighbor: number; street: number}[]);
    STREETS.forEach(([from, to], street) => {
      adjacency[from].push({neighbor: to, street});
      adjacency[to].push({neighbor: from, street});
    });
    const offsets = [0];
    for (const row of adjacency) offsets.push(offsets[offsets.length - 1] + row.length);
    const slots = adjacency.flat();
    return {nodes, segments, lengths, offsets, slots};
  },
  build(builder, {nodes, segments, lengths, offsets, slots}, values) {
    const parcelCapacity = values['output.sourceFeatureRows.length'];
    const vertexCapacity = values['output.geometry.positions.length'];
    const word = (id: string, value: number) =>
      builder.upload(id, 'uint32', Uint32Array.of(value)).view;
    const integers = (id: string, rows: readonly number[]) =>
      builder.upload(id, 'uint32', Uint32Array.from(rows)).view;
    const parcelPositions = builder.allocate('parcel-positions', 'float32x2', vertexCapacity);
    const polygonOffsets = builder.allocate('parcel-polygon-offsets', 'uint32', parcelCapacity + 1);
    const ringOffsets = builder.allocate('parcel-ring-offsets', 'uint32', 4);
    const boundaryHalfEdges = builder.allocate('parcel-half-edges', 'uint32', vertexCapacity);
    const count = builder.allocate('parcel-count', 'uint32', 1);
    const requiredCount = builder.allocate('parcel-required-count', 'uint32', 1);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUStreetParcelExtraction({
        network: {
          pieces: {
            geometry: {
              kind: 'lines',
              positions: builder.upload('piece-positions', 'float32x2', segments).view,
              lineOffsets: integers(
                'piece-offsets',
                Array.from({length: STREETS.length + 1}, (_, row) => 2 * row)
              )
            },
            sourceFeatureRows: integers(
              'piece-source-rows',
              STREETS.map((_, row) => row)
            ),
            status: {
              count: word('piece-count', STREETS.length),
              overflow: word('piece-overflow', 0),
              candidateOverflow: word('piece-candidate-overflow', 0),
              complete: word('piece-complete', 1)
            }
          },
          nodes: {
            positions: builder.upload(
              'node-positions',
              'float32x2',
              Float32Array.from(nodes.flat())
            ).view,
            status: {count: word('node-count', nodes.length)}
          },
          edges: {
            fromNodes: integers(
              'edge-from',
              STREETS.map(([from]) => from)
            ),
            toNodes: integers(
              'edge-to',
              STREETS.map(([, to]) => to)
            ),
            lengths: builder.upload('edge-lengths', 'float32', lengths).view
          },
          topology: {
            offsets: integers('csr-offsets', offsets),
            neighbors: integers(
              'csr-neighbors',
              slots.map(({neighbor}) => neighbor)
            ),
            edgeIds: integers(
              'csr-edge-ids',
              slots.map(({street}) => street)
            ),
            weights: builder.upload(
              'csr-weights',
              'float32',
              Float32Array.from(slots, ({street}) => lengths[street])
            ).view
          },
          status: {
            overflow: word('network-overflow', 0),
            uncertainCount: word('network-uncertain-count', 0)
          }
        },
        output: {
          geometry: {
            kind: 'polygons',
            positions: parcelPositions.view,
            featureOffsets: builder.allocate('parcel-feature-offsets', 'uint32', parcelCapacity + 1)
              .view,
            polygonOffsets: polygonOffsets.view,
            ringOffsets: ringOffsets.view
          },
          sourceFeatureRows: builder.allocate('parcel-source-rows', 'uint32', parcelCapacity).view,
          boundaryHalfEdges: boundaryHalfEdges.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: statusWord('parcel-overflow'),
            inputIncomplete: statusWord('parcel-input-incomplete'),
            candidateOverflow: statusWord('parcel-candidate-overflow'),
            invalidCount: statusWord('parcel-invalid-count'),
            unresolvedCount: statusWord('parcel-unresolved-count'),
            complete: statusWord('parcel-complete')
          }
        }
      })
    );
    const streets = builder.upload('street-context', 'float32x4', segments);
    return {
      outputs: {
        streets,
        parcelPositions,
        polygonOffsets,
        ringOffsets,
        boundaryHalfEdges,
        count,
        requiredCount
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const readWords = async (source: typeof outputs.count) => {
      const bytes = await read(source);
      return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    const [positionBytes, polygons, rings, halfEdges, [count], [requiredCount]] = await Promise.all(
      [
        read(outputs.parcelPositions),
        readWords(outputs.polygonOffsets),
        readWords(outputs.ringOffsets),
        readWords(outputs.boundaryHalfEdges),
        readWords(outputs.count),
        readWords(outputs.requiredCount)
      ]
    );
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      positionBytes.byteLength / 4
    );
    const point = (row: number): Point => [positions[2 * row], positions[2 * row + 1]];
    const indices: number[] = [];
    const owners: number[] = [];
    const boundary = new Float32Array(4 * rings[polygons[count]]);
    // Triangulate the published rings for display and draw each segment with implicit closure.
    for (let parcel = 0; parcel < count; parcel++) {
      const parcelRings: Point[][] = [];
      for (let ring = polygons[parcel]; ring < polygons[parcel + 1]; ring++) {
        const first = rings[ring];
        const end = rings[ring + 1];
        const points = Array.from({length: end - first}, (_, vertex) => point(first + vertex));
        points.forEach((start, vertex) => {
          boundary.set([...start, ...points[(vertex + 1) % points.length]], 4 * (first + vertex));
        });
        parcelRings.push(points);
      }
      const triangles = triangulatePolygon(parcelRings[0], parcelRings.slice(1));
      const firstVertex = rings[polygons[parcel]];
      indices.push(...triangles.map(vertex => firstVertex + vertex));
      for (let triangle = 0; triangle < triangles.length; triangle += 3) owners.push(parcel);
    }
    const fill = owners.length
      ? {
          positions: upload('display-positions', 'float32x2', positions),
          indices: upload('display-indices', 'uint32', Uint32Array.from(indices)),
          owners: upload('display-owners', 'uint32', Uint32Array.from(owners)),
          values: upload(
            'display-values',
            'uint32',
            Uint32Array.from({length: count}, (_, parcel) => parcel)
          ),
          triangleCount: owners.length
        }
      : undefined;
    const outline = boundary.length ? upload('display-boundary', 'float32x4', boundary) : undefined;
    return {fill, outline, boundary, halfEdges, count, requiredCount};
  },
  interaction: {
    kind: 'probe',
    hint: 'trace parcel edges',
    rest: [0.2, 0.18],
    resolveAfterRun: true,
    resolve(pointer, {extra}) {
      if (!extra) return {};
      const count = `${extra.count}/${extra.requiredCount} parcels`;
      const hit = findNearestSegment(extra.boundary, pointer.x, pointer.y);
      if (!hit) return {readout: count};
      const start = 4 * hit.index;
      const halfEdge = extra.halfEdges[hit.index];
      return {
        glyphs: [
          {
            shape: 'arrow',
            from: [extra.boundary[start], extra.boundary[start + 1]],
            to: [extra.boundary[start + 2], extra.boundary[start + 3]]
          }
        ],
        spotlight: null,
        readout: `Edge ${halfEdge >>> 1} ${halfEdge & 1 ? 'rev.' : 'fwd.'} · ${count}`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'lines', segments: outputs.streets, context: true, radius: 1.5},
    ...(extra?.fill ? [{layer: 'polygons' as const, ...extra.fill, alpha: 0.55}] : []),
    ...(extra?.outline
      ? [
          {
            layer: 'lines' as const,
            segments: extra.outline,
            color: [...theme.categories[0], 1] as const,
            radius: 1.4
          }
        ]
      : [])
  ]
});
