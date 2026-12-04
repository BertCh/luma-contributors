// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  TileFeatureMergePlan,
  type TileFeatureMergeTile
} from '@luma-contributors/analysis/geospatial-analysis';
import {
  GPUTileFeatureMerge,
  type GPUTileFeatureMergeOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {findNearestSegment} from '../../pick';
import {parameters} from './tile-feature-merge.parameters';

const SNAP_CELLS = [1 / 16, 1 / 2, 2];
const BOUNDARY_CAPACITY = 128;
const RING_CAPACITY = 16;
const VERTEX_CAPACITY = 128;
const MERGED_COLOR = [0.03, 0.69, 0.62, 1] as const;
const UNKEYED_COLOR = [0.94, 0.47, 0.12, 1] as const;

type Position = [number, number];

function rectangle(west: number, south: number, east: number, north: number): Position[] {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
}

function readWord(bytes: Uint8Array): number {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
}

function allocateDestinations(builder: RunBuilder, groupIndex: number) {
  const allocate = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => builder.allocate(`group-${groupIndex}-${name}`, format, length);
  const word = (name: string) => allocate(name, 'uint32', 1);
  const endpoints = allocate('boundary', 'float32x4', BOUNDARY_CAPACITY);
  const boundaryCount = word('boundary-count');
  const overflow = word('overflow');
  const candidateOverflow = word('candidate-overflow');
  const output: GPUTileFeatureMergeOutput = {
    geometry: {
      kind: 'polygons',
      positions: allocate('positions', 'float32x2', VERTEX_CAPACITY).view,
      featureOffsets: allocate('feature-offsets', 'uint32', RING_CAPACITY + 1).view,
      polygonOffsets: allocate('polygon-offsets', 'uint32', RING_CAPACITY + 1).view,
      ringOffsets: allocate('ring-offsets', 'uint32', RING_CAPACITY + 1).view
    },
    status: {
      count: word('count').view,
      overflow: overflow.view,
      candidateOverflow: candidateOverflow.view
    },
    boundary: {
      endpoints: endpoints.view,
      operandIds: allocate('boundary-operands', 'uint32', BOUNDARY_CAPACITY).view,
      sourceFeatureIds: allocate('boundary-sources', 'uint32', BOUNDARY_CAPACITY).view,
      status: {
        count: boundaryCount.view,
        requiredCount: word('boundary-required-count').view,
        overflow: word('boundary-overflow').view,
        candidateOverflow: word('boundary-candidate-overflow').view
      }
    }
  };
  return {output, endpoints, boundaryCount, overflow, candidateOverflow};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['vertexTolerance', 'featureIdIsStable'],
  caption:
    'Two synthetic decoded building tiles. The dissolved outline keeps the courtyard and drops the buffer-only part.',
  createInputs({world}) {
    // Adapt the courtyard, detached part and buffered overlap from the GPU spec.
    // Fractional coordinates make the coarser snap settings visible.
    const left = [
      [rectangle(4.25, 2.25, 10, 9.75), rectangle(6, 4, 9, 8).reverse()],
      [rectangle(9, 0.25, 10, 1)]
    ];
    const right = [
      [rectangle(6, 2.25, 12.5, 9.75), rectangle(7, 4, 10, 8).reverse()],
      [rectangle(13, 2, 15, 3.5)]
    ];
    const feature = (polygons: Position[][][], toTile: (position: Position) => Position) => ({
      id: 'parcel/42',
      properties: {layerName: 'buildings'},
      geometry: {
        type: 'MultiPolygon',
        coordinates: polygons.map(polygon => polygon.map(ring => ring.map(toTile)))
      }
    });
    const tiles: TileFeatureMergeTile[] = [
      {
        provider: 'synthetic',
        tileId: 'left',
        coordinates: 'planar',
        coreBounds: [0, 0, 4, 6],
        transform: {scale: [2, -2], translation: [0, 12]},
        data: [feature(left, ([x, y]) => [x / 2, (12 - y) / 2])]
      },
      {
        provider: 'synthetic',
        tileId: 'right',
        coordinates: 'planar',
        coreBounds: [0, 0, 8, 12],
        transform: {scale: [1, 1], translation: [8, 0]},
        data: [feature(right, ([x, y]) => [x - 8, y])]
      }
    ];
    const scale = Math.min(world.width / 15, 1 / 13);
    const project = (x: number, y: number): Position => [
      world.width / 2 + (x - 9) * scale,
      0.5 + (y - 6) * scale
    ];
    const rawSegments = [...left, ...right].flatMap(polygon =>
      polygon.flatMap(ring =>
        ring.slice(1).flatMap(([x, y], index) => [...project(...ring[index]), ...project(x, y)])
      )
    );
    const seam = new Float32Array([...project(8, 0), ...project(8, 12)]);
    return {tiles, project, rawSegments: Float32Array.from(rawSegments), seam};
  },
  build(builder, inputs, values) {
    const plan = new TileFeatureMergePlan({
      tiles: inputs.tiles.map(tile => ({
        ...tile,
        featureIdIsStable: values.featureIdIsStable === 1
      })),
      vertexTolerance: SNAP_CELLS[values.vertexTolerance]
    });
    const groups = plan.groups.map((group, groupIndex) => {
      const destinations = allocateDestinations(builder, groupIndex);
      const merge = builder.own(
        new GPUTileFeatureMerge(builder.graph, {
          plan,
          groupIndex,
          capacity: {intersections: 128, nodedSegments: 128},
          output: destinations.output
        })
      );
      builder.graph.add(merge);
      return {group, ...destinations};
    });
    return {
      outputs: {
        groups,
        raw: builder.upload('buffered-footprints', 'float32x4', inputs.rawSegments),
        seam: builder.upload('tile-seam', 'float32x4', inputs.seam)
      }
    };
  },
  async afterRun({read, upload, inputs, outputs}) {
    const boundaries = await Promise.all(
      outputs.groups.map(async destinations => {
        const [countBytes, overflowBytes, candidateBytes, segmentBytes] = await Promise.all([
          read(destinations.boundaryCount),
          read(destinations.overflow),
          read(destinations.candidateOverflow),
          read(destinations.endpoints)
        ]);
        const count = readWord(countBytes);
        if (!count || readWord(overflowBytes) || readWord(candidateBytes)) return null;
        const coordinates = new DataView(
          segmentBytes.buffer,
          segmentBytes.byteOffset,
          segmentBytes.byteLength
        );
        const segments = new Float32Array(count * 4);
        for (let endpoint = 0; endpoint < count * 2; endpoint++) {
          const offset = endpoint * 8;
          const x = coordinates.getFloat32(offset, true);
          const y = coordinates.getFloat32(offset + 4, true);
          segments.set(inputs.project(x, y), endpoint * 2);
        }
        return {segments, group: destinations.group};
      })
    );
    return {
      outputs,
      boundaries: boundaries.flatMap((boundary, index) =>
        boundary
          ? [
              {
                ...boundary,
                buffer: upload(`visible-boundary-${index}`, 'float32x4', boundary.segments)
              }
            ]
          : []
      )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect merged edges',
    rest: [0.5, 0.5],
    resolveAfterRun: true,
    resolve(pointer, {extra, outputs}) {
      if (extra?.outputs !== outputs) return {};
      let nearest: ReturnType<typeof findNearestSegment> = null;
      let selected: (typeof extra.boundaries)[number] | undefined;
      for (const boundary of extra.boundaries) {
        const hit = findNearestSegment(boundary.segments, pointer.x, pointer.y);
        if (hit && (!nearest || hit.distance < nearest.distance)) {
          nearest = hit;
          selected = boundary;
        }
      }
      if (!nearest || !selected) return {};
      const {identity, sources, approximation} = selected.group;
      return {
        glyphs: [{shape: 'ring', at: nearest.point, radius: 0.024}],
        readout: identity
          ? `${sources.length} tile rows · ${approximation ? 'approximate' : identity.featureId}`
          : `Unresolved ID · ${sources[0].tileId} tile`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.raw, radius: 1, alpha: 0.55},
    {layer: 'lines', context: true, segments: outputs.seam, radius: 1, alpha: 0.6},
    ...(extra?.outputs === outputs ? extra.boundaries : []).map(({buffer, group}) => ({
      layer: 'lines' as const,
      segments: buffer,
      radius: 2.5,
      color: group.identity ? MERGED_COLOR : UNKEYED_COLOR
    }))
  ]
});
