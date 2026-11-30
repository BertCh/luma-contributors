// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPointInPolygonJoin,
  GPUSpatialJoinPrepared
} from '../../../src/gpu-spatial-analysis/spatial-join/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  buildPolygonFeatureArrays,
  createRandom,
  type OraclePolygonFeature
} from './spatial-join-oracle';
import {createPolygonJoinRun} from './spatial-join-sort-utils';

type Point = [number, number];

/** Jagged "circle" with many vertices: shells with strong y-variation and a hole. */
export function createJaggedPolygon(
  centerX: number,
  centerY: number,
  radius: number,
  vertexCount: number,
  seed: number
): OraclePolygonFeature[number] {
  const random = createRandom(seed);
  const ring = (scale: number, count: number) =>
    Array.from({length: count}, (_, index) => {
      const angle = (index / count) * Math.PI * 2;
      const wobble = 1 + 0.25 * Math.sin(17 * angle) + 0.1 * (random() - 0.5);
      return [
        Math.fround(centerX + Math.cos(angle) * radius * scale * wobble),
        Math.fround(centerY + Math.sin(angle) * radius * scale * wobble)
      ];
    });
  return [ring(1, vertexCount), ring(0.3, Math.max(8, Math.floor(vertexCount / 50)))];
}

/** Five 50,000-vertex shells, each with a 1,000-vertex hole. */
function createLargeScene(pointCount: number): {features: OraclePolygonFeature[]; points: Point[]} {
  const features: OraclePolygonFeature[] = Array.from({length: 5}, (_, index) => [
    createJaggedPolygon(index * 30, 0, 12, 50_000, 500 + index)
  ]);
  const random = createRandom(901);
  const points: Point[] = Array.from({length: pointCount}, () => [
    Math.fround(random() * 150 - 15),
    Math.fround(random() * 30 - 15)
  ]);
  return {features, points};
}

/** Prepared join run: the index (BVH and slabs) is built once, encodings only query. */
function createPreparedRun(
  device: Device,
  features: OraclePolygonFeature[],
  points: Point[],
  options: {edgeSlabs: boolean; candidateCapacity: number}
) {
  const graph = new GPUCommandGraph(device, {id: 'edge-slabs-prepared'});
  const arrays = buildPolygonFeatureArrays(features);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32x2' | 'uint32'>(
    name: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      name,
      buffer,
      format,
      format === 'uint32' ? values.length : values.length / 2
    );
  };
  const polygons = {
    kind: 'polygons',
    positions: input('positions', arrays.polygonPositions, 'float32x2'),
    featureOffsets: input('feature-offsets', arrays.featureOffsets, 'uint32'),
    polygonOffsets: input('polygon-offsets', arrays.polygonOffsets, 'uint32'),
    ringOffsets: input('ring-offsets', arrays.ringOffsets, 'uint32')
  } as const;
  const featureRows = createOutputBuffer(device, points.length);
  const overflow = createOutputBuffer(device, 1);
  buffers.push(featureRows, overflow);
  const prepared = new GPUSpatialJoinPrepared({
    id: 'edge-slabs-prepared',
    geometry: polygons,
    edgeSlabs: options.edgeSlabs
  });
  graph.add(prepared);
  graph.add(
    new GPUPointInPolygonJoin({
      id: 'edge-slabs-prepared-join',
      points: {
        kind: 'points',
        positions: input('points', Float32Array.from(points.flat()), 'float32x2')
      },
      polygons,
      prepared,
      candidateCapacity: options.candidateCapacity,
      output: {
        pointFeatureIds: importGraphBuffer(graph, 'ids', featureRows, 'uint32', points.length),
        status: {overflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1)}
      }
    })
  );
  const compiled = graph.compile();
  return {
    encodeAndWait: async () => {
      submitGraph(device, compiled, undefined);
      await readUint32(overflow, 1);
    },
    read: async () => {
      submitGraph(device, compiled, undefined);
      return [...(await readUint32(featureRows, points.length))];
    },
    destroy: () => {
      compiled.destroy();
      prepared.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

export function createLargeEdgeSlabRuns(
  device: Device,
  pointCount: number,
  candidateCapacity: number
) {
  const {features, points} = createLargeScene(pointCount);
  const plain = {
    walk: createPolygonJoinRun(device, features, points, {
      spatialSort: true,
      candidateCapacity,
      boundaryRule: 'half-open',
      edgeSlabs: false
    }),
    slabs: createPolygonJoinRun(device, features, points, {
      spatialSort: true,
      candidateCapacity,
      boundaryRule: 'half-open',
      edgeSlabs: true
    })
  };
  const prepared = {
    walk: createPreparedRun(device, features, points, {edgeSlabs: false, candidateCapacity}),
    slabs: createPreparedRun(device, features, points, {edgeSlabs: true, candidateCapacity})
  };
  return {plain, prepared};
}
