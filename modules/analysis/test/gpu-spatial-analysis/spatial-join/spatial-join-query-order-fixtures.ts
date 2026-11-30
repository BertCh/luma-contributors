// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNearestFeatureJoin} from '../../../src/gpu-spatial-analysis/spatial-join/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRandom} from './spatial-join-oracle';
import {createSquareFeature} from './spatial-join-sort-utils';

type Point = [number, number];

export function createSegments(count: number, extent: number, seed: number): [Point, Point][] {
  const random = createRandom(seed);
  return Array.from({length: count}, () => {
    const start: Point = [Math.fround(random() * extent), Math.fround(random() * extent)];
    const angle = random() * Math.PI * 2;
    const length = random() * 2;
    return [
      start,
      [
        Math.fround(start[0] + Math.cos(angle) * length),
        Math.fround(start[1] + Math.sin(angle) * length)
      ]
    ];
  });
}

type NeighborRun = {
  encodeAndWait: () => Promise<void>;
  read: () => Promise<{ids: number[]; distanceBits: number[]; counts: number[]; overflow: number}>;
  destroy: () => void;
};

/** Compiles a k-nearest join (segment features, optional `maxDistance`) with `querySort`. */
export function createNeighborRun(
  device: Device,
  segments: [Point, Point][],
  points: Point[],
  options: {neighborCount: number; maxDistance?: number; querySort: boolean}
): NeighborRun {
  const graph = new GPUCommandGraph(device, {id: 'query-order-neighbors'});
  const {neighborCount} = options;
  const pointCount = points.length;
  const featureCount = segments.length;
  const buffers: Buffer[] = [];
  const input = (name: string, values: Float32Array, length: number) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, 'float32x2', length);
  };
  const output = <Format extends 'uint32' | 'float32'>(
    name: string,
    length: number,
    format: Format
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const neighborIds = output('ids', pointCount * neighborCount, 'uint32');
  const distances = output('distances', pointCount * neighborCount, 'float32');
  const counts = output('counts', pointCount, 'uint32');
  const overflow = output('overflow', 1, 'uint32');
  const maxDistance =
    options.maxDistance === undefined
      ? undefined
      : new GPUParameterBuffer(device, {
          id: 'max-distance',
          format: 'float32',
          length: 1,
          values: Float32Array.of(options.maxDistance)
        });
  graph.add(
    new GPUNearestFeatureJoin({
      id: 'query-order-neighbors',
      queries: {
        kind: 'points',
        positions: input('points', Float32Array.from(points.flat()), pointCount)
      },
      features: {
        kind: 'segments',
        starts: input(
          'starts',
          Float32Array.from(segments.flatMap(([start]) => start)),
          featureCount
        ),
        ends: input('ends', Float32Array.from(segments.flatMap(([, end]) => end)), featureCount)
      },
      neighborCount,
      radius: maxDistance?.importToGraph(graph),
      spatialSort: true,
      querySort: options.querySort,
      output: {
        neighborIds: neighborIds.view,
        neighborDistances: distances.view,
        neighborCounts: counts.view,
        status: {overflow: overflow.view}
      }
    })
  );
  const compiled = graph.compile();
  const encode = () => submitGraph(device, compiled, undefined);
  return {
    encodeAndWait: async () => {
      encode();
      await readUint32(overflow.buffer, 1);
    },
    read: async () => {
      encode();
      return {
        ids: [...(await readUint32(neighborIds.buffer, pointCount * neighborCount))],
        // Distances are compared as bit patterns: the results must be bitwise identical.
        distanceBits: [...(await readUint32(distances.buffer, pointCount * neighborCount))],
        counts: [...(await readUint32(counts.buffer, pointCount))],
        overflow: (await readUint32(overflow.buffer, 1))[0]
      };
    },
    destroy: () => {
      compiled.destroy();
      maxDistance?.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

export function createClusteredQueryScene(pointCount: number) {
  const columns = 224;
  const squares = Array.from({length: columns * columns}, (_, index) =>
    createSquareFeature(index % columns, Math.floor(index / columns), 0.8)
  );
  const random = createRandom(141);
  const centers = Array.from({length: 200}, () => [random() * columns, random() * columns]);
  const points: Point[] = Array.from({length: pointCount}, () => {
    const [centerX, centerY] = centers[Math.floor(random() * centers.length)];
    return [
      Math.fround(Math.min(columns, Math.max(0, centerX + (random() - 0.5) * 8))),
      Math.fround(Math.min(columns, Math.max(0, centerY + (random() - 0.5) * 8)))
    ];
  });
  // Input order is a shuffle of cluster membership, i.e. incoherent, the case the sort targets.
  return {columns, squares, points};
}
