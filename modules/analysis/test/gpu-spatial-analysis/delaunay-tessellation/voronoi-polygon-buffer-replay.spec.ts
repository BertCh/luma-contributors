// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUVoronoiDiagram} from '../../../src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram';
import {GPUBufferSurface} from '../../../src/gpu-spatial-analysis/polygon-buffer/gpu-buffer-surface';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  createBufferGraph,
  createBufferResult,
  getPolygonsArea,
  isInsidePolygons,
  readResultPolygons
} from '../polygon-buffer/polygon-buffer-test-utils';

it('buffers the live Voronoi cells when the clip window shrinks on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'voronoi-buffer-replay'});
  const buffers = createBufferGraph(device, graph);
  try {
    const positions = buffers.input('sites', Float32Array.of(-2, 1, 2, 1), 'float32x2', 2);
    const triangleWords = buffers.input('triangles', Uint32Array.of(0, 0, 0), 'uint32', 3);
    const triangles = graph.createDataView(triangleWords.buffer, {format: 'uint32x3', length: 1});
    const clipBounds = buffers.output('clip-bounds', 'float32x4', 1);
    const scalar = (name: string) => buffers.output(name, 'uint32', 1);
    const cellCount = scalar('cell-count');
    const cellComplete = scalar('cell-complete');
    const featureOffsets = buffers.output('cell-feature-offsets', 'uint32', 3);
    const polygonOffsets = buffers.output('cell-polygon-offsets', 'uint32', 3);
    const ringOffsets = buffers.output('cell-ring-offsets', 'uint32', 3);
    const geometry = {
      kind: 'polygons' as const,
      positions: buffers.output('cell-positions', 'float32x2', 10).view,
      featureOffsets: featureOffsets.view,
      polygonOffsets: polygonOffsets.view,
      ringOffsets: ringOffsets.view
    };
    graph.add(
      new GPUVoronoiDiagram({
        positions,
        triangles,
        triangleCount: buffers.input('triangle-count', Uint32Array.of(0), 'uint32', 1),
        clipBounds: clipBounds.view,
        output: {
          segments: buffers.output('edge-positions', 'float32x4', 1).view,
          siteIds: graph.createDataView(buffers.output('edge-sites', 'uint32', 2).view.buffer, {
            format: 'uint32x2',
            length: 1
          }),
          status: {
            count: scalar('edge-count').view,
            requiredCount: scalar('edge-required').view,
            overflow: scalar('edge-overflow').view
          },
          polygons: {
            geometry,
            sourceFeatureRows: buffers.output('cell-source-rows', 'uint32', 2).view,
            status: {
              count: cellCount.view,
              requiredCount: scalar('cell-required').view,
              vertexCount: scalar('cell-vertex-count').view,
              requiredVertexCount: scalar('cell-required-vertices').view,
              overflow: scalar('cell-overflow').view,
              complete: cellComplete.view
            }
          }
        }
      })
    );
    const buffered = createBufferResult(buffers, 'buffered-cells', 128, 16, 128);
    graph.add(
      new GPUBufferSurface({
        geometry,
        parameters: buffers.input(
          'buffer-parameters',
          Float32Array.of(0.25, 5, 0, 0),
          'float32',
          4
        ),
        joinStyle: 'mitre',
        quadSegments: 2,
        vertexTolerance: 1 / 1024,
        capacity: {intersections: 256, nodedSegments: 256},
        output: buffered.output
      })
    );

    const compiled = graph.compile();
    try {
      clipBounds.buffer.write(Float32Array.of(-4, 0, 4, 2));
      submitGraph(device, compiled);
      expect(await readUint32(cellCount.buffer, 1)).toEqual([2]);
      expect(await readUint32(cellComplete.buffer, 1)).toEqual([1]);
      expect(await readUint32(ringOffsets.buffer)).toEqual([0, 5, 10]);
      expect(await readUint32(buffered.overflow, 1)).toEqual([0]);
      const initial = await readResultPolygons(buffered);
      expect(isInsidePolygons(-2, 1, initial)).toBe(true);
      expect(isInsidePolygons(2, 1, initial)).toBe(true);

      // The new rectangle is inside row zero's cell. Row one's former position is a
      // probe for the stale second ring if the allocated offset terminal survives.
      clipBounds.buffer.write(Float32Array.of(-3, 0.5, -1, 1.5));
      submitGraph(device, compiled);
      expect(await readUint32(cellCount.buffer, 1)).toEqual([1]);
      expect(await readUint32(cellComplete.buffer, 1)).toEqual([1]);
      expect(await readUint32(buffered.overflow, 1)).toEqual([0]);
      const shrunk = await readResultPolygons(buffered);
      expect(shrunk).toHaveLength(1);
      expect(shrunk[0]).toHaveLength(1);
      expect(isInsidePolygons(-2, 1, shrunk)).toBe(true);
      expect(isInsidePolygons(2, 1, shrunk)).toBe(false);
      // The 2-by-1 clip window grows by 0.25 on each side with mitre joins.
      expect(getPolygonsArea(shrunk)).toBeCloseTo(2.5 * 1.5, 4);
      expect(await readUint32(featureOffsets.buffer)).toEqual([0, 1, 1]);
      expect(await readUint32(polygonOffsets.buffer)).toEqual([0, 1, 1]);
      expect(await readUint32(ringOffsets.buffer)).toEqual([0, 5, 5]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers.buffers) buffer.destroy();
  }
});
