// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  getGPUBufferSurfaceMaximumBoundaryRowCount,
  getGPUOffsetCurveParameterValues,
  GPUBufferSurface,
  planGPUPolygonOverlay,
  type GPUBufferSurfaceProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createGPULocalFrame} from '@luma-contributors/analysis/analysis-core';
import type {MapFeature} from '../../../map/features';
import {hasCrossingEdges} from '../vector-topology';
import type {ToolRun} from '../types';
import {
  BUFFER_QUADRANT_SEGMENTS,
  getBufferSurfaceOrigin,
  getSurfaceBufferSizing,
  type BufferSurfaceGeometry
} from './gv-2-buffer-plan';
import {runVectorGraph} from './gv-2-graph';
import {checkGeometryCapacity, getGeometryPaths} from './gv-2-limits';
import {
  checkStatusWord,
  packLineVertices,
  packPolygonRings,
  readFloat32Buffer,
  readUint32Buffer
} from './pack';

export function checkBufferGeometry(geometry: MapFeature['geometry'], row: number) {
  if (
    getGeometryPaths(geometry).some(path =>
      path.some(
        ([longitude, latitude]) =>
          !Number.isFinite(longitude) ||
          !Number.isFinite(latitude) ||
          Math.abs(longitude) > 180 ||
          Math.abs(latitude) > 90
      )
    ) ||
    hasCrossingEdges(geometry)
  ) {
    throw new Error(
      `The buffer for feature ${row + 1} crosses the antimeridian or a pole. Use a smaller buffer or a great-circle distance query for points.`
    );
  }
}

export function planBufferSurface(device: Device, geometry: BufferSurfaceGeometry) {
  const {
    kind,
    rawVertexCount,
    rawRingCount,
    boundaryRows,
    boundaryCapacity,
    ringCapacity,
    vertexCapacity,
    capacity,
    largestBuffer,
    workingBytes
  } = getSurfaceBufferSizing(geometry);
  const vertexTolerance = 1e-5;
  if (boundaryRows > getGPUBufferSurfaceMaximumBoundaryRowCount(device))
    throw new RangeError(
      'GPUBufferSurface exceeds its boundary row and intersection limit. Choose CPU.'
    );
  checkGeometryCapacity('GPUBufferSurface', device.limits, largestBuffer, workingBytes);
  planGPUPolygonOverlay(device, {
    id: 'GPUBufferSurface',
    left: {vertexCount: rawVertexCount, ringCount: rawRingCount},
    output: {vertexCapacity, ringCapacity, boundaryCapacity},
    operation: 'dissolve',
    capacity,
    vertexTolerance
  });
  return {kind, capacity, vertexTolerance, vertexCapacity, ringCapacity, boundaryCapacity};
}

function projectSurface(geometry: BufferSurfaceGeometry) {
  // Buffer admission checks the radius against this same local frame before dispatch.
  const frame = createGPULocalFrame({origin: getBufferSurfaceOrigin(getGeometryPaths(geometry))});
  const projectPath = (path: number[][]) =>
    path.map(([longitude, latitude]) => frame.project(longitude, latitude));
  switch (geometry.type) {
    case 'LineString':
      return {frame, geometry: {...geometry, coordinates: projectPath(geometry.coordinates)}};
    case 'MultiLineString':
    case 'Polygon':
      return {frame, geometry: {...geometry, coordinates: geometry.coordinates.map(projectPath)}};
    case 'MultiPolygon':
      return {
        frame,
        geometry: {
          ...geometry,
          coordinates: geometry.coordinates.map(polygon => polygon.map(projectPath))
        }
      };
  }
}

export async function runBufferSurface(
  input: ToolRun,
  device: Device,
  feature: MapFeature,
  geometry: BufferSurfaceGeometry,
  plan: ReturnType<typeof planBufferSurface>,
  meters: number,
  row: number
): Promise<MapFeature['geometry']> {
  const {signal, layer} = input;
  const {frame, geometry: projected} = projectSurface(geometry);
  const projectedInput = {
    ...input,
    layer: {...layer, features: [{...feature, geometry: projected}]},
    rows: [0]
  };
  const polygonData =
    plan.kind === 'polygons' ? packPolygonRings(projectedInput, [0, 0]) : undefined;
  const lineData = plan.kind === 'lines' ? packLineVertices(projectedInput, [0, 0]) : undefined;
  const {vertexCapacity, ringCapacity, boundaryCapacity, vertexTolerance, capacity} = plan;
  return runVectorGraph(
    device,
    signal,
    'workspace-buffer-surface',
    async ({graph, storage, submit}) => {
      const scalar = (name: string) => storage(name, 'uint32', 1);
      const positions = storage('output-positions', 'float32x2', vertexCapacity * 2);
      const featureOffsets = storage('output-features', 'uint32', ringCapacity + 1);
      const polygonOffsets = storage('output-polygons', 'uint32', ringCapacity + 1);
      const ringOffsets = storage('output-rings', 'uint32', ringCapacity + 1);
      const count = scalar('feature-count');
      const overflow = scalar('overflow');
      const candidateOverflow = scalar('candidate-overflow');
      const uncertainCount = scalar('uncertain-count');
      const boundaryOverflow = scalar('boundary-overflow');
      const boundaryCandidateOverflow = scalar('boundary-candidate-overflow');
      const source: GPUBufferSurfaceProps['geometry'] = lineData
        ? {
            kind: 'lines',
            positions: storage('positions', 'float32x2', lineData.vertices).view,
            lineOffsets: storage('lines', 'uint32', lineData.lineOffsets).view,
            featureOffsets: storage('features', 'uint32', lineData.featureOffsets).view
          }
        : {
            kind: 'polygons',
            positions: storage('positions', 'float32x2', polygonData!.vertices).view,
            featureOffsets: storage('features', 'uint32', polygonData!.featureOffsets).view,
            polygonOffsets: storage('polygons', 'uint32', polygonData!.polygonOffsets).view,
            ringOffsets: storage('rings', 'uint32', polygonData!.ringOffsets).view
          };
      graph.add(
        new GPUBufferSurface({
          geometry: source,
          spatialContext: frame.spatialContext,
          parameters: storage(
            'parameters',
            'float32',
            getGPUOffsetCurveParameterValues({distance: meters})
          ).view,
          joinStyle: 'round',
          capStyle: 'round',
          quadSegments: BUFFER_QUADRANT_SEGMENTS,
          vertexTolerance,
          capacity,
          output: {
            geometry: {
              kind: 'polygons',
              positions: positions.view,
              featureOffsets: featureOffsets.view,
              polygonOffsets: polygonOffsets.view,
              ringOffsets: ringOffsets.view
            },
            status: {
              count: count.view,
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view,
              uncertainCount: uncertainCount.view
            },
            boundary: {
              endpoints: storage('boundary-endpoints', 'float32x4', boundaryCapacity * 4).view,
              operandIds: storage('boundary-operands', 'uint32', boundaryCapacity).view,
              sourceFeatureIds: storage('boundary-features', 'uint32', boundaryCapacity).view,
              status: {
                count: scalar('boundary-count').view,
                requiredCount: scalar('boundary-required-count').view,
                overflow: boundaryOverflow.view,
                candidateOverflow: boundaryCandidateOverflow.view
              }
            }
          }
        })
      );
      await submit();
      for (const [status, limit] of [
        [overflow, 'output capacity'],
        [candidateOverflow, 'candidate and noding capacity'],
        [boundaryOverflow, 'boundary capacity'],
        [boundaryCandidateOverflow, 'boundary candidate capacity'],
        [uncertainCount, 'uncertain topology']
      ] as const) {
        checkStatusWord(
          await readUint32Buffer(status.buffer, signal, 1),
          'GPUBufferSurface ' + limit + ' (choose CPU)'
        );
      }
      const [featureCount] = await readUint32Buffer(count.buffer, signal, 1);
      if (!featureCount || featureCount > ringCapacity)
        throw new Error(`Could not buffer feature ${row + 1} on WebGPU. Choose CPU.`);
      const featureBounds = await readUint32Buffer(featureOffsets.buffer, signal, featureCount + 1);
      const polygonCount = featureBounds[featureCount];
      if (!polygonCount || polygonCount > ringCapacity)
        throw new Error('GPUBufferSurface returned an invalid polygon count.');
      const polygonBounds = await readUint32Buffer(polygonOffsets.buffer, signal, polygonCount + 1);
      const ringCount = polygonBounds[polygonCount];
      if (!ringCount || ringCount > ringCapacity)
        throw new Error('GPUBufferSurface returned an invalid ring count.');
      const ringBounds = await readUint32Buffer(ringOffsets.buffer, signal, ringCount + 1);
      const vertexCount = ringBounds[ringCount];
      if (!vertexCount || vertexCount > vertexCapacity)
        throw new Error('GPUBufferSurface returned an invalid vertex count.');
      const coordinates = await readFloat32Buffer(positions.buffer, signal, 2 * vertexCount);
      const geographic = frame.unprojectArray(coordinates);
      const polygons = Array.from({length: polygonCount}, (_, polygon) => {
        const rings: number[][][] = [];
        for (let ring = polygonBounds[polygon]; ring < polygonBounds[polygon + 1]; ring++) {
          const vertices: number[][] = [];
          for (let vertex = ringBounds[ring]; vertex < ringBounds[ring + 1]; vertex++)
            vertices.push([geographic[2 * vertex], geographic[2 * vertex + 1]]);
          if (vertices.length < 4) throw new Error('GPUBufferSurface returned an incomplete ring.');
          rings.push(vertices);
        }
        if (!rings.length) throw new Error('GPUBufferSurface returned an incomplete polygon.');
        return rings;
      });
      const result: MapFeature['geometry'] =
        polygons.length === 1
          ? {type: 'Polygon', coordinates: polygons[0]}
          : {type: 'MultiPolygon', coordinates: polygons};
      checkBufferGeometry(result, row);
      return result;
    },
    'GPUBufferSurface'
  );
}
