// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {ToolRun} from '../types';
import {getFeatureRowIssue, getGeometryCapacityIssue, samePlanarPosition} from './gv-2-limits';

const MAXIMUM_POLYGON_FEATURES = 256;
type SimplifySelection = Pick<ToolRun, 'layer' | 'rows' | 'engine' | 'device'>;

export function* getOpenRingVertices(ring: number[][]) {
  // Closing duplicates belong to the same cyclic run as the first vertex.
  let end = ring.length - 1;
  while (end > 1 && samePlanarPosition(ring[0], ring[end - 1])) end--;
  for (let vertex = 0; vertex < end; vertex++) {
    if (vertex === 0 || !samePlanarPosition(ring[vertex - 1], ring[vertex])) yield ring[vertex];
  }
}

function getSimplifyGeometryIssue(geometry: MapFeature['geometry']) {
  if (geometry.type === 'Polygon' && geometry.coordinates.length <= 2) return undefined;
  if (geometry.type === 'Polygon' || geometry.type === 'MultiPolygon')
    return 'WebGPU simplification supports single polygons with at most one hole. Choose CPU for multipart polygons or multiple holes.';
  if (geometry.type === 'LineString') {
    const first = geometry.coordinates[0];
    const last = geometry.coordinates.at(-1);
    if (first && last && !samePlanarPosition(first, last)) return undefined;
  }
  return 'WebGPU simplification supports open single-part lines and polygons. Choose CPU for closed or multipart lines.';
}

export function getLineSimplificationSizing(vertexCount: number, lineCount: number) {
  return {
    largestBuffer: Math.max(8 * vertexCount, 4 * (lineCount + 1)),
    workingBytes: 112 * vertexCount + 8 * lineCount
  };
}

export function getPolygonSimplificationSizing(vertexCount: number) {
  const pairCapacity = Math.max(256, 8 * vertexCount);
  return {
    pairCapacity,
    largestBuffer: Math.max(32 * vertexCount, 16 * pairCapacity),
    workingBytes: 1536 * vertexCount + 160 * pairCapacity
  };
}

export function getSimplifySelectionIssue({layer, rows, device}: SimplifySelection) {
  const rowIssue = getFeatureRowIssue(rows.length);
  if (rowIssue) return rowIssue;
  let polygonCount = 0;
  let lineCount = 0;
  let lineVertexCount = 0;
  for (const row of rows) {
    const feature = layer.features[row];
    if (!feature) continue;
    const {geometry} = feature;
    const issue = getSimplifyGeometryIssue(geometry);
    if (issue) return issue;
    if (geometry.type === 'LineString') {
      lineCount++;
      lineVertexCount += geometry.coordinates.length;
    } else if (geometry.type === 'Polygon') {
      if (++polygonCount > MAXIMUM_POLYGON_FEATURES)
        return `The WebGPU simplification limit is ${MAXIMUM_POLYGON_FEATURES} polygon features per selection. Filter the selection or choose CPU.`;
      let count = 0;
      for (const ring of geometry.coordinates) {
        for (const _vertex of getOpenRingVertices(ring)) count++;
      }
      const {largestBuffer, workingBytes} = getPolygonSimplificationSizing(count);
      const capacityIssue = getGeometryCapacityIssue(
        'GPUCoverageSimplification',
        largestBuffer,
        workingBytes,
        device?.limits
      );
      if (capacityIssue) return capacityIssue;
    }
  }
  const {largestBuffer, workingBytes} = getLineSimplificationSizing(lineVertexCount, lineCount);
  return getGeometryCapacityIssue(
    'GPULineSimplification',
    largestBuffer,
    workingBytes,
    device?.limits
  );
}

export function supportsSimplifySelection(input: SimplifySelection) {
  const issue = getSimplifySelectionIssue(input);
  if (issue && input.engine === 'WebGPU') throw new Error(issue);
  return !issue;
}
