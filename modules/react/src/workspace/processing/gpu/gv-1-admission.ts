// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getGeometryKind} from '../../../map/projection';
import type {ToolInput, ToolRun} from '../types';

type GeometryKind = ReturnType<typeof getGeometryKind>;
export type GeometryTask = 'measure' | 'centers' | 'centroid' | 'interior-point';
type GeometrySelection = {rows: number[]; outputRows: number[]};
type BufferLimits = Pick<Device['limits'], 'maxBufferSize' | 'maxStorageBufferBindingSize'>;

const MAXIMUM_ROWS = 200_000;
const MAXIMUM_VERTICES = 1_000_000;
const MAXIMUM_GPU_BYTES = 32 * 1024 * 1024;
const MAXIMUM_VALIDITY_PAIRS = 200_000;
const MAXIMUM_VALIDITY_PAIR_CHECKS = 100_000_000;
export const LABEL_SEARCH = {
  initialGridSize: 16,
  refinementGridSize: 8,
  refinementRounds: 6,
  refinementCandidates: 4
} as const;
const LABEL_CELLS =
  LABEL_SEARCH.initialGridSize ** 2 +
  LABEL_SEARCH.refinementGridSize ** 2 *
    LABEL_SEARCH.refinementRounds *
    LABEL_SEARCH.refinementCandidates;
const MAXIMUM_LABEL_CELL_VERTEX_CHECKS = 100_000_000;

/** Bound the packed layout, contributor scratch and label search before allocating any GPU buffers. */
export function selectGeometryBatches(input: ToolInput, task: GeometryTask, limits?: BufferLimits) {
  if (!input.rows.length) throw new Error('Select at least one feature.');
  if (input.rows.length > MAXIMUM_ROWS)
    throw new Error(
      'The WebGPU geometry row limit is 200,000. Filter the selection or choose CPU.'
    );

  const batches: Record<GeometryKind, GeometrySelection> = {
    point: {rows: [], outputRows: []},
    line: {rows: [], outputRows: []},
    polygon: {rows: [], outputRows: []}
  };
  let vertices = 0;
  let parts = 0;
  let rings = 0;
  let polygonVertices = 0;
  let polygonParts = 0;
  let validityPairChecks = 0;
  const checkTopology = task === 'centroid' || task === 'interior-point';

  for (const [outputRow, row] of input.rows.entries()) {
    const feature = input.layer.features[row];
    if (!feature) throw new Error(`Unknown row: ${row}`);
    const kind = getGeometryKind(feature);
    if (task === 'interior-point' && kind !== 'polygon')
      throw new Error('WebGPU interior points require polygons. Choose a polygon selection.');
    const batch = batches[kind];
    batch.rows.push(row);
    batch.outputRows.push(outputRow);
    const {geometry} = feature;
    switch (geometry.type) {
      case 'Point':
        if (task !== 'measure') vertices++;
        break;
      case 'MultiPoint':
        if (task !== 'measure') vertices += geometry.coordinates.length;
        break;
      case 'LineString':
      case 'MultiLineString': {
        const lines =
          geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
        parts += lines.length;
        for (const line of lines) vertices += line.length;
        break;
      }
      case 'Polygon':
      case 'MultiPolygon': {
        const polygons =
          geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
        parts += polygons.length;
        polygonParts += polygons.length;
        const precedingPolygonVertices = polygonVertices;
        for (const polygon of polygons) {
          rings += polygon.length;
          for (const ring of polygon) {
            vertices += ring.length;
            polygonVertices += ring.length;
          }
        }
        if (checkTopology) {
          const featureVertices = polygonVertices - precedingPolygonVertices;
          validityPairChecks += (featureVertices * (featureVertices - 1)) / 2;
          if (validityPairChecks > MAXIMUM_VALIDITY_PAIR_CHECKS)
            throw new Error(
              'WebGPU topology validation exceeds the 100 million possible same-feature segment pairs limit. Filter the selection or choose CPU.'
            );
        }
        break;
      }
    }
    if (vertices > MAXIMUM_VERTICES)
      throw new Error(
        'The WebGPU geometry vertex limit is 1 million. Filter the selection or choose CPU.'
      );
  }

  if (task === 'measure' && !batches.line.rows.length && !batches.polygon.rows.length)
    throw new Error('Measurement requires lines or polygons.');
  if (task === 'interior-point' && vertices * LABEL_CELLS > MAXIMUM_LABEL_CELL_VERTEX_CHECKS)
    throw new Error(
      'WebGPU interior points exceed the 100 million cell–vertex check limit. Filter the selection or choose CPU.'
    );

  const mostRows = Math.max(...Object.values(batches).map(batch => batch.rows.length));
  // Measures use a 16-word statistics row; centers also measure the two corners of each bound.
  // For labels this same allowance covers search and publication scratch.
  const scratchBytes = mostRows * 64;
  const groupedParts = task === 'measure' || task === 'centroid' ? polygonParts : 0;
  const groupRows = groupedParts > batches.polygon.rows.length ? batches.polygon.rows.length : 0;
  // Per-part statistics and radix columns, group statistics, IDs, offsets and area checks.
  const groupBytes = groupRows ? groupedParts * 128 + (groupRows + 1) * 72 : 0;
  const validityVertices = checkTopology ? polygonVertices : 0;
  const leafCapacity = validityVertices ? 2 ** Math.ceil(Math.log2(validityVertices)) : 0;
  const intersectionCapacity = Math.min(MAXIMUM_VALIDITY_PAIRS, validityVertices * 2);
  // Segment table, spatial sort and scan, BVH, ring bounds, pair columns and diagnostics.
  const validityBytes = validityVertices
    ? validityVertices * 72 +
      leafCapacity * 24 +
      rings * 16 +
      intersectionCapacity * 32 +
      (mostRows + 1) * 4 +
      4096
    : 0;
  const positionBytes = vertices * 8;
  const offsetBytes = (parts + rings + input.rows.length + 3) * 4;
  const resultBytes = input.rows.length * (task === 'centers' ? 32 : 16) + 8;
  const bindingLimit = limits && Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
  const bindingBytes = Math.max(
    scratchBytes,
    positionBytes,
    (parts + 1) * 4,
    (rings + 1) * 4,
    groupRows ? groupedParts * 64 : 0,
    validityVertices * 32,
    leafCapacity * 16,
    intersectionCapacity * 4
  );
  if (bindingLimit !== undefined && bindingBytes > bindingLimit)
    throw new Error(
      `WebGPU geometry exceeds the ${bindingLimit}-byte device buffer binding limit. Filter the selection or choose CPU.`
    );
  if (
    positionBytes +
      offsetBytes +
      resultBytes +
      scratchBytes * (task === 'centers' ? 2 : 1) +
      groupBytes +
      validityBytes >
    MAXIMUM_GPU_BYTES
  )
    throw new Error(
      'WebGPU geometry exceeds the 32 MiB buffer budget. Filter the selection or choose CPU.'
    );
  return {batches, intersectionCapacity};
}

/** Automatic dispatch declines a selection whose packing plan cannot run. Explicit dispatch
 * keeps the corresponding limit and recovery guidance before it tries to acquire a device. */
export function supportsGeometrySelection(
  input: ToolInput & Partial<Pick<ToolRun, 'device' | 'engine' | 'signal'>>,
  task: GeometryTask
) {
  input.signal?.throwIfAborted();
  try {
    selectGeometryBatches(input, task, input.device?.limits);
    return true;
  } catch (error) {
    if (input.engine === 'WebGPU') throw error;
    return false;
  }
}
