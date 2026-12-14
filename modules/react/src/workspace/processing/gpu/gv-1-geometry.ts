// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView
} from '@luma.gl/graph/api';
import {
  GPUGeometryValidity,
  GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK,
  type GPUGeometryMeasuresProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import {getGeometryKind, type Coordinate} from '../../../map/projection';
import {allocate, submitMoranCommands} from '../../../statistics/commands';
import {getInputKind} from '../../input-kind';
import type {MapDataset} from '../../session';
import {getGrid, type RasterGrid} from '../raster-grid';
import type {ToolInput, ToolRun} from '../types';
import {getPointPositions} from '../vector-common';
import {publishGridPrecision} from './gr-1-precision';
import {getFloat32Summary, getPreservedFieldSummary} from './gv-7-precision';
import {checkStatusWord, packLineVertices, packPolygonRings, readUint32Buffer} from './pack';

type GeometryKind = ReturnType<typeof getGeometryKind>;
type GeometryPacking = 'planar' | 'geographic' | 'topology' | 'label';
type GeometryPointTool = 'centers' | 'centroid' | 'interior-point';
export type GeometryPointReadback = {position: Coordinate; origin: Coordinate};
type GridCell = {index: number; center: Coordinate};

export function getGeometryDevice({device, signal}: ToolRun) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('A live shared WebGPU device is required.');
  return device;
}

function packPointGeometry(input: ToolInput) {
  // Keep a separate frame for each feature, including singleton points at the poles.
  // The shared planar point packer uses a single origin for the whole selection.
  const features = input.rows.map(row => getPointPositions(input.layer.features[row]));
  const origins: Coordinate[] = features.map(([[longitude, latitude]]) => [longitude, latitude]);
  const featureOffsets = new Uint32Array(features.length + 1);
  for (const [index, positions] of features.entries())
    featureOffsets[index + 1] = featureOffsets[index] + positions.length;
  const vertices = new Float32Array(featureOffsets[features.length] * 2);
  let offset = 0;
  for (const [index, positions] of features.entries()) {
    const [longitude, latitude] = origins[index];
    for (const position of positions) {
      vertices[offset++] = position[0] - longitude;
      vertices[offset++] = position[1] - latitude;
    }
  }
  return {vertices, featureOffsets, origins, origin: origins[0]};
}

export function packGeometryBatch(
  input: ToolInput,
  kind: GeometryKind,
  mode: GeometryPacking = 'planar'
) {
  const origin: Coordinate | undefined = mode === 'geographic' ? [0, 0] : undefined;
  const magnitudes = mode === 'label' ? new Map<number, number>() : undefined;
  const checkPosition: Parameters<typeof packPolygonRings>[3] =
    mode === 'topology' || mode === 'label'
      ? (row, original, packed, previous) => {
          if (previous && Math.abs(original[0] - previous[0]) > 180)
            throw new Error('Split edges that cross the date line before a planar operation.');
          if (magnitudes)
            magnitudes.set(
              row,
              Math.max(magnitudes.get(row) ?? 0, Math.abs(packed[0]), Math.abs(packed[1]))
            );
        }
      : undefined;
  try {
    switch (kind) {
      case 'point':
        return {...packPointGeometry(input), geometryType: 'points' as const};
      case 'line':
        return {
          ...packLineVertices(input, origin, undefined, checkPosition),
          geometryType: 'lines' as const
        };
      case 'polygon': {
        const packed = packPolygonRings(input, origin, undefined, checkPosition);
        // Bound float32 packing and float64 restoration using the values uploaded to WebGPU.
        const restorationError = Math.hypot(...packed.origin) * Number.EPSILON;
        const clearanceLimits =
          magnitudes &&
          input.rows.map(row =>
            Math.fround((magnitudes.get(row) ?? 0) * 2 ** -22 + restorationError)
          );
        return {...packed, clearanceLimits, geometryType: 'polygons' as const};
      }
    }
  } catch (cause) {
    throw new Error(
      `${cause instanceof Error ? cause.message : cause} Choose CPU to use the source coordinates.`,
      {cause}
    );
  }
}

type GeometryFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32';
type GeometryStorage = {
  graph: GPUCommandGraph;
  storage: <Format extends GeometryFormat>(
    name: string,
    format: Format,
    data: number | Float32Array | Uint32Array
  ) => {buffer: Buffer; view: GPUGraphDataView<Format>};
};

export function bindGeometry(
  {storage}: GeometryStorage,
  geometry: ReturnType<typeof packGeometryBatch>
): GPUGeometryMeasuresProps {
  const positions = storage('positions', 'float32x2', geometry.vertices).view;
  const featureOffsets = storage('features', 'uint32', geometry.featureOffsets).view;
  switch (geometry.geometryType) {
    case 'points':
      return {geometryType: 'points', positions, featureOffsets};
    case 'lines':
      return {
        geometryType: 'lines',
        positions,
        featureOffsets,
        lineOffsets: storage('lines', 'uint32', geometry.lineOffsets).view
      };
    case 'polygons':
      return {
        geometryType: 'polygons',
        positions,
        featureOffsets,
        ringOffsets: storage('rings', 'uint32', geometry.ringOffsets).view,
        polygonOffsets: storage('polygons', 'uint32', geometry.polygonOffsets).view
      };
  }
}

type PolygonLayout = Extract<GPUGeometryMeasuresProps, {geometryType: 'polygons'}>;

/** The contributor computes moments in the first vertex's frame. Give each polygon its own
 * moment origin, and reduce part areas, lengths and centroids in the contributor's group pass. */
export function groupPolygonParts(featureOffsets: Uint32Array) {
  const partCount = featureOffsets[featureOffsets.length - 1];
  const groupCount = featureOffsets.length - 1;
  if (partCount === groupCount) return undefined;
  const partOffsets = Uint32Array.from({length: partCount + 1}, (_, index) => index);
  const groups = new Uint32Array(partCount);
  for (let row = 0; row < groupCount; row++)
    groups.fill(row, featureOffsets[row], featureOffsets[row + 1]);
  return {partOffsets, groups, groupCount};
}

export function bindPolygonParts(
  {storage}: GeometryStorage,
  polygons: PolygonLayout,
  featureOffsets: Uint32Array
) {
  const grouping = groupPolygonParts(featureOffsets);
  if (!grouping) return undefined;
  const {partOffsets, groups, groupCount} = grouping;
  return {
    polygons: {...polygons, featureOffsets: storage('polygon-parts', 'uint32', partOffsets).view},
    groupIds: storage('polygon-groups', 'uint32', groups).view,
    groupCount,
    groups
  };
}

export function addGeometryValidity(
  {graph, storage}: GeometryStorage,
  layout: Exclude<GPUGeometryMeasuresProps, {geometryType: 'points'}>,
  count: number,
  intersectionCapacity: number
) {
  const issues = storage('validity-issues', 'uint32', count);
  const overflow = storage('validity-overflow', 'uint32', 1);
  const output = {issueCode: issues.view, status: {overflow: overflow.view}};
  graph.add(
    new GPUGeometryValidity(
      layout.geometryType === 'polygons'
        ? {
            polygons: {...layout, kind: 'polygons'},
            intersectionCapacity,
            ringClosure: 'explicit',
            orientation: 'ignore',
            output
          }
        : {lines: {...layout, kind: 'lines'}, output}
    )
  );
  return async (signal: AbortSignal, rows: readonly number[]) => {
    checkStatusWord(
      await readUint32Buffer(overflow.buffer, signal, 1),
      'GPUGeometryValidity intersection capacity (filter the selection or choose CPU)'
    );
    const codes = await readUint32Buffer(issues.buffer, signal, count);
    const invalid = codes.findIndex(code => (code & GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK) !== 0);
    if (invalid !== -1)
      throw new Error(
        `Invalid geometry at row ${rows[invalid] + 1}. Run Check validity or choose CPU.`
      );
  };
}

export async function runGeometryGraph<Result>(
  input: ToolRun,
  id: string,
  execute: (resources: GeometryStorage & {submit: () => Promise<void>}) => Promise<Result>
) {
  const device = getGeometryDevice(input);
  const {signal} = input;
  const graph = new GPUCommandGraph(device, {id});
  const owned: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    return await execute({
      graph,
      storage(name, format, data) {
        const buffer = allocate(device, owned, id + '-' + name, data);
        const {id: bufferId, byteLength, usage} = buffer;
        const handle = graph.importBuffer({id: bufferId, byteLength, usage}, buffer);
        const width = format === 'float32x4' ? 16 : format === 'float32x2' ? 8 : 4;
        return {
          buffer,
          view: graph.createDataView(handle, {format, length: buffer.byteLength / width})
        };
      },
      async submit() {
        signal.throwIfAborted();
        compiled = await graph.compileAsync();
        signal.throwIfAborted();
        const commands = compiled;
        submitMoranCommands(device, encoder => commands.encode(encoder, {parameters: undefined}));
        signal.throwIfAborted();
      }
    });
  } finally {
    compiled?.destroy();
    graph.destroy();
    for (const buffer of owned) buffer.destroy();
  }
}

export function readGeometryPoint(
  output: Float32Array,
  index: number,
  origin: Coordinate,
  row: number,
  allowBoundaryRounding = true
): Coordinate {
  function restore(local: number, offset: number, limit: number) {
    const position = local + offset;
    // Bound the rounding from the float32 offset and the GPU midpoint or moment.
    const tolerance = allowBoundaryRounding
      ? Math.abs(local) * 2 ** -21 + Math.abs(offset) * 2 * Number.EPSILON
      : 0;
    if (!Number.isFinite(position) || Math.abs(position) > limit + tolerance)
      throw new Error(
        `WebGPU produced no usable point within geographic bounds for row ${row + 1}. Check the geometry or choose CPU.`
      );
    return Math.max(-limit, Math.min(limit, position));
  }
  return [
    restore(output[2 * index], origin[0], 180),
    restore(output[2 * index + 1], origin[1], 90)
  ];
}

function getGeometryPointGrid(input: ToolRun, inferGrid: boolean) {
  const {layer, rows} = input;
  const saved = layer.summary?.some(item => item.label === 'grid');
  if (!saved && (!inferGrid || layer.count > 65_536)) return undefined;
  const kind = getInputKind(layer, rows);
  if (kind !== 'point' && kind !== 'polygon') return undefined;

  // Validate an inferred rectangular grid against the full source so filtering out a
  // column does not change the published dimensions or origin.
  const gridRows =
    !saved && kind === 'polygon' && rows.length < layer.count
      ? layer.features.flatMap((feature, row) => (getGeometryKind(feature) === kind ? [row] : []))
      : rows;
  try {
    const grid = getGrid({...input, rows: gridRows, kind});
    const cellsByRow = new Map<number, GridCell>();
    for (const [index, center] of grid.centers) cellsByRow.set(grid.rows[index], {index, center});
    const cells = rows.map(row => cellsByRow.get(row));
    if (cells.every(cell => cell !== undefined)) return {grid, cells, saved};
  } catch {
    // General geometry stays supported without claiming an unvalidated raster layout.
  }
  return undefined;
}

function restoreGridCenter(
  {position, origin}: GeometryPointReadback,
  {index, center}: GridCell,
  {width, spacing, firstCenter}: RasterGrid,
  row: number,
  tool: GeometryPointTool
): Coordinate | undefined {
  const column = index % width;
  const line = Math.floor(index / width);
  const horizontal = (position[0] - firstCenter[0]) / spacing[0] - column;
  const vertical = (firstCenter[1] - position[1]) / spacing[1] - line;
  if (!(Math.abs(horizontal) < 0.5 && Math.abs(vertical) < 0.5))
    throw new Error(
      `WebGPU returned a point outside the expected grid cell at row ${row + 1}. Choose CPU or a smaller extent.`
    );

  const matchesCenter = center.every((coordinate, axis) => {
    // In the GPU frame, |center - origin| plus a cell span bounds the inputs to
    // the rectangle midpoint and moments. Allow 16 float32 unit roundoffs for
    // packing and calculating that center, plus float64 origin restoration.
    const scale = Math.abs(coordinate - origin[axis]) + spacing[axis];
    const tolerance =
      scale * 2 ** -20 + 2 * Number.EPSILON * (Math.abs(coordinate) + Math.abs(origin[axis]));
    return Math.abs(position[axis] - coordinate) <= tolerance;
  });
  if (matchesCenter) return center;
  // A rectangle can have several equally good label positions. Keep the GPU's
  // choice when it lies in the source cell but differs from the grid center.
  if (tool === 'interior-point') return undefined;
  throw new Error(
    `WebGPU returned a point outside the float32 bound for the expected grid center at row ${row + 1}. Choose CPU or a smaller extent.`
  );
}

export function publishGeometryPoints(
  input: ToolRun,
  name: string,
  contributor: string,
  points: readonly GeometryPointReadback[],
  style: MapDataset['style'],
  tool: GeometryPointTool
): MapDataset {
  const {layer, rows} = input;
  const raster = getGeometryPointGrid(input, tool === 'centers');
  const centers = raster?.cells.map((cell, index) =>
    restoreGridCenter(points[index], cell, raster.grid, rows[index], tool)
  );
  const keepsLattice = raster && centers?.every(center => center !== undefined);
  const summary = keepsLattice ? getPreservedFieldSummary(layer) : getFloat32Summary(layer);
  const dataset: MapDataset = {
    name: `${name} · ${layer.name}`,
    source: `${layer.name} · WebGPU · ${contributor}`,
    style,
    ...(summary && {summary}),
    features: rows.map(
      (row, index): MapFeature => ({
        ...layer.features[row],
        bbox: undefined,
        geometry: {type: 'Point', coordinates: centers?.[index] ?? points[index].position}
      })
    )
  };
  return keepsLattice && !raster.saved
    ? publishGridPrecision(dataset, raster.grid, [], [])
    : dataset;
}
