// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GpuChartSeries} from '../types';
import type {PolygonsRunLayer, RunBuffer, RunLayer} from './define-run';
import type {RunRead} from './run-readbacks';

const MAXIMUM_ROWS = 4096;
const LAYER_BATCH_SIZE = 4;

export const MORAN_QUADRANT_LABELS = [
  'Not significant',
  'High–high',
  'Low–high',
  'Low–low',
  'High–low',
  'Untested'
] as const;

export function getMoranQuadrant(quadrant: number, zScore: number) {
  return Number.isFinite(zScore) ? quadrant : MORAN_QUADRANT_LABELS.length - 1;
}

/** Status for a polygon output that publishes one value per emitted polygon. */
export type CountedPolygonLayer = PolygonsRunLayer & {
  valueStatus: {count: RunBuffer; overflow: RunBuffer; converged?: RunBuffer};
};
type ChartSnapshotSeries = GpuChartSeries & {validCount?: number};

function hasValueStatus(layer: RunLayer): layer is CountedPolygonLayer {
  return layer.layer === 'polygons' && 'valueStatus' in layer;
}

export function isDisplayValue(value: number, format: SceneColumn['format']) {
  return format === 'uint32'
    ? value !== 0xffffffff
    : Number.isFinite(value) && Math.abs(value) < 1e20;
}

const readDirect: RunRead = ({buffer}, offset, length) => buffer.readAsync(offset, length);

type SceneColumn = {
  label: string;
  buffer: Buffer;
  format: 'float32' | 'uint32' | 'sint32';
  count: number;
  view?: 'categories' | 'histogram' | 'profile' | 'cumulative';
  categories?: Readonly<Record<number, string>>;
};

/** Only the host's explicit snapshot action calls these readers. Keep palette no-data out of statistics. */
export async function readSceneValues(
  {label, buffer, format, count, view, categories}: SceneColumn,
  read: RunRead = readDirect
): Promise<GpuChartSeries> {
  const length = Math.min(count, MAXIMUM_ROWS);
  const values = new Float64Array(length);
  if (length) {
    const bytes = await read({buffer}, 0, length * 4);
    const ArrayType: new (
      buffer: ArrayBufferLike,
      offset: number,
      length: number
    ) => Float32Array | Uint32Array | Int32Array =
      format === 'float32' ? Float32Array : format === 'uint32' ? Uint32Array : Int32Array;
    const words = new ArrayType(bytes.buffer, bytes.byteOffset, length);
    for (let index = 0; index < length; index++) {
      const value = words[index];
      values[index] = isDisplayValue(value, format) || categories?.[value] ? value : NaN;
    }
  }
  return {label, values, totalCount: count, view, categories};
}

export async function readSegmentLengths(
  buffer: Buffer,
  count: Buffer | number,
  read: RunRead = readDirect
): Promise<GpuChartSeries> {
  const capacity = Math.floor(buffer.byteLength / 16);
  const [bytes, totalCount] = await Promise.all([
    read({buffer}, 0, Math.min(MAXIMUM_ROWS, capacity) * 16),
    readCount(count, capacity, read)
  ]);
  const values = new Float64Array(Math.min(MAXIMUM_ROWS, totalCount));
  const points = new Float32Array(bytes.buffer, bytes.byteOffset, values.length * 4);
  for (let index = 0; index < values.length; index++) {
    const start = index * 4;
    values[index] = Math.hypot(
      points[start + 2] - points[start],
      points[start + 3] - points[start + 1]
    );
  }
  return {label: 'Segment length in display coordinates', values, totalCount, view: 'histogram'};
}

async function readCount(count: Buffer | number, capacity: number, read: RunRead) {
  if (typeof count === 'number') return Math.min(count, capacity);
  return Math.min(capacity, await readWord({buffer: count}, read));
}

async function readWord(source: {buffer: Buffer}, read: RunRead) {
  const bytes = await read(source, 0, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
}

async function readPolygonValueCount(layer: CountedPolygonLayer, read: RunRead) {
  const {count, overflow, converged} = layer.valueStatus;
  const [validCount, overflowFlag, convergenceFlag] = await Promise.all([
    readWord(count, read),
    readWord(overflow, read),
    converged ? readWord(converged, read) : 1
  ]);
  if (convergenceFlag !== 1) throw new Error('Isochrone routing did not converge.');
  if (overflowFlag !== 0 || validCount > layer.values.length) {
    throw new Error('Polygon triangles exceeded output capacity.');
  }
  return validCount;
}

async function readLayer(
  layer: RunLayer,
  read: RunRead,
  groups: Map<Buffer, symbol>
): Promise<ChartSnapshotSeries | undefined> {
  const values =
    ('segmentValues' in layer && layer.segmentValues) || ('values' in layer && layer.values);
  if (
    values &&
    (values.format === 'float32' || values.format === 'uint32' || values.format === 'sint32')
  ) {
    const count =
      layer.layer === 'lines'
        ? (layer.count ?? layer.segments.length)
        : layer.layer === 'dots'
          ? (layer.count ?? layer.positions.length)
          : layer.layer === 'segments'
            ? layer.segmentValues
              ? layer.edges.length
              : layer.nodes.length
            : layer.layer === 'raster'
              ? layer.rows * layer.columns
              : values.length;
    const validCount = hasValueStatus(layer) ? await readPolygonValueCount(layer, read) : undefined;
    const length =
      validCount ??
      (await readCount(typeof count === 'number' ? count : count.buffer, values.length, read));
    const view =
      layer.layer === 'chart'
        ? 'profile'
        : 'ramp' in layer && layer.ramp
          ? layer.ramp === 'categorical'
            ? 'categories'
            : undefined
          : values.format === 'uint32'
            ? 'categories'
            : undefined;
    const column = await readSceneValues(
      {label: values.id, buffer: values.buffer, format: values.format, count: length, view},
      read
    );
    column.field = values.id.replace(/-([a-z])/g, (_, letter: string) => letter.toUpperCase());
    // Only the same backing rows establish alignment. Equal counts or grid sizes do not.
    const rows =
      layer.layer === 'dots'
        ? layer.positions
        : layer.layer === 'lines'
          ? layer.segments
          : layer.layer === 'segments'
            ? layer.segmentValues
              ? layer.edges
              : layer.nodes
            : layer.layer === 'polygons'
              ? layer.owners
              : undefined;
    if (rows) {
      column.rowGroup = groups.get(rows.buffer) ?? Symbol();
      groups.set(rows.buffer, column.rowGroup);
    }
    if (layer.layer === 'raster' && column.values.length === layer.rows * layer.columns) {
      return {...column, view, columns: layer.columns};
    }
    if (
      layer.layer === 'chart' &&
      layer.kind === 'scatter' &&
      layer.xValues?.format === 'float32'
    ) {
      const horizontal = await readSceneValues(
        {
          label: layer.xValues.id,
          buffer: layer.xValues.buffer,
          format: 'float32',
          count: Math.min(length, layer.xValues.length)
        },
        read
      );
      return {
        ...column,
        values: column.values.subarray(0, horizontal.values.length),
        view: 'scatter',
        xLabel: horizontal.label,
        xValues: horizontal.values
      };
    }
    return validCount === undefined ? column : {...column, validCount};
  }
  function size(label: string, count: number) {
    return {label, values: Float64Array.of(count), view: 'histogram' as const};
  }
  switch (layer.layer) {
    case 'lines':
      return readSegmentLengths(
        layer.segments.buffer,
        typeof layer.count === 'number'
          ? layer.count
          : (layer.count?.buffer ?? layer.segments.length),
        read
      );
    case 'paths':
    case 'triangles': {
      const capacity =
        layer.layer === 'paths'
          ? layer.ids.length
          : layer.triangles.format === 'uint32x3'
            ? layer.triangles.length
            : Math.floor(layer.triangles.length / 3);
      const count = await readCount(
        typeof layer.count === 'number' ? layer.count : layer.count.buffer,
        capacity,
        read
      );
      return size(layer.layer === 'paths' ? 'Path vertices' : 'Triangles', count);
    }
    case 'segments':
      return size('Edges', layer.edges.length);
    case 'dots':
      return size('Points', layer.count ?? layer.positions.length);
    case 'image':
      return readImage(layer.colors, layer.encoding === 'normal' ? 3 : 4, read);
    default:
      return undefined;
  }
}

async function readImage(
  colors: RunBuffer,
  components: number,
  read: RunRead
): Promise<GpuChartSeries> {
  const length = Math.min(MAXIMUM_ROWS, colors.length);
  const bytes = await read(colors, 0, length * components * 4);
  const pixels = new Float32Array(bytes.buffer, bytes.byteOffset, length * components);
  const values = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const start = index * components;
    values[index] =
      components === 3
        ? Math.hypot(pixels[start], pixels[start + 1], pixels[start + 2])
        : pixels[start + 3];
  }
  return {
    label: components === 3 ? 'Normal magnitude' : 'Pixel opacity',
    values,
    totalCount: colors.length,
    view: 'histogram'
  };
}

/** Snapshot the non-context display layers, including any derived display values. */
export async function readLayerSeries(
  layers: readonly RunLayer[],
  read: RunRead
): Promise<ChartSnapshotSeries[]> {
  const outputs = layers.filter(
    layer => !layer.context && layer.layer !== 'text' && !('highlight' in layer && layer.highlight)
  );
  const groups = new Map<Buffer, symbol>();
  const series: ChartSnapshotSeries[] = [];
  for (let start = 0; start < outputs.length; start += LAYER_BATCH_SIZE) {
    const batch = await Promise.all(
      outputs.slice(start, start + LAYER_BATCH_SIZE).map(layer => readLayer(layer, read, groups))
    );
    for (const item of batch) if (item) series.push(item);
  }
  return series;
}
