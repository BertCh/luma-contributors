// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCellAggregation,
  GPUCellGeometry,
  GPUPointToCell,
  GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT,
  getGPUCellSumScale
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {decodeGPUGroupSum} from '@luma-contributors/analysis/dataframe-analysis';
import type {Device} from '@luma.gl/core/api';
import {readNumericAttribute} from '../../../map/features';
import type {MapDataset} from '../../session';
import type {ToolImplementation, ToolInput, ToolRun} from '../types';
import {requireColumnDevice, runColumnGraph} from './column-graph';
import {
  cacheH3Preparation,
  checkH3Binding,
  checkH3Capacity,
  createCellFeature,
  createCellStorage,
  createH3OutputCheck,
  type H3OutputRun,
  H3WebGPUUnsupported,
  MAXIMUM_H3_CELLS,
  MAXIMUM_H3_ROWS,
  readCellBoundary,
  readCellKey
} from './gm-3-cells';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['GPUPointToCell', 'GPUCellAggregation', 'GPUCellGeometry'];
const VERTICES = GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT;

const prepareH3Observations = cacheH3Preparation((input: ToolInput, field: string) => {
  const {layer, rows} = input;
  checkH3Capacity('H3 aggregation', rows.length, MAXIMUM_H3_ROWS, 'selected rows or positions', 0);
  let positionCount = 0;
  for (const row of rows) {
    const {geometry} = layer.features[row];
    if (geometry.type === 'Point') positionCount++;
    else if (geometry.type === 'MultiPoint') positionCount += geometry.coordinates.length;
    else throw new Error('Choose point observations.');
  }
  const capacity = Math.min(positionCount, MAXIMUM_H3_CELLS);
  checkH3Capacity(
    'H3 aggregation',
    positionCount,
    MAXIMUM_H3_ROWS,
    'selected rows or positions',
    positionCount * (field ? 656 : 400) + capacity * 164
  );

  const positions = new Float32Array(positionCount * 2);
  const measurements = field ? new Float32Array(positionCount) : undefined;
  let maximumMagnitude = 0;
  let validCount = 0;
  let position = 0;
  for (const row of rows) {
    const {geometry, properties} = layer.features[row];
    if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint') continue;
    // Match the CPU tool's shared numeric reader on raw attributes. NaN excludes only
    // the weighted pass.
    const measurement = field ? readNumericAttribute(properties[field]) : NaN;
    const packed = Math.fround(measurement);
    if (Number.isFinite(measurement) && !Number.isFinite(packed))
      throw new H3WebGPUUnsupported(
        'An H3 measurement exceeds the float32 range. Choose the CPU engine.'
      );
    for (const [longitude, latitude] of geometry.type === 'Point'
      ? [geometry.coordinates]
      : geometry.coordinates) {
      positions[position * 2] = longitude;
      positions[position * 2 + 1] = latitude;
      if (measurements) measurements[position] = packed;
      if (Number.isFinite(packed)) {
        maximumMagnitude = Math.max(maximumMagnitude, Math.abs(packed));
        validCount++;
      }
      position++;
    }
  }
  return {
    positions,
    positionCount,
    capacity,
    measurements,
    validCount,
    sumScale: maximumMagnitude ? getGPUCellSumScale(maximumMagnitude, validCount) : 1
  };
});

export function packH3Observations(input: ToolInput, device: Device | undefined, field: string) {
  const packed = prepareH3Observations(input, field);
  checkH3Binding(
    device,
    'H3 aggregation',
    Math.max(packed.positionCount * 16, packed.capacity * VERTICES * 8)
  );
  return packed;
}

export function assembleH3Bins(
  resolution: number,
  firstPositions: Float32Array,
  keys: Uint32Array,
  counts: Uint32Array,
  boundaries: Float32Array,
  vertexCounts: Uint32Array,
  weighted?: {
    keys: Uint32Array;
    counts: Uint32Array;
    sums: Uint32Array;
    sumScale: number;
  }
) {
  const measurements = new Map<string, {validCount: number; sum: number}>();
  weighted?.counts.forEach((validCount, row) => {
    const {value: sum} = decodeGPUGroupSum(weighted.sums, row, weighted.sumScale);
    measurements.set(readCellKey(weighted.keys, row), {validCount, sum});
  });
  // The contributor sorts keys; its minimum position ordinal preserves the CPU feature order.
  const orderedRows = Array.from(counts, (_, row) => row).sort(
    (first, second) => firstPositions[first] - firstPositions[second]
  );
  const features = orderedRows.map(row => {
    const count = counts[row];
    const cell = readCellKey(keys, row);
    const measurement = measurements.get(cell);
    if (measurement && (!measurement.validCount || measurement.validCount > count))
      throw new Error('WebGPU returned inconsistent H3 measurement counts. Choose the CPU engine.');
    if (measurement) measurements.delete(cell);
    const boundary = readCellBoundary(boundaries, row, vertexCounts[row], VERTICES, true);
    return createCellFeature(cell, resolution, boundary, {
      count,
      ...(weighted && {
        validCount: measurement?.validCount ?? 0,
        sum: measurement?.sum ?? null,
        mean: measurement ? measurement.sum / measurement.validCount : null
      })
    });
  });
  if (measurements.size)
    throw new Error('WebGPU returned inconsistent H3 cell keys. Choose the CPU engine.');
  return features;
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU rounds coordinates to float32, which can change bins near edges or collapse fine-resolution boundaries that require a lower resolution or the CPU engine. Measurements also use float32, and fixed-point totals can lose small contributions across a wide value range.',
  supports(input: ToolInput & Pick<ToolRun, 'values' | 'device'>) {
    try {
      packH3Observations(input, input.device, String(input.values['weight'] || ''));
      return true;
    } catch (error) {
      if (error instanceof H3WebGPUUnsupported) return false;
      throw error;
    }
  },
  async run(input: H3OutputRun): Promise<MapDataset> {
    const device = requireColumnDevice(input);
    const {layer, signal, values, progress} = input;
    const resolution = Number(values['resolution']);
    const field = String(values['weight'] || '');
    if (!Number.isInteger(resolution) || resolution < 0 || resolution > 15)
      throw new Error('Choose an H3 resolution from 0 to 15.');
    progress?.(0, 'Packing H3 observations');
    signal.throwIfAborted();
    const packed = packH3Observations(input, device, field);
    const dataset: MapDataset = {
      name: 'H3 · ' + layer.name,
      source: `${layer.name} · H3 resolution ${resolution} · ${field ? 'sum of ' + field : 'position count'}`,
      features: [],
      style: {field: field ? 'sum' : 'count', palette: 'Viridis'}
    };
    if (!packed.positionCount)
      return {...dataset, source: dataset.source + ' · WebGPU selected · skipped empty selection'};
    const checkOutput = createH3OutputCheck(input);

    return runColumnGraph(input, 'atlas-h3-aggregate', async context => {
      const {graph, submit} = context;
      const storage = createCellStorage(context);
      const {capacity, positionCount, sumScale} = packed;
      const assignments = storage('assigned-cells', 'uint32x2', positionCount * 2);
      const positionIndices = Float32Array.from({length: positionCount}, (_, row) => row);
      const firstPositions = storage('first-positions', 'float32', capacity);
      graph.add(
        new GPUPointToCell({
          family: 'h3',
          resolution,
          precision: 'double-single',
          positions: storage('positions', 'float32x2', packed.positions).view,
          output: {cells: assignments.view}
        })
      );
      function aggregate(id: string, measurements?: Float32Array) {
        const keys = storage(id + '-keys', 'uint32x2', capacity * 2);
        const counts = storage(id + '-counts', 'uint32', capacity);
        const count = storage(id + '-count', 'uint32', 1);
        const overflow = storage(id + '-overflow', 'uint32', 1);
        const sums = measurements && storage(id + '-sums', 'uint32x2', capacity * 2);
        const sumOverflow = measurements && storage(id + '-sum-overflow', 'uint32', 1);
        graph.add(
          new GPUCellAggregation({
            id,
            family: 'h3',
            resolution,
            cells: assignments.view,
            values: storage(id + '-values', 'float32', measurements ?? positionIndices).view,
            sumScale,
            output: {
              cells: keys.view,
              rowCount: counts.view,
              minimum: measurements ? undefined : firstPositions.view,
              fixedPointSum: sums?.view,
              status: {count: count.view, overflow: overflow.view, sumOverflow: sumOverflow?.view}
            }
          })
        );
        return {keys, counts, count, overflow, sums, sumOverflow};
      }
      const all = aggregate('h3-counts');
      const measured = packed.measurements && aggregate('h3-measurements', packed.measurements);
      const boundaries = storage('boundaries', 'float32x2', capacity * VERTICES * 2);
      const vertexCounts = storage('vertex-counts', 'uint32', capacity);
      graph.add(
        new GPUCellGeometry({
          family: 'h3',
          cells: all.keys.view,
          output: {boundaries: boundaries.view, vertexCounts: vertexCounts.view}
        })
      );

      await submit();
      progress?.(0.8, 'Reading H3 cells and boundaries');
      async function readTable(table: typeof all, expectedRows: number) {
        const [[count], overflow, sumOverflow] = await Promise.all([
          readUint32Buffer(table.count.buffer, signal, 1),
          readUint32Buffer(table.overflow.buffer, signal, 1),
          table.sumOverflow && readUint32Buffer(table.sumOverflow.buffer, signal, 1)
        ]);
        checkStatusWord(overflow, 'GPUCellAggregation H3 occupied-cell capacity (65,536 maximum)');
        if (sumOverflow)
          checkStatusWord(sumOverflow, 'GPUCellAggregation H3 sum range. Choose the CPU engine');
        if (count > capacity)
          throw new Error('WebGPU returned an invalid H3 table size. Choose the CPU engine.');
        if (table === all) checkOutput(count, field ? 6 : 3);
        const [keys, counts, sums] = await Promise.all([
          readUint32Buffer(table.keys.buffer, signal, count * 2),
          readUint32Buffer(table.counts.buffer, signal, count),
          table.sums && readUint32Buffer(table.sums.buffer, signal, count * 2)
        ]);
        if (counts.reduce((total, rows) => total + rows, 0) !== expectedRows)
          throw new Error('WebGPU H3 aggregation omitted input rows. Choose the CPU engine.');
        return {keys, counts, sums, count};
      }
      const occupied = await readTable(all, positionCount);
      const weighted = measured && (await readTable(measured, packed.validCount));
      const [firstPositionRows, coordinates, vertices] = await Promise.all([
        readFloat32Buffer(firstPositions.buffer, signal, occupied.count),
        readFloat32Buffer(boundaries.buffer, signal, occupied.count * VERTICES * 2),
        readUint32Buffer(vertexCounts.buffer, signal, occupied.count)
      ]);
      if (
        firstPositionRows.some(
          position => !Number.isInteger(position) || position < 0 || position >= positionCount
        )
      )
        throw new Error('WebGPU returned an invalid H3 first position. Choose the CPU engine.');
      return {
        ...dataset,
        source: dataset.source + ' · WebGPU (' + CONTRIBUTORS.join(', ') + ')',
        features: assembleH3Bins(
          resolution,
          firstPositionRows,
          occupied.keys,
          occupied.counts,
          coordinates,
          vertices,
          weighted?.sums && {...weighted, sums: weighted.sums, sumScale}
        )
      };
    });
  }
};

export default implementation;
