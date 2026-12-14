// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterArithmetic,
  GPURasterConditional,
  GPURasterZonalStatistics,
  getGPURasterArithmeticParameterValues,
  getGPURasterConditionalParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import type {MapDataset} from '../../session';
import {getBand, getGrid, getTarget, rasterResult} from '../raster-grid';
import {getAlignedBand, getAlignedBandPrecision} from '../raster-zones';
import type {ToolRun} from '../types';
import {
  checkRasterCount,
  checkRasterStorage,
  packThreshold,
  requireRasterDevice
} from './gr-2-raster-pass';
import {checkZoneWork, runZonalGrid} from './gr-2-zonal-pass';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';
import {packRasterValues, runRasterGraph} from './raster-graph';

export async function runChange(input: ToolRun): Promise<MapDataset> {
  const device = requireRasterDevice(input);
  const {values, signal} = input;
  checkZoneWork(input);
  checkRasterCount(input.rows.length, 'Raster selection row count');
  const grid = getGrid(input);
  checkRasterCount(grid.rows.length, 'Raster cell count');
  const earlierLayer = getTarget(input, 'before');
  if (earlierLayer.id !== input.layer.id)
    checkRasterCount(earlierLayer.features.length, 'Earlier raster row count');
  checkRasterStorage(device, grid.rows.length * 4, grid.rows.length * 96);
  const threshold = packThreshold(values['threshold']);
  const before = getAlignedBand(input, grid);
  const after = getBand(input.layer, grid, values['field']);
  if (values['zones']) return runZonalGrid(input, grid, threshold, after, before);
  const packedAfter = packRasterValues(after);
  const packedBefore = packRasterValues(
    before.map((value, index) => (grid.rows[index] < 0 ? NaN : value))
  );
  const earlierField = String(values['earlier']);
  const earlierPrecision = getAlignedBandPrecision(input, grid);
  input.progress?.(0.35, 'Comparing aligned raster cells on WebGPU');
  return runRasterGraph(
    input,
    'atlas-raster-change',
    grid,
    ({graph, grid: metadata, cellCount, storage, parameters, temporary}) => {
      const difference = storage('change', 'float32');
      const later = storage('later', 'float32', packedAfter).view;
      const earlier = storage('earlier', 'float32', packedBefore).view;
      graph.add(
        new GPURasterArithmetic({
          id: 'subtract',
          cellCount,
          a: later,
          b: earlier,
          parameters: parameters(
            'subtract-settings',
            getGPURasterArithmeticParameterValues({operation: 'subtract'})
          ),
          output: {values: difference.view}
        })
      );
      const magnitude = temporary('magnitude');
      const changed = storage('changed', 'float32');
      const classification = parameters(
        'threshold',
        getGPURasterConditionalParameterValues({comparison: '>=', threshold})
      );
      graph.add(
        new GPURasterArithmetic({
          id: 'absolute',
          cellCount,
          a: difference.view,
          parameters: parameters(
            'absolute-settings',
            getGPURasterArithmeticParameterValues({operation: 'absolute'})
          ),
          output: {values: magnitude}
        })
      );
      graph.add(
        new GPURasterConditional({
          cellCount,
          conditionValues: magnitude,
          parameters: classification,
          output: {values: changed.view}
        })
      );
      // The conditional preserves the earlier value only when both inputs are valid.
      const support = temporary('common-support');
      graph.add(
        new GPURasterConditional({
          id: 'common-support',
          cellCount,
          conditionValues: later,
          a: earlier,
          b: earlier,
          parameters: classification,
          output: {values: support}
        })
      );
      const keys = storage('comparison-zone', 'uint32', new Uint32Array(cellCount)).view;
      const counts = [support, difference.view].map((band, index) => {
        const id = 'comparison-count-' + index;
        const count = storage(id, 'uint32', Uint32Array.of(0));
        const overflow = storage(id + '-overflow', 'uint32', Uint32Array.of(0));
        graph.add(
          new GPURasterZonalStatistics({
            id,
            grid: metadata,
            zones: keys,
            zoneCapacity: 1,
            values: {id, format: 'float32', storage: {kind: 'buffer', values: band}},
            output: {validCount: count.view, status: {overflow: overflow.view}}
          })
        );
        return {count: count.buffer, overflow: overflow.buffer};
      });
      return {difference: difference.buffer, changed: changed.buffer, counts};
    },
    async outputs => {
      const [difference, changed, [commonCount, validCount]] = await Promise.all([
        readFloat32Buffer(outputs.difference, signal, grid.rows.length),
        readFloat32Buffer(outputs.changed, signal, grid.rows.length),
        Promise.all(
          outputs.counts.map(async ({count, overflow}) => {
            const [[valid], status] = await Promise.all([
              readUint32Buffer(count, signal, 1),
              readUint32Buffer(overflow, signal, 1)
            ]);
            checkStatusWord(status, 'GPURasterZonalStatistics cell change support');
            return valid;
          })
        )
      ]);
      if (device.isLost) throw new Error('The WebGPU device was lost during raster change.');
      if (commonCount !== validCount)
        throw new Error('Raster change exceeds float32 range. Choose CPU or smaller values.');
      input.progress?.(1, 'Read WebGPU cell changes');
      return rasterResult(
        input,
        grid,
        'Change',
        'Change',
        {
          Change: difference,
          Changed: changed,
          Earlier: before
        },
        `${values['field']} − ${earlierLayer.name} · ${earlierField} · absolute change ≥ ${Number(values['threshold'])} · WebGPU (GPURasterArithmetic, GPURasterConditional, GPURasterZonalStatistics)`,
        'Diverging',
        earlierPrecision && earlierPrecision !== true
          ? {Earlier: [...earlierPrecision]}
          : undefined,
        earlierPrecision === true ? ['Earlier'] : undefined
      );
    },
    outputs => outputs.difference
  );
}
