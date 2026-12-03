// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterBFASTBreakpoints} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {uploadDateAxis} from './_lib/axis';
import {
  getAccent,
  getChartRectangles,
  getLineLayer,
  getMapLayer,
  getVerticalRule
} from './_lib/charts';
import {getCellOutline, getProbeCell} from './_lib/probe';
import {createBlankMap, readUint32} from './_lib/readback';
import {createMapGrid, getSliceMap, placeOnGrid} from './_lib/stacks';
import {parameters} from './bfast-breakpoints.parameters';

const SLICE_COUNT = 16;
const SLICE_RANGE = [0, SLICE_COUNT - 1] as const;
const VALUE_RANGE = [0, 1] as const;
const [SERIES_FRAME] = getChartRectangles(1);
const OBSERVATION_NOISE = [0.012, -0.017, 0.016, -0.011];

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumBreakCount', 'minimumSegmentLength'],
  caption:
    'Synthetic raster of level shifts. Color shows break count from 0 to 3. Dashed lines mark the breaks in the probed series.',
  createInputs({aspect}) {
    const grid = createMapGrid(aspect, 18);
    const mapValues = new Float32Array(grid.mapColumns * grid.rows * SLICE_COUNT);
    for (let row = 0; row < grid.rows; row++) {
      for (let column = 0; column < grid.mapColumns; column++) {
        const east = (column + 0.5) / grid.mapColumns;
        const north = 1 - (row + 0.5) / grid.rows;
        // Spread the GPU fixture's four levels (0, 10, 16, 26) across overlapping footprints.
        const firstShift = Math.hypot(east - 0.42, north - 0.55) < 0.34 ? 0.2 : 0;
        const secondShift = Math.hypot(east - 0.64, north - 0.56) < 0.29 ? 0.12 : 0;
        const thirdShift = Math.hypot(east - 0.52, north - 0.36) < 0.24 ? 0.2 : 0;
        const levels = [
          0,
          firstShift,
          firstShift + secondShift,
          firstShift + secondShift + thirdShift
        ];
        for (let slice = 0; slice < SLICE_COUNT; slice++) {
          const noise = OBSERVATION_NOISE[slice % 4];
          mapValues[(row * grid.mapColumns + column) * SLICE_COUNT + slice] =
            0.2 + 0.08 * east + levels[Math.floor(slice / 4)] + noise;
        }
      }
    }
    const observed = placeOnGrid(grid, mapValues, SLICE_COUNT);
    const times = BigInt64Array.from(
      {length: SLICE_COUNT},
      (_, slice) => BigInt(slice) * 7_889_238n
    );
    return {grid, observed, times, sliceCount: SLICE_COUNT};
  },
  build(builder, inputs, {maximumBreakCount, minimumSegmentLength}) {
    const {grid, observed, times, sliceCount} = inputs;
    const breakCount = builder.allocate('break-count', 'uint32', grid.cellCount);
    const breakSlices = builder.allocate(
      'break-slices',
      'uint32',
      grid.cellCount * maximumBreakCount
    );
    const validity = builder.allocate('validity', 'uint32', grid.cellCount);
    builder.graph.add(
      new GPURasterBFASTBreakpoints({
        cellCount: grid.cellCount,
        sliceCount,
        values: builder.upload('observations', 'float32', observed).view,
        dateAxis: uploadDateAxis(builder, times),
        parameters: builder.upload('period', 'float32', Float32Array.of(1)).view,
        harmonicCount: 0,
        includeTrend: false,
        minimumSegmentLength,
        maximumBreakCount,
        output: {
          breakCount: breakCount.view,
          breakSlices: breakSlices.view,
          validity: validity.view
        }
      })
    );
    return {
      outputs: {
        breakCount,
        breakSlices,
        validity,
        blank: createBlankMap(builder, 'blank', grid.cellCount),
        firstSlice: builder.upload('first-slice', 'float32', getSliceMap(inputs, 0)),
        series: builder.allocate('probed-series', 'float32', sliceCount)
      }
    };
  },
  async afterRun({outputs, upload}) {
    const [counts, validity] = await Promise.all([
      readUint32(outputs.breakCount),
      readUint32(outputs.validity)
    ]);
    return upload(
      'break-map',
      'float32',
      Float32Array.from(counts, (count, cell) => (validity[cell] ? count : Number.NaN))
    );
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a pixel',
    rest: [0.74, 0.49],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const cell = getProbeCell(inputs.grid, world, pointer);
      const start = cell.index * SLICE_COUNT;
      outputs.series.write(inputs.observed.subarray(start, start + SLICE_COUNT));
      const counts = peek(outputs.breakCount);
      const validity = peek(outputs.validity);
      const slices = peek(outputs.breakSlices);
      const outline = getCellOutline(inputs.grid, world, cell);
      if (!counts || !validity || !slices) {
        return {spotlight: null, glyphs: [outline], readout: 'Reading pixel breaks'};
      }
      if (!validity[cell.index]) {
        return {spotlight: null, glyphs: [outline], readout: 'Unusable pixel series'};
      }
      const count = counts[cell.index];
      const offset = cell.index * values.maximumBreakCount;
      const breaks = Array.from(slices.subarray(offset, offset + count));
      return {
        spotlight: null,
        glyphs: [
          outline,
          ...breaks.map(slice => getVerticalRule(world, SERIES_FRAME, SLICE_RANGE, slice, true))
        ],
        readout: count
          ? `${count} ${count === 1 ? 'break' : 'breaks'} at slices ${breaks.join(', ')}`
          : 'No breaks'
      };
    }
  },
  draw: ({inputs: {grid}, outputs, extra, theme}) => [
    getMapLayer(outputs.firstSlice, grid, grid.mapLeft, {context: true, range: VALUE_RANGE}),
    {
      ...getLineLayer(outputs.series, SERIES_FRAME, VALUE_RANGE, getAccent(theme, 0)),
      context: true
    },
    getMapLayer(extra ?? outputs.blank, grid, grid.mapLeft, {range: [0, 3], bands: 4})
  ]
});
