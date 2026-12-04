// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUAreaAdjustedAccuracy} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getRasterCell, getRasterCellCenter} from '../../pick';
import {createChartAxes, createMatrixTicks, getChartRectangle} from '../../text/index';
import {parameters} from './area-adjusted-accuracy.parameters';

const CLASS_ORDER = [17, 4] as const;
const CLASS_COUNT = CLASS_ORDER.length;
const CLASS_LABELS = CLASS_ORDER.map(String);
const MATRIX_PANEL = [0.15, 0.26, 0.49, 0.78] as const;
const AREA_PANEL = [0.59, 0.26, 0.95, 0.78] as const;
const AREA_RANGE = [-50, 175] as const;

function getAreaPosition(world: {width: number; height: number}, classIndex: number, area: number) {
  const [left, bottom, right, top] = getChartRectangle(world, AREA_PANEL);
  const fraction = (area - AREA_RANGE[0]) / (AREA_RANGE[1] - AREA_RANGE[0]);
  return [
    left + ((classIndex + 0.5) / CLASS_COUNT) * (right - left),
    bottom + fraction * (top - bottom)
  ] as const;
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic survey with four observations in stratum 1 and three in stratum 2.',
  createInputs: ({world}) => ({world}),
  build(builder) {
    // The unequal-area headless fixture, with reference rows and mapped columns.
    const firstCounts = builder.upload('first-counts', 'float32', Float32Array.of(1, 1, 0, 2));
    const secondCounts = builder.upload('second-counts', 'uint32', Uint32Array.of(1, 1, 1, 0));
    const mappedAreas = builder.allocate('mapped-areas', 'float32', 2);
    const areaProportions = builder.allocate('area-proportions', 'float32', CLASS_COUNT ** 2);
    const classAreas = builder.allocate('class-areas', 'float32x4', CLASS_COUNT);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUAreaAdjustedAccuracy({
        strata: [firstCounts, secondCounts].map(({view}) => ({
          classOrder: CLASS_ORDER,
          confusionMatrix: view
        })),
        mappedAreas: mappedAreas.view,
        output: {
          areaProportions: areaProportions.view,
          classAreas: classAreas.view,
          classProportions: builder.allocate('class-proportions', 'float32x4', CLASS_COUNT).view,
          overallAccuracy: builder.allocate('overall-accuracy', 'float32x4', 1).view,
          validity: statusWord('validity'),
          status: {
            complete: statusWord('complete'),
            invalidCount: statusWord('invalid-count'),
            inputIncomplete: statusWord('input-incomplete'),
            approximation: statusWord('approximation')
          }
        }
      })
    );
    return {
      outputs: {areaProportions, classAreas},
      update: values =>
        mappedAreas.write(Float32Array.of(values['mappedAreas[0]'], values['mappedAreas[1]']))
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const bytes = await read(outputs.classAreas);
    const areas = new Float32Array(bytes.buffer, bytes.byteOffset, CLASS_COUNT * 4);
    const estimates = new Float32Array(CLASS_COUNT * 2);
    const intervals = new Float32Array(CLASS_COUNT * 4);
    for (let classIndex = 0; classIndex < CLASS_COUNT; classIndex++) {
      const offset = classIndex * 4;
      estimates.set(getAreaPosition(inputs.world, classIndex, areas[offset]), classIndex * 2);
      intervals.set(getAreaPosition(inputs.world, classIndex, areas[offset + 2]), offset);
      intervals.set(getAreaPosition(inputs.world, classIndex, areas[offset + 3]), offset + 2);
    }
    return {
      areas,
      estimates: upload('plot-estimates', 'float32x2', estimates),
      intervals: upload('plot-intervals', 'float32x4', intervals)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect weighted estimates',
    rest: [0.235, 0.35],
    resolveAfterRun: true,
    resolve(pointer, {outputs, extra, world, peek}) {
      if (pointer.unitX < 0.54) {
        const bounds = getChartRectangle(world, MATRIX_PANEL);
        const {row, column, index} = getRasterCell(
          CLASS_COUNT,
          CLASS_COUNT,
          bounds,
          pointer.x,
          pointer.y
        );
        const cellCenter = getRasterCellCenter(CLASS_COUNT, CLASS_COUNT, bounds, column, row);
        const value = peek(outputs.areaProportions)?.[index];
        return {
          glyphs: [{shape: 'crosshair', at: cellCenter}],
          readout:
            value === undefined
              ? 'Reading area share…'
              : `Ref ${CLASS_ORDER[row]} / map ${CLASS_ORDER[column]} · ${(100 * value).toFixed(1)}%`,
          spotlight: null
        };
      }
      const {u: horizontalFraction} = getChartPosition(AREA_PANEL, world, pointer.x, pointer.y);
      const classIndex = Math.min(CLASS_COUNT - 1, Math.floor(horizontalFraction * CLASS_COUNT));
      if (!extra) return {readout: 'Reading class area…'};
      const [area, , lower, upper] = extra.areas.subarray(classIndex * 4, classIndex * 4 + 4);
      return {
        glyphs: [{shape: 'crosshair', at: getAreaPosition(world, classIndex, area)}],
        readout: `${CLASS_ORDER[classIndex]} · ${area.toFixed(1)} [${lower.toFixed(1)}, ${upper.toFixed(1)}]`,
        spotlight: null
      };
    }
  },
  draw: ({outputs, extra, theme, world}) => {
    const matrixTicks = createMatrixTicks({
      rectangle: getChartRectangle(world, MATRIX_PANEL),
      rows: CLASS_LABELS,
      columns: CLASS_LABELS,
      rowTitle: 'Ref.',
      columnTitle: 'Mapped'
    });
    const {grid, ...areaAxes} = createChartAxes({
      rectangle: getChartRectangle(world, AREA_PANEL),
      x: {categories: CLASS_LABELS},
      y: {range: AREA_RANGE, ticks: [0, 50, 100, 150], title: 'Area (units)'}
    });
    const intervalColor = [...theme.categories[0], 1] as const;
    return [
      {
        layer: 'raster',
        values: outputs.areaProportions,
        columns: CLASS_COUNT,
        rows: CLASS_COUNT,
        panel: MATRIX_PANEL,
        range: [0, 0.5]
      },
      {layer: 'text', ...matrixTicks},
      {layer: 'text', ...grid},
      ...(extra
        ? [
            {layer: 'lines' as const, segments: extra.intervals, color: intervalColor},
            {layer: 'dots' as const, positions: extra.estimates, radius: 6, color: intervalColor}
          ]
        : []),
      {layer: 'text', ...areaAxes}
    ];
  }
});
