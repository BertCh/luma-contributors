// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addRoofStatisticsRecipe,
  getGPURoofStatisticsParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './roof-statistics.parameters';

type Rectangle = readonly [left: number, top: number, right: number, bottom: number];

const GRID = {
  width: 24,
  height: 16,
  affine: [2, 0, 100, 0, -3, 224] as const,
  pixelInterpretation: 'area' as const
};
const MAP = [0.03, 0.16, 0.56, 0.88] as const;
const HISTOGRAM = [0.65, 0.23, 0.97, 0.76] as const;
const COUNT_RANGE = [0, 100] as const;
const SLOPE_EDGES = Float32Array.of(0, 15, 30, 90);
const SLOPE_CLASS_COUNT = SLOPE_EDGES.length - 1;
const FOOTPRINTS: readonly (readonly Rectangle[])[] = [
  [
    [1, 2, 10, 14],
    [4, 5, 7, 11]
  ],
  [[12, 3, 18, 13]],
  [[20, 5, 23, 11]]
];

function contains([left, top, right, bottom]: Rectangle, column: number, row: number): boolean {
  return left < column && column < right && top < row && row < bottom;
}

export default defineOperationRun({
  parameters,
  caption:
    'Roof colors show the selected height percentile. Bars count roof cells in 0–15°, 15–30° and 30–90° pitch classes for each synthetic footprint.',
  createInputs({world}) {
    const bounds = getChartRectangle(world, MAP);
    const mapPoint = (column: number, row: number): [number, number] => [
      bounds[0] + (column / GRID.width) * (bounds[2] - bounds[0]),
      bounds[3] - (row / GRID.height) * (bounds[3] - bounds[1])
    ];
    const positions: number[] = [];
    const polygonOffsets = [0];
    const ringOffsets = [0];
    const outline: number[] = [];
    const vertices: number[] = [];
    const owners: number[] = [];
    const indices: number[] = [];
    const surface = new Float32Array(GRID.width * GRID.height);
    const terrain = new Float32Array(surface.length);
    const ownership = new Int32Array(surface.length).fill(-1);
    const surfaceValidity = new Uint32Array(surface.length).fill(1);

    for (const [feature, rings] of FOOTPRINTS.entries()) {
      const [shell, courtyard] = rings;
      for (const [left, top, right, bottom] of rings) {
        const corners = [
          [left, top],
          [right, top],
          [right, bottom],
          [left, bottom]
        ];
        for (const [index, [column, row]] of corners.entries()) {
          positions.push(100 + 2 * column, 224 - 3 * row);
          const [nextColumn, nextRow] = corners[(index + 1) % corners.length];
          outline.push(...mapPoint(column, row), ...mapPoint(nextColumn, nextRow));
        }
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);

      // Tessellate the rectangular display footprints, leaving the courtyard open.
      const [left, top, right, bottom] = shell;
      const tiles: Rectangle[] = courtyard
        ? [
            [left, top, right, courtyard[1]],
            [left, courtyard[3], right, bottom],
            [left, courtyard[1], courtyard[0], courtyard[3]],
            [courtyard[2], courtyard[1], right, courtyard[3]]
          ]
        : [shell];
      for (const [tileLeft, tileTop, tileRight, tileBottom] of tiles) {
        const vertex = vertices.length / 2;
        vertices.push(
          ...mapPoint(tileLeft, tileBottom),
          ...mapPoint(tileRight, tileBottom),
          ...mapPoint(tileRight, tileTop),
          ...mapPoint(tileLeft, tileTop)
        );
        indices.push(vertex, vertex + 1, vertex + 2, vertex, vertex + 2, vertex + 3);
        owners.push(feature, feature);
      }
    }

    for (let index = 0; index < terrain.length; index++) {
      const column = (index % GRID.width) + 0.5;
      const row = Math.floor(index / GRID.width) + 0.5;
      const feature = FOOTPRINTS.findIndex(
        ([shell, courtyard]) =>
          contains(shell, column, row) && !(courtyard && contains(courtyard, column, row))
      );
      ownership[index] = feature;
      terrain[index] = 100 + (column + row) / 8;
      surface[index] =
        terrain[index] + (feature === 0 ? 8 + column * 1.5 : feature === 1 ? 16 + row * 0.75 : 0);
      if (feature === 2) surfaceValidity[index] = 0;
    }

    return {
      bounds,
      ownership,
      surface,
      terrain,
      surfaceValidity,
      positions: Float32Array.from(positions),
      featureOffsets: Uint32Array.from(polygonOffsets, (_, index) => index),
      polygonOffsets: Uint32Array.from(polygonOffsets),
      ringOffsets: Uint32Array.from(ringOffsets),
      outline: Float32Array.from(outline),
      vertices: Float32Array.from(vertices),
      indices: Uint32Array.from(indices),
      owners: Uint32Array.from(owners)
    };
  },
  build(builder, inputs, values) {
    const packed = getGPURoofStatisticsParameterValues(GRID, values.zFactor);
    const terrain = builder.upload('terrain', 'float32', inputs.terrain);
    const derivatives = builder.upload('derivatives', 'float32', packed.derivatives);
    const probabilities = builder.upload(
      'probabilities',
      'float32',
      Float32Array.of(values.heightProbabilities)
    );
    const height = builder.allocate('height-median', 'float32', FOOTPRINTS.length);
    const ground = builder.allocate('ground-median', 'float32', FOOTPRINTS.length);
    const quantiles = builder.allocate('height-quantiles', 'float32', FOOTPRINTS.length);
    const classCounts = builder.allocate(
      'pitch-counts',
      'uint32',
      FOOTPRINTS.length * SLOPE_CLASS_COUNT
    );
    const footprintWords = (id: string) => builder.allocate(id, 'uint32', FOOTPRINTS.length).view;
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    addRoofStatisticsRecipe(builder.graph, {
      surfaceGrid: GRID,
      terrainGrid: GRID,
      surface: makeGPURasterBand(builder.upload('surface', 'float32', inputs.surface).view, GRID, {
        id: 'surface',
        validity: builder.upload('surface-validity', 'uint32', inputs.surfaceValidity).view
      }),
      terrain: makeGPURasterBand(terrain.view, GRID, {id: 'terrain'}),
      footprints: {
        positions: builder.upload('positions', 'float32x2', inputs.positions).view,
        featureOffsets: builder.upload('feature-offsets', 'uint32', inputs.featureOffsets).view,
        polygonOffsets: builder.upload('polygon-offsets', 'uint32', inputs.polygonOffsets).view,
        ringOffsets: builder.upload('ring-offsets', 'uint32', inputs.ringOffsets).view,
        crossingCapacity: 128
      },
      rasterizationParameters: builder.upload('placement', 'float32', packed.rasterization).view,
      derivativeParameters: derivatives.view,
      slopeClassEdges: builder.upload('slope-edges', 'float32', SLOPE_EDGES).view,
      heightProbabilities: probabilities.view,
      output: {
        height: {
          median: height.view,
          quantiles: quantiles.view,
          validCount: footprintWords('height-count'),
          validity: footprintWords('height-validity')
        },
        ground: {
          median: ground.view,
          validCount: footprintWords('ground-count'),
          validity: footprintWords('ground-validity')
        },
        slope: {
          classCounts: classCounts.view,
          validCount: footprintWords('slope-count'),
          validity: footprintWords('slope-validity')
        },
        status: {
          candidateOverflow: statusWord('candidate-overflow'),
          invalidInput: statusWord('invalid-input'),
          complete: statusWord('complete'),
          unresolvedCount: statusWord('unresolved-count')
        }
      }
    });
    return {
      outputs: {
        terrain,
        quantiles,
        ground,
        classCounts,
        outline: builder.upload('outline', 'float32x4', inputs.outline),
        vertices: builder.upload('vertices', 'float32x2', inputs.vertices),
        indices: builder.upload('indices', 'uint32', inputs.indices),
        owners: builder.upload('owners', 'uint32', inputs.owners)
      },
      update(current) {
        derivatives.write(getGPURoofStatisticsParameterValues(GRID, current.zFactor).derivatives);
        probabilities.write(Float32Array.of(current.heightProbabilities));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a roof',
    rest: [0.11, 0.45],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const {column, row, index, isInside} = getRasterCell(
        GRID.width,
        GRID.height,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const feature = inputs.ownership[index];
      const at = isInside
        ? getRasterCellCenter(GRID.width, GRID.height, inputs.bounds, column, row)
        : ([pointer.x, pointer.y] as const);
      const glyphs = [{shape: 'crosshair' as const, at}];
      if (!isInside || feature < 0) return {glyphs, readout: 'Outside roofs'};
      const height = peek(outputs.quantiles)?.[feature];
      const ground = peek(outputs.ground)?.[feature];
      if (height === undefined || ground === undefined) return {glyphs, readout: 'Reading roof…'};
      const percentile = Math.round(values.heightProbabilities * 100);
      const roof = Number.isFinite(height)
        ? `p${percentile} ${height.toFixed(1)} m`
        : 'No roof height';
      return {glyphs, readout: `${roof} · ground ${ground.toFixed(1)} m`};
    }
  },
  draw: ({inputs, outputs, world, theme}) => {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, HISTOGRAM),
      x: {categories: ['', 'Roof 1', '', '', 'Roof 2', '', '', 'Roof 3', '']},
      y: {range: COUNT_RANGE, ticks: [0, 50, 100], title: 'Pitch counts'}
    });
    return [
      {
        layer: 'raster',
        values: outputs.terrain,
        columns: GRID.width,
        rows: GRID.height,
        panel: MAP,
        context: true,
        range: [100, 105]
      },
      {
        layer: 'polygons',
        positions: outputs.vertices,
        indices: outputs.indices,
        owners: outputs.owners,
        values: outputs.quantiles,
        triangleCount: inputs.owners.length,
        range: [8, 28]
      },
      {layer: 'lines', segments: outputs.outline, color: [...theme.ink, 0.75], context: true},
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.classCounts,
        panel: HISTOGRAM,
        range: COUNT_RANGE
      },
      {layer: 'text', ...axes}
    ];
  }
});
