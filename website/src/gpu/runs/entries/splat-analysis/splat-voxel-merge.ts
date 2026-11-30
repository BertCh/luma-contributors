// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatVoxelMerge reduces the mountain to one moment-matched Gaussian per occupied voxel.
// The north-up map shows the source count and largest fitted scale at each fitted centre.
// The pointer changes cell size and outlines the voxel footprint it crosses.

import {
  getGPUSplatVoxelMergeParameterValues,
  GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE,
  GPUSplatVoxelMerge
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, findParameter} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatDisplayKernel, addSplatMapPoints} from './_lib/display';
import {uploadSplatScene} from './_lib/graph';
import {
  createSplatSceneData,
  getMapOfWorld,
  getWorldOfMap,
  type SplatSceneData
} from './_lib/scene';
import {
  allocateSplatFitOutput,
  getSplatFitGrid,
  getSplatFitReadout,
  MAXIMUM_ROWS_PER_FIT,
  type SplatFitStatus
} from './_lib/splat-voxel-merge-support';
import {parameters} from './splat-voxel-merge.parameters';

const SCALE_FLOORS = [GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE, 2, 6, 16, 32] as const;
const CELL_SIZE = findParameter(parameters, 'grid.cellSize');
const LEGEND = createLegend({
  title: 'Sources per voxel',
  entries: ['1', '2–4', '5–9', '10+'].map((label, index) => ({label, swatch: index}))
});

type Outputs = {
  source: RunBuffer<'float32x2'>;
  merged: RunBuffer<'float32x2'>;
  sourceCountClasses: RunBuffer<'uint32'>;
  largestScales: RunBuffer<'float32'>;
  status: SplatFitStatus;
};

export default defineOperationRun<SplatSceneData, Outputs>({
  parameters,
  caption:
    'North-up map of a synthetic mountain survey. Dot colour shows the source count per ' +
    'voxel and halo size shows the largest fitted one-sigma scale in metres. Gray dots are ' +
    'the original centres. “Approx.” flags fit diagnostics such as opacity saturation.',
  createInputs: ({aspect}) => createSplatSceneData(aspect),
  build(builder, data, values) {
    const source = uploadSplatScene(builder, data);
    const fit = allocateSplatFitOutput(builder, 'merged', data.count);
    const grid = getSplatFitGrid(data, values['grid.cellSize'], CELL_SIZE.min);
    const settings = builder.upload(
      'merge-settings',
      'float32',
      getGPUSplatVoxelMergeParameterValues({}, grid)
    );
    builder.graph.add(
      new GPUSplatVoxelMerge({
        scene: source.scene,
        grid,
        outputCapacity: data.count,
        maximumRowsPerVoxel: MAXIMUM_ROWS_PER_FIT,
        parameters: settings.view,
        output: fit.views
      })
    );
    const sourceCountClasses = builder.allocate('source-count-classes', 'uint32', data.count);
    const largestScales = builder.allocate('largest-fitted-scales', 'float32', data.count);
    addSplatDisplayKernel(builder, {
      id: 'merge-encodings',
      count: data.count,
      bindings: {
        sourceCounts: {buffer: fit.sourceCounts, type: 'u32', access: 'read'},
        scales: {buffer: fit.scales, type: 'f32', access: 'read'},
        classes: {buffer: sourceCountClasses, type: 'u32', access: 'read_write'},
        largestScales: {buffer: largestScales, type: 'f32', access: 'read_write'}
      },
      body: `let count = sourceCounts[sourceCountsOffset + index];
classes[classesOffset + index] = u32(count > 1u) + u32(count > 4u) + u32(count > 9u);
largestScales[largestScalesOffset + index] = scales[scalesOffset + index * 3u + 2u];`
    });
    return {
      outputs: {
        source: addSplatMapPoints(builder, 'source', data, source.positions).positions,
        merged: addSplatMapPoints(builder, 'merged-map', data, fit.positions, fit.mask).positions,
        sourceCountClasses,
        largestScales,
        status: fit.status
      },
      update: current =>
        settings.write(
          getGPUSplatVoxelMergeParameterValues(
            {minimumScale: SCALE_FLOORS[current.minimumScale]},
            {...grid, cellSize: current['grid.cellSize']}
          )
        )
    };
  },
  interaction: bindAxes<SplatSceneData, Outputs>(parameters, {
    kind: 'window',
    hint: 'resize the voxel',
    x: 'grid.cellSize',
    decorate(values, pointer, {inputs, outputs, peek}) {
      const cellSize = values['grid.cellSize'];
      const {origin} = getSplatFitGrid(inputs, cellSize, CELL_SIZE.min);
      const [east, north] = getMapOfWorld(inputs, pointer.x, pointer.y);
      const west = origin[0] + Math.floor((east - origin[0]) / cellSize) * cellSize;
      const south = origin[1] + Math.floor((north - origin[1]) / cellSize) * cellSize;
      const {count, diagnostic} = getSplatFitReadout(outputs.status, peek);
      const sourceCount = inputs.count.toLocaleString('en-US');
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: getWorldOfMap(inputs, west, south),
            maximum: getWorldOfMap(inputs, west + cellSize, south + cellSize)
          }
        ],
        readout: `cellSize ${cellSize} m · ${count}${diagnostic} · from ${sourceCount} rows`
      };
    }
  }),
  draw: ({outputs, theme}) => [
    {layer: 'dots', positions: outputs.source, context: true, radius: 1.55, alpha: 0.9},
    {
      layer: 'dots',
      positions: outputs.merged,
      values: outputs.largestScales,
      range: [0, 32],
      sizeByValue: true,
      radius: 7.2,
      color: [...theme.ink, 0.36]
    },
    {
      layer: 'dots',
      positions: outputs.merged,
      values: outputs.sourceCountClasses,
      range: [0, 3],
      radius: 2.8
    },
    {layer: 'text', ...LEGEND}
  ]
});
