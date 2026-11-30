// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// A vertical slice of the voxel grid shows the terrain and other splats in profile.
// Move up or down to step north or south through the synthetic survey.

import {
  getGPUSplatToVoxelGridParameterValues,
  GPUSplatToVoxelGrid,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type ParameterValues} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addSplatDisplayKernel, DISPLAY_NO_DATA, getSplatPixel} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, SPLAT_CLASS} from './_lib/scene';
import {parameters} from './splat-to-voxel-grid.parameters';

const CELL_SIZE = 10;
const NORTH_ROW_COUNT = 58;
const LEVEL_COUNT = 52;
const SOUTH_EDGE_TARGET = -260;
const PROBE_EAST_OFFSET = 120;
const SLICE_SETTINGS_LENGTH = 4;
const PRODUCTS = [
  {name: 'count', range: [0, 24]},
  {name: 'density', range: [0, 3.5]},
  {name: 'occupancy', range: [0, 1]}
] as const;

function getSliceSettings(northRow: number, values: ParameterValues): Float32Array {
  return Float32Array.of(northRow, values.output, values.supportSigma, values.minimumAlpha);
}

export default defineOperationRun({
  parameters,
  caption:
    'Vertical slice of a synthetic mountain, facing north with east to the right. ' +
    'Move up to slice farther north. Elevation is exaggerated about 1.9×.',
  createInputs({aspect}) {
    const data = createSplatSceneData(aspect);
    // Centre a voxel column on a mast leg so the 10 m lattice samples its thin splats.
    const mastOffset = data.semanticIds.indexOf(SPLAT_CLASS.mast) * 3;
    const mastEast = data.positions[mastOffset];
    const mastNorth = data.positions[mastOffset + 1];
    const mastColumn = Math.ceil((mastEast + data.extent.halfEast) / CELL_SIZE);
    const mastRow = Math.ceil((mastNorth - SOUTH_EDGE_TARGET) / CELL_SIZE);
    const westEdge = mastEast - (mastColumn + 0.5) * CELL_SIZE;
    const southEdge = mastNorth - (mastRow + 0.5) * CELL_SIZE;
    const width = Math.ceil((data.extent.halfEast - westEdge) / CELL_SIZE);
    const grid: GPUSplatVoxelGrid = {
      origin: [westEdge, southEdge, data.extent.bottom],
      cellSize: CELL_SIZE,
      dimensions: [width, NORTH_ROW_COUNT, LEVEL_COUNT]
    };
    const section = {width, height: LEVEL_COUNT};
    const northCentres = Float32Array.from(
      Array.from({length: NORTH_ROW_COUNT}, (_, row) => [0, (row + 0.5) / NORTH_ROW_COUNT]).flat()
    );
    const rest = [
      (mastEast + PROBE_EAST_OFFSET - westEdge) / (width * CELL_SIZE),
      1 - (mastRow + 0.5) / NORTH_ROW_COUNT
    ] as const;
    return {
      data,
      grid,
      section,
      rest,
      northIndex: createPointIndex(northCentres),
      northRow: mastRow
    };
  },
  build(builder, inputs) {
    const {data, grid, section} = inputs;
    const [columns, northRows, levels] = grid.dimensions;
    const sliceSize = section.width * section.height;
    const cellCount = columns * northRows * levels;
    const scene = uploadSplatScene(builder, data);
    const settings = builder.upload(
      'voxel-settings',
      'float32',
      getGPUSplatToVoxelGridParameterValues({}, grid)
    );
    const count = builder.allocate('voxel-count', 'uint32', cellCount);
    const density = builder.allocate('voxel-density', 'float32', cellCount);
    const occupancy = builder.allocate('voxel-occupancy', 'float32', cellCount);
    const status = allocateSplatStatus(builder, 'voxel', [
      'invalidCount',
      'candidateOverflow',
      'approximation',
      'unresolvedCount',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatToVoxelGrid({
        scene: scene.scene,
        grid,
        parameters: settings.view,
        output: {
          count: count.view,
          density: density.view,
          occupancy: occupancy.view,
          status: status.views
        }
      })
    );

    const selection = builder.allocate('slice-selection', 'float32', SLICE_SETTINGS_LENGTH);
    // The raster reads only the leading cells. The trailer tags the matching CPU readback.
    const slice = builder.allocate('voxel-slice', 'float32', sliceSize + SLICE_SETTINGS_LENGTH);
    addSplatDisplayKernel(builder, {
      id: 'voxel-slice-display',
      count: sliceSize,
      bindings: {
        count: {buffer: count, type: 'u32', access: 'read'},
        density: {buffer: density, type: 'f32', access: 'read'},
        occupancy: {buffer: occupancy, type: 'f32', access: 'read'},
        selection: {buffer: selection, type: 'f32', access: 'read'},
        sliceValues: {buffer: slice, type: 'f32', access: 'read_write'}
      },
      body: `
let level = ${levels - 1}u - index / ${columns}u;
let column = index % ${columns}u;
let northRow = u32(selection[selectionOffset]);
let product = u32(selection[selectionOffset + 1u]);
let cell = column + ${columns}u * (northRow + ${northRows}u * level);
var value = f32(count[countOffset + cell]);
switch product {
  case 1u: { value = density[densityOffset + cell]; }
  case 2u: { value = occupancy[occupancyOffset + cell]; }
  default: {}
}
sliceValues[sliceValuesOffset + index] = select(${DISPLAY_NO_DATA}, value, value > 0.0);
if (index < ${SLICE_SETTINGS_LENGTH}u) {
  sliceValues[sliceValuesOffset + ${sliceSize}u + index] = selection[selectionOffset + index];
}`
    });

    return {
      outputs: {slice, status: status.buffers},
      update(current) {
        settings.write(
          getGPUSplatToVoxelGridParameterValues(
            {supportSigma: current.supportSigma, minimumAlpha: current.minimumAlpha},
            grid
          )
        );
        selection.write(getSliceSettings(inputs.northRow, current));
      }
    };
  },
  interaction: {
    kind: 'level',
    hint: 'move the slice',
    rest: ({inputs}) => inputs.rest,
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const {section, grid} = inputs;
      const northRow = chooseSticky(inputs.northIndex, 0, 1 - pointer.unitY, inputs.northRow);
      const moved = northRow !== inputs.northRow;
      inputs.northRow = northRow;
      const pixel = getSplatPixel(section, world, pointer.x, pointer.y);
      const centre = [
        ((pixel.column + 0.5) / section.width) * world.width,
        (1 - (pixel.row + 0.5) / section.height) * world.height
      ] as const;
      const east = grid.origin[0] + (pixel.column + 0.5) * grid.cellSize;
      const north = grid.origin[1] + (northRow + 0.5) * grid.cellSize;
      const elevation = grid.origin[2] + (section.height - pixel.row - 0.5) * grid.cellSize;
      const product = PRODUCTS[values.output] ?? PRODUCTS[0];
      const slice = peek(outputs.slice);
      const sliceSize = section.width * section.height;
      const settings = getSliceSettings(northRow, values);
      const isCurrent = settings.every((setting, index) => setting === slice?.[sliceSize + index]);
      const value = isCurrent ? slice?.[pixel.index] : undefined;
      const loss = peek(outputs.status.candidateOverflow)?.[0];
      const invalid = peek(outputs.status.invalidCount)?.[0];
      let sample = '…';
      if (value !== undefined) {
        const measured = Number.isFinite(value) ? value : 0;
        sample =
          product.name === 'count'
            ? String(measured)
            : measured.toLocaleString('en-US', {maximumSignificantDigits: 3});
      }
      return {
        rerun: moved,
        glyphs: [{shape: 'crosshair', at: centre}],
        readout:
          `north ${north.toFixed(2)} m · ${product.name} ${sample}` +
          (isCurrent && loss ? ' (candidate loss)' : '') +
          (isCurrent && invalid ? ` · ${invalid} invalid` : '') +
          ` · east ${east.toFixed(2)} m · elevation ${elevation} m`
      };
    }
  },
  draw: ({inputs, outputs, values}) => [
    {
      layer: 'raster',
      values: outputs.slice,
      columns: inputs.section.width,
      rows: inputs.section.height,
      range: (PRODUCTS[values.output] ?? PRODUCTS[0]).range
    }
  ]
});
