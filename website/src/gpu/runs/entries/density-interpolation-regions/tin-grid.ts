// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUTINGridParameterValues,
  GPUDelaunayTessellation,
  GPUTINGrid
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './tin-grid.parameters';

export default defineOperationRun({
  parameters,
  rebuildOn: ['grid.width', 'grid.height'],
  caption: 'Two triangles interpolate four distinct synthetic sites. The raster stops at the hull.',
  createInputs({world}) {
    // The headless crease fixture uses a duplicate with a different value at its first site.
    const positions = Float32Array.of(0, 0, 0, 0, 4, 0, 0, 4, 3, 3);
    return {
      positions,
      values: Float32Array.of(0, 999, 8, 12, 0),
      drawPositions: positions.map((coordinate, index) =>
        index % 2 === 0
          ? ((coordinate + 0.5) / 6) * world.width
          : ((coordinate + 1.5) / 6) * world.height
      )
    };
  },
  build(builder, inputs, controls) {
    const width = controls['grid.width'];
    const height = controls['grid.height'];
    const grid: GPURasterMetadata = {
      width,
      height,
      affine: [6 / width, 0, -0.5, 0, -6 / height, 4.5],
      pixelInterpretation: 'area'
    };
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const values = builder.upload('source-values', 'float32', inputs.values);
    const affine = builder.upload('parameters', 'float32', getGPUTINGridParameterValues(grid));
    const triangles = builder.allocate('triangles', 'uint32x3', 8);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const count = builder.allocate('triangle-count', 'uint32', 1);
    const triangulation = {
      triangles: triangles.view,
      status: {
        count: count.view,
        requiredCount: scalar('required-count'),
        overflow: scalar('triangle-overflow'),
        invalidCount: scalar('invalid-sites'),
        converged: scalar('converged'),
        iterationLimitReached: scalar('iteration-limit-reached'),
        approximation: scalar('approximation')
      }
    };
    builder.graph.add(
      new GPUDelaunayTessellation({positions: positions.view, output: triangulation})
    );
    const surface = builder.allocate('surface', 'float32', width * height);
    const validity = builder.allocate('validity', 'uint32', width * height);
    builder.graph.add(
      new GPUTINGrid({
        grid,
        parameters: affine.view,
        positions: positions.view,
        values: values.view,
        triangulation,
        output: {
          values: surface.view,
          validity: validity.view,
          status: {
            complete: scalar('complete'),
            inputIncomplete: scalar('input-incomplete'),
            invalidCount: scalar('invalid-triangles'),
            unresolvedCount: scalar('unresolved-cells')
          }
        }
      })
    );
    return {
      outputs: {
        surface,
        validity,
        triangles,
        count,
        drawPositions: builder.upload('draw-positions', 'float32x2', inputs.drawPositions)
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'sample a cell',
    rest: [0.42, 0.58],
    resolve(pointer, {outputs, values, world, peek}) {
      const width = values['grid.width'];
      const height = values['grid.height'];
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(width, height, bounds, pointer.x, pointer.y);
      const at = getRasterCellCenter(width, height, bounds, column, row);
      const validity = peek(outputs.validity)?.[index];
      const value = peek(outputs.surface)?.[index];
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout:
          validity === undefined || value === undefined
            ? 'Reading cell'
            : validity === 0
              ? 'No valid sample'
              : `Cell value ${value.toFixed(2)}`
      };
    }
  },
  draw: ({outputs, values}) => [
    {
      layer: 'raster',
      values: outputs.surface,
      columns: values['grid.width'],
      rows: values['grid.height'],
      range: [0, 12]
    },
    {
      layer: 'triangles',
      context: true,
      positions: outputs.drawPositions,
      triangles: outputs.triangles,
      count: outputs.count
    },
    {layer: 'dots', context: true, positions: outputs.drawPositions, radius: 3}
  ]
});
