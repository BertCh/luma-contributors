// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudRasterizeParameterValues,
  GPUPointCloudRasterize,
  type GPUPointCloudRasterizeGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './pointcloud-rasterize.parameters';

const EMPTY_CELL_VALUE = -40;

export default defineOperationRun({
  parameters,
  caption: 'Nearby synthetic point elevations form an inverse-distance-weighted raster.',
  createInputs({random, world}) {
    const height = 24;
    const width = Math.max(12, Math.round(height * world.width));
    const grid: GPUPointCloudRasterizeGrid = {
      width,
      height,
      affine: [1, 0, -width / 2, 0, -1, height / 2],
      pixelInterpretation: 'area'
    };
    // Adapt the radius fixture: a point at a cell centre, an exterior return, and gaps in support.
    const positions: number[] = [];
    const dots: number[] = [];
    const addPoint = (column: number, row: number, elevation: number) => {
      positions.push(column - width / 2, height / 2 - row, elevation);
      dots.push((column / width) * world.width, 1 - row / height);
    };
    addPoint(Math.floor(width / 2) + 0.5, Math.floor(height / 2) + 0.5, 24);
    addPoint(-0.25, 7.5, 12);
    for (let sample = 0; sample < 135; sample++) {
      const across = random();
      const down = random();
      const ridge = 0.51 + 0.2 * Math.sin(across * Math.PI * 2);
      const distance = Math.abs(down - ridge);
      if (distance > 0.24 && random() < 0.84) continue;
      const elevation = 4 + 16 * Math.max(0, 1 - distance / 0.34) + random() * 5;
      addPoint(across * width, down * height, elevation);
    }
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(width * height * 2);
    for (let cell = 0; cell < width * height; cell++) {
      centers.set(
        getRasterCellCenter(width, height, bounds, cell % width, Math.floor(cell / width)),
        cell * 2
      );
    }
    return {
      grid,
      positions: Float32Array.from(positions),
      dots: Float32Array.from(dots),
      centers: createPointIndex(centers),
      probeCell: -1
    };
  },
  build(builder, {grid, positions, dots}, values) {
    const cellCount = grid.width * grid.height;
    const allocateFloat = (name: string) => builder.allocate(name, 'float32', cellCount);
    const idw = allocateFloat('idw');
    const pointCount = builder.allocate('point-count', 'uint32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const pack = (radius: number, power: number) =>
      getGPUPointCloudRasterizeParameterValues({
        grid,
        radius,
        power,
        emptyCellValue: EMPTY_CELL_VALUE
      });
    const settings = builder.upload('parameters', 'float32', pack(values.radius, values.power));
    builder.graph.add(
      new GPUPointCloudRasterize({
        grid,
        positions: builder.upload('positions', 'float32x3', positions).view,
        parameters: settings.view,
        output: {
          pointCount: pointCount.view,
          minimum: allocateFloat('minimum').view,
          maximum: allocateFloat('maximum').view,
          mean: allocateFloat('mean').view,
          standardDeviation: allocateFloat('standard-deviation').view,
          idw: idw.view,
          validity: validity.view
        }
      })
    );
    return {
      outputs: {dots: builder.upload('dots', 'float32x2', dots), idw, pointCount, validity},
      update: current => settings.write(pack(current.radius, current.power))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a cell',
    rest: ({
      inputs: {
        grid: {width, height}
      }
    }) => [(Math.floor(width / 2) + 0.5) / width, (Math.floor(height / 2) + 0.5) / height],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {width, height} = inputs.grid;
      const bounds = [0, 0, world.width, world.height] as const;
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const at = getRasterCellCenter(width, height, bounds, cell % width, Math.floor(cell / width));
      const validity = peek(outputs.validity)?.[cell];
      const idw = peek(outputs.idw)?.[cell];
      const pointCount = peek(outputs.pointCount)?.[cell];
      const glyphs = [{shape: 'crosshair', at}] as const;
      if (validity === 0) return {glyphs, readout: 'Empty cell'};
      if (idw === undefined || pointCount === undefined || validity === undefined) {
        return {glyphs, readout: 'Reading cell'};
      }
      return {
        glyphs,
        readout: `IDW ${idw.toFixed(1)} m · ${pointCount} ${pointCount === 1 ? 'point' : 'points'}`
      };
    }
  },
  draw: ({inputs: {grid}, outputs}) => [
    {layer: 'dots', context: true, positions: outputs.dots, radius: 2.2},
    {
      layer: 'raster',
      columns: grid.width,
      rows: grid.height,
      values: outputs.idw,
      range: [0, 25],
      fade: true
    }
  ]
});
