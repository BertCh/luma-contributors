// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudPlotMetricsParameterValues,
  GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT,
  GPUPointCloudPlotMetrics,
  GPUPointCloudRasterize,
  type GPUPointCloudRasterizeGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './pointcloud-plot-metrics.parameters';

const COVER_PANEL = [0, 0.08, 0.49, 0.92] as const;
const PERCENTILE_PANEL = [0.51, 0.08, 1, 0.92] as const;

export default defineOperationRun({
  parameters,
  createInputs({random, world}) {
    const height = 12;
    const width = Math.max(6, Math.round((height * world.width * 0.49) / 0.84));
    const grid: GPUPointCloudRasterizeGrid = {
      width,
      height,
      affine: [1, 0, 0, 0, -1, height],
      pixelInterpretation: 'area'
    };
    // Adapt the bin handoff fixture with repeated heights, unknown ordinals and empty cells.
    const positions: number[] = [];
    const elevations: number[] = [];
    const returnNumbers: number[] = [];
    const dots: number[] = [];
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const ridge = 0.5 + 0.19 * Math.sin((column / width) * 2 * Math.PI);
        const distance = Math.abs((row + 0.5) / height - ridge);
        if (distance > 0.3 && random() < 0.65) continue;
        const canopy = 5 + 15 * Math.max(0, 1 - distance / 0.35);
        for (let sample = 0; sample < 9; sample++) {
          const east = column + 0.1 + 0.8 * random();
          const south = row + 0.1 + 0.8 * random();
          const returnNumber = sample % 4;
          const elevation = Math.round(canopy * (1 - 0.17 * returnNumber) + 6 * random() - 3);
          positions.push(east, height - south, elevation);
          elevations.push(elevation);
          returnNumbers.push(returnNumber);
          dots.push(
            (east / width) * world.width * COVER_PANEL[2],
            COVER_PANEL[3] - (south / height) * (COVER_PANEL[3] - COVER_PANEL[1])
          );
        }
      }
    }
    return {
      grid,
      positions: Float32Array.from(positions),
      elevations: Float32Array.from(elevations),
      returnNumbers: Uint32Array.from(returnNumbers),
      dots: Float32Array.from(dots)
    };
  },
  build(builder, {grid, positions, elevations, returnNumbers, dots}, values) {
    const cellCount = grid.width * grid.height;
    const floatBand = (name: string) => builder.allocate(name, 'float32', cellCount);
    const cellRows = builder.allocate('cell-rows', 'uint32', elevations.length);
    const binComplete = builder.allocate('bin-complete', 'uint32', 1);
    builder.graph.add(
      new GPUPointCloudRasterize({
        mode: 'bin',
        grid,
        positions: builder.upload('positions', 'float32x3', positions).view,
        output: {
          pointCount: builder.allocate('bin-count', 'uint32', cellCount).view,
          minimum: floatBand('minimum').view,
          maximum: floatBand('maximum').view,
          mean: floatBand('mean').view,
          standardDeviation: floatBand('standard-deviation').view,
          idw: floatBand('idw').view,
          validity: builder.allocate('bin-validity', 'uint32', cellCount).view,
          cellRows: cellRows.view,
          status: {complete: binComplete.view}
        }
      })
    );
    const pack = (current: Record<string, number>) =>
      getGPUPointCloudPlotMetricsParameterValues({
        heightThreshold: current.heightThreshold,
        percentileProbabilities: [current.percentileProbabilities]
      });
    const settings = builder.upload('plot-settings', 'float32', pack(values));
    const cover = floatBand('canopy-cover');
    const percentile = floatBand('height-percentile');
    builder.graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'cells',
          grid,
          cellRows: cellRows.view,
          status: {complete: binComplete.view}
        },
        elevations: builder.upload('elevations', 'float32', elevations).view,
        returnNumber: builder.upload('return-numbers', 'uint32', returnNumbers).view,
        areas: builder.upload('areas', 'float32', new Float32Array(cellCount).fill(1)).view,
        parameters: settings.view,
        output: {
          pointCount: builder.allocate('point-count', 'uint32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          canopyCover: cover.view,
          pointDensity: floatBand('point-density').view,
          heightPercentile: percentile.view,
          returnRatio: builder.allocate(
            'return-ratio',
            'float32',
            cellCount * GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT
          ).view,
          status: {complete: builder.allocate('metrics-complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {dots: builder.upload('dots', 'float32x2', dots), cover, percentile},
      update: current => settings.write(pack(current))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'move threshold and percentile',
    x: 'percentileProbabilities',
    y: 'heightThreshold',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Above ${values.heightThreshold} m · P${Math.round(100 * values.percentileProbabilities)}`
    })
  }),
  draw: ({inputs: {grid}, outputs}) => [
    {layer: 'dots', context: true, positions: outputs.dots, radius: 1.3},
    {
      layer: 'raster',
      columns: grid.width,
      rows: grid.height,
      panel: COVER_PANEL,
      values: outputs.cover,
      range: [0, 1]
    },
    {
      layer: 'raster',
      columns: grid.width,
      rows: grid.height,
      panel: PERCENTILE_PANEL,
      values: outputs.percentile,
      range: [0, 24]
    }
  ]
});
