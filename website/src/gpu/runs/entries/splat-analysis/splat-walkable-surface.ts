// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatWalkableSurface,
  GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH,
  getGPUSplatWalkableSurfaceParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-walkable-surface.parameters';

const ROWS = 16;
const LAYER_COUNT = 8;

export default defineOperationRun({
  parameters,
  caption:
    'Colors show connected floor regions in a synthetic scene with a low roof and a raised crossing.',
  createInputs({world}) {
    const columns = Math.max(16, Math.min(40, Math.round(ROWS * world.width)));
    const bounds = [0, 0, world.width, 1] as const;
    const divider = 4 * Math.floor(columns / 8);
    const positions: number[] = [];
    const scales: number[] = [];
    const rotations: number[] = [];
    const centers: number[] = [];
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < columns; column++) {
        const inDivider = column === divider;
        const underRoof = inDivider && row >= 3 && row <= 5;
        const onStep = inDivider && row >= 10 && row <= 12;
        if (inDivider && !underRoof && !onStep) continue;

        const east = column + 0.5;
        const north = ROWS - row - 0.5;
        positions.push(east, north, onStep ? 0.9375 : 0.4375);
        scales.push(0.42, 0.42, 0.125);
        rotations.push(1, 0, 0, 0);
        if (underRoof) {
          positions.push(east, north, 1.5);
          scales.push(0.27, 0.27, 0.5);
          rotations.push(1, 0, 0, 0);
        }
        centers.push(...getRasterCellCenter(columns, ROWS, bounds, column, row));
      }
    }
    return {
      bounds,
      columns,
      centers: Float32Array.from(centers),
      positions: Float32Array.from(positions),
      scales: Float32Array.from(scales),
      rotations: Float32Array.from(rotations),
      opacities: new Float32Array(positions.length / 3).fill(1)
    };
  },
  build(builder, inputs) {
    const cellCount = inputs.columns * ROWS;
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH
    );
    const centers = builder.upload('centers', 'float32x2', inputs.centers);
    const occupancy = builder.allocate('occupancy', 'uint32', cellCount * LAYER_COUNT);
    const elevation = builder.allocate('elevation', 'float32', cellCount);
    const slowness = builder.allocate('slowness', 'float32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const regionLabels = builder.allocate('region-labels', 'uint32', cellCount);
    const status = allocateSplatStatus(builder, 'walkable-surface', [
      'invalidCount',
      'unresolvedCount',
      'candidateOverflow',
      'approximation',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatWalkableSurface({
        scene: {
          positions: builder.upload('positions', 'float32x3', inputs.positions).view,
          scales: builder.upload('scales', 'float32x3', inputs.scales).view,
          rotations: builder.upload('rotations', 'float32x4', inputs.rotations).view,
          opacities: builder.upload('opacities', 'float32', inputs.opacities).view
        },
        grid: {
          width: inputs.columns,
          height: ROWS,
          affine: [1, 0, 0, 0, -1, ROWS],
          pixelInterpretation: 'area'
        },
        minimumElevation: 0,
        layerHeight: 0.5,
        layerCount: LAYER_COUNT,
        parameters: settings.view,
        output: {
          occupancy: occupancy.view,
          elevation: elevation.view,
          slowness: slowness.view,
          validity: validity.view,
          regionLabels: regionLabels.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        centers,
        elevation,
        slowness,
        validity,
        regionLabels,
        complete: status.buffers.complete
      },
      update: ({maximumStepHeight, minimumHeadroom}) =>
        settings.write(
          getGPUSplatWalkableSurfaceParameterValues({
            sigmaLevel: 1,
            maximumStepHeight,
            minimumHeadroom,
            minimumFloorElevation: 0,
            maximumFloorElevation: 1.25
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe the floor',
    rest: [0.25, 0.65],
    resolve(pointer, {inputs: {bounds, columns}, outputs, peek}) {
      const {column, row, index} = getRasterCell(columns, ROWS, bounds, pointer.x, pointer.y);
      const valid = peek(outputs.validity)?.[index];
      const region = peek(outputs.regionLabels)?.[index];
      const elevation = peek(outputs.elevation)?.[index];
      const slowness = peek(outputs.slowness)?.[index];
      const complete = peek(outputs.complete)?.[0];
      let readout = 'Reading floor…';
      if (complete === 0) {
        readout = 'Incomplete floor analysis';
      } else if (valid === 0) {
        readout = 'Blocked cell';
      } else if (
        valid === 1 &&
        region !== undefined &&
        elevation !== undefined &&
        slowness !== undefined
      ) {
        readout = `Region ${region} · ${elevation.toFixed(2)} m · ${slowness.toFixed(2)} s/m`;
      }
      return {
        glyphs: [{shape: 'crosshair', at: getRasterCellCenter(columns, ROWS, bounds, column, row)}],
        readout
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centers, radius: 2},
    {
      layer: 'raster',
      values: outputs.regionLabels,
      columns: inputs.columns,
      rows: ROWS,
      ramp: 'categorical',
      alpha: 0.8
    }
  ]
});
