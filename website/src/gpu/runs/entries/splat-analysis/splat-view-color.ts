// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatViewColorParameterValues,
  GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH,
  GPUSplatViewColor
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp, findParameter, type Point} from '../../interaction';
import {getGroundElevation} from './_lib/scene';
import {parameters} from './splat-view-color.parameters';

const ROWS = 80;
const HALF_NORTH = 480;
const METERS_PER_WORLD_UNIT = 2 * HALF_NORTH;
const CAMERA_HEIGHT = 740;
const DEGREE = 1;
const COEFFICIENT_WORD_COUNT = 3 * (DEGREE + 1) ** 2;
const DC_BASIS = 1 / Math.sqrt(4 * Math.PI);
const eastParameter = findParameter(parameters, 'cameraPosition[0]');
const northParameter = findParameter(parameters, 'cameraPosition[1]');

function projectCamera(east: number, north: number, world: {width: number; height: number}): Point {
  return [
    world.width / 2 + east / METERS_PER_WORLD_UNIT,
    world.height / 2 + north / METERS_PER_WORLD_UNIT
  ];
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic mountain with one Gaussian color per map cell. Camera height stays at 740 m.',
  createInputs: ({aspect}) => {
    const columns = clamp(Math.round(ROWS * aspect), 8, 192);
    const count = columns * ROWS;
    const positions = new Float32Array(count * 3);
    const elevations = new Float32Array(count);
    const coefficients = new Float32Array(count * COEFFICIENT_WORD_COUNT);
    for (let index = 0; index < count; index++) {
      const east = (((index % columns) + 0.5) / columns - 0.5) * METERS_PER_WORLD_UNIT * aspect;
      const north = (0.5 - (Math.floor(index / columns) + 0.5) / ROWS) * METERS_PER_WORLD_UNIT;
      const height = getGroundElevation(east, north);
      positions.set([east, north, height], index * 3);
      elevations[index] = height;

      // Use the terrain normal to orient each first-order lobe and vary the tint by direction.
      const eastSlope = getGroundElevation(east + 1, north) - height;
      const northSlope = getGroundElevation(east, north + 1) - height;
      const normalLength = Math.hypot(eastSlope, northSlope, 1);
      const alpine = clamp((height - 30) / 320, 0, 1);
      const baseColor = [0.17 + 0.37 * alpine, 0.29 + 0.25 * alpine, 0.25 + 0.32 * alpine];
      const coefficientOffset = index * COEFFICIENT_WORD_COUNT;
      coefficients.set(
        baseColor.map(color => (color - 0.5) / DC_BASIS),
        coefficientOffset
      );
      // Degree-1 basis order is proportional to [-y, z, -x].
      const northLobe = (-0.66 * northSlope) / normalLength;
      const zenithLobe = -0.66 / normalLength;
      const eastLobe = (-0.66 * eastSlope) / normalLength;
      coefficients.set(
        [
          northLobe - 0.28,
          northLobe,
          northLobe + 0.3,
          zenithLobe,
          zenithLobe,
          zenithLobe,
          eastLobe + 0.33,
          eastLobe - 0.2,
          eastLobe - 0.18
        ],
        coefficientOffset + 3
      );
    }
    return {columns, positions, elevations, coefficients};
  },
  build(builder, inputs) {
    const count = inputs.elevations.length;
    const positions = builder.upload('centers', 'float32x3', inputs.positions);
    const coefficients = builder.upload('coefficients', 'float32x3', inputs.coefficients);
    const elevations = builder.upload('elevations', 'float32', inputs.elevations);
    const camera = builder.allocate('camera', 'float32', GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH);
    const colors = builder.allocate('colors', 'float32x4', count);
    const validity = builder.allocate('validity', 'uint32', count);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    builder.graph.add(
      new GPUSplatViewColor({
        degree: DEGREE,
        positions: positions.view,
        coefficients: coefficients.view,
        parameters: camera.view,
        output: {
          colors: colors.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    return {
      outputs: {colors, elevations},
      update: values =>
        camera.write(
          getGPUSplatViewColorParameterValues({
            cameraPosition: [values[eastParameter.id], values[northParameter.id], CAMERA_HEIGHT]
          })
        )
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the camera',
    rest: ({world, toUnit}) =>
      toUnit(projectCamera(eastParameter.default, northParameter.default, world)),
    resolve(pointer, {world}) {
      const east = Math.fround(
        clamp(
          (clamp(pointer.x, 0, world.width) - world.width / 2) * METERS_PER_WORLD_UNIT,
          eastParameter.min,
          eastParameter.max
        )
      );
      const north = Math.fround(
        clamp(
          (clamp(pointer.y, 0, world.height) - world.height / 2) * METERS_PER_WORLD_UNIT,
          northParameter.min,
          northParameter.max
        )
      );
      return {
        values: {[eastParameter.id]: east, [northParameter.id]: north},
        glyphs: [{shape: 'crosshair', at: projectCamera(east, north, world)}],
        readout: `Camera E ${east.toFixed(0)} · N ${north.toFixed(0)} m`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevations,
      columns: inputs.columns,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 380]
    },
    {layer: 'image', colors: outputs.colors, columns: inputs.columns, rows: ROWS, smoothing: true}
  ]
});
