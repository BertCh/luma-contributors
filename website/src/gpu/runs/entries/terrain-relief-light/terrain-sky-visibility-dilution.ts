// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSkyVisibilityDilutionParameterValues,
  getGPUTerrainHorizonParameterValues,
  GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH,
  GPU_TERRAIN_HORIZON_PARAMETER_LENGTH,
  GPUSkyVisibilityDilution
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {addChannel} from '../density-interpolation-regions/support/channel';
import {parameters} from './terrain-sky-visibility-dilution.parameters';

// The analytic test's four directions, with extra satellites at different elevations.
const SKY = [
  [0, 30],
  [120, 30],
  [240, 30],
  [0, 90],
  [55, 18],
  [150, 52],
  [200, 22],
  [295, 40],
  [325, 23]
] as const;
const HORIZON_SECTORS = 16;
const CELL_SIZE = 10;

export default defineOperationRun({
  parameters,
  createInputs({aspect, world}) {
    const height = 28;
    const width = Math.max(16, Math.min(56, Math.round(height * aspect)));
    const grid = makeGPURasterMetadata({
      width,
      height,
      cellSize: CELL_SIZE,
      origin: [0, height * CELL_SIZE]
    });
    const elevation = Float32Array.from({length: width * height}, (_, index) => {
      // Extend the test's asymmetric ridge into a winding crest and a lower spur.
      const column = (index % width) / (width - 1);
      const row = Math.floor(index / width) / (height - 1);
      const crest = (column - 0.43 - 0.15 * Math.sin((row + 0.1) * Math.PI)) / 0.035;
      const spur = (row - 0.62 + 0.48 * (column - 0.28)) / 0.055;
      return (
        78 * Math.exp(-(crest ** 2)) + 43 * Math.exp(-(spur ** 2) - ((column - 0.28) / 0.18) ** 2)
      );
    });
    return {grid, elevation, bounds: [0, 0, world.width, world.height] as const, rotation: 0};
  },
  build(builder, inputs) {
    const {grid} = inputs;
    const cellCount = grid.width * grid.height;
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const satelliteDirections = builder.allocate('satellite-directions', 'float32x2', SKY.length);
    const mask = builder.allocate(
      'elevation-mask',
      'float32',
      GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH
    );
    const horizonSettings = builder.allocate(
      'horizon-settings',
      'float32',
      GPU_TERRAIN_HORIZON_PARAMETER_LENGTH
    );
    const dilution = builder.allocate('dilution', 'float32x4', cellCount);
    const visibleSatelliteCount = builder.allocate('visible-satellite-count', 'uint32', cellCount);
    builder.graph.add(
      new GPUSkyVisibilityDilution({
        grid,
        terrain: {
          kind: 'dem',
          elevation: makeGPURasterBand(elevation.view, grid),
          parameters: horizonSettings.view,
          directionCount: HORIZON_SECTORS,
          horizon: builder.allocate('horizon', 'float32', cellCount * HORIZON_SECTORS).view,
          maximumRadius: 22,
          stepGrowth: 1
        },
        satelliteDirections: satelliteDirections.view,
        parameters: mask.view,
        output: {
          dilution: dilution.view,
          visibleSatelliteCount: visibleSatelliteCount.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          cellFlags: builder.allocate('cell-flags', 'uint32', cellCount).view,
          status: {approximation: builder.allocate('approximation', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {
        elevation,
        positionDilution: addChannel(builder, dilution, 1, 'position-dilution'),
        visibleSatelliteCount
      },
      update({elevationMaskDegrees, maximumDistance}) {
        mask.write(getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees}));
        horizonSettings.write(getGPUTerrainHorizonParameterValues({maximumDistance}, grid));
        satelliteDirections.write(
          Float32Array.from(
            SKY.flatMap(([azimuth, elevation]) => [
              (azimuth + inputs.rotation + 360) % 360,
              elevation
            ])
          )
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'rotate the sky',
    rest: [0.5, 0.22],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const center = [world.width / 2, world.height / 2] as const;
      const rotation = Math.round(
        (Math.atan2(pointer.x - center[0], pointer.y - center[1]) * 180) / Math.PI
      );
      const changed = rotation !== inputs.rotation;
      inputs.rotation = rotation;
      const {index} = getRasterCell(
        inputs.grid.width,
        inputs.grid.height,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const count = peek(outputs.visibleSatelliteCount)?.[index];
      const positionDilution = peek(outputs.positionDilution)?.[index];
      const dilutionLabel =
        positionDilution === undefined
          ? '…'
          : Number.isFinite(positionDilution)
            ? positionDilution.toFixed(2)
            : '—';
      const readout =
        count === undefined
          ? `Sky ${rotation}°`
          : `${rotation}° · ${count} sats · PDOP ${dilutionLabel}`;
      return {
        rerun: changed,
        glyphs: [{shape: 'arrow', from: center, to: [pointer.x, pointer.y]}],
        readout
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'grey',
      range: [0, 85],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.positionDilution,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'sequential',
      range: [1.4, 4.5],
      alpha: 0.83
    }
  ]
});
