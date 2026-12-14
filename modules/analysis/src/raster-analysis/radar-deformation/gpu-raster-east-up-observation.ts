// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {SENSOR_DIRECTION_WGSL} from './radar-deformation-wgsl';

export type GPURasterEastUpObservationOutput = RasterCellOutput<
  'eastCoefficient' | 'adjustedDisplacement'
>;
export type GPURasterEastUpObservationProps = RasterCellProps<
  'lineOfSightDisplacement' | 'northDisplacement' | 'incidenceDegrees' | 'sensorAzimuthDegrees',
  GPURasterEastUpObservationOutput
>;

/**
 * Reduce one toward-sensor observation to adjustedDisplacement =
 * eastCoefficient × eastDisplacement + upDisplacement, holding north fixed.
 * Angles follow GPURasterLineOfSightProjection. All displacements share units.
 * Reject directions with an up component below 0.01 to limit noise amplification.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterEastUpObservation extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterEastUpObservationProps) {
    super(props, {
      operation: 'GPURasterEastUpObservation',
      id: 'raster-east-up-observation',
      inputs: [
        'lineOfSightDisplacement',
        'northDisplacement',
        'incidenceDegrees',
        'sensorAzimuthDegrees'
      ],
      outputs: ['eastCoefficient', 'adjustedDisplacement'],
      helpers: SENSOR_DIRECTION_WGSL,
      body: /* wgsl */ `
        if (!validSensorAngles(incidenceDegrees, sensorAzimuthDegrees)) {
          return vec2f(getNaN());
        }
        let direction = sensorDirection(incidenceDegrees, sensorAzimuthDegrees);
        // Normalization can amplify a line-of-sight error at most 100 times.
        let minimumUpComponent = 0.01;
        if (direction.z < minimumUpComponent) {
          return vec2f(getNaN());
        }
        let remaining = lineOfSightDisplacement - direction.y * northDisplacement;
        return vec2f(direction.x, remaining) / direction.z;
      `
    });
  }
}
