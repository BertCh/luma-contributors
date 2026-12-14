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

export type GPURasterLineOfSightProjectionOutput = RasterCellOutput<'lineOfSightDisplacement'>;
export type GPURasterLineOfSightProjectionProps = RasterCellProps<
  | 'eastDisplacement'
  | 'northDisplacement'
  | 'upDisplacement'
  | 'incidenceDegrees'
  | 'sensorAzimuthDegrees',
  GPURasterLineOfSightProjectionOutput
>;

/**
 * Project local east, north and up displacements onto the ground-to-sensor
 * direction. Incidence is measured from up, sensor azimuth clockwise from
 * north. Angles are in degrees and displacement units are preserved.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterLineOfSightProjection
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterLineOfSightProjectionProps) {
    super(props, {
      operation: 'GPURasterLineOfSightProjection',
      id: 'raster-line-of-sight-projection',
      inputs: [
        'eastDisplacement',
        'northDisplacement',
        'upDisplacement',
        'incidenceDegrees',
        'sensorAzimuthDegrees'
      ],
      outputs: ['lineOfSightDisplacement'],
      helpers: SENSOR_DIRECTION_WGSL,
      body: /* wgsl */ `
        if (!validSensorAngles(incidenceDegrees, sensorAzimuthDegrees)) {
          return getNaN();
        }
        let direction = sensorDirection(incidenceDegrees, sensorAzimuthDegrees);
        return dot(direction, vec3f(eastDisplacement, northDisplacement, upDisplacement));
      `
    });
  }
}
