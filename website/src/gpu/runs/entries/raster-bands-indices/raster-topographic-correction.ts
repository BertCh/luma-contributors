// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterTopographicCorrectionParameterValues,
  GPURasterTopographicCorrection,
  GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-topographic-correction.parameters';

const SUN_REST: [number, number] = [0.75, 0.5];

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic image at left and corrected reflectance at right. Move the assumed sun to see where the correction becomes undefined.',
  createInputs() {
    const columns = 96;
    const rows = 64;
    const cellCount = columns * rows;
    const slope = new Float32Array(cellCount);
    const aspect = new Float32Array(cellCount);
    const reflectance = new Float32Array(cellCount);
    const validity = new Uint32Array(cellCount);
    const degreesPerRadian = 180 / Math.PI;
    for (let row = 0; row < rows; row++) {
      const north = 1 - (row + 0.5) / rows;
      const bend = 2 * Math.PI * north;
      for (let column = 0; column < columns; column++) {
        const east = (column + 0.5) / columns;
        const index = row * columns + column;
        const eastGradient = 0.84 * Math.cos(2 * Math.PI * (2 * east + 0.22 * Math.sin(bend)));
        const northGradient = eastGradient * 0.22 * Math.PI * Math.cos(bend);
        const gradient = Math.hypot(eastGradient, northGradient);
        slope[index] = Math.atan(gradient) * degreesPerRadian;
        aspect[index] =
          gradient === 0
            ? -1
            : (Math.atan2(-eastGradient, -northGradient) * degreesPerRadian + 360) % 360;
        const albedo = north > 0.52 + 0.13 * Math.sin(5 * east) ? 0.57 : 0.27;
        // Bake direct illumination from the rest sun (270° azimuth, 45° altitude) into the input.
        reflectance[index] = (albedo * (1 + eastGradient)) / Math.hypot(1, gradient);
        validity[index] = Math.hypot(east - 0.78, north - 0.7) > 0.055 ? 1 : 0;
      }
    }
    return {
      columns,
      rows,
      slope,
      aspect,
      reflectance,
      validity,
      azimuth: Float32Array.of(270),
      altitude: Float32Array.of(45)
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: inputs.columns, height: inputs.rows, cellSize: 1});
    const cellCount = inputs.reflectance.length;
    const raw = builder.upload('reflectance', 'float32', inputs.reflectance);
    const validity = builder.upload('input-validity', 'uint32', inputs.validity);
    const slope = builder.upload('slope', 'float32', inputs.slope);
    const aspect = builder.upload('aspect', 'float32', inputs.aspect);
    const azimuth = builder.upload('azimuth', 'float32', inputs.azimuth);
    const altitude = builder.upload('altitude', 'float32', inputs.altitude);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH
    );
    const corrected = builder.allocate('corrected', 'float32', cellCount);
    builder.graph.add(
      new GPURasterTopographicCorrection({
        grid,
        input: {
          id: 'reflectance',
          format: 'float32',
          storage: {kind: 'buffer', values: raw.view},
          validity: validity.view
        },
        terrain: {slope: slope.view, aspect: aspect.view},
        sun: {azimuth: azimuth.view, altitude: altitude.view},
        parameters: settings.view,
        output: {
          incidenceCosine: builder.allocate('incidence', 'float32', cellCount).view,
          values: corrected.view,
          validity: builder.allocate('corrected-validity', 'uint32', cellCount).view,
          status: builder.allocate('status', 'uint32', cellCount).view
        }
      })
    );
    return {
      outputs: {raw, corrected},
      update(values) {
        azimuth.write(inputs.azimuth);
        altitude.write(inputs.altitude);
        settings.write(
          getGPURasterTopographicCorrectionParameterValues({
            cCoefficient: values.cCoefficient,
            minimumCosine: values.minimumCosine
          })
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'move the sun',
    rest: SUN_REST,
    resolve(pointer, {inputs}) {
      const azimuth = Math.round(360 * pointer.unitX) % 360;
      const altitude = Math.round(75 - 60 * pointer.unitY);
      const changed = inputs.azimuth[0] !== azimuth || inputs.altitude[0] !== altitude;
      inputs.azimuth[0] = azimuth;
      inputs.altitude[0] = altitude;
      return {
        rerun: changed,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `Sun ${azimuth}° · ${altitude}° up`
      };
    }
  },
  draw: ({inputs, outputs}) => {
    const {columns, rows} = inputs;
    return [
      {
        layer: 'raster',
        context: true,
        values: outputs.raw,
        columns,
        rows,
        range: [0, 0.85],
        panel: [0, 0, 0.49, 1]
      },
      {
        layer: 'raster',
        values: outputs.corrected,
        columns,
        rows,
        range: [0, 0.85],
        panel: [0.51, 0, 1, 1]
      }
    ];
  }
});
