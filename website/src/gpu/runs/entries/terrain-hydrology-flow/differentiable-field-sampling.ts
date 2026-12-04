// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDifferentiableFieldSamplingParameterValues,
  GPUDifferentiableFieldSampling
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './differentiable-field-sampling.parameters';

const COLUMNS = 3;
const ROWS = 2;
const FIELD_PLACEMENT = {origin: [10, 20], cellSize: [2, -4]} as const;

function getAnchor(values: Record<string, number>, width: number): [number, number] {
  return [((values['positions.x'] - 10) / 6) * width, (values['positions.y'] - 12) / 8];
}

export default defineOperationRun({
  parameters,
  caption: 'Velocity in ink, x derivative in blue and y derivative in orange.',
  createInputs({world}) {
    // The headless signed affine fixture has row zero at the top and cell centres at y = 18 and 14.
    const velocities = new Float32Array(COLUMNS * ROWS * 2);
    const eastward = new Float32Array(COLUMNS * ROWS);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        const index = row * COLUMNS + column;
        const offsetX = 2 * column;
        const offsetY = -4 * row;
        eastward[index] = 1 + 2 * offsetX - 3 * offsetY;
        velocities.set([eastward[index], -2 - 1.5 * offsetX + 0.5 * offsetY], 2 * index);
      }
    }
    return {world, velocities, eastward};
  },
  build(builder, {velocities, eastward}) {
    const positions = builder.allocate('positions', 'float32x2', 1);
    const sampled = builder.allocate('sampled', 'float32x2', 1);
    const jacobians = builder.allocate('jacobians', 'float32x4', 1);
    const settings = builder.upload(
      'parameters',
      'float32',
      getGPUDifferentiableFieldSamplingParameterValues({fieldPlacement: FIELD_PLACEMENT})
    );
    builder.graph.add(
      new GPUDifferentiableFieldSampling({
        fieldWidth: COLUMNS,
        fieldHeight: ROWS,
        velocities: builder.upload('velocities', 'float32x2', velocities).view,
        positions: positions.view,
        parameters: settings.view,
        output: {
          velocities: sampled.view,
          jacobians: jacobians.view,
          validity: builder.allocate('validity', 'uint32', 1).view
        }
      })
    );
    return {
      outputs: {eastward: builder.upload('eastward', 'float32', eastward), sampled, jacobians},
      update: values =>
        positions.write(Float32Array.of(values['positions.x'], values['positions.y']))
    };
  },
  async afterRun({inputs, outputs, values, upload}) {
    const [velocityBytes, jacobianBytes] = await Promise.all([
      outputs.sampled.buffer.readAsync(),
      outputs.jacobians.buffer.readAsync()
    ]);
    const velocity = new Float32Array(velocityBytes.buffer, velocityBytes.byteOffset, 2);
    const jacobian = new Float32Array(jacobianBytes.buffer, jacobianBytes.byteOffset, 4);
    const [x, y] = getAnchor(values, inputs.world.width);
    const scale = Math.min(inputs.world.width, 1);
    const vector = (id: string, east: number, north: number, length: number) =>
      upload(
        id,
        'float32x4',
        Float32Array.of(x, y, x + east * length * scale, y + north * length * scale)
      );
    return {
      velocity: vector('velocity', velocity[0], velocity[1], 0.013),
      alongX: vector('along-x', jacobian[0], jacobian[1], 0.07),
      alongY: vector('along-y', jacobian[2], jacobian[3], 0.07)
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'place',
    hint: 'move sample position',
    x: 'positions.x',
    y: 'positions.y',
    decorate: (values, _pointer, {world}) => ({
      glyphs: [{shape: 'ring', at: getAnchor(values, world.width), radius: 0.018}],
      readout: `position (${values['positions.x']}, ${values['positions.y']}) m`
    })
  }),
  draw: ({outputs, extra, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.eastward,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 21]
    },
    ...(extra
      ? ([
          {layer: 'lines', segments: extra.velocity, color: [...theme.ink, 1], radius: 2},
          {layer: 'lines', segments: extra.alongX, color: [...theme.categories[0], 1], radius: 3},
          {layer: 'lines', segments: extra.alongY, color: [...theme.categories[1], 1], radius: 3}
        ] as const)
      : [])
  ]
});
