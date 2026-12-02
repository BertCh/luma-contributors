// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVectorFieldTopologyParameterValues,
  GPUVectorFieldTopology
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {addMaskedPoints} from '../geometry-processing/shared/shape-segments';
import {parameters} from './vector-field-topology.parameters';

const ROW_COUNT = 48;
const CRITICAL_CAPACITY = 16;
const CORE_RADIUS = 0.22;

export default defineOperationRun({
  parameters,
  rebuildOn: ['u.scale', 'v.scale'],
  caption:
    'Swirling strength in a synthetic Lamb–Oseen vortex. The colored dot marks the GPU-classified core.',
  createInputs({world}) {
    const columns = Math.max(16, Math.min(128, Math.round((ROW_COUNT * world.width) / 2) * 2));
    const length = columns * ROW_COUNT;
    const grid: GPURasterMetadata = {
      width: columns,
      height: ROW_COUNT,
      pixelInterpretation: 'area',
      affine: [world.width / columns, 0, 0, 0, -1 / ROW_COUNT, 1]
    };
    const center: [number, number] = [world.width / 2, 0.5];
    return {grid, center, velocityU: new Float32Array(length), velocityV: new Float32Array(length)};
  },
  build(builder, {grid, center, velocityU, velocityV}, values) {
    const horizontal = builder.allocate('u', 'float32', velocityU.length);
    const vertical = builder.allocate('v', 'float32', velocityV.length);
    const controls = builder.upload(
      'parameters',
      'float32',
      getGPUVectorFieldTopologyParameterValues({}, grid)
    );
    const swirlingStrength = builder.allocate('swirling-strength', 'float32', velocityU.length);
    const positions = builder.allocate('positions', 'float32x2', CRITICAL_CAPACITY);
    const classes = builder.allocate('classes', 'uint32', CRITICAL_CAPACITY);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1);
    const count = statusWord('count');
    builder.graph.add(
      new GPUVectorFieldTopology({
        grid,
        u: {
          id: 'u',
          storage: {kind: 'buffer', values: horizontal.view},
          format: 'float32',
          scale: values['u.scale']
        },
        v: {
          id: 'v',
          storage: {kind: 'buffer', values: vertical.view},
          format: 'float32',
          scale: values['v.scale']
        },
        parameters: controls.view,
        output: {
          diagnostics: builder.allocate('diagnostics', 'float32x4', velocityU.length).view,
          swirlingStrength: swirlingStrength.view,
          validity: builder.allocate('validity', 'uint32', velocityU.length).view,
          criticalPoints: {
            ids: builder.allocate('ids', 'uint32', CRITICAL_CAPACITY).view,
            positions: positions.view,
            classes: classes.view,
            status: {
              count: count.view,
              requiredCount: statusWord('required-count').view,
              overflow: statusWord('overflow').view,
              unresolvedCount: statusWord('unresolved-count').view,
              complete: statusWord('complete').view
            }
          }
        }
      })
    );
    return {
      outputs: {
        swirlingStrength,
        positions: addMaskedPoints(builder, 'critical-points', positions, count),
        classes
      },
      update() {
        const [columnStep, , originX, , rowStep, originY] = grid.affine;
        for (let index = 0; index < velocityU.length; index++) {
          const offsetX = originX + ((index % grid.width) + 0.5) * columnStep - center[0];
          const offsetY = originY + (Math.floor(index / grid.width) + 0.5) * rowStep - center[1];
          const radiusSquared = (offsetX ** 2 + offsetY ** 2) / CORE_RADIUS ** 2;
          const angularSpeed =
            radiusSquared === 0 ? 1 : -Math.expm1(-radiusSquared) / radiusSquared;
          velocityU[index] = -offsetY * angularSpeed;
          velocityV[index] = offsetX * angularSpeed;
        }
        horizontal.write(velocityU);
        vertical.write(velocityV);
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move the vortex',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, world}) {
      const center = inputs.center;
      const positionX = Math.max(0.08 * world.width, Math.min(0.92 * world.width, pointer.x));
      const positionY = Math.max(0.08, Math.min(0.92, pointer.y));
      const changed = positionX !== center[0] || positionY !== center[1];
      center[0] = positionX;
      center[1] = positionY;
      return {
        rerun: changed,
        glyphs: [{shape: 'ring', at: [positionX, positionY], radius: CORE_RADIUS * 0.25}],
        readout: `vortex x ${positionX.toFixed(2)} · y ${positionY.toFixed(2)}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.swirlingStrength,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'sequential',
      range: [0, 1.5],
      smoothing: true
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.classes,
      radius: 0.024
    }
  ]
});
