// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMeshSignedDistanceFieldParameterValues,
  GPUMeshSignedDistanceField,
  GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './mesh-signed-distance-field.parameters';

const COLUMNS = 64;
const ROWS = 48;

export default defineOperationRun({
  parameters,
  caption: 'An open box leaves some signed distances unresolved near its missing lid.',
  createInputs({world}) {
    const middleX = world.width / 2;
    const middleY = world.height / 2;
    const halfSide = Math.min(world.width, world.height) * 0.28;
    const left = middleX - halfSide;
    const right = middleX + halfSide;
    const top = middleY - halfSide;
    const bottom = middleY + halfSide;
    const low = -0.25;
    const high = 0.25;
    const positions = Float32Array.of(
      left,
      top,
      low,
      right,
      top,
      low,
      right,
      bottom,
      low,
      left,
      bottom,
      low,
      left,
      top,
      high,
      right,
      top,
      high,
      right,
      bottom,
      high,
      left,
      bottom,
      high
    );
    // Outward-facing triangles from the open-cube fixture, with the +z face omitted.
    const triangles = Uint32Array.of(
      0,
      2,
      1,
      0,
      3,
      2,
      0,
      1,
      5,
      0,
      5,
      4,
      1,
      2,
      6,
      1,
      6,
      5,
      2,
      3,
      7,
      2,
      7,
      6,
      3,
      0,
      4,
      3,
      4,
      7
    );
    // Mesh coordinates increase down the slice. Convert the projected outline to drawing y.
    const upperY = world.height - top;
    const lowerY = world.height - bottom;
    const outline = Float32Array.of(
      left,
      upperY,
      right,
      upperY,
      right,
      upperY,
      right,
      lowerY,
      right,
      lowerY,
      left,
      lowerY,
      left,
      lowerY,
      left,
      upperY
    );
    return {
      world,
      bounds: [0, 0, world.width, world.height] as const,
      positions,
      triangles,
      outline
    };
  },
  build(builder, inputs) {
    const cellCount = COLUMNS * ROWS;
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH
    );
    const distances = builder.allocate('distances', 'float32', cellCount);
    const unsignedDistances = builder.allocate('unsigned-distances', 'float32', cellCount);
    const outline = builder.upload('outline', 'float32x4', inputs.outline);
    builder.graph.add(
      new GPUMeshSignedDistanceField({
        grid: {
          dimensions: [COLUMNS, ROWS, 1],
          sampleLocation: 'lattice-point',
          parameters: parameterBuffer.view
        },
        positions: builder.upload('positions', 'float32x3', inputs.positions).view,
        triangles: builder.upload('triangles', 'uint32x3', inputs.triangles).view,
        output: {
          distances: distances.view,
          unsignedDistances: unsignedDistances.view,
          windingNumber: builder.allocate('winding-number', 'float32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    const spacingX = inputs.world.width / COLUMNS;
    const spacingY = inputs.world.height / ROWS;
    return {
      outputs: {distances, unsignedDistances, outline},
      update: values =>
        parameterBuffer.write(
          getGPUMeshSignedDistanceFieldParameterValues({
            origin: [spacingX / 2, spacingY / 2, values['origin[2]']],
            spacing: [spacingX, spacingY, 1],
            windingTolerance: values.windingTolerance
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe mesh distance',
    rest: [0.58, 0.55],
    resolve(pointer, {inputs, outputs, peek}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row);
      const signed = peek(outputs.distances)?.[index];
      const unsigned = peek(outputs.unsignedDistances)?.[index];
      let readout = 'Sampling mesh distance';
      if (signed !== undefined && Number.isFinite(signed)) {
        readout = `Signed ${signed.toFixed(3)} m`;
      } else if (unsigned !== undefined && Number.isFinite(unsigned)) {
        readout = `Unsigned ${unsigned.toFixed(3)} m · sign withheld`;
      }
      return {glyphs: [{shape: 'crosshair', at}], readout};
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'lines', context: true, segments: outputs.outline, color: [...theme.ink, 0.7]},
    {
      layer: 'raster',
      values: outputs.distances,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'diverging',
      range: [-0.3, 0.3],
      alpha: 0.86
    }
  ]
});
