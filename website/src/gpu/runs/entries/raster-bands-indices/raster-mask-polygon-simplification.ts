// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPULineSimplificationParameterValues,
  GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH,
  GPURasterMaskPolygonSimplification
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterMaskPolygonsParameterValues,
  GPURasterMaskPolygons,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-mask-polygon-simplification.parameters';
import {drawRaster} from './support/bands';
import {readFloat32, readUint32} from './support/labels';

// The headless staircase fixture, padded with no-data and one isolated class cell.
const MASK = ['........', '.1122...', '.1112.3.', '.1112...', '.1112...', '........'];

function allocatePolygonPorts(builder: RunBuilder, prefix: string) {
  const positions = builder.allocate(`${prefix}-positions`, 'float32x2', 32);
  const ringOffsets = builder.allocate(`${prefix}-ring-offsets`, 'uint32', 5);
  const ringCount = builder.allocate(`${prefix}-ring-count`, 'uint32', 1);
  const scalar = (name: string) => builder.allocate(`${prefix}-${name}`, 'uint32', 1).view;
  return {
    positions,
    ringOffsets,
    ringCount,
    scalar,
    columns: {
      positions: positions.view,
      ringOffsets: ringOffsets.view,
      polygonOffsets: builder.allocate(`${prefix}-polygon-offsets`, 'uint32', 5).view,
      polygonClassValue: builder.allocate(`${prefix}-classes`, 'uint32', 4).view,
      sourceFeatureRows: builder.allocate(`${prefix}-source-rows`, 'uint32', 4).view
    },
    area: builder.allocate(`${prefix}-areas`, 'float32', 4).view,
    status: {
      count: scalar('count'),
      ringCount: ringCount.view,
      vertexCount: scalar('vertex-count'),
      requiredCount: scalar('required-count'),
      requiredRingCount: scalar('required-ring-count'),
      requiredVertexCount: scalar('required-vertex-count'),
      overflow: scalar('overflow'),
      complete: scalar('complete')
    }
  };
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['simplifyBoundary'],
  buildCache: 2,
  caption: 'The outline shows the simplified rings over the original class cells.',
  createInputs({world}) {
    const columns = MASK[0].length;
    const rows = MASK.length;
    const grid = makeGPURasterMetadata({width: columns, height: rows, origin: [0, rows]});
    const classes = Uint32Array.from(MASK.join(''), value =>
      value === '.' ? 0xffffffff : Number(value)
    );
    return {
      grid,
      classes,
      columns,
      rows,
      xScale: world.width / columns,
      yScale: world.height / rows
    };
  },
  build(builder, {grid, classes}, values) {
    const classBuffer = builder.upload('classes', 'uint32', classes);
    const polygonizer = allocatePolygonPorts(builder, 'source');
    const simplified = allocatePolygonPorts(builder, 'simplified');
    const packedGrid = getGPURasterMaskPolygonsParameterValues({}, grid);
    const gridParameters = builder.upload('mask-parameters', 'float32', packedGrid);
    const tolerance = builder.allocate(
      'simplification-parameters',
      'float32',
      GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH,
      GPURasterMaskPolygonSimplification
    );
    const input = {
      ...polygonizer.columns,
      polygonArea: polygonizer.area,
      status: polygonizer.status
    };
    builder.graph.add(
      new GPURasterMaskPolygons({
        grid,
        input: makeGPURasterBand(classBuffer.view, grid, {id: 'classes'}),
        parameters: gridParameters.view,
        output: input
      })
    );
    builder.graph.add(
      new GPURasterMaskPolygonSimplification({
        input,
        parameters: tolerance.view,
        simplifyBoundary: values.simplifyBoundary === 1,
        maximumIterations: 8,
        output: {
          ...simplified.columns,
          sourcePolygonArea: simplified.area,
          status: {
            ...simplified.status,
            inputIncomplete: simplified.scalar('input-incomplete'),
            candidateOverflow: simplified.scalar('candidate-overflow'),
            approximation: simplified.scalar('approximation'),
            converged: simplified.scalar('converged'),
            iterationLimitReached: simplified.scalar('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {
        classes: classBuffer,
        positions: simplified.positions,
        ringOffsets: simplified.ringOffsets,
        ringCount: simplified.ringCount
      },
      update(current) {
        tolerance.write(getGPULineSimplificationParameterValues({tolerance: current.tolerance}));
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const [positions, offsets, [ringCount]] = await Promise.all([
      readFloat32(outputs.positions),
      readUint32(outputs.ringOffsets),
      readUint32(outputs.ringCount)
    ]);
    if (ringCount === 0) return undefined;

    const segments = new Float32Array(4 * (offsets[ringCount] - ringCount));
    const {xScale, yScale} = inputs;
    let segmentOffset = 0;
    for (let ring = 0; ring < ringCount; ring++) {
      for (let vertex = offsets[ring]; vertex + 1 < offsets[ring + 1]; vertex++) {
        segments[segmentOffset++] = positions[2 * vertex] * xScale;
        segments[segmentOffset++] = positions[2 * vertex + 1] * yScale;
        segments[segmentOffset++] = positions[2 * vertex + 2] * xScale;
        segments[segmentOffset++] = positions[2 * vertex + 3] * yScale;
      }
    }
    return upload('simplified-ring-segments', 'float32x4', segments);
  },
  interaction: bindAxes(parameters, {
    kind: 'reach',
    hint: 'change boundary tolerance',
    x: 'tolerance',
    decorate(values, pointer, {world}) {
      const halfLength = (values.tolerance * world.width) / MASK[0].length;
      return {
        glyphs: [
          {
            shape: 'line',
            from: [pointer.x - halfLength, pointer.y],
            to: [pointer.x + halfLength, pointer.y]
          }
        ]
      };
    }
  }),
  draw: ({inputs, outputs, extra}) => [
    drawRaster(inputs, outputs.classes, {context: true}),
    ...(extra ? [{layer: 'lines' as const, segments: extra, radius: 1.6}] : [])
  ]
});
