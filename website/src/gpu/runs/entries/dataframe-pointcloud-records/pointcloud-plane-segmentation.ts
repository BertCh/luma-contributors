// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudPlaneSegmentationParameterValues,
  GPUPointCloudPlaneSegmentation,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './pointcloud-plane-segmentation.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Highlighted inliers in a synthetic roof, wall and outlier cloud.',
  createInputs({world}) {
    // Densify the headless fixture's sloped roof, and vary elevation and normal errors separately.
    const positions: number[] = [];
    const normals: number[] = [];
    const projected: number[] = [];
    const addPoint = (x: number, y: number, z: number, normalAngle: number) => {
      positions.push(x, y, z);
      normals.push(-Math.sin(normalAngle), 0, Math.cos(normalAngle));
      projected.push(world.width * (0.43 + 0.105 * x + 0.045 * y), 0.28 + 0.11 * y + 0.11 * z);
    };
    for (let row = 0; row < 6; row++) {
      for (let column = 0; column < 7; column++) {
        const x = -2.4 + column * 0.8;
        const y = -1.75 + row * 0.7;
        const elevationError = (((3 * column + 5 * row) % 13) - 6) * 0.036;
        const angleError = ((((2 * column + 3 * row) % 9) - 4) * Math.PI) / 28;
        const orientation = (row + column) % 2 === 0 ? 0 : Math.PI;
        addPoint(x, y, 2 + x / 2 + elevationError, Math.atan(0.5) + angleError + orientation);
      }
    }
    for (let row = 0; row < 4; row++) {
      for (let column = 0; column < 4; column++) {
        addPoint(3.2, -1.5 + column, 0.1 + row * 0.67, Math.PI / 2);
      }
    }
    addPoint(-3, -1, 0.4, 0);
    addPoint(-2.5, 1.7, 3.4, 0);
    addPoint(0.5, -2, 0.4, 0);
    return {
      positions: Float32Array.from(positions),
      normals: Float32Array.from(normals),
      projected: Float32Array.from(projected)
    };
  },
  build(builder, inputs) {
    const pointCount = inputs.positions.length / 3;
    const positions = builder.upload('positions', 'float32x3', inputs.positions);
    const normals = builder.upload('normals', 'float32x3', inputs.normals);
    const centers = builder.upload('projected-positions', 'float32x2', inputs.projected);
    const parameterWords = builder.allocate(
      'parameters',
      'uint32',
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH
    );
    const sourceRows = builder.allocate('source-rows', 'uint32', pointCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: positions.view,
        normals: normals.view,
        parameters: parameterWords.view,
        output: {
          sourceRows: sourceRows.view,
          coefficients: builder.allocate('coefficients', 'float32x4', 1).view,
          anchor: builder.allocate('anchor', 'float32x3', 1).view,
          rootMeanSquareError: builder.allocate('root-mean-square-error', 'float32', 1).view,
          validity: statusWord('validity'),
          status: {
            count: count.view,
            requiredCount: statusWord('required-count'),
            overflow: statusWord('overflow'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            approximation: statusWord('approximation'),
            code: statusWord('code')
          }
        }
      })
    );
    const inlierCenters = builder.allocate('inlier-positions', 'float32x2', pointCount);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'project-plane-inliers',
          operation: 'PointCloudPlaneSegmentationDisplay',
          invocationCount: pointCount,
          bindings: [
            getWGSLKernelBinding('centers', centers.view),
            getWGSLKernelBinding('rows', sourceRows.view),
            getWGSLKernelBinding('rowCount', count.view),
            getWGSLKernelBinding('inlierCenters', inlierCenters.view, 'read_write')
          ],
          body: /* wgsl */ `
let destination = inlierCentersOffset + index * 2u;
var center = vec2f(-10.0);
if (index < rowCount[rowCountOffset]) {
  let centerWord = centersOffset + rows[rowsOffset + index] * 2u;
  center = vec2f(centers[centerWord], centers[centerWord + 1u]);
}
inlierCenters[destination] = center.x;
inlierCenters[destination + 1u] = center.y;`
        })
      ]
    });
    return {
      outputs: {centers, inlierCenters},
      update: values =>
        parameterWords.write(
          getGPUPointCloudPlaneSegmentationParameterValues({
            distanceThreshold: values['distanceThreshold'],
            maximumNormalAngleDegrees: values['maximumNormalAngleDegrees']
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust plane tolerances',
    x: 'distanceThreshold',
    y: 'maximumNormalAngleDegrees',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${values['distanceThreshold'].toFixed(2)} m · ${values['maximumNormalAngleDegrees']}°`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centers, radius: 3},
    {layer: 'dots', positions: outputs.inlierCenters, radius: 4.5}
  ]
});
