// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUSemanticVoxelFusionParameterValues,
  getGPUVolumeVoxelizationParameterValues,
  GPUSemanticVoxelFusion
} from '@luma-contributors/analysis/raster-analysis';
import {getGPUSplatCameraParameterValues} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './semantic-voxel-fusion.parameters';

const DIMENSIONS = [32, 24, 2] as const;
const [WIDTH, HEIGHT, LAYERS] = DIMENSIONS;
const PIXEL_COUNT = WIDTH * HEIGHT;
const CELL_COUNT = PIXEL_COUNT * LAYERS;
const FEATURE_COUNT = 2;

function packCamera(sceneToCameraX: number): Float32Array {
  return getGPUSplatCameraParameterValues({
    kind: 'orthographic',
    viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, sceneToCameraX, 0, 0, 1],
    principalPoint: [0, 0],
    pixelSize: [1, 1],
    near: 0,
    far: 3
  });
}

export default defineOperationRun({
  parameters,
  caption:
    'Shift the second camera along x and change its weight. The synthetic foreground patch leaves earlier evidence on the rear plane intact.',
  createInputs() {
    // Like the plane fixture, two aligned class channels disagree and the nearer depth occludes
    // previously observed rear voxels. Each camera sees one first-visible surface per pixel.
    const firstClass = new Float32Array(PIXEL_COUNT);
    const firstFeatures = new Float32Array(PIXEL_COUNT * FEATURE_COUNT);
    const secondFeatures = new Float32Array(PIXEL_COUNT * FEATURE_COUNT);
    const firstDepth = new Float32Array(PIXEL_COUNT).fill(1.5);
    const secondDepth = firstDepth.slice();
    for (let pixel = 0; pixel < PIXEL_COUNT; pixel++) {
      const column = pixel % WIDTH + 0.5;
      const row = Math.floor(pixel / WIDTH) + 0.5;
      const firstProbability =
        Math.abs(column - 15) / 13 + Math.abs(row - 12) / 10 < 1 ? 0.9 : 0.2;
      const secondProbability =
        (column - 19) ** 2 / 121 + (row - 12) ** 2 / 81 < 1 ? 0.1 : 0.8;
      firstClass[pixel] = firstProbability;
      firstFeatures.set([firstProbability, 1 - firstProbability], pixel * FEATURE_COUNT);
      secondFeatures.set([secondProbability, 1 - secondProbability], pixel * FEATURE_COUNT);
      if ((column - 18) ** 2 / 25 + (row - 12) ** 2 / 36 < 1) secondDepth[pixel] = 0.5;
    }
    return {firstClass, firstFeatures, secondFeatures, firstDepth, secondDepth};
  },
  build(builder, inputs) {
    const placement = builder.upload(
      'placement',
      'float32',
      getGPUVolumeVoxelizationParameterValues({origin: [0, 0, 0], voxelSize: 1})
    );
    const mean = builder.allocate('mean', 'float32', CELL_COUNT * FEATURE_COUNT);
    const weightSum = builder.allocate('weight-sum', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const camera = builder.upload('second-camera', 'float32', packCamera(0));
    const weights = builder.allocate('second-weights', 'float32', PIXEL_COUNT);
    const weightValues = new Float32Array(PIXEL_COUNT);

    // Reset before every preview and fuse two views into the same imported state, in graph order.
    for (const [id, reset, depth, features] of [
      ['first', true, inputs.firstDepth, inputs.firstFeatures],
      ['second', false, inputs.secondDepth, inputs.secondFeatures]
    ] as const) {
      const statusView = (name: string) => builder.allocate(`${id}-${name}`, 'uint32', 1).view;
      builder.graph.add(
        new GPUSemanticVoxelFusion({
          id,
          grid: {dimensions: DIMENSIONS, parameters: placement.view},
          imageGrid: {width: WIDTH, height: HEIGHT},
          cameraKind: 'orthographic',
          splatCameraParameters: reset
            ? builder.upload('first-camera', 'float32', packCamera(0)).view
            : camera.view,
          depth: {
            id: `${id}-camera-z`,
            format: 'float32',
            storage: {kind: 'buffer', values: builder.upload(`${id}-depth`, 'float32', depth).view}
          },
          featureCount: FEATURE_COUNT,
          values: builder.upload(`${id}-features`, 'float32', features).view,
          pixelWeights: reset ? undefined : weights.view,
          parameters: builder.upload(
            `${id}-settings`,
            'float32',
            getGPUSemanticVoxelFusionParameterValues({reset})
          ).view,
          output: {
            mean: mean.view,
            weightSum: weightSum.view,
            validity: validity.view,
            status: {
              invalidCount: statusView('invalid'),
              inputIncomplete: statusView('input-incomplete'),
              approximation: statusView('approximation'),
              complete: statusView('complete')
            }
          }
        })
      );
    }

    const rearProbability = builder.allocate('rear-probability', 'float32', PIXEL_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-rear-probability',
          operation: 'SemanticVoxelFusionDisplay',
          invocationCount: PIXEL_COUNT,
          bindings: [
            {name: 'mean', view: mean.view, type: 'f32', access: 'read'},
            {name: 'rearProbability', view: rearProbability.view, type: 'f32', access: 'read_write'}
          ],
          body: `
let voxel = ${PIXEL_COUNT}u + index;
rearProbability[rearProbabilityOffset + index] = mean[meanOffset + ${FEATURE_COUNT}u * voxel];`
        })
      ]
    });

    return {
      outputs: {
        firstClass: builder.upload('first-class', 'float32', inputs.firstClass),
        rearProbability
      },
      update(current) {
        camera.write(packCamera(current.cameraParameters));
        weights.write(weightValues.fill(current.pixelWeights));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'shift and weigh',
    x: 'cameraParameters',
    y: 'pixelWeights',
    decorate: (current, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `pose x ${current.cameraParameters} m · weight ${current.pixelWeights}`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.firstClass,
      columns: WIDTH,
      rows: HEIGHT,
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.rearProbability,
      columns: WIDTH,
      rows: HEIGHT,
      ramp: 'diverging',
      range: [0, 1]
    }
  ]
});
