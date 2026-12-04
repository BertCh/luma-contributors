// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getGPUParticleFilterLocalizationParameterValues,
  getGPUParticleFilterLocalizationRandomKeyValues,
  getGPUParticleFilterLocalizationRangeValues,
  GPUParticleFilterLocalization
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {parameters} from './particle-filter-localization.parameters';

const PARTICLE_COUNT = 160;
const OBSERVED_RANGE = 4;
const REST: [number, number] = [0.5, 0.32];

export default defineOperationRun({
  parameters,
  caption: 'Synthetic poses update from one landmark range. The large dot is the pose estimate.',
  createInputs({seed, world}) {
    const scale = Math.min(world.width, world.height) / 18;
    const centerX = world.width / 2;
    const centerY = world.height / 2;
    const poses = new Float32Array(3 * PARTICLE_COUNT);
    const positions = new Float32Array(2 * PARTICLE_COUNT);
    const weights = new Float32Array(PARTICLE_COUNT);
    // Extend the headless range fixture's planar poses and unequal prior weights to a cloud.
    for (let particle = 0; particle < PARTICLE_COUNT; particle++) {
      const angle = particle * Math.PI * (3 - Math.sqrt(5));
      const radius = Math.sqrt((particle + 0.5) / PARTICLE_COUNT);
      const positionX = 5.75 * radius * Math.cos(angle) - 0.5;
      const positionY = 4.5 * radius * Math.sin(angle);
      poses.set([positionX, positionY, 0.3 * Math.sin(angle)], 3 * particle);
      positions.set([centerX + scale * positionX, centerY + scale * positionY], 2 * particle);
      weights[particle] = particle % 2 === 0 ? 1 : 3;
    }
    return {
      poses,
      positions,
      weights,
      scale,
      centerX,
      centerY,
      randomKey: getGPUParticleFilterLocalizationRandomKeyValues({seed: seed >>> 0, step: 1}),
      landmark: [0, Math.fround(((0.5 - REST[1]) * world.height) / scale)] as [number, number]
    };
  },
  build(builder, inputs) {
    const poses = builder.upload('prior-poses', 'float32x3', inputs.poses);
    const priorPositions = builder.upload('prior-positions', 'float32x2', inputs.positions);
    const weights = builder.upload('prior-weights', 'float32', inputs.weights);
    const randomKey = builder.upload('random-key', 'uint32', inputs.randomKey);
    const controls = builder.allocate('parameters', 'float32', 7);
    const rangeRow = builder.allocate('landmark-range', 'float32x4', 1);
    const nextPoses = builder.allocate('next-poses', 'float32x3', PARTICLE_COUNT);
    const nextWeights = builder.allocate('next-weights', 'float32', PARTICLE_COUNT);
    const estimate = builder.allocate('estimate', 'float32x3', 1);
    const effectiveSampleSize = builder.allocate('effective-sample-size', 'float32', 1);
    const resampled = builder.allocate('resampled', 'uint32', 1);
    const status = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUParticleFilterLocalization({
        particleCount: PARTICLE_COUNT,
        poses: poses.view,
        weights: weights.view,
        parameters: controls.view,
        randomKey: randomKey.view,
        observation: {kind: 'range', values: rangeRow.view},
        output: {
          poses: nextPoses.view,
          weights: nextWeights.view,
          posteriorWeights: builder.allocate('posterior-weights', 'float32', PARTICLE_COUNT).view,
          ancestorIds: builder.allocate('ancestor-ids', 'uint32', PARTICLE_COUNT).view,
          validity: builder.allocate('validity', 'uint32', PARTICLE_COUNT).view,
          estimate: estimate.view,
          effectiveSampleSize: effectiveSampleSize.view,
          resampled: resampled.view,
          status: {
            approximation: status('approximation'),
            complete: status('complete'),
            invalidCount: status('invalid-count'),
            unresolvedCount: status('unresolved-count')
          }
        }
      })
    );
    const nextPositions = builder.allocate('next-positions', 'float32x2', PARTICLE_COUNT);
    const estimatePosition = builder.allocate('estimate-position', 'float32x2', 1);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'particle-localization-display',
          operation: 'ParticleLocalizationDisplay',
          invocationCount: PARTICLE_COUNT,
          bindings: [
            {name: 'nextPoseWords', view: nextPoses.view, type: 'f32', access: 'read'},
            {name: 'estimateWords', view: estimate.view, type: 'f32', access: 'read'},
            {
              name: 'nextPositionWords',
              view: nextPositions.view,
              type: 'f32',
              access: 'read_write'
            },
            {
              name: 'estimatePositionWords',
              view: estimatePosition.view,
              type: 'f32',
              access: 'read_write'
            }
          ],
          body: `
let scale = f32(${inputs.scale.toFixed(9)});
let centerX = f32(${inputs.centerX.toFixed(9)});
let centerY = f32(${inputs.centerY.toFixed(9)});
let poseWord = nextPoseWordsOffset + 3u * index;
let positionWord = nextPositionWordsOffset + 2u * index;
nextPositionWords[positionWord] = centerX + scale * nextPoseWords[poseWord];
nextPositionWords[positionWord + 1u] = centerY + scale * nextPoseWords[poseWord + 1u];
if (index == 0u) {
  estimatePositionWords[estimatePositionWordsOffset] = centerX + scale * estimateWords[estimateWordsOffset];
  estimatePositionWords[estimatePositionWordsOffset + 1u] = centerY + scale * estimateWords[estimateWordsOffset + 1u];
}
`
        })
      ]
    });
    return {
      outputs: {
        priorPositions,
        nextPositions,
        nextWeights,
        estimatePosition,
        effectiveSampleSize,
        resampled
      },
      update: ({forward, standardDeviation}) => {
        controls.write(
          getGPUParticleFilterLocalizationParameterValues({
            forward,
            forwardStandardDeviation: 0.16,
            lateralStandardDeviation: 0.12,
            resampleThreshold: 0.5
          })
        );
        rangeRow.write(
          getGPUParticleFilterLocalizationRangeValues({
            landmarkX: inputs.landmark[0],
            landmarkY: inputs.landmark[1],
            range: OBSERVED_RANGE,
            standardDeviation
          })
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the landmark',
    rest: REST,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const landmarkX = Math.fround(((pointer.unitX - 0.5) * world.width) / inputs.scale);
      const landmarkY = Math.fround(((0.5 - pointer.unitY) * world.height) / inputs.scale);
      const rerun = landmarkX !== inputs.landmark[0] || landmarkY !== inputs.landmark[1];
      inputs.landmark = [landmarkX, landmarkY];
      const at: [number, number] = [
        inputs.centerX + inputs.scale * landmarkX,
        inputs.centerY + inputs.scale * landmarkY
      ];
      const effectiveSampleSize = peek(outputs.effectiveSampleSize)?.[0];
      const resampled = peek(outputs.resampled)?.[0];
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at},
          {shape: 'ring', at, radius: OBSERVED_RANGE * inputs.scale}
        ],
        readout:
          effectiveSampleSize === undefined
            ? `Range ${OBSERVED_RANGE} m`
            : `ESS ${effectiveSampleSize.toFixed(0)}/${PARTICLE_COUNT}${resampled ? ' · resampled' : ''}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', positions: outputs.priorPositions, radius: 1.8, context: true},
    {
      layer: 'dots',
      positions: outputs.nextPositions,
      values: outputs.nextWeights,
      range: [0, 2 / PARTICLE_COUNT],
      radius: 3.6,
      sizeByValue: true,
      fade: true
    },
    {layer: 'dots', positions: outputs.estimatePosition, color: [0.92, 0.39, 0.16, 1], radius: 5.2}
  ]
});
