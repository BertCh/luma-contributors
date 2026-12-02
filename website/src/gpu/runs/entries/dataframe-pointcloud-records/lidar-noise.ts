// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPULidarNoiseParameterValues,
  GPULidarNoiseModel,
  GPU_LIDAR_NOISE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addKernel} from '../geometry-processing/shared/shape-segments';
import {parameters} from './lidar-noise.parameters';

const PULSE_COUNT = 320;
const SUB_RAY_COUNT = 11;
const MAXIMUM_RETURNS = 2;
const NEAR_DISTANCE = 0.35;
const FAR_DISTANCE = 0.71;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic screen and wall in grey. Wider beams catch both surfaces at slat edges, producing a second return in a different color.',
  createInputs({world, seed}) {
    const scannerOrigin = [world.width / 2, 0.14, 0] as const;
    const scanHalfAngle = Math.min(0.8, Math.atan((world.width * 0.4) / FAR_DISTANCE));
    const screenHalfWidth = NEAR_DISTANCE * Math.tan(scanHalfAngle);
    const pulseIds = Uint32Array.from({length: PULSE_COUNT}, (_, row) => row + 1);
    const directions = new Float32Array(PULSE_COUNT * 3);
    const ranges = new Float32Array(PULSE_COUNT * SUB_RAY_COUNT);
    const sampleAttributes = new Float32Array(ranges.length * 3);
    const cleanPoints = new Float32Array(PULSE_COUNT * 2);
    for (let pulse = 0; pulse < PULSE_COUNT; pulse++) {
      const angle = ((2 * pulse) / (PULSE_COUNT - 1) - 1) * scanHalfAngle;
      const directionX = Math.sin(angle);
      const directionY = Math.cos(angle);
      directions.set([directionX, directionY, 0], pulse * 3);
      for (let subRay = 0; subRay < SUB_RAY_COUNT; subRay++) {
        const offset = (subRay - 5) * 0.02;
        const rayAngle = angle + offset;
        const incidence = Math.cos(rayAngle);
        // Intersect the ray with the slatted screen and continue through its gaps to the wall.
        const slatCoordinate = 2.75 * ((NEAR_DISTANCE * Math.tan(rayAngle)) / screenHalfWidth + 1);
        const hitsSlat = slatCoordinate - Math.floor(slatCoordinate) < 0.52;
        const range = (hitsSlat ? NEAR_DISTANCE : FAR_DISTANCE) / incidence;
        const sample = pulse * SUB_RAY_COUNT + subRay;
        ranges[sample] = range;
        sampleAttributes.set([incidence, hitsSlat ? 0.18 : 0.73, Math.abs(offset)], sample * 3);
        if (offset === 0) {
          cleanPoints.set(
            [scannerOrigin[0] + directionX * range, scannerOrigin[1] + directionY * range],
            pulse * 2
          );
        }
      }
    }
    return {seed, scannerOrigin, pulseIds, directions, ranges, sampleAttributes, cleanPoints};
  },
  build(builder, inputs) {
    const capacity = PULSE_COUNT * MAXIMUM_RETURNS;
    const calibration = builder.allocate('calibration', 'uint32', GPU_LIDAR_NOISE_PARAMETER_LENGTH);
    const positions = builder.allocate('positions', 'float32x3', capacity);
    const returnNumbers = builder.allocate('return-numbers', 'uint32', capacity);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1);
    const count = statusWord('count');
    builder.graph.add(
      new GPULidarNoiseModel({
        pulseIds: builder.upload('pulse-ids', 'uint32', inputs.pulseIds).view,
        directions: builder.upload('directions', 'float32x3', inputs.directions).view,
        ranges: builder.upload('clean-ranges', 'float32', inputs.ranges).view,
        sampleAttributes: builder.upload('sample-attributes', 'float32x3', inputs.sampleAttributes)
          .view,
        subRayCount: SUB_RAY_COUNT,
        maximumReturns: MAXIMUM_RETURNS,
        parameters: calibration.view,
        output: {
          ids: builder.allocate('ids', 'uint32', capacity).view,
          positions: positions.view,
          ranges: builder.allocate('noisy-ranges', 'float32', capacity).view,
          intensities: builder.allocate('intensities', 'float32', capacity).view,
          sourcePulseRows: builder.allocate('source-pulse-rows', 'uint32', capacity).view,
          returnNumbers: returnNumbers.view,
          status: {
            count: count.view,
            requiredCount: statusWord('required-count').view,
            overflow: statusWord('overflow').view,
            candidateOverflow: statusWord('candidate-overflow').view,
            complete: statusWord('complete').view,
            approximation: statusWord('approximation').view
          }
        }
      })
    );
    const display = builder.allocate('display-positions', 'float32x2', capacity);
    addKernel(builder, {
      id: 'lidar-return-display',
      invocationCount: capacity,
      bindings: [
        {name: 'positions', buffer: positions, access: 'read'},
        {name: 'count', buffer: count, access: 'read'},
        {name: 'display', buffer: display, access: 'read_write'}
      ],
      body: `var place = vec2f(-1e6);
if (index < count[countOffset]) {
  let offset = positionsOffset + index * 3u;
  place = vec2f(positions[offset], positions[offset + 1u]);
}
display[displayOffset + index * 2u] = place.x;
display[displayOffset + index * 2u + 1u] = place.y;`
    });
    return {
      outputs: {
        clean: builder.upload('clean-points', 'float32x2', inputs.cleanPoints),
        display,
        returnNumbers
      },
      update: values =>
        calibration.write(
          getGPULidarNoiseParameterValues({
            seed: inputs.seed,
            scannerOrigin: inputs.scannerOrigin,
            rangeResolution: 0.24,
            beamHalfAngleRadians: values.beamHalfAngleRadians,
            rangeSigmaIntercept: values.rangeSigmaIntercept,
            reflectanceDropout: values.reflectanceDropout
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust aperture and jitter',
    x: 'beamHalfAngleRadians',
    y: 'rangeSigmaIntercept',
    decorate(values, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `aperture ${values.beamHalfAngleRadians.toFixed(3)} rad · σ ${values.rangeSigmaIntercept.toFixed(3)}`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', positions: outputs.clean, context: true, radius: 2},
    {layer: 'dots', positions: outputs.display, values: outputs.returnNumbers, radius: 2.5}
  ]
});
