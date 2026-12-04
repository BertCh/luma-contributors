// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTwoViewTriangulation,
  getGPUTwoViewTriangulationParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addKernelPass} from '../_shared/run-helpers/kernel';
import {parameters} from './two-view-triangulation.parameters';

const HALF_BASELINE = 0.55;
const FOCAL_LENGTH = 100;
const HORIZONTAL_SCALE = 0.135;
const DEPTH_SCALE = 0.058;
const DEPTH_ORIGIN = 0.23;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic pinhole stereo in X–Z. Bright dots are the GPU’s compact sparse seed.',
  createInputs: ({world}) => {
    // Parallel-axis rig as in the WebGPU spec. Vary depth and right-image row error independently.
    const observations: number[] = [];
    for (let depthRow = 0; depthRow < 5; depthRow++) {
      const depth = 2.4 + depthRow * 2.3;
      for (let column = 0; column < 6; column++) {
        const horizontal = (column - 2.5) * 0.95 + (depthRow % 2) * 0.18;
        const rowError = ((column + 2 * depthRow) % 6) * 1.7;
        observations.push(
          ((horizontal + HALF_BASELINE) / depth) * FOCAL_LENGTH,
          0,
          ((horizontal - HALF_BASELINE) / depth) * FOCAL_LENGTH,
          rowError
        );
      }
    }
    // Parallel bearings and a midpoint behind both cameras.
    observations.push(0, 0, 0, 0);
    observations.push(
      (HALF_BASELINE / -2) * FOCAL_LENGTH,
      0,
      (HALF_BASELINE / 2) * FOCAL_LENGTH,
      0
    );
    const matchCount = observations.length / 4;
    const intrinsics = [FOCAL_LENGTH, 0, 0, 0, FOCAL_LENGTH, 0, 0, 0, 1];
    return {
      world,
      matchCount,
      observations: Float32Array.from(observations),
      featureIds: Uint32Array.from({length: matchCount * 2}, (_, index) => 100 + index),
      intrinsics: Float32Array.of(...intrinsics, ...intrinsics),
      extrinsics: Float32Array.of(
        1,
        0,
        0,
        HALF_BASELINE,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
        -HALF_BASELINE,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        0
      )
    };
  },
  build(builder, inputs) {
    const {matchCount, world} = inputs;
    const controls = builder.allocate('thresholds', 'float32', 2);
    const points = builder.allocate('midpoints', 'float32x4', matchCount);
    const seedPoints = builder.allocate('seed-points', 'float32x4', matchCount);
    const seedCount = builder.allocate('seed-count', 'uint32', 1);
    builder.graph.add(
      new GPUTwoViewTriangulation({
        cameraCount: 2,
        pairCount: 1,
        matchCount,
        capacity: matchCount,
        intrinsics: builder.upload('intrinsics', 'float32', inputs.intrinsics).view,
        extrinsics: builder.upload('extrinsics', 'float32', inputs.extrinsics).view,
        pairs: builder.upload('pairs', 'uint32x4', Uint32Array.of(0, 1, 0, matchCount)).view,
        mask: builder.upload('mask', 'uint32', Uint32Array.of(1)).view,
        observations: builder.upload('observations', 'float32x4', inputs.observations).view,
        featureIds: builder.upload('feature-ids', 'uint32x2', inputs.featureIds).view,
        parameters: controls.view,
        output: {
          points: points.view,
          depths: builder.allocate('depths', 'float32x2', matchCount).view,
          parallax: builder.allocate('parallax', 'float32', matchCount).view,
          reprojectionResiduals: builder.allocate('residuals', 'float32x2', matchCount).view,
          validity: builder.allocate('validity', 'uint32', matchCount).view,
          cameraPair: {
            pairRow: builder.allocate('pair-row', 'uint32', 1).view,
            cameraRows: builder.allocate('camera-rows', 'uint32x2', 1).view,
            intrinsics: builder.allocate('selected-intrinsics', 'float32', 18).view,
            extrinsics: builder.allocate('selected-extrinsics', 'float32', 24).view
          },
          seed: {
            ids: builder.allocate('seed-ids', 'uint32', matchCount).view,
            points: seedPoints.view,
            sourceFeatureIds: builder.allocate('seed-feature-ids', 'uint32x2', matchCount).view,
            status: {
              count: seedCount.view,
              requiredCount: builder.allocate('required-count', 'uint32', 1).view,
              overflow: builder.allocate('overflow', 'uint32', 1).view,
              complete: builder.allocate('complete', 'uint32', 1).view
            }
          }
        }
      })
    );

    function projectForDisplay(id: string, source: RunBuffer<'float32x4'>, compact: boolean) {
      const positions = builder.allocate(id, 'float32x2', matchCount);
      addKernelPass(builder, {
        id: `${id}-project`,
        invocationCount: matchCount,
        bindings: [
          {name: 'sourcePoints', buffer: source, access: 'read'},
          {name: 'positions', buffer: positions, access: 'read_write'},
          ...(compact ? [{name: 'seedCount', buffer: seedCount, access: 'read' as const}] : [])
        ],
        body: `
let destination = positionsOffset + index * 2u;
positions[destination] = -2.0;
positions[destination + 1u] = -2.0;
${compact ? 'if (index >= seedCount[seedCountOffset]) { return; }' : ''}
let sourceRow = sourcePointsOffset + index * 4u;
let horizontal = sourcePoints[sourceRow];
let depth = sourcePoints[sourceRow + 2u];
if ((bitcast<u32>(horizontal) & 0x7f800000u) == 0x7f800000u ||
    (bitcast<u32>(depth) & 0x7f800000u) == 0x7f800000u) { return; }
positions[destination] = ${world.width.toFixed(6)} * (0.5 + ${HORIZONTAL_SCALE} * horizontal);
positions[destination + 1u] = ${DEPTH_ORIGIN} + ${DEPTH_SCALE} * depth;`
      });
      return positions;
    }
    const midpoints = projectForDisplay('display-midpoints', points, false);
    const seed = projectForDisplay('display-seed', seedPoints, true);
    const leftCamera = world.width * (0.5 - HORIZONTAL_SCALE * HALF_BASELINE);
    const rightCamera = world.width * (0.5 + HORIZONTAL_SCALE * HALF_BASELINE);
    const cameraPositions = Float32Array.of(leftCamera, DEPTH_ORIGIN, rightCamera, DEPTH_ORIGIN);
    const cameras = builder.upload('camera-positions', 'float32x2', cameraPositions);
    const baseline = builder.upload('baseline', 'float32x4', cameraPositions);
    return {
      outputs: {midpoints, seed, cameras, baseline},
      update: values =>
        controls.write(
          getGPUTwoViewTriangulationParameterValues({
            minimumParallax: (values['minimumParallax'] * Math.PI) / 180,
            maximumReprojectionResidual: values['maximumReprojectionResidual']
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust seed thresholds',
    x: 'minimumParallax',
    y: 'maximumReprojectionResidual',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Parallax ≥ ${values['minimumParallax']}° · error ≤ ${values['maximumReprojectionResidual']} px`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.baseline},
    {layer: 'dots', context: true, positions: outputs.cameras, radius: 4.5},
    {layer: 'dots', positions: outputs.midpoints, radius: 2.7, alpha: 0.42},
    {layer: 'dots', positions: outputs.seed, radius: 3.7}
  ]
});
