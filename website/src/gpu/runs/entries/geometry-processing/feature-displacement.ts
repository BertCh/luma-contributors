// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUFeatureDisplacement,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  getGPUFeatureDisplacementParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './feature-displacement.parameters';
import {addPairSegments} from './shared/shape-segments';

// The headless coupled-solve fixture, scaled and rotated into separate groups.
const CLUSTER = [
  [-0.45, 0],
  [0.45, 0],
  [0.25, 0.75]
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Tethers show where each symbol started. Color shows how far it moved.',
  createInputs({world, random}) {
    const positions: number[] = [];
    const scale = Math.min(0.105, world.width / 7);
    for (const centerY of [0.28, 0.72]) {
      for (const column of [0.2, 0.5, 0.8]) {
        const angle = random() * 2 * Math.PI;
        const cosine = Math.cos(angle);
        const sine = Math.sin(angle);
        for (const [offsetX, offsetY] of CLUSTER) {
          positions.push(
            column * world.width + scale * (offsetX * cosine - offsetY * sine),
            centerY + scale * (offsetX * sine + offsetY * cosine)
          );
        }
      }
    }
    return Float32Array.from(positions);
  },
  build(builder, inputs) {
    const original = builder.upload('original-positions', 'float32x2', inputs);
    const positionCount = original.length;
    const positions = builder.allocate('adjusted-positions', 'float32x2', positionCount);
    const magnitude = builder.allocate('displacement-magnitude', 'float32', positionCount);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH
    );
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUFeatureDisplacement({
        positions: original.view,
        parameters: controls.view,
        gridSide: 7,
        candidateCapacity: positionCount - 1,
        maximumIterations: 24,
        output: {
          positions: positions.view,
          displacementMagnitude: magnitude.view,
          validity: builder.allocate('validity', 'uint32', positionCount).view,
          status: {
            candidateOverflow: statusView('candidate-overflow'),
            unresolvedCount: statusView('unresolved-count'),
            invalidCount: statusView('invalid-count'),
            iterationCount: statusView('iteration-count'),
            converged: statusView('converged'),
            iterationLimitReached: statusView('iteration-limit-reached'),
            approximation: statusView('approximation')
          }
        }
      })
    );
    const tethers = addPairSegments(builder, 'displacement', original, positions);
    return {
      outputs: {original, positions, magnitude, tethers},
      update: ({minimumSeparation, maximumDisplacement}) =>
        controls.write(
          getGPUFeatureDisplacementParameterValues({
            minimumSeparation,
            maximumDisplacement,
            anchorWeight: 0.5,
            separationPaddingRatio: 0.25
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust spacing and cap',
    x: 'minimumSeparation',
    y: 'maximumDisplacement',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, theme}) => [
    {layer: 'dots', positions: outputs.original, context: true, radius: 4},
    {layer: 'lines', segments: outputs.tethers, radius: 2.2, color: [...theme.categories[1], 0.85]},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.magnitude,
      // Keep zero displacement above the background-colored start of the sequential ramp.
      range: [-0.02, 0.06],
      radius: 13
    }
  ]
});
