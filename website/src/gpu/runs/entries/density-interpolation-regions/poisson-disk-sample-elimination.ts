// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPoissonDiskSampleEliminationParameterValues,
  GPUPoissonDiskSampleElimination
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {parameters} from './poisson-disk-sample-elimination.parameters';

const POINTER_REST = [0.5, 0.5] as const;
const SEED = 37;

export default defineOperationRun({
  parameters,
  rebuildOn: ['sampleCount'],
  caption: 'Move a candidate through the cloud. Bright points survive weighted elimination.',
  createInputs({world}) {
    // Expand the headless fixture's duplicate pair, crowded neighborhood and isolate
    // into a synthetic cloud. The first row follows the pointer.
    return Float32Array.of(
      POINTER_REST[0],
      1 - POINTER_REST[1],
      0.19,
      0.26,
      0.19,
      0.26,
      0.23,
      0.29,
      0.21,
      0.2,
      0.14,
      0.22,
      0.39,
      0.69,
      0.33,
      0.7,
      0.45,
      0.7,
      0.37,
      0.75,
      0.41,
      0.63,
      0.7,
      0.36,
      0.64,
      0.36,
      0.76,
      0.37,
      0.69,
      0.43,
      0.72,
      0.3,
      0.81,
      0.74,
      0.77,
      0.71,
      0.83,
      0.66,
      0.86,
      0.79,
      0.13,
      0.63,
      0.53,
      0.24,
      0.6,
      0.8,
      0.85,
      0.26
    ).map((coordinate, index) => (index % 2 === 0 ? coordinate * world.width : coordinate));
  },
  build(builder, candidates, values) {
    const candidatePositions = builder.upload('candidate-positions', 'float32x2', candidates);
    const packet = builder.upload(
      'parameters',
      'uint32',
      getGPUPoissonDiskSampleEliminationParameterValues(values.domainArea, SEED)
    );
    const ids = builder.allocate('ids', 'uint32', values.sampleCount);
    const positions = builder.allocate('positions', 'float32x2', values.sampleCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPoissonDiskSampleElimination({
        candidatePositions: candidatePositions.view,
        sampleCount: values.sampleCount,
        domainArea: values.domainArea,
        parameters: packet.view,
        output: {
          ids: ids.view,
          positions: positions.view,
          status: {
            count: count.view,
            requiredCount: statusView('required-count'),
            overflow: statusView('overflow'),
            complete: statusView('complete'),
            unresolvedCount: statusView('unresolved-count'),
            iterationCount: statusView('iteration-count'),
            converged: statusView('converged'),
            iterationLimitReached: statusView('iteration-limit-reached'),
            approximation: statusView('approximation')
          }
        }
      })
    );
    return {
      outputs: {candidatePositions, positions, count},
      update(current) {
        candidatePositions.write(candidates);
        packet.write(getGPUPoissonDiskSampleEliminationParameterValues(current.domainArea, SEED));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move a candidate',
    rest: POINTER_REST,
    resolve(pointer, {inputs, outputs, world, values, peek}) {
      const x = Math.fround(clamp(pointer.unitX, 0.08, 0.92) * world.width);
      const y = Math.fround(clamp(1 - pointer.unitY, 0.08, 0.92));
      const moved = inputs[0] !== x || inputs[1] !== y;
      inputs[0] = x;
      inputs[1] = y;
      const count = peek(outputs.count)?.[0];
      return {
        rerun: moved,
        glyphs: [{shape: 'crosshair', at: [x, y]}],
        readout: count === undefined ? `sampleCount ${values.sampleCount}` : `${count} retained`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.candidatePositions, radius: 3},
    {layer: 'dots', positions: outputs.positions, radius: 10, color: [...theme.categories[1], 1]}
  ]
});
