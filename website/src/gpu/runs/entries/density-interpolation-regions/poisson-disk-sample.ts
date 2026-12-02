// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPoissonDiskSampleParameterValues,
  GPUPoissonDiskSample
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, type PointIndex} from '../../pick';
import {parameters} from './poisson-disk-sample.parameters';

const CAPACITY = 2048;

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius'],
  caption: 'Probe a sample to see how its separation radius keeps other points away.',
  createInputs({world}) {
    const bounds = [world.width * 0.08, 0.12, world.width * 0.92, 0.88] as const;
    const [left, bottom, right, top] = bounds;
    const outline = new Float32Array([
      left,
      bottom,
      right,
      bottom,
      right,
      bottom,
      right,
      top,
      right,
      top,
      left,
      top,
      left,
      top,
      left,
      bottom
    ]);
    const probe: {positions: Float32Array | null; index: PointIndex | null; row: number} = {
      positions: null,
      index: null,
      row: -1
    };
    return {bounds, outline, probe};
  },
  build(builder, {bounds, outline}, values) {
    // Clear the untouched tail on replay so a smaller sample cannot leave old dots behind.
    const emptyPositions = new Float32Array(CAPACITY * 2).fill(-10);
    const positions = builder.upload('positions', 'float32x2', emptyPositions);
    const count = builder.allocate('count', 'uint32', 1);
    const seed = builder.upload(
      'seed',
      'uint32',
      getGPUPoissonDiskSampleParameterValues(values.seed)
    );
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPoissonDiskSample({
        domain: {kind: 'rectangle', bounds},
        radius: values.radius,
        parameters: seed.view,
        output: {
          positions: positions.view,
          ids: builder.allocate('ids', 'uint32', CAPACITY).view,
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
      outputs: {positions, count, outline: builder.upload('outline', 'float32x4', outline)},
      update(current) {
        positions.write(emptyPositions);
        seed.write(getGPUPoissonDiskSampleParameterValues(current.seed));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe sample spacing',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs: {probe}, outputs, peek, values}) {
      const positions = peek(outputs.positions);
      const count = peek(outputs.count)?.[0] ?? 0;
      const radius = values.radius;
      if (positions instanceof Float32Array && positions !== probe.positions) {
        probe.positions = positions;
        probe.index = count ? createPointIndex(positions, count) : null;
        probe.row = -1;
      }
      probe.row =
        positions && probe.index ? chooseSticky(probe.index, pointer.x, pointer.y, probe.row) : -1;
      const nearest: [number, number] =
        positions && probe.row >= 0
          ? [positions[2 * probe.row], positions[2 * probe.row + 1]]
          : [pointer.x, pointer.y];
      return {
        glyphs: [{shape: 'ring', at: nearest, radius}],
        readout: `radius ${radius.toFixed(2)} · ${count} points`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'lines', context: true, segments: outputs.outline, color: [...theme.muted, 0.8]},
    {layer: 'dots', positions: outputs.positions, radius: 6, color: [...theme.categories[1], 1]}
  ]
});
