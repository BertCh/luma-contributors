// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpectralUnmixingParameterValues,
  GPURasterEndmemberDiscovery
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './raster-endmember-discovery.parameters';
import {readUint32} from './support/labels';

// The headless triangle fixture, including the interior seed anchor and two excluded spectra.
const SPECTRA = [10, -5, 8, 14, -5, 8, 10, -2, 12, 11, -4, 9, 100, 200, 300, 0, NaN, 0];
const MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1];

export default defineOperationRun({
  parameters,
  rebuildOn: ['endmemberCount', 'maximumIterations'],
  caption:
    'Synthetic spectra plotted on the first two bands. The highlighted endmembers were selected using all three.',
  createInputs({world}) {
    const points = new Float32Array(8);
    for (let cell = 0; cell < 4; cell++) {
      points[cell * 2] = (0.18 + ((SPECTRA[cell * 3] - 10) / 4) * 0.64) * world.width;
      points[cell * 2 + 1] = 0.24 + ((SPECTRA[cell * 3 + 1] + 5) / 3) * 0.55;
    }
    return {points, index: createPointIndex(points), pickedCell: -1};
  },
  build(builder, inputs, {endmemberCount, maximumIterations}) {
    const sourceCellRows = builder.allocate('source-cell-rows', 'uint32', endmemberCount);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPURasterEndmemberDiscovery({
        cellCount: SPECTRA.length / 3,
        bandCount: 3,
        endmemberCount,
        maximumIterations,
        values: builder.upload('spectra', 'float32', Float32Array.from(SPECTRA)).view,
        mask: builder.upload('mask', 'uint32', Uint32Array.from(MASK)).view,
        parameters: builder.upload('parameters', 'uint32', getGPUSpectralUnmixingParameterValues())
          .view,
        output: {
          sourceCellRows: sourceCellRows.view,
          endmembers: builder.allocate('endmembers', 'float32', endmemberCount * 3).view,
          validity: scalar('validity'),
          status: {
            iterationCount: iterationCount.view,
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            invalidCount: scalar('invalid-count'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {
      outputs: {
        points: builder.upload('points', 'float32x2', inputs.points),
        sourceCellRows,
        iterationCount
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const sourceRows = await readUint32(outputs.sourceCellRows);
    if (sourceRows.some(row => row >= inputs.points.length / 2)) return;
    // Gather the plotted vertices identified by the GPU for both display layers.
    const selected = new Float32Array(sourceRows.length * 2);
    sourceRows.forEach((row, index) =>
      selected.set(inputs.points.subarray(2 * row, 2 * row + 2), 2 * index)
    );
    const edgeCount = sourceRows.length === 2 ? 1 : sourceRows.length;
    const segments = new Float32Array(edgeCount * 4);
    for (let edge = 0; edge < edgeCount; edge++) {
      const next = (edge + 1) % sourceRows.length;
      segments.set(selected.subarray(2 * edge, 2 * edge + 2), 4 * edge);
      segments.set(selected.subarray(2 * next, 2 * next + 2), 4 * edge + 2);
    }
    return {
      segments: upload('selected-simplex', 'float32x4', segments),
      selected: upload('selected-endmembers', 'float32x2', selected)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a spectrum',
    rest: [0.34, 0.58],
    resolve(pointer, {inputs, outputs, peek}) {
      const cell = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.pickedCell);
      inputs.pickedCell = cell;
      const selected = peek(outputs.sourceCellRows)?.includes(cell);
      const rounds = peek(outputs.iterationCount)?.[0];
      const spectrum = SPECTRA.slice(3 * cell, 3 * cell + 3).join(', ');
      return {
        glyphs: [
          {shape: 'ring', at: [inputs.points[2 * cell], inputs.points[2 * cell + 1]], radius: 0.035}
        ],
        readout: `${spectrum} · ${selected ? 'selected' : 'candidate'}${rounds === undefined ? '' : ` · ${rounds} ${rounds === 1 ? 'round' : 'rounds'}`}`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.points,
      radius: 6
    },
    ...(extra
      ? [
          {
            layer: 'lines' as const,
            segments: extra.segments,
            radius: 3.5,
            color: [...theme.categories[0], 1] as const
          },
          {
            layer: 'dots' as const,
            positions: extra.selected,
            radius: 9,
            color: [...theme.categories[0], 1] as const
          }
        ]
      : [])
  ]
});
