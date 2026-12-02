// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPULagrangianVortexBoundariesParameterValues,
  GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH,
  GPULagrangianVortexBoundaries
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {chooseSticky, createPointIndex, getRasterCellCenter, type PointIndex} from '../../pick';
import {readUints} from '../categories-cells-tests/_lib/readback';
import {parameters} from './lagrangian-vortex-boundaries.parameters';

const COLUMNS = 41;
const ROWS = 21;
const CELL_COUNT = COLUMNS * ROWS;
const GRID = {
  width: COLUMNS,
  height: ROWS,
  pixelInterpretation: 'point',
  affine: [0.05, 0, 0, 0, -0.05, 1]
} as const satisfies GPURasterMetadata;
const TEMPORAL_CONTEXT = {
  unit: 'second',
  epoch: 0n,
  encoding: 'float32-relative',
  axis: {kind: 'regular', step: 1}
} as const;

export default defineOperationRun({
  parameters,
  caption: 'Color shows integrated vorticity deviation. Dots mark strict local peaks.',
  createInputs({world}) {
    // Regularly spaced snapshots of the double gyre used in the GPU spec.
    const snapshots = [0, 1, 2].map(time => {
      const u = new Float32Array(CELL_COUNT);
      const v = new Float32Array(CELL_COUNT);
      const deformation = 0.15 * Math.sin((2 * Math.PI * time) / 10);
      for (let cell = 0; cell < CELL_COUNT; cell++) {
        const x = GRID.affine[0] * (cell % COLUMNS);
        const y = GRID.affine[4] * Math.floor(cell / COLUMNS) + GRID.affine[5];
        const warped = x + deformation * x * (x - 2);
        const derivative = 1 + 2 * deformation * (x - 1);
        u[cell] = -0.1 * Math.PI * Math.sin(Math.PI * warped) * Math.cos(Math.PI * y);
        v[cell] = 0.1 * Math.PI * Math.cos(Math.PI * warped) * Math.sin(Math.PI * y) * derivative;
      }
      return {u, v};
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const cellPositions = new Float32Array(2 * CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      cellPositions.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * cell);
    }
    return {
      snapshots,
      cellPositions,
      cellIndex: createPointIndex(cellPositions),
      focus: {cell: -1}
    };
  },
  build(builder, {snapshots}) {
    const slices = snapshots.map(({u, v}, index) => {
      const uploadBand = (component: 'u' | 'v', values: Float32Array) => {
        const id = `velocity-${component}-${index}`;
        return {
          id,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: builder.upload(id, 'float32', values).view}
        };
      };
      return {u: uploadBand('u', u), v: uploadBand('v', v)};
    });
    const timing = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'vortex-timing',
        format: 'float32',
        length: GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH
      })
    );
    const lavd = builder.allocate('lavd', 'float32', CELL_COUNT);
    const ivd = builder.allocate('ivd', 'float32', CELL_COUNT);
    const centreIds = builder.allocate('centre-ids', 'uint32', CELL_COUNT);
    const centreCount = builder.allocate('centre-count', 'uint32', 1);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPULagrangianVortexBoundaries({
        grid: GRID,
        slices,
        temporalContext: TEMPORAL_CONTEXT,
        maximumIterations: 32,
        parameters: timing.importToGraph(builder.graph),
        output: {
          lavd: lavd.view,
          ivd: ivd.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          ivdValidity: builder.allocate('ivd-validity', 'uint32', CELL_COUNT).view,
          meanVorticity: builder.allocate('mean-vorticity', 'float32', slices.length).view,
          status: {
            approximation: statusWord('approximation'),
            converged: statusWord('converged'),
            iterationCount: statusWord('iteration-count'),
            iterationLimitReached: statusWord('iteration-limit')
          },
          centres: {
            ids: centreIds.view,
            status: {
              count: centreCount.view,
              requiredCount: statusWord('centre-required-count'),
              overflow: statusWord('centre-overflow')
            }
          }
        }
      })
    );
    return {
      outputs: {lavd, ivd, centreIds, centreCount},
      update: ({duration, minimumLagrangianDeviation}) =>
        timing.write(
          getGPULagrangianVortexBoundariesParameterValues(
            {startTime: 0, duration, timeStep: 0.125, minimumLagrangianDeviation},
            GRID,
            TEMPORAL_CONTEXT,
            slices.length
          )
        )
    };
  },
  async afterRun({inputs: {cellPositions}, outputs, upload}) {
    const [[count], ids] = await Promise.all([
      readUints(outputs.centreCount),
      readUints(outputs.centreIds)
    ]);
    if (count === 0) return null;
    const positions = new Float32Array(2 * count);
    for (let centre = 0; centre < count; centre++) {
      const offset = 2 * ids[centre];
      positions.set(cellPositions.subarray(offset, offset + 2), 2 * centre);
    }
    return upload('centre-positions', 'float32x2', positions);
  },
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      values: outputs.lavd,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 4.5],
      ramp: 'sequential',
      smoothing: true
    },
    ...(extra ? [{layer: 'dots' as const, positions: extra, radius: 4}] : [])
  ],
  interaction: bindAxes<
    {cellPositions: Float32Array; cellIndex: PointIndex; focus: {cell: number}},
    {lavd: RunBuffer<'float32'>; ivd: RunBuffer<'float32'>}
  >(parameters, {
    kind: 'pad',
    hint: 'set duration and threshold',
    x: 'duration',
    y: 'minimumLagrangianDeviation',
    decorate(values, pointer, {inputs: {cellPositions, cellIndex, focus}, outputs, peek}) {
      const cell = chooseSticky(cellIndex, pointer.x, pointer.y, focus.cell);
      focus.cell = cell;
      const at = [cellPositions[2 * cell], cellPositions[2 * cell + 1]] as const;
      const glyphs = [{shape: 'crosshair' as const, at}];
      const lavd = peek(outputs.lavd)?.[cell];
      const ivd = peek(outputs.ivd)?.[cell];
      const label = (value: number | undefined) =>
        Number.isFinite(value) ? value?.toFixed(2) : '—';
      return {
        glyphs,
        readout: `${values.duration}s · cutoff ${values.minimumLagrangianDeviation.toFixed(1)} · LAVD ${label(lavd)} · IVD ${label(ivd)}`
      };
    }
  })
});
