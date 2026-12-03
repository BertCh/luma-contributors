// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUFlowPathlinesParameterValues,
  GPUFlowPathlines
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {parameters} from './flow-pathlines.parameters';

const MODES = ['pathline', 'streakline', 'ribbon'] as const;
const SNAPSHOT_TIMES = [0, 1, 3];
const ANGULAR_SPEEDS = [0.45, 1.55, 0.85];
const DRIFT_SPEEDS = [0.07, 0, -0.06];
const SEED_OFFSETS = [-1, -0.5, 0, 0.5, 1];
const MAXIMUM_ITERATIONS = 32;
const RELEASE_COUNT = 24;

function getDefaultRelease(width: number): [number, number] {
  return [0.5 * width + 0.27 * Math.min(width, 1), 0.5];
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['mode'],
  buildCache: MODES.length,
  caption:
    'Move the release point through a synthetic vortex whose speed and drift vary over time.',
  createInputs: ({world}) => {
    const height = 32;
    const width = Math.max(16, Math.round(height * world.width));
    const grid: GPURasterMetadata = {
      width,
      height,
      affine: [world.width / width, 0, 0, 0, -1 / height, 1],
      pixelInterpretation: 'area'
    };
    const cellCount = width * height;
    const velocityX = new Float32Array(cellCount * SNAPSHOT_TIMES.length);
    const velocityY = new Float32Array(velocityX.length);
    const speed = new Float32Array(cellCount);
    for (let cell = 0; cell < cellCount; cell++) {
      const x = ((cell % width) + 0.5) * grid.affine[0] - world.width / 2;
      const y = 0.5 + (Math.floor(cell / width) + 0.5) * grid.affine[4];
      for (const [snapshot, angularSpeed] of ANGULAR_SPEEDS.entries()) {
        const row = snapshot * cellCount + cell;
        velocityX[row] = -angularSpeed * y + DRIFT_SPEEDS[snapshot];
        velocityY[row] = angularSpeed * x;
        if (snapshot === 1) speed[cell] = Math.hypot(velocityX[row], velocityY[row]);
      }
    }
    return {
      grid,
      velocityX,
      velocityY,
      speed,
      releaseHalfWidth: 0.14 * Math.min(world.width, 1),
      release: getDefaultRelease(world.width)
    };
  },
  build(builder, inputs, values) {
    const mode = MODES[values.mode];
    const ribbon = mode === 'ribbon';
    const streakline = mode === 'streakline';
    const slots = streakline ? RELEASE_COUNT : MAXIMUM_ITERATIONS + 1;
    const seedCount = SEED_OFFSETS.length;
    const vertexCount = seedCount * slots;
    const seeds = builder.allocate('seeds', 'float32x2', seedCount);
    const ribbonSeeds = ribbon ? builder.allocate('ribbon-seeds', 'float32x2', seedCount) : null;
    const timing = builder.allocate('timing', 'float32', 4 + SNAPSHOT_TIMES.length);
    const positions = builder.allocate(
      'positions',
      ribbon ? 'float32x4' : 'float32x2',
      vertexCount
    );
    const validity = builder.allocate('validity', 'uint32', vertexCount);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    const band = (id: string, values: Float32Array) => ({
      id,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: builder.upload(id, 'float32', values).view}
    });
    builder.graph.add(
      new GPUFlowPathlines({
        grid: inputs.grid,
        mode,
        maximumIterations: MAXIMUM_ITERATIONS,
        releaseCount: streakline ? RELEASE_COUNT : undefined,
        temporalContext: {
          axis: {kind: 'irregular'},
          encoding: 'float32-relative',
          epoch: 0n,
          unit: 'second'
        },
        snapshotCount: SNAPSHOT_TIMES.length,
        parameters: timing.view,
        seeds: seeds.view,
        ribbonSeeds: ribbonSeeds?.view,
        velocityX: band('velocity-x', inputs.velocityX),
        velocityY: band('velocity-y', inputs.velocityY),
        output: {
          positions: positions.view,
          times: builder.allocate('times', 'float32x2', vertexCount).view,
          validity: validity.view,
          traceDiagnostics: builder.allocate(
            'trace-diagnostics',
            'uint32x4',
            streakline ? vertexCount : seedCount
          ).view,
          lastAcceptedState: streakline
            ? builder.allocate('last-accepted-state', 'float32x4', vertexCount).view
            : undefined,
          ribbonGeometry: ribbon
            ? builder.allocate('ribbon-geometry', 'float32x2', vertexCount).view
            : undefined,
          status: {approximation: approximation.view}
        }
      })
    );
    const speed = builder.upload('snapshot-speed', 'float32', inputs.speed);
    const segments = builder.allocate('segments', 'float32x4', vertexCount * (ribbon ? 3 : 1));
    // Draw adjacent valid vertices within a seed's history. Ribbons add the other edge and ties.
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'draw-flow-pathlines',
          operation: 'draw-flow-pathlines',
          bindings: [
            {name: 'positions', view: positions.view, type: 'f32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'segments', view: segments.view, type: 'f32', access: 'read_write'}
          ],
          invocationCount: segments.length,
          body: `
  let vertex = index % ${vertexCount}u;
  let segmentKind = index / ${vertexCount}u;
  let nextVertex = select(vertex + 1u, vertex, segmentKind == 2u);
  let firstComponent = positionsOffset + vertex * ${ribbon ? 4 : 2}u + select(0u, 2u, segmentKind == 1u);
  let secondComponent = positionsOffset + nextVertex * ${ribbon ? 4 : 2}u + select(0u, 2u, segmentKind != 0u);
  var line = vec4f(-10.0);
  if ((segmentKind == 2u || vertex % ${slots}u != ${slots - 1}u) &&
      validity[validityOffset + vertex] != 0u && validity[validityOffset + nextVertex] != 0u) {
    line = vec4f(positions[firstComponent], positions[firstComponent + 1u],
                 positions[secondComponent], positions[secondComponent + 1u]);
  }
  let outputBase = segmentsOffset + index * 4u;
  segments[outputBase] = line.x;
  segments[outputBase + 1u] = line.y;
  segments[outputBase + 2u] = line.z;
  segments[outputBase + 3u] = line.w;`
        })
      ]
    });
    return {
      outputs: {speed, seeds, segments},
      update: current => {
        const [x, y] = inputs.release;
        const {releaseHalfWidth} = inputs;
        // Horizontal spacing gives the default releases distinct distances from the vortex center.
        const releasePositions = SEED_OFFSETS.map(offset => x + offset * releaseHalfWidth);
        seeds.write(Float32Array.from(releasePositions.flatMap(seedX => [seedX, y])));
        ribbonSeeds?.write(
          Float32Array.from(releasePositions.flatMap(seedX => [seedX + releaseHalfWidth / 4, y]))
        );
        timing.write(
          getGPUFlowPathlinesParameterValues({
            snapshotTimes: SNAPSHOT_TIMES,
            startTime: current.startTime,
            endTime: current.endTime,
            timeStep: 0.12
          })
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the release',
    rest: ({world, toUnit}) => toUnit(getDefaultRelease(world.width)),
    resolve(pointer, {inputs, world, values}) {
      const seedMargin = inputs.releaseHalfWidth + inputs.grid.affine[0] / 2;
      const x = clamp(
        pointer.x,
        seedMargin,
        world.width - seedMargin - inputs.releaseHalfWidth / 4
      );
      const y = clamp(pointer.y, 0.12, 0.88);
      const moved = Math.abs(inputs.release[0] - x) + Math.abs(inputs.release[1] - y) > 1e-6;
      if (moved) inputs.release = [x, y];
      return {
        rerun: moved,
        glyphs: [{shape: 'crosshair', at: inputs.release}],
        readout: `${MODES[values.mode]} · seeds (${(x / world.width).toFixed(2)}, ${y.toFixed(2)})`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.speed,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      smoothing: true,
      range: [0, 1.4],
      alpha: 0.6
    },
    {layer: 'dots', context: true, positions: outputs.seeds, radius: 3},
    {layer: 'lines', segments: outputs.segments, radius: 2.2, color: [0.05, 0.68, 0.71, 0.95]}
  ]
});
