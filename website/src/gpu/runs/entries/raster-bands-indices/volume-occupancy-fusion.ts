// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUVolumeOccupancyFusionParameterValues,
  getGPUVolumeVoxelizationParameterValues,
  GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE,
  GPUVolumeOccupancyFusion
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './volume-occupancy-fusion.parameters';

const DIMENSIONS = [40, 24, 3] as const;
const [WIDTH, HEIGHT, DEPTH] = DIMENSIONS;
const SLICE = 1;
const SLICE_CELL_COUNT = WIDTH * HEIGHT;
const WALL_Y = 15.5;
const REST = [0.5, 0.75] as const;
const CONTEXT_RAY_STEP = 8;

function getSensorPosition(unitX: number, unitY: number): [number, number] {
  const column = Math.min(WIDTH - 5, Math.max(4, Math.floor(unitX * WIDTH)));
  const row = Math.min(11, Math.max(2, Math.floor((1 - unitY) * HEIGHT)));
  return [column + 0.5, row + 0.5];
}

export default defineOperationRun({
  parameters,
  caption:
    'Move a synthetic range sensor across a horizontal voxel slice. Rays stop at two wall sections or continue through the gap. Stronger evidence gives a deeper color.',
  createInputs: ({world}) => {
    const targets: number[] = [];
    const hits: number[] = [];
    // As in the headless fixtures, repeated hits add evidence and clipped no-return rays
    // leave only free evidence. Wall contacts use the fixture's quarter-cell lattice.
    for (let column = 4; column < WIDTH - 4; column++) {
      const noReturn = column >= 17 && column <= 22;
      for (const offset of [0.25, 0.75]) {
        targets.push(column + offset, WALL_Y, SLICE + 0.5);
        hits.push(noReturn ? 0 : 1);
      }
    }
    return {
      targets: Float32Array.from(targets),
      hits: Uint32Array.from(hits),
      sensor: getSensorPosition(...REST),
      worldWidth: world.width
    };
  },
  build(builder, inputs) {
    const rayCount = inputs.hits.length;
    const origins = builder.allocate('origins', 'float32x3', rayCount);
    const endpoints = builder.allocate('endpoints', 'float32x3', rayCount);
    const hits = builder.upload('hits', 'uint32', inputs.hits);
    const gridParameters = builder.upload(
      'grid-placement',
      'float32',
      getGPUVolumeVoxelizationParameterValues({origin: [0, 0, 0], voxelSize: 1})
    );
    const evidence = builder.allocate('evidence-parameters', 'uint32', 3);
    const logOdds = builder.allocate('log-odds', 'sint32', SLICE_CELL_COUNT * DEPTH);
    const validity = builder.allocate('validity', 'uint32', SLICE_CELL_COUNT * DEPTH);
    builder.graph.add(
      new GPUVolumeOccupancyFusion({
        grid: {dimensions: DIMENSIONS, parameters: gridParameters.view},
        origins: origins.view,
        endpoints: endpoints.view,
        hits: hits.view,
        parameters: evidence.view,
        // Each interaction draws a fresh scan, so revisiting a sensor pose restores the result.
        reset: true,
        output: {
          logOdds: logOdds.view,
          validity: validity.view,
          status: {
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            invalidParameters: builder.allocate('invalid-parameters', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );

    const colors = builder.allocate('slice-colors', 'float32x4', SLICE_CELL_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-occupancy-slice',
          operation: 'VolumeOccupancyFusionDisplay',
          invocationCount: SLICE_CELL_COUNT,
          bindings: [
            {name: 'logOdds', view: logOdds.view, type: 'i32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'colors', view: colors.view, type: 'f32', access: 'read_write'}
          ],
          body: `
let column = index % ${WIDTH}u;
let row = ${HEIGHT - 1}u - index / ${WIDTH}u;
let voxel = column + row * ${WIDTH}u + ${SLICE * SLICE_CELL_COUNT}u;
let odds = f32(logOdds[logOddsOffset + voxel]) / ${GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE}.0;
let shade = select(vec3f(0.05, 0.55, 0.65), vec3f(0.91, 0.37, 0.02), odds >= 0.0);
let strength = 0.25 + 0.75 * min(abs(odds) / 2.0, 1.0);
let opacity = select(0.0, strength, validity[validityOffset + voxel] != 0u);
let color = vec4f(shade * opacity, opacity);
let firstWord = colorsOffset + index * 4u;
colors[firstWord] = color.r;
colors[firstWord + 1u] = color.g;
colors[firstWord + 2u] = color.b;
colors[firstWord + 3u] = color.a;`
        })
      ]
    });

    const rayPositions = new Float32Array(rayCount * 3);
    const rayEndpoints = new Float32Array(inputs.targets);
    const contextRayCount = Math.ceil(rayCount / CONTEXT_RAY_STEP);
    const linePositions = new Float32Array(contextRayCount * 4);
    const lines = builder.allocate('sample-rays', 'float32x4', contextRayCount);
    return {
      outputs: {colors, lines},
      update({freeLogOdds, occupiedLogOdds}) {
        const [sensorX, sensorY] = inputs.sensor;
        const rangeLimitY = HEIGHT + 0.5;
        const throughGapScale = (rangeLimitY - sensorY) / (WALL_Y - sensorY);
        for (let ray = 0; ray < rayCount; ray++) {
          const firstWord = ray * 3;
          rayPositions[firstWord] = sensorX;
          rayPositions[firstWord + 1] = sensorY;
          rayPositions[firstWord + 2] = SLICE + 0.5;
          if (inputs.hits[ray] === 0) {
            rayEndpoints[firstWord] =
              sensorX + (inputs.targets[firstWord] - sensorX) * throughGapScale;
            rayEndpoints[firstWord + 1] = rangeLimitY;
          }
        }
        for (let line = 0; line < contextRayCount; line++) {
          const endpoint = line * CONTEXT_RAY_STEP * 3;
          linePositions[4 * line] = (sensorX / WIDTH) * inputs.worldWidth;
          linePositions[4 * line + 1] = sensorY / HEIGHT;
          linePositions[4 * line + 2] = (rayEndpoints[endpoint] / WIDTH) * inputs.worldWidth;
          linePositions[4 * line + 3] = rayEndpoints[endpoint + 1] / HEIGHT;
        }
        origins.write(rayPositions);
        endpoints.write(rayEndpoints);
        lines.write(linePositions);
        evidence.write(getGPUVolumeOccupancyFusionParameterValues({freeLogOdds, occupiedLogOdds}));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the sensor',
    rest: REST,
    resolve(pointer, {inputs, world}) {
      const sensor = getSensorPosition(pointer.unitX, pointer.unitY);
      const changed = sensor[0] !== inputs.sensor[0] || sensor[1] !== inputs.sensor[1];
      inputs.sensor = sensor;
      return {
        rerun: changed,
        glyphs: [
          {shape: 'crosshair', at: [(sensor[0] / WIDTH) * world.width, sensor[1] / HEIGHT]}
        ],
        readout: `Sensor cell (${Math.floor(sensor[0])}, ${Math.floor(sensor[1])})`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.lines, alpha: 0.45},
    {layer: 'image', colors: outputs.colors, columns: WIDTH, rows: HEIGHT, smoothing: false}
  ]
});
