// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatClearanceCorridor,
  GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH,
  GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS,
  getGPUSplatClearanceCorridorParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatDisplayKernel, DISPLAY_NO_DATA, formatFloat} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-clearance-corridor.parameters';

// Adapt the turning-path fixture to a top-down scene with off-path obstacles.
const WAYPOINTS = [
  [0, 0],
  [1.55, 0],
  [2.9, 0.75],
  [4.5, 0.75]
] as const;
const OBSTACLES = [
  [0.775, 1.58, 0.18, 0.24],
  [2.225, -1.03, 0.18, 0.24],
  [3.7, 2.4, 0.18, 0.24]
] as const;
const OUTLINE_SEGMENTS = 40;
const MAXIMUM_CLEARANCE = 0.75;

type CorridorReadoutBuffers = {
  clearance: RunBuffer<'float32'>;
  firstStop: RunBuffer<'uint32'>;
  rowStatus: RunBuffer<'uint32'>;
};

export default defineOperationRun({
  parameters,
  caption:
    'Blue outlines show certified spheres around a synthetic path. Orange marks obstacle extents.',
  createInputs({world}) {
    const scale = Math.min(world.width / 7.4, world.height / 5.3);
    const offsetX = world.width / 2 - 2.25 * scale;
    const offsetY = world.height / 2 - 0.55 * scale;
    const project = (x: number, y: number) => [offsetX + x * scale, offsetY + y * scale];
    const pathSegments = WAYPOINTS.slice(1).flatMap(([x, y], section) => {
      const [startX, startY] = WAYPOINTS[section];
      return [...project(startX, startY), ...project(x, y)];
    });
    return {scale, offsetX, offsetY, project, pathSegments};
  },
  build(builder, inputs) {
    const sectionCount = WAYPOINTS.length - 1;
    const path = builder.upload(
      'waypoints',
      'float32x3',
      Float32Array.from(WAYPOINTS.flatMap(([x, y]) => [x, y, 0]))
    );
    const scene = {
      positions: builder.upload(
        'obstacle-positions',
        'float32x3',
        Float32Array.from(OBSTACLES.flatMap(([x, y]) => [x, y, 0]))
      ).view,
      scales: builder.upload(
        'obstacle-scales',
        'float32x3',
        Float32Array.from(OBSTACLES.flatMap(([, , scaleX, scaleY]) => [scaleX, scaleY, scaleX]))
      ).view,
      rotations: builder.upload(
        'obstacle-rotations',
        'float32x4',
        Float32Array.from(OBSTACLES.flatMap(() => [1, 0, 0, 0]))
      ).view,
      opacities: builder.upload(
        'obstacle-opacities',
        'float32',
        new Float32Array(OBSTACLES.length).fill(1)
      ).view
    };
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH
    );
    const positions = builder.allocate('sphere-centres', 'float32x3', sectionCount);
    const radii = builder.allocate('sphere-radii', 'float32', sectionCount);
    const clearance = builder.allocate('clearance', 'float32', sectionCount);
    const validity = builder.allocate('validity', 'uint32', sectionCount);
    const rowStatus = builder.allocate('row-status', 'uint32', sectionCount);
    const firstStop = builder.allocate('first-stop', 'uint32', 1);
    const status = allocateSplatStatus(builder, 'corridor', [
      'count',
      'complete',
      'invalidCount',
      'unresolvedCount'
    ]);
    builder.graph.add(
      new GPUSplatClearanceCorridor({
        search: 'exhaustive',
        scene,
        path: path.view,
        parameters: parameterBuffer.view,
        output: {
          positions: positions.view,
          radii: radii.view,
          clearance: clearance.view,
          validity: validity.view,
          obstacleIds: builder.allocate('obstacle-ids', 'uint32', sectionCount).view,
          rowStatus: rowStatus.view,
          firstBlockedOrUnresolvedSection: firstStop.view,
          status: status.views
        }
      })
    );
    const pathLines = builder.upload(
      'path-lines',
      'float32x4',
      Float32Array.from(inputs.pathSegments)
    );
    const obstacleLines = builder.allocate(
      'obstacle-lines',
      'float32x4',
      OBSTACLES.length * OUTLINE_SEGMENTS
    );
    const sphereLines = builder.allocate(
      'sphere-lines',
      'float32x4',
      sectionCount * OUTLINE_SEGMENTS
    );
    addSplatDisplayKernel(builder, {
      id: 'display-corridor-spheres',
      count: sphereLines.length,
      bindings: {
        positions: {buffer: positions, type: 'f32', access: 'read'},
        radii: {buffer: radii, type: 'f32', access: 'read'},
        validity: {buffer: validity, type: 'u32', access: 'read'},
        sphereLines: {buffer: sphereLines, type: 'f32', access: 'read_write'}
      },
      declarations: /* wgsl */ `
fn sphereOutlinePoint(centre: vec2f, radius: f32, angle: f32) -> vec2f {
  let point = centre + radius * vec2f(cos(angle), sin(angle));
  return vec2f(${formatFloat(inputs.offsetX)}, ${formatFloat(inputs.offsetY)}) +
    point * ${formatFloat(inputs.scale)};
}`,
      body: /* wgsl */ `
let section = index / ${OUTLINE_SEGMENTS}u;
let edge = index % ${OUTLINE_SEGMENTS}u;
var endpoints = vec4f(${DISPLAY_NO_DATA});
if (validity[validityOffset + section] != 0u) {
  let centreBase = positionsOffset + section * 3u;
  let centre = vec2f(positions[centreBase], positions[centreBase + 1u]);
  let radius = radii[radiiOffset + section];
  let angleStep = 6.28318530718 / ${formatFloat(OUTLINE_SEGMENTS)};
  endpoints = vec4f(sphereOutlinePoint(centre, radius, f32(edge) * angleStep),
    sphereOutlinePoint(centre, radius, f32(edge + 1u) * angleStep));
}
let destination = sphereLinesOffset + index * 4u;
sphereLines[destination] = endpoints.x;
sphereLines[destination + 1u] = endpoints.y;
sphereLines[destination + 2u] = endpoints.z;
sphereLines[destination + 3u] = endpoints.w;`
    });
    return {
      outputs: {pathLines, obstacleLines, sphereLines, clearance, firstStop, rowStatus},
      update({sigmaLevel, minimumClearance}) {
        parameterBuffer.write(
          getGPUSplatClearanceCorridorParameterValues({
            sigmaLevel,
            minimumClearance,
            maximumClearance: MAXIMUM_CLEARANCE
          })
        );
        const segments = OBSTACLES.flatMap(([x, y, scaleX, scaleY]) => {
          const pointAt = (edge: number) => {
            const angle = edge * ((2 * Math.PI) / OUTLINE_SEGMENTS);
            return inputs.project(
              x + sigmaLevel * scaleX * Math.cos(angle),
              y + sigmaLevel * scaleY * Math.sin(angle)
            );
          };
          return Array.from({length: OUTLINE_SEGMENTS}, (_, edge) => [
            ...pointAt(edge),
            ...pointAt(edge + 1)
          ]).flat();
        });
        obstacleLines.write(Float32Array.from(segments));
      }
    };
  },
  interaction: bindAxes<unknown, CorridorReadoutBuffers>(parameters, {
    kind: 'pad',
    hint: 'set sigma and clearance',
    x: 'sigmaLevel',
    y: 'minimumClearance',
    decorate({sigmaLevel, minimumClearance}, pointer, {outputs, peek}) {
      const firstStop = peek(outputs.firstStop)?.[0];
      const rowStatus = peek(outputs.rowStatus);
      const clearance = peek(outputs.clearance);
      let readout = `σ ${sigmaLevel.toFixed(2)} · min ${minimumClearance.toFixed(3)} m`;
      if (firstStop === 0xffffffff && clearance) {
        readout = `Certified ≥ ${Math.min(...clearance).toFixed(3)} m`;
      } else if (firstStop !== undefined && firstStop !== 0xffffffff && rowStatus) {
        const blocked = rowStatus[firstStop] === GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS.blocked;
        readout = `Section ${firstStop + 1} ${blocked ? 'blocked' : 'unresolved'}`;
      }
      return {glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}], readout};
    }
  }),
  draw: ({outputs}) => [
    {layer: 'lines', segments: outputs.pathLines, context: true, radius: 1.4},
    {
      layer: 'lines',
      segments: outputs.obstacleLines,
      context: true,
      color: [0.94, 0.49, 0.19, 0.9]
    },
    {layer: 'lines', segments: outputs.sphereLines, color: [0.17, 0.61, 0.86, 0.95], radius: 1.6}
  ]
});
