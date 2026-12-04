// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMeshMeasures} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './mesh-measures.parameters';

const OUTWARD_TRIANGLES = Uint32Array.of(0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3);
const REVERSED_TRIANGLES = Uint32Array.of(0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2);
const APEX_BASE_X = 0.12;
const APEX_BASE_Y = 0.24;
const HEIGHT_TO_X = 0.038;
const HEIGHT_TO_Y = 0.105;
const X_SCALE = 0.135;
const DEFAULT_HEIGHT = 4;

export default defineOperationRun({
  parameters,
  caption:
    'Drag the apex, open the tetrahedron or reverse its winding to compare the GPU measurements.',
  createInputs: ({world}) => ({
    width: world.width,
    positions: Float32Array.of(0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, DEFAULT_HEIGHT),
    projected: new Float32Array(8)
  }),
  build(builder, inputs) {
    const positions = builder.upload('mesh-positions', 'float32x3', inputs.positions);
    const triangles = builder.upload('mesh-triangles', 'uint32x3', OUTWARD_TRIANGLES);
    const projected = builder.allocate('projected', 'float32x2', 4);
    const volumeCenter = builder.upload('volume-plot-center', 'float32', Float32Array.of(0.5));
    const zeroLine = builder.upload(
      'volume-zero-line',
      'float32x4',
      Float32Array.of(0.68 * inputs.width, 0.48, 0.78 * inputs.width, 0.48)
    );
    const inputWord = (name: string, value: number) =>
      builder.upload(name, 'uint32', Uint32Array.of(value));
    const vertexCount = inputWord('mesh-vertex-count', 4);
    const faceCount = inputWord('mesh-face-count', 4);
    const requiredFaceCount = inputWord('mesh-required-face-count', 4);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const area = builder.allocate('area', 'float32', 1);
    const signedVolume = builder.allocate('signed-volume', 'float32', 1);
    const boundaryEdgeCount = builder.allocate('boundary-edge-count', 'uint32', 1);
    builder.graph.add(
      new GPUMeshMeasures({
        mesh: {
          frame: {
            id: 'tetrahedron-meters',
            axes: ['x', 'y', 'z'],
            units: ['meters', 'meters', 'meters']
          },
          positions: positions.view,
          triangles: triangles.view,
          status: {
            vertexCount: vertexCount.view,
            requiredVertexCount: inputWord('mesh-required-vertex-count', 4).view,
            count: faceCount.view,
            requiredCount: requiredFaceCount.view,
            overflow: inputWord('mesh-overflow', 0).view,
            complete: inputWord('mesh-complete', 1).view
          }
        },
        output: {
          area: area.view,
          minimum: builder.allocate('minimum', 'float32x3', 1).view,
          maximum: builder.allocate('maximum', 'float32x3', 1).view,
          signedVolume: signedVolume.view,
          boundaryEdgeCount: boundaryEdgeCount.view,
          nonManifoldEdgeCount: statusWord('non-manifold-edge-count'),
          inconsistentWindingEdgeCount: statusWord('inconsistent-winding-edge-count'),
          validity: statusWord('validity'),
          status: {
            complete: statusWord('complete'),
            inputIncomplete: statusWord('input-incomplete'),
            invalidCount: statusWord('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {
        projected,
        triangles,
        faceCount,
        area,
        signedVolume,
        boundaryEdgeCount,
        volumeCenter,
        zeroLine
      },
      update(values) {
        const count = Uint32Array.of(values['mesh.status.count']);
        faceCount.write(count);
        requiredFaceCount.write(count);
        triangles.write(values['mesh.triangles'] === 1 ? REVERSED_TRIANGLES : OUTWARD_TRIANGLES);
        positions.write(inputs.positions);
        for (let vertex = 0; vertex < 4; vertex++) {
          const [x, y, z] = inputs.positions.subarray(3 * vertex, 3 * vertex + 3);
          inputs.projected[2 * vertex] =
            inputs.width * (APEX_BASE_X + X_SCALE * x + 0.1 * y + HEIGHT_TO_X * z);
          inputs.projected[2 * vertex + 1] = APEX_BASE_Y + 0.072 * y + HEIGHT_TO_Y * z;
        }
        projected.write(inputs.projected);
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'drag the apex',
    rest: [
      APEX_BASE_X + HEIGHT_TO_X * DEFAULT_HEIGHT,
      1 - (APEX_BASE_Y + HEIGHT_TO_Y * DEFAULT_HEIGHT)
    ],
    resolve(pointer, {inputs, outputs, peek}) {
      const height = Math.fround(
        Math.round(10 * Math.max(1.5, Math.min(5.5, (pointer.y - APEX_BASE_Y) / HEIGHT_TO_Y))) / 10
      );
      const horizontal = (pointer.x / inputs.width - APEX_BASE_X - HEIGHT_TO_X * height) / X_SCALE;
      const apexX = Math.fround(Math.round(10 * Math.max(-1, Math.min(1, horizontal))) / 10);
      const rerun = apexX !== inputs.positions[9] || height !== inputs.positions[11];
      inputs.positions[9] = apexX;
      inputs.positions[11] = height;
      const volume = peek(outputs.signedVolume)?.[0];
      const boundary = peek(outputs.boundaryEdgeCount)?.[0];
      const area = peek(outputs.area)?.[0];
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: [
              inputs.width * (APEX_BASE_X + X_SCALE * apexX + HEIGHT_TO_X * height),
              APEX_BASE_Y + HEIGHT_TO_Y * height
            ]
          }
        ],
        readout:
          volume === undefined || boundary === undefined || area === undefined
            ? 'Measuring mesh'
            : `${Number.isFinite(volume) ? `${volume.toFixed(2)} m³` : 'Volume unavailable'} · ${boundary} boundary · ${area.toFixed(1)} m²`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.projected,
      triangles: outputs.triangles,
      count: outputs.faceCount
    },
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.area,
      range: [0, 32],
      panel: [0.54, 0.24, 0.64, 0.72]
    },
    {layer: 'lines', context: true, segments: outputs.zeroLine, alpha: 0.55},
    {
      layer: 'chart',
      kind: 'scatter',
      values: outputs.signedVolume,
      xValues: outputs.volumeCenter,
      range: [-6, 6],
      panel: [0.68, 0.24, 0.78, 0.72],
      radius: 5
    },
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.boundaryEdgeCount,
      range: [0, 4],
      panel: [0.82, 0.24, 0.92, 0.72]
    },
    {
      layer: 'text',
      labels: [
        {text: 'Area', at: [0.59, 0.81], space: 'canvas'},
        {text: 'Volume', at: [0.73, 0.81], space: 'canvas'},
        {text: 'Boundary', at: [0.87, 0.81], space: 'canvas'}
      ]
    }
  ]
});
