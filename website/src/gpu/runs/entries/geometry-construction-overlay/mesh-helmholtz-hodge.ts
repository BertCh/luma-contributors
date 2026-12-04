// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMeshHelmholtzHodge,
  MESH_HODGE_CODE
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {parameters, TOLERANCE_CHOICES} from './mesh-helmholtz-hodge.parameters';
import {addKernelPass, getViewBuffer} from './shared/kernel';

// Unequal-area fan and rotated hat-function gradient from the circulation fixture.
const VERTICES = [
  [0, 0],
  [4, 0],
  [4, 2],
  [0, 2],
  [1, 1]
] as const;
const TRIANGLES = [
  [0, 1, 4],
  [1, 2, 4],
  [3, 2, 4],
  [3, 0, 4]
] as const;
const CIRCULATION = [
  [-1, 0],
  [0, -1 / 3],
  [1, 0],
  [0, 1]
] as const;
const DEFAULT_FLOW = [2, -1] as const;

function addFlowArrows(
  builder: RunBuilder,
  id: string,
  field: RunBuffer<'float32x3'>,
  centers: RunBuffer<'float32x2'>,
  code: RunBuffer<'uint32'>,
  scale: number
) {
  const segments = builder.allocate(id, 'float32x4', 3 * field.length);
  // The contributor stores packed triples, while WGSL arrays of vec3f have a 16-byte stride.
  const fieldWords = builder.graph.createDataView(field.view.buffer, {
    format: 'float32',
    length: 3 * field.length
  });
  addKernelPass(builder, {
    id: `${id}-display`,
    invocationCount: field.length,
    bindings: [
      {name: 'fieldWords', buffer: getViewBuffer(fieldWords), access: 'read'},
      {name: 'centers', buffer: centers, access: 'read'},
      {name: 'code', buffer: code, access: 'read'},
      {name: 'segments', buffer: segments, access: 'read_write'}
    ],
    body: /* wgsl */ `
  let segmentWord = segmentsOffset + 3u * index;
  var shaft = vec4f(-2.0);
  var leftHead = shaft;
  var rightHead = shaft;
  if (code[codeOffset] == 0u) {
    let fieldWord = fieldWordsOffset + 3u * index;
    let delta = vec2f(fieldWords[fieldWord], fieldWords[fieldWord + 1u]) * ${scale.toExponential(8)};
    let magnitude = length(delta);
    if (magnitude > 0.000001) {
      let center = centers[centersOffset + index];
      let tip = center + 0.5 * delta;
      let back = tip - 0.28 * delta;
      let wing = 0.17 * vec2f(-delta.y, delta.x);
      shaft = vec4f(center - 0.5 * delta, tip);
      leftHead = vec4f(back + wing, tip);
      rightHead = vec4f(back - wing, tip);
    }
  }
  segments[segmentWord] = shaft;
  segments[segmentWord + 1u] = leftHead;
  segments[segmentWord + 2u] = rightHead;`
  });
  return segments;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'toleranceSquared'],
  caption: 'Gradient at left and residual at right for a synthetic unequal-area triangle fan.',
  createInputs({world}) {
    const scale = Math.min(0.105 * world.width, 0.21);
    return {
      scale,
      panelCenters: [0.25 * world.width, 0.75 * world.width] as const,
      flow: [...DEFAULT_FLOW] as [number, number]
    };
  },
  build(builder, inputs, {maximumIterations, toleranceSquared}) {
    const vertexCount = VERTICES.length;
    const triangleCount = TRIANGLES.length;
    const positions = builder.upload(
      'mesh-positions',
      'float32x3',
      new Float32Array(VERTICES.flatMap(([east, north]) => [east, north, 0]))
    );
    const triangles = builder.upload(
      'mesh-triangles',
      'uint32x3',
      new Uint32Array(TRIANGLES.flat())
    );
    const faceVectors = builder.allocate('face-vectors', 'float32x3', triangleCount);
    const gradient = builder.allocate('gradient', 'float32x3', triangleCount);
    const residual = builder.allocate('residual', 'float32x3', triangleCount);
    const residualSquared = builder.allocate('residual-squared', 'float32', 1);
    const status = {
      code: builder.allocate('code', 'uint32', 1),
      complete: builder.allocate('complete', 'uint32', 1),
      converged: builder.allocate('converged', 'uint32', 1),
      iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1)
    };
    builder.graph.add(
      new GPUMeshHelmholtzHodge({
        positions: positions.view,
        triangles: triangles.view,
        faceVectors: faceVectors.view,
        maximumIterations,
        toleranceSquared: Number(TOLERANCE_CHOICES[toleranceSquared]),
        output: {
          potential: builder.allocate('potential', 'float32', vertexCount).view,
          gradient: gradient.view,
          residual: residual.view,
          residualSquared: residualSquared.view,
          status: {
            code: status.code.view,
            complete: status.complete.view,
            converged: status.converged.view,
            iterationLimitReached: status.iterationLimitReached.view
          }
        }
      })
    );
    const panels = (
      [
        ['gradient', gradient],
        ['residual', residual]
      ] as const
    ).map(([id, field], panelIndex) => {
      const projected = VERTICES.map(([east, north]) => [
        inputs.panelCenters[panelIndex] + (east - 2) * inputs.scale,
        0.47 + (north - 1) * inputs.scale
      ]);
      const centers = TRIANGLES.flatMap(corners => [
        corners.reduce<number>((sum, vertex) => sum + projected[vertex][0], 0) / 3,
        corners.reduce<number>((sum, vertex) => sum + projected[vertex][1], 0) / 3
      ]);
      return {
        positions: builder.upload(`${id}-panel`, 'float32x2', new Float32Array(projected.flat())),
        arrows: addFlowArrows(
          builder,
          `${id}-arrows`,
          field,
          builder.upload(`${id}-centers`, 'float32x2', new Float32Array(centers)),
          status.code,
          0.43 * inputs.scale
        )
      };
    });
    return {
      outputs: {triangles, panels, status, residualSquared},
      update() {
        faceVectors.write(
          new Float32Array(
            CIRCULATION.flatMap(([east, north]) => [
              east + inputs.flow[0],
              north + inputs.flow[1],
              0
            ])
          )
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'steer the flow',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek, world}) {
      const east = DEFAULT_FLOW[0] + 4 * (pointer.unitX - 0.5);
      const north = DEFAULT_FLOW[1] + 4 * (0.5 - pointer.unitY);
      const rerun = east !== inputs.flow[0] || north !== inputs.flow[1];
      inputs.flow = [east, north];
      const code = peek(outputs.status.code)?.[0];
      const limited = peek(outputs.status.iterationLimitReached)?.[0];
      const residualSquared = peek(outputs.residualSquared)?.[0];
      const anchor = world.width / 2;
      const flowLabel = `Flow ${east.toFixed(1)}, ${north.toFixed(1)}`;
      const residualLabel =
        residualSquared !== undefined && Number.isFinite(residualSquared)
          ? ` · weak residual² ${residualSquared.toExponential(1)}`
          : '';
      const readout =
        code !== undefined && code !== MESH_HODGE_CODE.SUCCESS
          ? `Projection failed (${code})`
          : `${flowLabel}${limited ? ' · budget' : ''}${residualLabel}`;
      return {
        rerun,
        glyphs: [
          {
            shape: 'arrow',
            from: [anchor, 0.83],
            to: [anchor + east * 0.35 * inputs.scale, 0.83 + north * 0.35 * inputs.scale]
          }
        ],
        readout
      };
    }
  },
  draw: ({outputs}) => [
    ...outputs.panels.map(panel => ({
      layer: 'triangles' as const,
      context: true,
      positions: panel.positions,
      triangles: outputs.triangles,
      count: TRIANGLES.length
    })),
    {layer: 'lines', segments: outputs.panels[0].arrows, color: [0.051, 0.616, 0.573, 1]},
    {layer: 'lines', segments: outputs.panels[1].arrows, color: [0.82, 0.475, 0.161, 1]}
  ]
});
