// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPULabelSurfaceNets} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './label-surface-nets.parameters';

const GRID = {nx: 9, ny: 7, nz: 9};
const LAYER_SIZE = GRID.nx * GRID.ny;
const CUT_RADIUS = 0.9;
const REST = [0.08, 0.88] as const;

function getCutPosition(
  width: number,
  scale: number,
  unitX: number,
  unitY: number
): [number, number] {
  return [
    width / 2 + (unitX - 0.5) * (GRID.nx - 1) * scale,
    0.5 + (0.5 - unitY) * (GRID.nz - 1) * scale
  ];
}

function clampCutCell(cell: number, layerCount: number): number {
  const layer = Math.min(Math.floor(cell / GRID.nx), layerCount - 1);
  return layer * GRID.nx + (cell % GRID.nx);
}

export default defineOperationRun({
  parameters,
  caption: 'Smooth the shared mesh, trim z layers, or move the missing-sample window.',
  rebuildOn: ['maximumIterations', 'grid.nz'],
  buildCache: 5,
  createInputs({world}) {
    // Combine the headless suite's closed-ball and three-material junction fixtures.
    const labels = Uint32Array.from({length: LAYER_SIZE * GRID.nz}, (_, row) => {
      const column = row % GRID.nx;
      const depth = Math.floor(row / GRID.nx) % GRID.ny;
      const height = Math.floor(row / LAYER_SIZE);
      return (column - 4) ** 2 + (depth - 3) ** 2 + (height - 4) ** 2 <= 8
        ? column < 4
          ? 7
          : 13
        : 0;
    });
    const scale = Math.min(world.width / 9, world.height / 9);
    const centers = new Float32Array(2 * GRID.nx * GRID.nz);
    for (let index = 0; index < GRID.nx * GRID.nz; index++) {
      centers[2 * index] = world.width / 2 + scale * ((index % GRID.nx) - 4);
      centers[2 * index + 1] = 0.5 + scale * (Math.floor(index / GRID.nx) - 4);
    }
    const pickIndex = createPointIndex(centers);
    const cutCell = pickIndex.nearest(...getCutPosition(world.width, scale, ...REST));
    return {labels, centers, pickIndex, cutCell, world, scale};
  },
  build(builder, inputs, values) {
    const grid = {...GRID, nz: values['grid.nz']};
    const sampleCount = LAYER_SIZE * grid.nz;
    const vertexCapacity = (grid.nx - 1) * (grid.ny - 1) * (grid.nz - 1);
    const triangleCapacity = 6 * vertexCapacity;
    const positions = builder.allocate('positions', 'float32x3', vertexCapacity);
    const triangles = builder.allocate('triangles', 'uint32x3', triangleCapacity);
    const validity = builder.allocate('validity', 'uint32', sampleCount);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1);
    const count = statusWord('count');
    const vertexCount = statusWord('vertex-count');
    builder.graph.add(
      new GPULabelSurfaceNets({
        grid,
        labels: builder.upload('labels', 'uint32', inputs.labels.subarray(0, sampleCount)).view,
        validity: validity.view,
        maximumIterations: values['maximumIterations'],
        output: {
          positions: positions.view,
          triangles: triangles.view,
          labelPairs: builder.allocate('label-pairs', 'uint32x2', triangleCapacity).view,
          sourceCellRows: builder.allocate('source-cell-rows', 'uint32', triangleCapacity).view,
          status: {
            count: count.view,
            vertexCount: vertexCount.view,
            requiredCount: statusWord('required-count').view,
            requiredVertexCount: statusWord('required-vertex-count').view,
            complete: statusWord('complete').view,
            overflow: statusWord('overflow').view,
            iterationCount: statusWord('iteration-count').view,
            converged: statusWord('converged').view,
            iterationLimitReached: statusWord('iteration-limit-reached').view
          }
        }
      })
    );
    const projected = builder.allocate('projected', 'float32x2', vertexCapacity);
    const {world, scale} = inputs;
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'project-label-surface',
          operation: 'LabelSurfaceDisplay',
          invocationCount: vertexCapacity,
          bindings: [
            {name: 'positions', view: positions.view, type: 'f32', access: 'read'},
            {name: 'vertexCount', view: vertexCount.view, type: 'u32', access: 'read'},
            {name: 'projected', view: projected.view, type: 'f32', access: 'read_write'}
          ],
          body: `
if (index >= vertexCount[vertexCountOffset]) { return; }
let source = positionsOffset + 3u * index;
let depth = positions[source + 1u] - 3.0;
let horizontal = positions[source] - 4.0 + 0.42 * depth;
let vertical = positions[source + 2u] - 4.0 + 0.28 * depth;
let projectedRow = projectedOffset + 2u * index;
projected[projectedRow] = ${(world.width / 2).toFixed(8)} + ${scale.toFixed(8)} * horizontal;
projected[projectedRow + 1u] = 0.5 + ${scale.toFixed(8)} * vertical;`
        })
      ]
    });

    const mask = new Uint32Array(sampleCount);
    return {
      outputs: {projected, triangles, count},
      update() {
        inputs.cutCell = clampCutCell(inputs.cutCell, grid.nz);
        const column = inputs.cutCell % grid.nx;
        const height = Math.floor(inputs.cutCell / grid.nx);
        for (let row = 0; row < sampleCount; row++) {
          // Omit one depth column of samples at the selected x,z location.
          mask[row] = Number(row % grid.nx !== column || Math.floor(row / LAYER_SIZE) !== height);
        }
        validity.write(mask);
      }
    };
  },
  interaction: {
    kind: 'window',
    hint: 'move missing samples',
    rest: REST,
    resolve(pointer, {inputs, outputs, values, peek}) {
      const {centers, scale, cutCell, world} = inputs;
      const layerCount = values['grid.nz'];
      const activeCellCount = GRID.nx * layerCount;
      if (inputs.pickIndex.count !== activeCellCount) {
        inputs.pickIndex = createPointIndex(centers, activeCellCount);
      }
      const [x, y] = getCutPosition(world.width, scale, pointer.unitX, pointer.unitY);
      const cell = chooseSticky(inputs.pickIndex, x, y, clampCutCell(cutCell, layerCount));
      inputs.cutCell = cell;
      const count = peek(outputs.count)?.[0];
      return {
        rerun: cell !== cutCell,
        glyphs: [
          {
            shape: 'ring',
            at: [centers[2 * cell], centers[2 * cell + 1]],
            radius: scale * CUT_RADIUS
          }
        ],
        readout: count === undefined ? 'validity: missing column' : `validity: ${count} triangles`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'triangles',
      positions: outputs.projected,
      triangles: outputs.triangles,
      count: outputs.count
    }
  ]
});
