// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUWeightedVoronoiFieldMetric,
  GPUWeightedVoronoiFieldProps
} from './gpu-weighted-voronoi-field';
import {
  getVoronoiGridWGSL,
  getVoronoiInputBindings,
  getVoronoiOutputBindings,
  getVoronoiOutputWGSL,
  WEIGHTED_VORONOI_OPERATION
} from './weighted-voronoi-kernels';
import {GPU_WEIGHTED_VORONOI_NONE} from './weighted-voronoi-parameters';

export function createJumpFloodVoronoiNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUWeightedVoronoiFieldProps & {id: string; metric: GPUWeightedVoronoiFieldMetric},
  steps: readonly number[]
): GPUCommandNode<Parameters>[] {
  const {id, grid} = props;
  const cellCount = grid.width * grid.height;
  const seedCount = props.seedPositions.length;
  const operation = WEIGHTED_VORONOI_OPERATION;
  const anchorScores = createTransientView(graph, `${id}-anchor-scores`, 'uint32', cellCount);
  const anchorNominations = createTransientView(
    graph,
    `${id}-anchor-nominations`,
    'uint32x2',
    seedCount
  );
  const first = createTransientView(graph, `${id}-first-field`, 'uint32', cellCount);
  const second = createTransientView(graph, `${id}-second-field`, 'uint32', cellCount);
  const gridWGSL = getVoronoiGridWGSL(props);
  const inputBindings = getVoronoiInputBindings(props);

  const nodes = [
    ...[anchorScores, first].map(view =>
      createFillNode(graph, {
        id: `${view.buffer.id}-clear`,
        operation,
        view,
        type: 'u32',
        value: `${GPU_WEIGHTED_VORONOI_NONE}u`
      })
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-nominate-anchors`,
      operation,
      variant: 'nominate-anchors',
      bindings: [
        ...inputBindings,
        getWGSLKernelBinding('anchorScores', anchorScores, 'atomic'),
        getWGSLKernelBinding('anchorNominations', anchorNominations, 'read_write')
      ],
      invocationCount: seedCount,
      declarations: gridWGSL,
      body: /* wgsl */ `
let nomination = anchorNominationsOffset + index * 2u;
let seed = getSeed(index);
if (!isUsableSeed(seed)) {
  anchorNominations[nomination] = NONE;
  return;
}
let delta = bitcast<vec2<f32>>(seed.positionBits) - vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
let inverseColumn = vec2<f32>(parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
let inverseRow = vec2<f32>(parameters[parametersOffset + 8u], parameters[parametersOffset + 9u]);
let gridPosition = vec2<f32>(dot(inverseColumn, delta), dot(inverseRow, delta)) - CELL_CENTER_SHIFT;
let clamped = clamp(gridPosition, vec2<f32>(0.0), vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
let cell = vec2<u32>(floor(clamped + 0.5));
let cellIndex = cell.y * WIDTH + cell.x;
let scoreKey = getScoreKey(getCellPosition(cell), seed);
anchorNominations[nomination] = cellIndex;
anchorNominations[nomination + 1u] = scoreKey;
atomicMin(&anchorScores[anchorScoresOffset + cellIndex], scoreKey);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-select-anchors`,
      operation,
      variant: 'select-anchors',
      bindings: [
        getWGSLKernelBinding('anchorScores', anchorScores),
        getWGSLKernelBinding('anchorNominations', anchorNominations),
        getWGSLKernelBinding('seedField', first, 'atomic')
      ],
      invocationCount: seedCount,
      body: /* wgsl */ `
let nomination = anchorNominationsOffset + index * 2u;
let anchor = anchorNominations[nomination];
if (anchor == ${GPU_WEIGHTED_VORONOI_NONE}u) { return; }
if (anchorScores[anchorScoresOffset + anchor] == anchorNominations[nomination + 1u]) {
  atomicMin(&seedField[seedFieldOffset + anchor], index);
}
`
    })
  ];
  let source = first;
  for (const [passIndex, step] of steps.entries()) {
    const destination = source === first ? second : first;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-jump-flood-${passIndex}`,
        operation,
        variant: 'jump-flood-step',
        bindings: [
          ...inputBindings,
          getWGSLKernelBinding('sourceField', source),
          getWGSLKernelBinding('destinationField', destination, 'read_write')
        ],
        invocationCount: cellCount,
        declarations: gridWGSL + 'override JUMP_STEP: u32;',
        constants: {JUMP_STEP: step},
        body: /* wgsl */ `
let cell = vec2<u32>(index % WIDTH, index / WIDTH);
let position = getCellPosition(cell);
var bestIndex = NONE;
var bestScore = NONE;
for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
  for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
    let neighbor = vec2<i32>(cell) + vec2<i32>(columnOffset, rowOffset) * i32(JUMP_STEP);
    if (any(neighbor < vec2<i32>(0)) || neighbor.x >= i32(WIDTH) || neighbor.y >= i32(HEIGHT)) { continue; }
    let neighborIndex = u32(neighbor.y) * WIDTH + u32(neighbor.x);
    let seedIndex = sourceField[sourceFieldOffset + neighborIndex];
    if (seedIndex == NONE) { continue; }
    let score = getScoreKey(position, getSeed(seedIndex));
    if (isBetter(score, seedIndex, bestScore, bestIndex)) {
      bestIndex = seedIndex;
      bestScore = score;
    }
  }
}
destinationField[destinationFieldOffset + index] = bestIndex;
`
      })
    );
    source = destination;
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-finalize-jump-flood`,
      operation,
      variant: 'finalize-jump-flood',
      bindings: [
        ...inputBindings,
        getWGSLKernelBinding('sourceField', source),
        ...getVoronoiOutputBindings(props)
      ],
      invocationCount: cellCount,
      declarations: gridWGSL + getVoronoiOutputWGSL(props),
      body: /* wgsl */ `
let seedIndex = sourceField[sourceFieldOffset + index];
if (seedIndex == NONE || !isIncluded(index)) {
  writeCell(index, NONE, NONE);
  return;
}
let cell = vec2<u32>(index % WIDTH, index / WIDTH);
writeCell(index, seedIndex, getScoreKey(getCellPosition(cell), getSeed(seedIndex)));
`
    })
  );
  return nodes;
}
