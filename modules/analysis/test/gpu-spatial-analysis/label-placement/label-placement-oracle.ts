// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUPointLabelPlacementParameters,
  GPUPointLabelPosition
} from '../../../src/gpu-spatial-analysis/label-placement/index';

export type Point = readonly [number, number];
export type Box = readonly [number, number, number, number];
export type Label = {anchor: Point; size: Point; priority: number; mask?: number};

export type PlacementScene = GPUPointLabelPlacementParameters & {
  coordinateUnits: 'map' | 'screen';
  labels: readonly Label[];
  obstacleBoxes?: readonly Box[];
  candidatePositions?: readonly GPUPointLabelPosition[];
};

export const MISSING_POSITION = 0xffffffff;

const REFERENCE_POSITIONS: readonly GPUPointLabelPosition[] = [
  'upper-right',
  'lower-right',
  'upper-left',
  'lower-left',
  'right',
  'left',
  'above',
  'below'
];
const MAP_DIRECTIONS: Record<GPUPointLabelPosition, Point> = {
  'upper-right': [1, 1],
  'lower-right': [1, -1],
  'upper-left': [-1, 1],
  'lower-left': [-1, -1],
  right: [1, 0],
  left: [-1, 0],
  above: [0, 1],
  below: [0, -1]
};

export function getReferenceCandidates(scene: PlacementScene, label: Label): Box[] {
  const gap = scene.gap ?? 0;
  return (scene.candidatePositions ?? REFERENCE_POSITIONS).map(position => {
    const [horizontal, mapVertical] = MAP_DIRECTIONS[position];
    const vertical = scene.coordinateUnits === 'map' ? mapVertical : -mapVertical;
    const [width, height] = label.size;
    const centerX = label.anchor[0] + horizontal * (gap + width / 2);
    const centerY = label.anchor[1] + vertical * (gap + height / 2);
    return [centerX - width / 2, centerY - height / 2, centerX + width / 2, centerY + height / 2];
  });
}

export function overlaps(first: Box, second: Box): boolean {
  const overlapWidth = Math.min(first[2], second[2]) - Math.max(first[0], second[0]);
  const overlapHeight = Math.min(first[3], second[3]) - Math.max(first[1], second[1]);
  return overlapWidth > 0 && overlapHeight > 0;
}

export function isUsableBox(box: Box, cellSize: number): boolean {
  return (
    box.every(coordinate => Number.isFinite(coordinate) && Math.abs(coordinate) <= 2 ** 60) &&
    box[2] > box[0] &&
    box[3] > box[1] &&
    box[2] - box[0] <= cellSize &&
    box[3] - box[1] <= cellSize
  );
}

export function isUsableLabel(scene: PlacementScene, label: Label): boolean {
  return (
    label.mask !== 0 &&
    Number.isFinite(label.priority) &&
    label.anchor.every(value => Number.isFinite(value) && Math.abs(value) <= 2 ** 60) &&
    label.size.every(dimension => dimension > 0 && dimension <= scene.cellSize) &&
    getReferenceCandidates(scene, label).some(box => isUsableBox(box, scene.cellSize))
  );
}

export function comparePriority(labels: readonly Label[], first: number, second: number): number {
  return labels[second].priority - labels[first].priority || first - second;
}

/**
 * Sequential, dense greedy oracle for usable parameters on small scenes. Candidates are
 * generated from centers in float64; use exactly representable geometry for exact parity.
 */
export function placeLabelsOnCPU(scene: PlacementScene): {
  chosenPositions: number[];
  boxes: (Box | undefined)[];
  count: number;
  invalidCount: number;
} {
  const {labels, cellSize, obstacleBoxes = [], candidatePositions = REFERENCE_POSITIONS} = scene;
  const candidates = labels.map(label => getReferenceCandidates(scene, label));
  const chosenPositions = labels.map(() => MISSING_POSITION);
  const boxes = new Array<Box | undefined>(labels.length).fill(undefined);
  const placedRows: number[] = [];
  const usableRows = labels.map((_, row) => row).filter(row => isUsableLabel(scene, labels[row]));
  const invalidObstacles = obstacleBoxes.filter(box => !isUsableBox(box, cellSize)).length;
  const invalidCount =
    labels.filter(label => label.mask !== 0).length - usableRows.length + invalidObstacles;

  if (invalidObstacles === 0) {
    for (const row of usableRows.sort((first, second) => comparePriority(labels, first, second))) {
      const slot = candidates[row].findIndex(
        candidate =>
          isUsableBox(candidate, cellSize) &&
          !obstacleBoxes.some(obstacle => overlaps(candidate, obstacle)) &&
          !placedRows.some(other => overlaps(candidate, boxes[other]!))
      );
      if (slot < 0) continue;
      chosenPositions[row] = REFERENCE_POSITIONS.indexOf(candidatePositions[slot]);
      boxes[row] = candidates[row][slot];
      placedRows.push(row);
    }
  }
  if (scene.refinementStep && placedRows.length > 0) {
    const proposals = new Map(
      placedRows.map(row => [
        row,
        proposeBox(scene, row, REFERENCE_POSITIONS[chosenPositions[row]], boxes[row]!, [
          ...obstacleBoxes,
          ...placedRows.filter(other => other !== row).map(other => boxes[other]!)
        ])
      ])
    );
    const result = boxes.slice();
    for (const row of placedRows) {
      const proposal = proposals.get(row)!;
      const hitsPlaced = placedRows.some(
        other =>
          other !== row &&
          (overlaps(proposal, boxes[other]!) ||
            (comparePriority(labels, other, row) < 0 && overlaps(proposal, proposals.get(other)!)))
      );
      const losesWitness = usableRows.some(
        other =>
          boxes[other] === undefined &&
          comparePriority(labels, row, other) < 0 &&
          candidates[other].some(
            candidate =>
              isUsableBox(candidate, cellSize) &&
              overlaps(candidate, boxes[row]!) &&
              !overlaps(candidate, proposal)
          )
      );
      if (
        !hitsPlaced &&
        !losesWitness &&
        !obstacleBoxes.some(obstacle => overlaps(proposal, obstacle))
      ) {
        result[row] = proposal;
      }
    }
    return {chosenPositions, boxes: result, count: placedRows.length, invalidCount};
  }
  return {chosenPositions, boxes, count: placedRows.length, invalidCount};
}

/** Dense, axis-wise force reference using edge intervals. */
function proposeBox(
  scene: PlacementScene,
  row: number,
  position: GPUPointLabelPosition,
  box: Box,
  neighbours: readonly Box[]
): Box {
  const radius = scene.cellSize / 4;
  const anchor = scene.labels[row].anchor;
  const shift = ([0, 1] as const).map(axis => {
    const crossAxis = 1 - axis;
    const axisMaximum = axis + 2;
    const crossMaximum = crossAxis + 2;
    let positive = 0;
    let negative = 0;
    for (const neighbour of neighbours) {
      if (box[crossAxis] >= neighbour[crossMaximum] || neighbour[crossAxis] >= box[crossMaximum])
        continue;
      const distanceToNegativeSide = box[axis] - neighbour[axisMaximum];
      const distanceToPositiveSide = neighbour[axis] - box[axisMaximum];
      if (distanceToNegativeSide >= 0)
        positive = Math.max(positive, 1 - distanceToNegativeSide / radius);
      if (distanceToPositiveSide >= 0)
        negative = Math.max(negative, 1 - distanceToPositiveSide / radius);
    }
    const spring = Math.max(
      -1,
      Math.min(1, (anchor[axis] - (box[axis] + box[axisMaximum]) / 2) / scene.cellSize)
    );
    return (
      Math.max(-1, Math.min(1, spring + positive - negative)) *
      scene.cellSize *
      (scene.refinementStep ?? 0)
    );
  });
  const moved: Box = [box[0] + shift[0], box[1] + shift[1], box[2] + shift[0], box[3] + shift[1]];
  const [horizontal, mapVertical] = MAP_DIRECTIONS[position];
  const vertical = scene.coordinateUnits === 'map' ? mapVertical : -mapVertical;
  const gap = scene.gap ?? 0;
  const preservesGap = [horizontal, vertical].every((direction, axis) => {
    if (direction === 0) return true;
    return direction > 0
      ? moved[axis] - anchor[axis] >= gap
      : anchor[axis] - moved[axis + 2] >= gap;
  });
  const representable = moved.every(edge => Math.fround(edge) === edge);
  return representable && isUsableBox(moved, scene.cellSize) && preservesGap ? moved : box;
}

export const PRIORITY_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['upper-right', 'lower-left'],
  gridOrigin: [-5, -5],
  cellSize: 4,
  obstacleBoxes: [[0, 1, 1, 2]],
  labels: [
    {anchor: [0, -3], size: [2, 4], priority: 1},
    {anchor: [0, 0], size: [2, 2], priority: 9},
    {anchor: [4, 0], size: [2, 2], priority: 4},
    {anchor: [4, 0], size: [2, 2], priority: 4},
    {anchor: [4, 0], size: [2, 2], priority: 4},
    {anchor: [NaN, 0], size: [0, 0], priority: NaN, mask: 0}
  ]
} as const satisfies PlacementScene;

export const REFINEMENT_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['right'],
  gridOrigin: [0, -8],
  cellSize: 8,
  gap: 4,
  refinementStep: 0.25,
  obstacleBoxes: [
    [2, 1, 4, 2],
    [33, -1, 36, 1]
  ],
  labels: [
    {anchor: [0, 0], size: [4, 4], priority: 9},
    {anchor: [-3.5, -2], size: [4, 4], priority: 1},
    {anchor: [32, 0], size: [4, 4], priority: 6},
    {anchor: [63, 0], size: [4, 4], priority: 6}
  ]
} as const satisfies PlacementScene;

export const REFINEMENT_CROSSING_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['right'],
  cellSize: 16,
  gap: 0,
  refinementStep: 0.25,
  obstacleBoxes: [[1, -0.5, 2, 0.5]],
  labels: [{anchor: [0, 0], size: [1, 1], priority: 1}]
} as const satisfies PlacementScene;

export const PRIORITY_PATH_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['right'],
  cellSize: 4,
  labels: [0, 3, 6].map((coordinate, row) => ({
    anchor: [coordinate, 0] as const,
    size: [4, 2] as const,
    priority: 3 - row
  }))
} as const satisfies PlacementScene;

export const PRIORITY_CARDINALITY_SCENE = {
  ...PRIORITY_PATH_SCENE,
  labels: Array.from({length: 6}, (_, group) =>
    PRIORITY_PATH_SCENE.labels.map((label, row) => ({
      ...label,
      anchor: [20 * group + label.anchor[0], 0] as const,
      priority: row === 1 ? 9 : 1
    }))
  ).flat()
} satisfies PlacementScene;

export const BOUNDED_POSITION_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['right', 'left'],
  cellSize: 2 ** 37,
  labels: [{anchor: [2 ** 60, 0], size: [2 ** 37, 2], priority: 1}]
} as const satisfies PlacementScene;

export const OBSTACLE_PRECISION_SCENE = {
  coordinateUnits: 'map',
  candidatePositions: ['right'],
  gridOrigin: [2 ** 24, 0],
  cellSize: 8,
  labels: [{anchor: [2 ** 24, 0], size: [2.5, 2], priority: 1}],
  obstacleBoxes: [[2 ** 24 + 2, -1, 2 ** 24 + 4, 1]]
} as const satisfies PlacementScene;
