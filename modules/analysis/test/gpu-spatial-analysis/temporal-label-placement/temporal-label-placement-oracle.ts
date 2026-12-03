// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_POINT_LABEL_POSITIONS,
  type GPUPointLabelPosition
} from '../../../src/gpu-spatial-analysis/label-placement/index';
import {
  getGPUTemporalLabelPlacementParameterValues,
  type GPUTemporalLabelPlacementParameters
} from '../../../src/gpu-spatial-analysis/temporal-label-placement/index';
import {
  getReferenceCandidates,
  isUsableBox,
  isUsableLabel,
  MISSING_POSITION,
  overlaps,
  placeLabelsOnCPU,
  type Box,
  type PlacementScene,
  type Point
} from '../label-placement/label-placement-oracle';

export type TemporalLabel = {
  anchor: Point;
  size: Point;
  tier: number;
  mask?: number;
  visibilityFraction?: number;
};

export type TemporalScene = GPUTemporalLabelPlacementParameters & {
  labels: readonly TemporalLabel[];
  candidatePositions: readonly GPUPointLabelPosition[];
  obstacleBoxes?: readonly Box[];
};

export type LabelHistory = {
  position: number;
  admitted: boolean;
  opacity: number;
  visible: boolean;
};

type Candidate = {position: number; box: Box};

export function createEmptyHistory(count: number): LabelHistory[] {
  return Array.from({length: count}, () => ({
    position: MISSING_POSITION,
    admitted: false,
    opacity: 0,
    visible: false
  }));
}

/** Encode once with the same column formats used by the GPU fixture. */
export function getTemporalEncodedColumns(scene: TemporalScene) {
  return {
    anchors: new Float32Array(scene.labels.flatMap(label => label.anchor)),
    sizes: new Float32Array(scene.labels.flatMap(label => label.size)),
    tiers: new Uint32Array(scene.labels.map(label => label.tier)),
    mask: new Uint32Array(scene.labels.map(label => label.mask ?? 1)),
    visibility: new Float32Array(scene.labels.map(label => label.visibilityFraction ?? 1)),
    obstacles: new Float32Array(scene.obstacleBoxes?.flat() ?? [])
  };
}

/**
 * Exhaustive CPU oracle for small, drawable scenes with exactly representable geometry and
 * enough iteration/cell capacity. Uses ordered scans over accepted boxes and arrays of eligible
 * slots, without GPU cells, packed solver states, or sort keys.
 */
export function placeTemporalLabelsOnCPU(
  scene: TemporalScene,
  previous: readonly LabelHistory[]
): {
  history: LabelHistory[];
  draw: (Candidate | undefined)[];
  appearanceCount: number;
  disappearanceCount: number;
  unresolvedCount: number;
  invalidCount: number;
  validity: number;
} {
  const columns = getTemporalEncodedColumns(scene);
  const [
    originX,
    originY,
    cellSize,
    gap,
    ,
    increase,
    decrease,
    showThreshold,
    hideThreshold,
    appearanceBudget,
    departureBudget
  ] = getGPUTemporalLabelPlacementParameterValues(scene);
  const rows = scene.labels.map((_, row) => row);
  const obstacles: Box[] = (scene.obstacleBoxes ?? []).map((_, index) => {
    const word = index * 4;
    return [
      columns.obstacles[word],
      columns.obstacles[word + 1],
      columns.obstacles[word + 2],
      columns.obstacles[word + 3]
    ];
  });
  const invalidRows = rows.map(row => {
    const fraction = columns.visibility[row];
    return (
      columns.mask[row] !== 0 &&
      (columns.tiers[row] > 255 || !Number.isFinite(fraction) || fraction < 0 || fraction > 1)
    );
  });
  const visible = rows.map(
    row =>
      columns.mask[row] !== 0 &&
      !invalidRows[row] &&
      columns.visibility[row] >= (previous[row].visible ? hideThreshold : showThreshold)
  );
  const tierOrder = (first: number, second: number) => columns.tiers[second] - columns.tiers[first];
  const incumbentOrder = (first: number, second: number) =>
    Number(previous[second].admitted) - Number(previous[first].admitted);
  const freshScene: PlacementScene = {
    cellSize,
    gap,
    gridOrigin: [originX, originY],
    obstacleBoxes: obstacles,
    candidatePositions: scene.candidatePositions,
    coordinateUnits: 'screen',
    labels: rows.map(row => ({
      anchor: [columns.anchors[row * 2], columns.anchors[row * 2 + 1]],
      size: [columns.sizes[row * 2], columns.sizes[row * 2 + 1]],
      priority: 2 * columns.tiers[row] + Number(previous[row].admitted),
      mask: Number(visible[row])
    }))
  };
  const fresh = placeLabelsOnCPU(freshScene);
  const invalidCount = fresh.invalidCount + invalidRows.filter(Boolean).length;
  if (obstacles.some(box => !isUsableBox(box, cellSize))) {
    return {
      history: [...previous],
      draw: rows.map(() => undefined),
      appearanceCount: 0,
      disappearanceCount: 0,
      unresolvedCount: rows.length,
      invalidCount,
      validity: 0
    };
  }
  const footprints = rows.map(row => {
    const label = freshScene.labels[row];
    if (!isUsableLabel(freshScene, label)) return [];
    return getReferenceCandidates(freshScene, label).flatMap((box, slot) =>
      isUsableBox(box, cellSize)
        ? [{position: GPU_POINT_LABEL_POSITIONS.indexOf(scene.candidatePositions[slot]), box}]
        : []
    );
  });
  const historical = footprints.map((candidates, row) =>
    candidates.find(candidate => candidate.position === previous[row].position)
  );
  const options = footprints.map((candidates, row) => {
    const knownFresh = candidates.find(
      candidate => candidate.position === fresh.chosenPositions[row]
    );
    return [...(previous[row].admitted ? [historical[row]] : []), knownFresh, ...candidates].filter(
      (candidate): candidate is Candidate =>
        Boolean(candidate && !obstacles.some(box => overlaps(box, candidate.box)))
    );
  });
  const priorityOrder = rows
    .slice()
    .sort(
      (first, second) => tierOrder(first, second) || incumbentOrder(first, second) || first - second
    );
  function place(order: readonly number[], allowed?: ReadonlySet<number>) {
    const layout: (Candidate | undefined)[] = rows.map(() => undefined);
    for (const row of order) {
      if (allowed && !previous[row].admitted && !allowed.has(row)) continue;
      layout[row] = options[row].find(
        candidate => !layout.some(other => other && overlaps(other.box, candidate.box))
      );
    }
    return layout;
  }

  const preferred = place(priorityOrder);
  const preferredAppearances = priorityOrder.filter(
    row => preferred[row] && !previous[row].admitted
  );
  const shortlisted =
    preferredAppearances.length > appearanceBudget
      ? place(priorityOrder, new Set(preferredAppearances.slice(0, appearanceBudget)))
      : preferred;
  const protecting =
    rows.filter(row => previous[row].admitted && !shortlisted[row]).length > departureBudget;
  const effective = protecting
    ? place(
        rows
          .slice()
          .sort(
            (first, second) =>
              incumbentOrder(first, second) || tierOrder(first, second) || first - second
          )
      )
    : shortlisted;
  const appearances = priorityOrder.filter(row => effective[row] && !previous[row].admitted);
  const departures = rows
    .filter(
      row => previous[row].admitted && (!options[row].length || (!protecting && !effective[row]))
    )
    .sort((first, second) => tierOrder(second, first) || first - second);
  const admittedRows = new Set(appearances.slice(0, appearanceBudget));
  const releasedRows = new Set(departures.slice(0, departureBudget));
  const deferred = rows.filter(row =>
    previous[row].admitted
      ? !releasedRows.has(row) && (!effective[row] || (protecting && !preferred[row]))
      : (preferred[row] || effective[row]) && !admittedRows.has(row)
  );
  const quantize = (step: number) => Math.floor(step * 2 ** 24) / 2 ** 24;
  const history = rows.map(row => {
    const admitted = previous[row].admitted ? !releasedRows.has(row) : admittedRows.has(row);
    const opacity = admitted
      ? Math.min(1, previous[row].opacity + quantize(increase))
      : Math.max(0, previous[row].opacity - quantize(decrease));
    const position =
      admitted || opacity > 0
        ? ((admitted ? effective[row]?.position : undefined) ?? previous[row].position)
        : MISSING_POSITION;
    return {admitted, opacity, position, visible: visible[row]};
  });
  const draw = rows.map(row =>
    history[row].admitted && history[row].opacity > 0 ? effective[row] : undefined
  );
  for (const row of rows) {
    const ghost = historical[row];
    if (draw[row] || !ghost || history[row].opacity === 0) continue;
    if (
      obstacles.some(box => overlaps(box, ghost.box)) ||
      draw.some(candidate => candidate && overlaps(candidate.box, ghost.box))
    )
      continue;
    draw[row] = ghost;
  }
  return {
    history,
    draw,
    appearanceCount: admittedRows.size,
    disappearanceCount: releasedRows.size,
    unresolvedCount: deferred.length,
    invalidCount,
    validity: 1
  };
}

export const MOVING_LABEL_SCENE: TemporalScene = {
  cellSize: 4,
  gridOrigin: [-8, -8],
  candidatePositions: ['right', 'left'],
  opacityIncrease: 0.5,
  labels: [
    {anchor: [-2, 0], size: [4, 2], tier: 1, mask: 0},
    {anchor: [0, 0], size: [4, 2], tier: 1},
    {anchor: [0, 0], size: [4, 2], tier: 1}
  ]
};
