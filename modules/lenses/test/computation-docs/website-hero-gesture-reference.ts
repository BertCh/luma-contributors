// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VertexDragState} from '../../../../website/src/gpu/runs/entries/geometry-processing/shared/pointer-support';

// A 200 × 100 CSS pixel hero. From (50, 45), Right and Up each travel 5% of one axis,
// reaching (60, 40). The GPU fixture computes 3 × horizontal + 2 × vertical + offset + regions.
export const HERO_REFERENCE = {
  rest: {
    position: [0.25, 0.45],
    pixelsAtDoubleDensity: [100, 90],
    horizontal: 25,
    vertical: 45,
    readout: 'position 25,45',
    value: 176
  },
  steered: {
    position: [0.3, 0.4],
    pixelsAtDoubleDensity: [120, 80],
    horizontal: 30,
    vertical: 40,
    readout: 'position 30,40',
    value: 181,
    valueWithOffsetTwelve: 188
  },
  endStop: {
    position: [0.8, 0.4],
    horizontal: 80,
    vertical: 40,
    readout: 'position 80,40 · 2 regions',
    settledValue: 327
  }
} as const;

// The drag ends 3/16 units from vertex 0 and 1/16 unit from vertex 1. The 0.45 hold
// radius keeps vertex 0, while the poster's vertex 3 is outside that radius.
export const VERTEX_DRAG_REFERENCE = {
  base: [0.25, 0.25],
  target: [0.4375, 0.25],
  shell: [0.4375, 0.25, 0.5, 0.25, 0.5, 0.75, 0.25, 0.75],
  firstTwoHorizontalPositions: [0.4375, 0.5]
} as const;

export function createVertexDragFixture(): VertexDragState {
  const positions = Float32Array.of(0.25, 0.25, 0.5, 0.25, 0.5, 0.75, 0.25, 0.75);
  return {
    drag: null,
    hero: {feature: 0, vertex: 3},
    set: {
      count: 1,
      positions,
      basePositions: positions.slice(),
      closeRings: false,
      outlineOffsets: Uint32Array.of(0, 4),
      fillOffsets: Uint32Array.of(0, 4),
      triangleOffsets: Uint32Array.of(0, 2),
      featureOffsets: Uint32Array.of(0, 1),
      polygonOffsets: Uint32Array.of(0, 1),
      ringOffsets: Uint32Array.of(0, 4),
      centers: Float32Array.of(0.375, 0.5),
      fillVertices: positions.slice(),
      fillIndices: Uint32Array.of(0, 1, 2, 0, 2, 3),
      fillOwners: Uint32Array.of(0, 0),
      fillTriangleCount: 2,
      outline: Float32Array.from([
        0.25, 0.25, 0.5, 0.25, 0.5, 0.25, 0.5, 0.75,
        0.5, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.25
      ]),
      outlineCount: 4
    }
  };
}
