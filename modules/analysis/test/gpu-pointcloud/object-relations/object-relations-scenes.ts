// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RelationFixtureBox} from './object-relations-reference';

export const STACKED_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 1, 8], size: [4, 2, 4], classId: 1},
  {center: [0, -1, 8], size: [2, 2, 2], yaw: Math.PI / 4, classId: 2},
  {center: [2, -1, 8], size: [2, 2, 2], classId: 2},
  {center: [3, -1, 8], size: [2, 2, 2], classId: 2},
  {center: [0, 1.75, 8], size: [1, 1, 1], yaw: Math.PI / 4, classId: 3},
  {center: [0, -4, 8], size: [1, 1, 1], classId: 3}
];

export const DIAGONALLY_SEPARATED_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 8], size: [2, 2, 2]},
  {center: [3, -3, 8], size: [2, 2, 2], yaw: Math.PI / 4}
];

// Their projected AABBs overlap, but the two width-0.5 rectangles are one unit apart on the side axis.
export const PARALLEL_ROTATED_STRIPS: readonly RelationFixtureBox[] = [
  {center: [0, 0, 8], size: [4, 2, 0.5], yaw: Math.PI / 4},
  {center: [-Math.SQRT1_2, 0, 8 + Math.SQRT1_2], size: [4, 2, 0.5], yaw: Math.PI / 4}
];

// The positive-area crossing contains none of either rectangle's corners.
export const CROSSING_SUPPORT_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 1, 8], size: [4, 2, 1]},
  {center: [0, -1, 8], size: [4, 2, 1], yaw: Math.PI / 2}
];

export const EQUAL_ENTRY_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 6], size: [2, 2, 2]},
  {center: [0, 0, 7], size: [2, 2, 4]}
];

// The stored X equals the binary32 seed cutoff, even though the normalized X exceeds it.
export const SEED_THRESHOLD_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 5], size: [4, 2, 1], up: [0.9, -0.4, 0]},
  {center: [0, 0, 8], size: [4, 2, 1], up: [0.9, -0.4, 0]}
];

export const RANKED_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 6], size: [2, 2, 2], classId: 4, objectId: 12},
  {center: [0, 0, 2], size: [1, 1, 1], classId: 8, objectId: 6},
  {center: [3, 0, 6], size: [1, 1, 1], classId: 7, objectId: 22},
  {center: [-3, 0, 6], size: [1, 1, 1], classId: 7, objectId: 2},
  {center: [0, 0, 10], size: [1, 1, 1], classId: 0xffffffff, objectId: 1}
];

export const MIXED_UP_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 6], size: [4, 2, 2], up: [1, 0, 0]},
  {center: [2, 0, 6], size: [1, 2, 1], up: [1, 0, 0]},
  {center: [0, 6, 12], size: [2, 2, 2]},
  {center: [0, 0, 2], size: [1, 1, 1], status: 2}
];

export const MIXED_UP_CUBES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 4], size: [2, 2, 2], up: [0, 1, 0]},
  {center: [4, 0, 4], size: [2, 2, 2], up: [1, 0, 0]}
];

// The directed up vectors differ by atan(1 / 64), between half a degree and one degree.
export const NEARLY_ALIGNED_GRAVITY_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 1, 8], size: [4, 2, 4]},
  {center: [0, -1.25, 8], size: [2, 2, 2], up: [0, -1, 1 / 64]}
];

export const OPPOSITE_UP_BOXES: readonly RelationFixtureBox[] = [
  NEARLY_ALIGNED_GRAVITY_BOXES[0],
  {...NEARLY_ALIGNED_GRAVITY_BOXES[1], up: [0, 1, 0]}
];

// The long X and Z edges cross in projection, so neither vertex-to-box minimum is the answer.
export const MIXED_UP_EDGE_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 4], size: [6, 1, 1], up: [0, 1, 0]},
  {center: [0.5, 3, 4.5], size: [6, 1, 1], up: [1, 0, 0]}
];

export const MIXED_UP_INTERSECTING_BOXES: readonly RelationFixtureBox[] = [
  MIXED_UP_EDGE_BOXES[0],
  {...MIXED_UP_EDGE_BOXES[1], center: [0.5, 0, 4.5]}
];

export const DEGENERATE_SEED_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 2], size: [2, 2, 2], up: [0.5, 0, 0]},
  {center: [0, 0, 6], size: [2, 2, 2], up: [0.5, 0, 0]}
];

export const ROUNDED_DISTANCE_TIE_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 0], size: [2, 2, 2], classId: 1},
  {center: [3, 2 + 2 ** -12, 0], size: [2, 2, 2], classId: 7},
  {center: [-3, 0, 0], size: [2, 2, 2], classId: 7}
];

export const POSITIVE_THRESHOLD_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 4], size: [2, 2, 2]},
  {center: [0.25, -2.125, 4.125], size: [2, 2, 2]}
];

export const THIN_CONTAINMENT_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, -32, 0], size: [1, 2 ** -19, 1]},
  {center: [0, 0, 0], size: [2, 64, 2]}
];

export const SMALL_SEPARATED_BOXES: readonly RelationFixtureBox[] = [
  {center: [0, 0, 0], size: [2 ** -20, 2 ** -30, 2 ** -20]},
  {center: [3 * 2 ** -21, 0, 0], size: [2 ** -20, 2 ** -30, 2 ** -20]}
];
