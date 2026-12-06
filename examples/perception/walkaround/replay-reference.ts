// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_BACKGROUND_LABEL} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {type ReplayCamera} from './src/index';

const SCENE = [
  {
    label: GPU_BACKGROUND_LABEL,
    ranges: [
      [-3.7, 3.7],
      [-1.4, 1.25],
      [-1.6, 6.75]
    ]
  },
  {
    label: 0,
    ranges: [
      [-1.48, -0.62],
      [0.14, 1.25],
      [2.35, 3.16]
    ]
  },
  {
    label: 1,
    ranges: [
      [0.56, 1.31],
      [-0.24, 1.25],
      [3.12, 3.8]
    ]
  },
  {
    label: 2,
    ranges: [
      [-0.6, 0.28],
      [-0.47, 1.25],
      [4.63, 5.23]
    ]
  }
];

/** Independent six-face intersection oracle. Enumerates hits directly in float64. */
export function referenceReplayPixel(
  camera: ReplayCamera,
  column: number,
  row: number
): {label: number; depth: number} {
  const angle = camera.yaw;
  const horizontal = (column - 79.5) / 100;
  const vertical = (row - 47.5) / 100;
  const direction = [
    horizontal * Math.cos(angle) + Math.sin(angle),
    vertical,
    Math.cos(angle) - horizontal * Math.sin(angle)
  ];
  let depth = Infinity;
  let label = -1;
  for (const box of SCENE) {
    for (const [axis, planes] of box.ranges.entries()) {
      if (Math.abs(direction[axis]) < 1e-12) continue;
      for (const plane of planes) {
        const time = (plane - camera.position[axis]) / direction[axis];
        if (!(time > 0 && time < depth)) continue;
        const onFace = box.ranges.every(([lower, upper], other) => {
          if (axis === other) return true;
          const position = camera.position[other] + time * direction[other];
          return position >= lower - 1e-12 && position <= upper + 1e-12;
        });
        if (onFace) {
          depth = time;
          label = box.label;
        }
      }
    }
  }
  return {depth, label};
}

/** Expected first-frame channels after the RGBA8 texture round trip. */
export function referenceReplayRgb(column: number, row: number): readonly number[] {
  const camera = {position: [0, 0, 0], yaw: 0} as const;
  const {depth, label} = referenceReplayPixel(camera, column, row);
  const colors = [
    [0.44, 0.54, 0.66],
    [0.96, 0.36, 0.23],
    [0.2, 0.77, 0.63],
    [0.93, 0.68, 0.23]
  ];
  const horizontal = (depth * (column - 79.5)) / 100;
  const vertical = (depth * (row - 47.5)) / 100;
  const parity =
    (Math.floor(2 * horizontal) + Math.floor(2 * vertical) + Math.floor(2 * depth)) & 1;
  const shade =
    (parity ? 1 : 0.8) + 0.075 * Math.sin(23 * horizontal) * Math.sin(19 * depth + 21 * vertical);
  const floor = label === GPU_BACKGROUND_LABEL && Math.abs(vertical - 1.25) < 1e-12;
  const base = floor ? [0.27, 0.35, 0.43] : colors[label === GPU_BACKGROUND_LABEL ? 0 : label + 1];
  return base.map(component => Math.round(Math.min(1, component * shade) * 255) / 255);
}

/** Axis-aligned separation of the first-frame visible extrema. */
export function referenceVisibleCratePlinthGap(): number {
  const camera = {position: [0, 0, 0], yaw: 0} as const;
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (let row = 0; row < 96; row++) {
    for (let column = 0; column < 160; column++) {
      const {depth, label} = referenceReplayPixel(camera, column, row);
      if (label !== 0 && label !== 1) continue;
      const world = [((column - 79.5) * depth) / 100, ((row - 47.5) * depth) / 100, depth];
      for (let axis = 0; axis < 3; axis++) {
        if (label === 0) maximum[axis] = Math.max(maximum[axis], world[axis]);
        if (label === 1) minimum[axis] = Math.min(minimum[axis], world[axis]);
      }
    }
  }
  return Math.hypot(...minimum.map((value, axis) => Math.max(0, value - maximum[axis])));
}

/** First-frame fitted box separation after translating the crate left in the map. */
export function referenceFittedCratePlinthGap(crateLeftwardShift = 0): number {
  const camera = {position: [0, 0, 0], yaw: 0} as const;
  const footprintPoint = (column: number, row: number) => {
    const {depth} = referenceReplayPixel(camera, column, row);
    return [((column - 79.5) * depth) / 100, depth] as const;
  };

  // The crate's minimum-area rectangle is axis aligned. Its right and back
  // supports come from a side-face ray and a top-face ray, respectively.
  const [crateRight] = footprintPoint(55, 60);
  const [, crateBack] = footprintPoint(59, 52);

  // The plinth's minimum-area rectangle follows its long silhouette edge from
  // the far left to the near right (0.353707 m² versus 0.362185 m² axis aligned).
  // The leftmost front-face ray supplies the opposite support line.
  const [farLeftX, farLeftDepth] = footprintPoint(95, 60);
  const [nearRightX, nearRightDepth] = footprintPoint(121, 60);
  const [nearLeftX, nearLeftDepth] = footprintPoint(98, 60);
  const edgeX = nearRightX - farLeftX;
  const edgeDepth = nearRightDepth - farLeftDepth;
  const edgeLength = Math.hypot(edgeX, edgeDepth);
  const acrossX = edgeDepth / edgeLength;
  const acrossDepth = -edgeX / edgeLength;
  const width = (nearLeftX - farLeftX) * acrossX + (nearLeftDepth - farLeftDepth) * acrossDepth;
  const plinthLeft = farLeftX + width * acrossX;
  const plinthLeftDepth = farLeftDepth + width * acrossDepth;

  // The height intervals overlap. These footprint corners remain the closest
  // pair as the crate moves left.
  return Math.hypot(plinthLeft - (crateRight - crateLeftwardShift), plinthLeftDepth - crateBack);
}

/** Rotate a camera-frame point about world Y, then translate it in metres. */
export function referenceReplayPointToWorld(
  {position, yaw}: ReplayCamera,
  [x, y, z]: readonly number[]
): readonly number[] {
  return [
    position[0] + Math.cos(yaw) * x + Math.sin(yaw) * z,
    position[1] + y,
    position[2] - Math.sin(yaw) * x + Math.cos(yaw) * z
  ];
}

/** Pixel-centre bounds of all raster samples that hit one object. */
export function referenceReplayBounds(camera: ReplayCamera, label: number): readonly number[] {
  const bounds = [160, 96, -1, -1];
  for (let row = 0; row < 96; row++) {
    for (let column = 0; column < 160; column++) {
      if (referenceReplayPixel(camera, column, row).label !== label) continue;
      bounds[0] = Math.min(bounds[0], column);
      bounds[1] = Math.min(bounds[1], row);
      bounds[2] = Math.max(bounds[2], column);
      bounds[3] = Math.max(bounds[3], row);
    }
  }
  return bounds.map((coordinate, edge) => coordinate + (edge < 2 ? -0.5 : 0.5));
}
