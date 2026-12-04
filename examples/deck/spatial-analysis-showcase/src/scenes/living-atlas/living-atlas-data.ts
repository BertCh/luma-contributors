// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Viewport} from '@deck.gl/core';
import type {ViewState} from '../scene';

type Point = readonly [number, number];

// Original synthetic geometry in local units. The map uses an affine embedding near the equator.
// The operators use local coordinates for geometry and CSS pixels for label footprints.
const ORIGIN: Point = [-30, 0];
const DEGREES_PER_UNIT = 0.001;
const FLAT_VIEW = {latitude: ORIGIN[1], pitch: 0, bearing: 0} as const;

export function getLivingAtlasPosition([horizontal, vertical]: Point): [number, number] {
  return [ORIGIN[0] + horizontal * DEGREES_PER_UNIT, ORIGIN[1] + vertical * DEGREES_PER_UNIT];
}

export const LIVING_ATLAS_CAMERA_PATH = [
  {...FLAT_VIEW, longitude: ORIGIN[0], zoom: 13},
  {...FLAT_VIEW, longitude: ORIGIN[0], zoom: 15},
  {...FLAT_VIEW, longitude: ORIGIN[0] - 0.016, zoom: 13},
  {...FLAT_VIEW, longitude: ORIGIN[0], zoom: 13}
] as const satisfies readonly ViewState[];

export const LIVING_ATLAS_LABELS = [
  {id: 407, name: 'Market', anchor: [3, 0], priority: 10},
  {id: 103, name: 'Quay', anchor: [0, 0], priority: 10},
  {id: 811, name: 'Marina', anchor: [24, 4], priority: 5},
  {id: 251, name: 'Depot', anchor: [-26, -4], priority: 5}
] as const;

function rectangle(left: number, bottom: number, right: number, top: number): readonly Point[] {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top]
  ];
}

export const LIVING_ATLAS_BUILDINGS = [
  {id: 82, ring: rectangle(-24, -9, -20, -6)},
  {id: 34, ring: rectangle(-17, 5, -13, 8)},
  {id: 61, ring: rectangle(-7, -7, -2, -4)},
  {id: 47, ring: rectangle(1, 4, 7, 8)},
  {id: 25, ring: rectangle(12, -5, 17, -2)},
  {id: 96, ring: rectangle(19, 8, 23, 11)}
] as const;

export const LIVING_ATLAS_FLOW_NODES: readonly Point[] = [
  [-26, -4],
  [-25, -2],
  [-24, 1],
  [24, 4],
  [25, 6],
  [26, 9]
];

export const LIVING_ATLAS_ROUTES = [
  {id: 203, source: 0, destination: 3},
  {id: 112, source: 1, destination: 4},
  {id: 305, source: 2, destination: 5}
] as const;

export const LIVING_ATLAS_LABEL_WIDTH = 68;
export const LIVING_ATLAS_LABEL_HEIGHT = 24;
export const LIVING_ATLAS_LABEL_GAP = 6;
export const LIVING_ATLAS_OVERVIEW_COUNT = 3;
const SCREEN_SUBPIXELS = 16;
const SCREEN_SUBPIXEL = 1 / SCREEN_SUBPIXELS;

/** The label graph has one obstacle slot per label. Park unused slots above the viewport. */
export function createLivingAtlasObstacleBoxes(): Float32Array<ArrayBuffer> {
  const boxes = new Float32Array(LIVING_ATLAS_LABELS.length * 4);
  for (const row of LIVING_ATLAS_LABELS.keys()) boxes.set([0, -2, 1, -1], row * 4);
  return boxes;
}

export type LivingAtlasFrame = {
  anchors: Float32Array<ArrayBuffer>;
  mask: Uint32Array<ArrayBuffer>;
  obstacleBoxes: Float32Array<ArrayBuffer>;
  targetFeatureCount: typeof LIVING_ATLAS_OVERVIEW_COUNT | typeof LIVING_ATLAS_BUILDINGS.length;
};

/** Project stable slots and block the portions of candidate boxes outside the viewport. */
export function getLivingAtlasFrame(
  viewport: Pick<Viewport, 'project' | 'width' | 'height' | 'zoom'>
): LivingAtlasFrame {
  const anchors = new Float32Array(LIVING_ATLAS_LABELS.length * 2);
  const mask = new Uint32Array(LIVING_ATLAS_LABELS.length);
  const obstacleBoxes = createLivingAtlasObstacleBoxes();
  const horizontalReach = LIVING_ATLAS_LABEL_WIDTH + LIVING_ATLAS_LABEL_GAP;
  const verticalMargin = LIVING_ATLAS_LABEL_HEIGHT / 2;
  for (const [row, {anchor}] of LIVING_ATLAS_LABELS.entries()) {
    const projected = viewport.project(getLivingAtlasPosition(anchor), {
      topLeft: true
    });
    // The fixed fractional grid keeps integer-sized footprint offsets exact in float32.
    const horizontal = Math.round(projected[0] * SCREEN_SUBPIXELS) / SCREEN_SUBPIXELS;
    const vertical = Math.round(projected[1] * SCREEN_SUBPIXELS) / SCREEN_SUBPIXELS;
    const leftEdge = horizontal - horizontalReach;
    const rightEdge = horizontal + horizontalReach;
    const leftFits = leftEdge >= 0 && horizontal - LIVING_ATLAS_LABEL_GAP <= viewport.width;
    const rightFits = horizontal + LIVING_ATLAS_LABEL_GAP >= 0 && rightEdge <= viewport.width;
    const heightFits = vertical >= verticalMargin && vertical <= viewport.height - verticalMargin;
    if (!heightFits || (!leftFits && !rightFits)) continue;
    anchors.set([horizontal, vertical], row * 2);
    mask[row] = 1;

    if (!leftFits || !rightFits) {
      // All candidate edges lie on the same grid. This subpixel overlaps the blocked box
      // strictly outside the usable columns, where no in-bounds candidate can overlap it.
      const obstacleLeft = leftFits ? rightEdge - SCREEN_SUBPIXEL : leftEdge;
      obstacleBoxes.set(
        [obstacleLeft, vertical - 1, obstacleLeft + SCREEN_SUBPIXEL, vertical + 1],
        row * 4
      );
    }
  }
  return {
    anchors,
    mask,
    obstacleBoxes,
    targetFeatureCount:
      viewport.zoom < 14 ? LIVING_ATLAS_OVERVIEW_COUNT : LIVING_ATLAS_BUILDINGS.length
  };
}

/** Compare effective graph inputs. Masked anchors are stored as zero by getLivingAtlasFrame. */
export function isSameLivingAtlasFrame(
  first: LivingAtlasFrame | undefined,
  second: LivingAtlasFrame
): boolean {
  return (
    first !== undefined &&
    first.targetFeatureCount === second.targetFeatureCount &&
    first.mask.every((value, index) => value === second.mask[index]) &&
    first.anchors.every((value, index) => value === second.anchors[index]) &&
    first.obstacleBoxes.every((value, index) => value === second.obstacleBoxes[index])
  );
}
