// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatLookAtCamera,
  getSplatSliceCamera,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {LabPosition, LabScene} from './lab-scene';

export type LabSize = {width: number; height: number};
export type LabOrbit = {target: LabPosition; azimuth: number; elevation: number; distance: number};

// The perspective camera requires a positive near plane. Keep all normal positive
// float32 depths so a nearby occluder is not silently clipped out of the viewshed.
const OBSERVER_NEAR = 2 ** -126;

export function getDefaultOrbit(scene: LabScene): LabOrbit {
  const {east, north, top, halfWidth} = scene.extent;
  if (scene.kind === 'worked')
    return {target: [0, 6, 0], azimuth: -Math.PI / 2, elevation: 0, distance: 6};
  return {
    target: [east, north, top * 0.26],
    azimuth: -1.03,
    elevation: 0.49,
    distance: halfWidth * 2.95
  };
}

export function getOrbitCamera(scene: LabScene, size: LabSize, orbit: LabOrbit) {
  const {azimuth, elevation, distance, target} = orbit;
  const horizontal = distance * Math.cos(elevation);
  const eye: LabPosition = [
    target[0] + horizontal * Math.cos(azimuth),
    target[1] + horizontal * Math.sin(azimuth),
    target[2] + distance * Math.sin(elevation)
  ];
  const camera = getSplatLookAtCamera({
    ...size,
    eye,
    target,
    verticalFieldOfViewDegrees: 42,
    near: scene.kind === 'worked' ? 0.05 : 1,
    far: scene.extent.halfWidth * 12
  });
  if (scene.kind === 'worked') {
    // The selected pixel centre must lie on the optical axis at both even and odd sizes.
    camera.principalPoint = [Math.floor(size.width / 2) + 0.5, Math.floor(size.height / 2) + 0.5];
  }
  return camera;
}

export function getLabMapGrid(scene: LabScene, size: LabSize): GPUSplatRasterGrid {
  const side = Math.min(size.width, size.height);
  const {east, north, halfWidth} = scene.extent;
  return {
    width: side,
    height: side,
    westEdge: east - halfWidth,
    northEdge: north + halfWidth,
    cellSize: (2 * halfWidth) / side
  };
}

/** Camera for the continuous position queries displayed on the north-up viewshed map. */
export function getLabObserverCamera(scene: LabScene, size: LabSize, observer: LabPosition) {
  return getSplatLookAtCamera({
    ...size,
    eye: observer,
    target: [observer[0], observer[1], observer[2] - 1],
    up: [0, 1, 0],
    verticalFieldOfViewDegrees: 170,
    near: OBSERVER_NEAR,
    far: 5 * scene.extent.halfWidth
  });
}

export function getLabSection(
  scene: LabScene,
  width: number,
  position: number,
  azimuthDegrees: number
) {
  const {east, north, halfWidth, top, bottom} = scene.extent;
  const radians = (azimuthDegrees * Math.PI) / 180;
  const direction = [Math.sin(radians), Math.cos(radians)] as const;
  const offset = position * halfWidth;
  const centerEast = east + offset * direction[1];
  const centerNorth = north - offset * direction[0];
  const pixelSize = (2 * halfWidth) / width;
  const start = [
    centerEast - halfWidth * direction[0],
    centerNorth - halfWidth * direction[1]
  ] as const;
  const end = [
    centerEast + halfWidth * direction[0],
    centerNorth + halfWidth * direction[1]
  ] as const;
  const camera = getSplatSliceCamera({
    origin: [...start, top],
    columnDirection: [...direction, 0],
    rowDirection: [0, 0, -1],
    pixelSize
  });
  return {camera, width, height: Math.ceil((top - bottom) / pixelSize), start, end};
}
