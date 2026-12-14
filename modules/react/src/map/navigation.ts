// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Bounds, type MapCamera, type MapSize, MAX_LATITUDE, getTransform} from './projection';

export type CameraGesture = symbol | {source: 'wheel' | 'keys'; time: number};
export type CameraHistory = {
  camera: MapCamera | null;
  past: readonly MapCamera[];
  future: readonly MapCamera[];
  gesture?: CameraGesture;
};

export const INITIAL_HISTORY: CameraHistory = {camera: null, past: [], future: []};
const HISTORY_LIMIT = 50;

export function getVisibleBounds(camera: MapCamera, size: MapSize): Bounds {
  const {world} = getTransform(camera, size);
  const [west, north] = world([0, 0]);
  const [east, south] = world([size.width, size.height]);
  return [
    Math.max(-180, west),
    Math.max(-MAX_LATITUDE, south),
    Math.min(180, east),
    Math.min(MAX_LATITUDE, north)
  ];
}

export function isCameraValid({longitude, latitude, zoom}: MapCamera) {
  return (
    Number.isFinite(longitude) &&
    Math.abs(longitude) <= 180 &&
    Number.isFinite(latitude) &&
    Math.abs(latitude) <= MAX_LATITUDE &&
    Number.isFinite(zoom) &&
    zoom >= -2 &&
    zoom <= 22
  );
}

export function parseDestination(text: string, zoom: number): MapCamera | null {
  const parts = text.trim().split(/\s*,\s*|\s+/);
  if (
    parts.length < 2 ||
    parts.length > 3 ||
    !parts.every(part => /^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(part))
  )
    return null;
  const [longitude, latitude, level = Math.max(zoom, 9)] = parts.map(Number);
  const camera = {longitude, latitude, zoom: level};
  return isCameraValid(camera) ? camera : null;
}

export function sameCamera(first: MapCamera, second: MapCamera) {
  return (
    first.longitude === second.longitude &&
    first.latitude === second.latitude &&
    first.zoom === second.zoom
  );
}

// A drag (including switching to a pinch) has one token. Wheel and keyboard bursts
// have no reliable end event, so close a group after a pause or change of source.
function continuesGesture(previous?: CameraGesture, next?: CameraGesture) {
  if (!previous || !next) return false;
  if (typeof previous === 'symbol' || typeof next === 'symbol') return previous === next;
  return (
    previous.source === next.source && next.time >= previous.time && next.time - previous.time < 320
  );
}

export function moveCamera(
  history: CameraHistory,
  fitted: MapCamera,
  update: MapCamera | null | ((camera: MapCamera) => MapCamera),
  gesture?: CameraGesture
): CameraHistory {
  const current = history.camera ?? fitted;
  const camera = typeof update === 'function' ? update(current) : update;
  if (sameCamera(current, camera ?? fitted)) {
    // Home and drawing can switch between a responsive fit and fixed coordinates.
    return {
      ...history,
      camera,
      gesture: continuesGesture(history.gesture, gesture) ? gesture : undefined
    };
  }
  const past = continuesGesture(history.gesture, gesture)
    ? history.past
    : [...history.past.slice(1 - HISTORY_LIMIT), current];
  return {past, camera, future: [], gesture};
}

export function revisitCamera(
  history: CameraHistory,
  fitted: MapCamera,
  direction: 'past' | 'future'
): CameraHistory {
  const camera = history[direction].at(-1);
  if (!camera) return history;
  const other = direction === 'past' ? 'future' : 'past';
  return {
    ...history,
    camera,
    gesture: undefined,
    [direction]: history[direction].slice(0, -1),
    [other]: [...history[other], history.camera ?? fitted]
  };
}
