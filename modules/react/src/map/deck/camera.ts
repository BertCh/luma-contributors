// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {OrthographicView, OrthographicViewport} from '@deck.gl/core';
import {project, unproject, type Coordinate, type MapCamera, type MapSize} from '../projection';

const WORLD_WIDTH = 256;

export function toDeckPosition(position: readonly number[]): Coordinate {
  const [horizontal, vertical] = project(position);
  return [horizontal * WORLD_WIDTH, vertical * WORLD_WIDTH];
}

export function toDeckCamera(camera: MapCamera) {
  return {target: toDeckPosition([camera.longitude, camera.latitude]), zoom: camera.zoom};
}

export function fromDeckCamera({target, zoom}: ReturnType<typeof toDeckCamera>): MapCamera {
  const [longitude, latitude] = unproject([target[0] / WORLD_WIDTH, target[1] / WORLD_WIDTH]);
  return {longitude, latitude, zoom};
}

export function getDeckProjection(camera: MapCamera, size: MapSize) {
  const viewport = new OrthographicViewport({...size, ...toDeckCamera(camera)});
  return {
    screen(position: readonly number[]): Coordinate {
      const [horizontal, vertical] = viewport.project(toDeckPosition(position));
      return [horizontal, vertical];
    },
    world(point: Coordinate): Coordinate {
      const [horizontal, vertical] = viewport.unproject(point);
      return unproject([horizontal / WORLD_WIDTH, vertical / WORLD_WIDTH]);
    }
  };
}

export const PRIMARY_VIEW = 'workspace-primary';
export const COMPARISON_VIEW = 'workspace-comparison';

/** Both clips are translated windows onto the same CSS-pixel projection. */
export function getDeckViews(size: MapSize, split?: number) {
  const divider =
    split === undefined ? size.width : Math.round(size.width * Math.max(0, Math.min(1, split)));
  const clips = [
    {id: PRIMARY_VIEW, left: 0, right: divider},
    {id: COMPARISON_VIEW, left: divider, right: size.width}
  ].filter(({left, right}) => right > left);
  return {
    views: clips.map(
      ({id, left, right}) => new OrthographicView({id, x: left, width: right - left})
    ),
    viewState(camera: MapCamera) {
      const {target, zoom} = toDeckCamera(camera);
      return Object.fromEntries(
        clips.map(({id, left, right}) => [
          id,
          {
            zoom,
            target: [
              target[0] + ((left + right - size.width) / 2) * 2 ** -zoom,
              target[1]
            ] as Coordinate
          }
        ])
      );
    }
  };
}
