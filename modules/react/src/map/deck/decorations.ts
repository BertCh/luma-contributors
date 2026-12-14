// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {PathLayer, TextLayer} from '@deck.gl/layers';
import {
  getTransform,
  MAX_LATITUDE,
  type Coordinate,
  type MapCamera,
  type MapSize
} from '../projection';
import type {Basemap, MapContext} from '../render';
import {parseMapColor} from './attributes';
import {toDeckPosition} from './camera';
import {MAP_COLORS, PAINT_PARAMETERS} from './layers';

type MapLabel = {text: string; position: Coordinate};

function buildTextLayer(id: string, data: MapLabel[], basemap: Basemap, grid: boolean) {
  const [, , , color, halo] = MAP_COLORS[basemap];
  return new TextLayer<MapLabel>({
    id,
    data,
    parameters: PAINT_PARAMETERS,
    getPosition: ({position}) => position,
    getText: ({text}) => text,
    getColor: parseMapColor(color),
    fontFamily: 'system-ui, sans-serif',
    fontSettings: {sdf: !grid},
    fontWeight: 550,
    outlineColor: parseMapColor(halo),
    outlineWidth: grid ? 0 : 0.2,
    getSize: grid ? 10 : 11,
    getTextAnchor: grid ? 'start' : 'middle',
    getAlignmentBaseline: 'center',
    characterSet: 'auto'
  });
}

export function buildGridLayers(view: MapCamera, size: MapSize, basemap: Basemap): Layer[] {
  const {left, top, scale, screen, world} = getTransform(view, size);
  const [west, north] = world([0, 0]);
  const [east, south] = world([size.width, size.height]);
  const minimum = (80 * 360) / scale;
  const magnitude = 10 ** Math.floor(Math.log10(minimum));
  const step = Math.min(
    90,
    (minimum <= magnitude ? 1 : minimum <= 2 * magnitude ? 2 : minimum <= 5 * magnitude ? 5 : 10) *
      magnitude
  );
  const gridLeft = Math.max(0, left);
  const gridTop = Math.max(0, top);
  const gridRight = Math.min(size.width, left + scale);
  const gridBottom = Math.min(size.height, top + scale);
  const paths: Coordinate[][] = [];
  const labels: MapLabel[] = [];
  const position = (point: Coordinate) => toDeckPosition(world(point));
  function tickLabel(value: number, point: Coordinate) {
    labels.push({text: `${Number(value.toFixed(8))}°`, position: position(point)});
  }
  for (
    let tick = Math.ceil(Math.max(west, -180) / step);
    tick * step <= Math.min(east, 180);
    tick++
  ) {
    const longitude = tick * step;
    const [horizontal] = screen([longitude, 0]);
    paths.push([position([horizontal, gridTop]), position([horizontal, gridBottom])]);
    tickLabel(longitude, [horizontal + 3, Math.min(gridBottom - 8, size.height - 32)]);
  }
  for (
    let tick = Math.ceil(Math.max(south, -MAX_LATITUDE) / step);
    tick * step <= Math.min(north, MAX_LATITUDE);
    tick++
  ) {
    const latitude = tick * step;
    const vertical = screen([0, latitude])[1];
    paths.push([position([gridLeft, vertical]), position([gridRight, vertical])]);
    tickLabel(latitude, [gridLeft + 4, vertical - 6]);
  }
  return [
    new PathLayer<Coordinate[]>({
      id: 'workspace-graticule',
      data: paths,
      parameters: PAINT_PARAMETERS,
      positionFormat: 'XY',
      getPath: path => path,
      getColor: parseMapColor(MAP_COLORS[basemap][3] + '55'),
      getWidth: 0.7,
      widthUnits: 'pixels'
    }),
    buildTextLayer('workspace-grid-labels', labels, basemap, true)
  ];
}

export function buildPlaceLabels(
  context: MapContext | undefined,
  view: MapCamera,
  size: MapSize,
  basemap: Basemap
) {
  if (basemap === 'None' || !context?.labels?.length) return [];
  const {screen} = getTransform(view, size);
  const occupied = new Map<string, Coordinate[]>();
  const data: MapLabel[] = [];
  for (const place of context.labels) {
    if (view.zoom < (place.minimumZoom ?? 0)) continue;
    const position = screen(place.point);
    const [left, top] = position;
    if (left < -75 || top < -19 || left > size.width + 75 || top > size.height + 19) continue;
    const column = Math.floor(left / 75);
    const row = Math.floor(top / 19);
    let overlaps = false;
    for (let horizontal = column - 1; horizontal <= column + 1 && !overlaps; horizontal++) {
      for (let vertical = row - 1; vertical <= row + 1 && !overlaps; vertical++) {
        overlaps = Boolean(
          occupied
            .get(`${horizontal},${vertical}`)
            ?.some(
              ([otherLeft, otherTop]) =>
                Math.abs(otherLeft - left) < 75 && Math.abs(otherTop - top) < 19
            )
        );
      }
    }
    if (overlaps) continue;
    const key = `${column},${row}`;
    const cell = occupied.get(key) ?? [];
    cell.push(position);
    occupied.set(key, cell);
    data.push({text: place.name, position: toDeckPosition(place.point)});
  }
  return data.length ? [buildTextLayer('workspace-place-labels', data, basemap, false)] : [];
}
