// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {coordEach} from '@turf/meta';
import type {MapFeature} from './features';
import type {MapStyle} from './layers';
import {
  project,
  getTransform,
  MAX_LATITUDE,
  type Coordinate,
  type MapCamera,
  type MapSize,
  getGeometryKind
} from './projection';

export type Basemap = 'Light' | 'Dark' | 'Paper' | 'None';
/** Keep feature objects immutable and publish a new context after editing a reused array. */
export type MapContext = {
  land?: readonly MapFeature[];
  water?: readonly MapFeature[];
  borders?: readonly MapFeature[];
  labels?: readonly {name: string; point: Coordinate; minimumZoom?: number}[];
  credit?: string;
};
export type MapOverlay = {
  id: string;
  /** Keep feature objects immutable. Publish a new overlay object after editing a reused array. */
  features: readonly MapFeature[];
  style: MapStyle;
  fills: readonly string[];
  included?: ReadonlySet<number>;
  comparison?: readonly string[];
};
export type RenderMapProps = {
  layers: readonly MapOverlay[];
  context?: MapContext;
  camera: MapCamera;
  size: MapSize;
  basemap: Basemap;
  showLabels: boolean;
  showGrid: boolean;
  split?: number;
};
const THEMES = {
  Light: ['#dbeaf2', '#f4f4ef', '#c6cfd3', '#596b7b', '#ffffff'],
  Dark: ['#121d2e', '#233249', '#42526b', '#d1daea', '#172234'],
  Paper: ['#e8e7e2', '#fffdf5', '#cfccbd', '#756b5f', '#fffdf5'],
  None: ['#ffffff', '#ffffff', '#ffffff', '#848b95', '#ffffff']
};

export function getMapHalo(basemap: Basemap) {
  return THEMES[basemap][4];
}

type ProjectedBounds = {west: number; east: number; north: number; south: number};
type IndexedRow = {index: number; bounds: ProjectedBounds};
type BoundsNode = ProjectedBounds & ({rows: IndexedRow[]} | {children: [BoundsNode, BoundsNode]});
type ProjectedCollection = {
  snapshot: readonly MapFeature[];
  root: BoundsNode;
  allRows: number[];
  publications: WeakSet<MapContext | MapOverlay>;
};
const featureBounds = new WeakMap<MapFeature, ProjectedBounds>();
const collectionBounds = new WeakMap<readonly MapFeature[], ProjectedCollection>();
const shapeCache = new WeakMap<MapFeature, ReturnType<typeof buildShape>>();

function emptyBounds(): ProjectedBounds {
  return {west: Infinity, east: -Infinity, north: Infinity, south: -Infinity};
}

function getProjectedBounds(feature: MapFeature) {
  const cached = featureBounds.get(feature);
  if (cached) return cached;
  const bounds = emptyBounds();
  coordEach(feature, position => {
    const [horizontal, vertical] = project(position);
    bounds.west = Math.min(bounds.west, horizontal);
    bounds.east = Math.max(bounds.east, horizontal);
    bounds.north = Math.min(bounds.north, vertical);
    bounds.south = Math.max(bounds.south, vertical);
  });
  featureBounds.set(feature, bounds);
  return bounds;
}

function buildBoundsNode(rows: IndexedRow[]): BoundsNode {
  const bounds = emptyBounds();
  for (const {bounds: row} of rows) {
    bounds.west = Math.min(bounds.west, row.west);
    bounds.east = Math.max(bounds.east, row.east);
    bounds.north = Math.min(bounds.north, row.north);
    bounds.south = Math.max(bounds.south, row.south);
  }
  if (rows.length <= 16) return {...bounds, rows};
  const horizontal = bounds.east - bounds.west >= bounds.south - bounds.north;
  rows.sort(({bounds: first}, {bounds: second}) =>
    horizontal
      ? first.west + first.east - second.west - second.east
      : first.north + first.south - second.north - second.south
  );
  const middle = Math.floor(rows.length / 2);
  return {
    ...bounds,
    children: [buildBoundsNode(rows.slice(0, middle)), buildBoundsNode(rows.slice(middle))]
  };
}

function intersectsBounds(first: ProjectedBounds, second: ProjectedBounds) {
  return (
    first.east >= second.west &&
    first.west <= second.east &&
    first.south >= second.north &&
    first.north <= second.south
  );
}

function getCollectionIndex(features: readonly MapFeature[], publication: MapContext | MapOverlay) {
  let collection = collectionBounds.get(features);
  // Check reused arrays when published. Camera and pointer updates can use the same
  // index without visiting every feature.
  if (
    !collection ||
    collection.snapshot.length !== features.length ||
    (!collection.publications.has(publication) &&
      collection.snapshot.some((feature, index) => feature !== features[index]))
  ) {
    const rows: IndexedRow[] = [];
    features.forEach((feature, index) => {
      const bounds = getProjectedBounds(feature);
      if (bounds.west <= bounds.east && bounds.north <= bounds.south) rows.push({index, bounds});
    });
    collection = {
      snapshot: [...features],
      allRows: rows.map(row => row.index),
      root: buildBoundsNode(rows),
      publications: new WeakSet()
    };
    collectionBounds.set(features, collection);
  }
  collection.publications.add(publication);
  return collection;
}

function queryRows({root, allRows}: ProjectedCollection, extent: ProjectedBounds) {
  if (
    root.west >= extent.west &&
    root.east <= extent.east &&
    root.north >= extent.north &&
    root.south <= extent.south
  )
    return allRows;
  const matches: number[] = [];
  function visit(node: BoundsNode) {
    if (!intersectsBounds(node, extent)) return;
    if ('rows' in node) {
      for (const {index, bounds} of node.rows) {
        if (intersectsBounds(bounds, extent)) matches.push(index);
      }
    } else {
      for (const child of node.children) visit(child);
    }
  }
  visit(root);
  return matches.sort((first, second) => first - second);
}

function buildShape({geometry}: MapFeature) {
  if (geometry.type === 'Point') return {points: [project(geometry.coordinates)]};
  if (geometry.type === 'MultiPoint') return {points: geometry.coordinates.map(project)};
  const path = new Path2D();
  function line(coordinates: number[][]) {
    coordinates.forEach((point, index) => {
      if (index) path.lineTo(...project(point));
      else path.moveTo(...project(point));
    });
    if (geometry.type.endsWith('Polygon')) path.closePath();
  }
  switch (geometry.type) {
    case 'LineString':
      line(geometry.coordinates);
      break;
    case 'Polygon':
    case 'MultiLineString':
      geometry.coordinates.forEach(line);
      break;
    case 'MultiPolygon':
      for (const polygon of geometry.coordinates) polygon.forEach(line);
      break;
  }
  return {path};
}
function shape(feature: MapFeature) {
  const existing = shapeCache.get(feature);
  if (existing) return existing;
  const created = buildShape(feature);
  shapeCache.set(feature, created);
  return created;
}

function drawFeature(
  context: CanvasRenderingContext2D,
  feature: MapFeature,
  scale: number,
  fill: string,
  stroke: string,
  size: number,
  width: number
) {
  const geometry = shape(feature);
  context.lineWidth = width / scale;
  if (fill) context.fillStyle = fill;
  context.strokeStyle = stroke;
  if (geometry.points) {
    for (const point of geometry.points) {
      context.beginPath();
      context.arc(...point, size / scale, 0, 2 * Math.PI);
      if (fill) context.fill();
      if (width) context.stroke();
    }
  } else {
    if (fill) context.fill(geometry.path, 'evenodd');
    if (width) context.stroke(geometry.path);
  }
}

export function renderMap(canvas: HTMLCanvasElement, props: RenderMapProps) {
  const {layers, context: base, camera, size, basemap, split, showLabels, showGrid} = props;
  const {width, height} = size;
  const {left, top, scale, screen, world} = getTransform(camera, size);
  const canvasContext = canvas.getContext('2d');
  if (!canvasContext || canvasContext.isContextLost?.()) return;
  const context = canvasContext;
  context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  const [water, land, boundary, label, halo] = THEMES[basemap];
  context.fillStyle = water;
  context.fillRect(0, 0, width, height);
  context.lineJoin = 'round';
  context.lineCap = 'round';
  function visibleRows(
    collection: ProjectedCollection,
    start: number,
    end: number,
    margin: number
  ) {
    return queryRows(collection, {
      west: (width * start - left - margin) / scale,
      east: (width * end - left + margin) / scale,
      north: (-top - margin) / scale,
      south: (height - top + margin) / scale
    });
  }
  function background(
    features: readonly MapFeature[] | undefined,
    fill: string,
    stroke: string,
    lineWidth: number
  ) {
    if (basemap === 'None' || !base || !features) return;
    for (const row of visibleRows(getCollectionIndex(features, base), 0, 1, 2)) {
      const feature = features[row];
      if (feature) drawFeature(context, feature, scale, fill, stroke, 0, lineWidth);
    }
  }
  context.save();
  context.translate(left, top);
  context.scale(scale, scale);
  background(base?.land, land, boundary, 0.85);
  background(base?.water, water, boundary, 0.55);
  for (let layerIndex = layers.length - 1; layerIndex >= 0; layerIndex--) {
    const layer = layers[layerIndex];
    const {style, features, fills, comparison, included} = layer;
    const collection = getCollectionIndex(features, layer);
    const paint = (colors: readonly string[], start: number, end: number) => {
      context.save();
      if (start > 0 || end < 1) {
        context.beginPath();
        context.rect(
          (width * start - left) / scale,
          -top / scale,
          (width * (end - start)) / scale,
          height / scale
        );
        context.clip();
      }
      let batch: {color: string; bounds: ProjectedBounds} | undefined;
      function flushBatch() {
        if (!batch) return;
        context.fill();
        batch = undefined;
      }
      const radius = style.size / scale;
      for (const index of visibleRows(collection, start, end, style.size + 2)) {
        const feature = features[index];
        if (!feature) continue;
        const kind = getGeometryKind(feature);
        const color = colors[index] ?? style.color;
        const opacity = style.opacity * (included && !included.has(index) ? 0.09 : 1);
        const point = feature.geometry.type === 'Point' && shape(feature).points?.[0];
        if (point && opacity === 1 && !style.outline) {
          const [horizontal, vertical] = point;
          // Only combine disjoint marks so paint order and antialiased overlaps are preserved.
          const padding = radius + 1 / scale;
          const bounds = {
            west: horizontal - padding,
            east: horizontal + padding,
            north: vertical - padding,
            south: vertical + padding
          };
          if (batch && (batch.color !== color || intersectsBounds(batch.bounds, bounds)))
            flushBatch();
          if (!batch) {
            context.beginPath();
            context.globalAlpha = opacity;
            context.fillStyle = color;
            batch = {color, bounds};
          } else {
            batch.bounds.west = Math.min(batch.bounds.west, bounds.west);
            batch.bounds.east = Math.max(batch.bounds.east, bounds.east);
            batch.bounds.north = Math.min(batch.bounds.north, bounds.north);
            batch.bounds.south = Math.max(batch.bounds.south, bounds.south);
          }
          context.moveTo(horizontal + radius, vertical);
          context.arc(horizontal, vertical, radius, 0, 2 * Math.PI);
          continue;
        }
        flushBatch();
        context.globalAlpha = opacity;
        drawFeature(
          context,
          feature,
          scale,
          kind === 'line' ? '' : color,
          kind === 'line' ? color : halo,
          style.size,
          kind === 'line' ? style.size : style.outline ? (kind === 'point' ? 0.7 : 0.45) : 0
        );
      }
      flushBatch();
      context.restore();
    };
    if (split !== undefined && comparison) {
      paint(fills, 0, split);
      paint(comparison, split, 1);
    } else paint(fills, 0, 1);
  }
  background(base?.borders, '', basemap === 'Dark' ? '#adbcd1' : '#ffffff', 1.05);
  context.restore();
  if (showGrid) {
    const [west, north] = world([0, 0]);
    const [east, south] = world([width, height]);
    const minimumStep = (80 * 360) / scale;
    const magnitude = 10 ** Math.floor(Math.log10(minimumStep));
    const step = Math.min(
      90,
      [1, 2, 5, 10].find(value => value * magnitude >= minimumStep)! * magnitude
    );
    const gridLeft = Math.max(0, left);
    const gridTop = Math.max(0, top);
    const gridBottom = Math.min(height, top + scale);
    context.lineWidth = 0.7;
    context.strokeStyle = label + '55';
    context.fillStyle = label;
    context.font = '10px system-ui';
    context.textAlign = 'start';
    context.beginPath();
    for (
      let tick = Math.ceil(Math.max(west, -180) / step);
      tick * step <= Math.min(east, 180);
      tick++
    ) {
      const longitude = tick * step;
      const [horizontal] = screen([longitude, 0]);
      context.moveTo(horizontal, gridTop);
      context.lineTo(horizontal, gridBottom);
      context.fillText(
        Number(longitude.toFixed(8)) + '°',
        horizontal + 3,
        Math.min(gridBottom - 4, height - 28)
      );
    }
    for (
      let tick = Math.ceil(Math.max(south, -MAX_LATITUDE) / step);
      tick * step <= Math.min(north, MAX_LATITUDE);
      tick++
    ) {
      const latitude = tick * step;
      const vertical = screen([0, latitude])[1];
      context.moveTo(gridLeft, vertical);
      context.lineTo(Math.min(width, left + scale), vertical);
      context.fillText(Number(latitude.toFixed(8)) + '°', gridLeft + 4, vertical - 3);
    }
    context.stroke();
  }
  if (showLabels && basemap !== 'None') {
    context.font = '550 11px system-ui';
    context.textAlign = 'center';
    context.lineWidth = 3.5;
    context.strokeStyle = halo + 'df';
    context.fillStyle = label;
    const taken = new Map<string, Coordinate[]>();
    for (const place of base?.labels ?? []) {
      if (camera.zoom < (place.minimumZoom ?? 0)) continue;
      const [horizontal, vertical] = screen(place.point);
      if (horizontal < 0 || horizontal > width || vertical < 0 || vertical > height) continue;
      const column = Math.floor(horizontal / 75);
      const row = Math.floor(vertical / 19);
      let collision = false;
      for (
        let nearbyColumn = column - 1;
        nearbyColumn <= column + 1 && !collision;
        nearbyColumn++
      ) {
        for (let nearbyRow = row - 1; nearbyRow <= row + 1 && !collision; nearbyRow++) {
          collision = Boolean(
            taken
              .get(`${nearbyColumn}:${nearbyRow}`)
              ?.some(
                ([previous, above]) =>
                  Math.abs(previous - horizontal) < 75 && Math.abs(above - vertical) < 19
              )
          );
        }
      }
      if (collision) continue;
      const bucket = `${column}:${row}`;
      const positions = taken.get(bucket);
      if (positions) positions.push([horizontal, vertical]);
      else taken.set(bucket, [[horizontal, vertical]]);
      context.strokeText(place.name, horizontal, vertical);
      context.fillText(place.name, horizontal, vertical);
    }
  }
}

export function pickRow(
  canvas: HTMLCanvasElement,
  layer: MapOverlay,
  point: Coordinate,
  transform: ReturnType<typeof getTransform>
) {
  const context = canvas.getContext('2d');
  if (!context || context.isContextLost?.()) return null;
  const {left, top, scale} = transform;
  const horizontal = (point[0] - left) / scale,
    vertical = (point[1] - top) / scale;
  const tolerance = (layer.style.size + 4) / scale;
  const rows = queryRows(getCollectionIndex(layer.features, layer), {
    west: horizontal - tolerance,
    east: horizontal + tolerance,
    north: vertical - tolerance,
    south: vertical + tolerance
  });
  context.save();
  context.resetTransform();
  context.lineWidth = (layer.style.size + 8) / scale;
  try {
    for (let candidate = rows.length - 1; candidate >= 0; candidate--) {
      const index = rows[candidate];
      if (layer.included && !layer.included.has(index)) continue;
      const feature = layer.features[index];
      if (!feature) continue;
      const {path, points} = shape(feature);
      if (
        points
          ? points.some(
              ([longitude, latitude]) =>
                Math.hypot(longitude - horizontal, latitude - vertical) <= tolerance
            )
          : getGeometryKind(feature) === 'line'
            ? context.isPointInStroke(path, horizontal, vertical)
            : context.isPointInPath(path, horizontal, vertical, 'evenodd')
      )
        return index;
    }
    return null;
  } finally {
    context.restore();
  }
}

export function drawHighlight(
  canvas: HTMLCanvasElement,
  layer: MapOverlay | undefined,
  rows: readonly number[],
  camera: MapCamera,
  size: MapSize
) {
  const context = canvas.getContext('2d');
  if (!context || context.isContextLost?.()) return;
  const {left, top, scale} = getTransform(camera, size);
  const horizontalRatio = canvas.width / size.width;
  const verticalRatio = canvas.height / size.height;
  context.resetTransform();
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!layer) return;
  context.setTransform(
    scale * horizontalRatio,
    0,
    0,
    scale * verticalRatio,
    left * horizontalRatio,
    top * verticalRatio
  );
  for (const row of rows) {
    const feature = layer.features[row];
    if (!feature || (layer.included && !layer.included.has(row))) continue;
    const kind = getGeometryKind(feature);
    const width = kind === 'line' ? layer.style.size + 2 : 2;
    drawFeature(context, feature, scale, '', '#172238', layer.style.size + 3, width + 2);
    drawFeature(
      context,
      feature,
      scale,
      kind === 'line' ? '' : '#ffdc503a',
      '#ffe15b',
      layer.style.size + 3,
      width
    );
  }
}
