// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../features';
import {getGeometryKind, type Coordinate} from '../projection';
import type {MapOverlay} from '../render';
import {toDeckPosition} from './camera';

export type MapColor = [red: number, green: number, blue: number, alpha: number];
export type MapPart<Geometry> = {row: number; geometry: Geometry};
export type MapBatch =
  | {kind: 'point'; parts: MapPart<Coordinate>[]}
  | {kind: 'line'; parts: MapPart<Coordinate[]>[]}
  | {kind: 'polygon'; parts: MapPart<Coordinate[][]>[]; outlines: MapPart<Coordinate[]>[]};

let colorContext: CanvasRenderingContext2D | null | undefined;
const RESIDENT_FILL: MapColor = [255, 255, 255, 255];

function parseColorChannel(component: string, maximum: number) {
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?%?$/i.test(component)) return undefined;
  const amount = Number.parseFloat(component);
  return Math.min(
    255,
    Math.max(
      0,
      Math.round(component.endsWith('%') ? (amount * 255) / 100 : (amount * 255) / maximum)
    )
  );
}

function parseRgb(color: string): MapColor | undefined {
  const value = /^rgba?\(([^()]*)\)$/i.exec(color)?.[1].trim();
  if (!value) return undefined;
  const [components, transparency, extra] = value.split('/');
  if (extra !== undefined) return undefined;
  const commaSeparated = components.includes(',');
  const channels = commaSeparated
    ? components.split(',').map(channel => channel.trim())
    : components.trim().split(/\s+/);
  if (
    channels.length !== 3 &&
    !(commaSeparated && channels.length === 4 && transparency === undefined)
  ) {
    return undefined;
  }
  if (commaSeparated && transparency !== undefined) return undefined;
  const [red, green, blue] = channels.slice(0, 3).map(channel => parseColorChannel(channel, 255));
  const alpha = parseColorChannel(transparency?.trim() ?? channels[3] ?? '1', 1);
  return red === undefined || green === undefined || blue === undefined || alpha === undefined
    ? undefined
    : [red, green, blue, alpha];
}

/** The Canvas CSS parser also handles named colors and modern color functions. */
export function parseMapColor(input: string): MapColor | undefined {
  const color = input.trim();
  const hexadecimal = /^#([\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/i.exec(color)?.[1];
  if (hexadecimal) {
    const expanded =
      hexadecimal.length < 5 ? [...hexadecimal].map(digit => digit + digit).join('') : hexadecimal;
    const byte = (offset: number) => Number.parseInt(expanded.slice(offset, offset + 2), 16);
    return [byte(0), byte(2), byte(4), expanded.length === 8 ? byte(6) : 255];
  }
  if (color.toLowerCase() === 'transparent') return [0, 0, 0, 0];
  const rgb = parseRgb(color);
  if (rgb) return rgb;
  if (typeof document === 'undefined') return undefined;
  colorContext ??= document.createElement('canvas').getContext('2d', {willReadFrequently: true});
  if (!colorContext) return undefined;
  colorContext.fillStyle = '#010203';
  colorContext.fillStyle = color;
  const normalized = colorContext.fillStyle;
  colorContext.fillStyle = '#040506';
  colorContext.fillStyle = color;
  if (colorContext.fillStyle !== normalized) return undefined;
  if (normalized.startsWith('#')) return parseMapColor(normalized);
  const canonical = parseRgb(normalized);
  if (canonical) return canonical;
  colorContext.globalCompositeOperation = 'copy';
  colorContext.fillRect(0, 0, 1, 1);
  const [red, green, blue, alpha] = colorContext.getImageData(0, 0, 1, 1).data;
  return [red, green, blue, alpha];
}

const batches = new WeakMap<
  readonly MapFeature[],
  {snapshot: readonly MapFeature[]; publications: WeakSet<object>; geometry: MapBatch[]}
>();

/** Keep consecutive geometry kinds in source paint order and retain original row IDs. */
export function getMapBatches(
  features: readonly MapFeature[],
  publication: object = features
): MapBatch[] {
  const cached = batches.get(features);
  if (
    cached &&
    cached.snapshot.length === features.length &&
    (cached.publications.has(publication) ||
      cached.snapshot.every((feature, row) => feature === features[row]))
  ) {
    cached.publications.add(publication);
    return cached.geometry;
  }
  const result: MapBatch[] = [];
  const projectLine = (line: number[][]) => line.map(toDeckPosition);
  features.forEach((feature, row) => {
    const {geometry} = feature;
    const kind = getGeometryKind(feature);
    let batch = result.at(-1);
    if (!batch || batch.kind !== kind) {
      if (kind === 'polygon') batch = {kind, parts: [], outlines: []};
      else if (kind === 'line') batch = {kind, parts: []};
      else batch = {kind, parts: []};
      result.push(batch);
    }
    switch (geometry.type) {
      case 'Point':
      case 'MultiPoint':
        if (batch.kind === 'point') {
          const points = geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates;
          for (const point of points) batch.parts.push({row, geometry: toDeckPosition(point)});
        }
        break;
      case 'LineString':
      case 'MultiLineString':
        if (batch.kind === 'line') {
          const lines =
            geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
          for (const line of lines) batch.parts.push({row, geometry: projectLine(line)});
        }
        break;
      case 'Polygon':
      case 'MultiPolygon':
        if (batch.kind === 'polygon') {
          const polygons =
            geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
          for (const polygon of polygons) {
            const rings = polygon.map(projectLine);
            batch.parts.push({row, geometry: rings});
            for (const ring of rings) {
              const first = ring[0];
              const last = ring.at(-1);
              if (!first || !last) continue;
              const closed = first[0] === last[0] && first[1] === last[1];
              batch.outlines.push({row, geometry: closed ? ring : [...ring, first]});
            }
          }
        }
        break;
    }
  });
  batches.set(features, {
    snapshot: [...features],
    publications: new WeakSet([publication]),
    geometry: result
  });
  return result;
}

type MapColors = {fills: Uint8Array; strokes: Uint8Array};
const overlayColors = new WeakMap<
  MapOverlay,
  {variants: Map<string, MapColors>; parsed: Map<string, MapColor | undefined>}
>();

/** Pack one unorm8x4 color per source row before duplicating it for multipart geometry. */
export function getMapColors(
  overlay: MapOverlay,
  halo: string,
  comparison = false,
  resident = false
): MapColors {
  let cachedColors = overlayColors.get(overlay);
  if (!cachedColors) {
    cachedColors = {variants: new Map(), parsed: new Map()};
    overlayColors.set(overlay, cachedColors);
  }
  const {variants, parsed} = cachedColors;
  function parseOnce(color: string) {
    if (!parsed.has(color)) parsed.set(color, parseMapColor(color));
    return parsed.get(color);
  }
  const variant = JSON.stringify([halo, comparison, resident]);
  const cached = variants.get(variant);
  if (cached && cached.fills.length === overlay.features.length * 4) return cached;
  const {features, style, included} = overlay;
  const colors = comparison ? overlay.comparison : overlay.fills;
  const fills = new Uint8Array(features.length * 4);
  const strokes = new Uint8Array(fills.length);
  const defaultFill = parseOnce(style.color) ?? [0, 0, 0, 255];
  const outline = parseOnce(halo) ?? [255, 255, 255, 255];
  const opacity = Number.isFinite(style.opacity) ? Math.max(0, Math.min(1, style.opacity)) : 1;
  features.forEach((_feature, row) => {
    const text = colors?.[row] ?? style.color;
    const fill = resident ? RESIDENT_FILL : (parseOnce(text) ?? defaultFill);
    const alpha = opacity * (included && !included.has(row) ? 0.09 : 1);
    const offset = row * 4;
    fills.set(fill, offset);
    strokes.set(outline, offset);
    fills[offset + 3] = Math.round(fill[3] * alpha);
    strokes[offset + 3] = Math.round(outline[3] * alpha);
  });
  const result = {fills, strokes};
  variants.set(variant, result);
  return result;
}

export function packPartColors(parts: readonly {row: number}[], rows: Uint8Array) {
  const colors = new Uint8Array(parts.length * 4);
  parts.forEach(({row}, index) => {
    const source = row * 4;
    const target = index * 4;
    colors[target] = rows[source];
    colors[target + 1] = rows[source + 1];
    colors[target + 2] = rows[source + 2];
    colors[target + 3] = rows[source + 3];
  });
  return colors;
}
