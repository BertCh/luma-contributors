// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {PathLayer, ScatterplotLayer, SolidPolygonLayer} from '@deck.gl/layers';
import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../features';
import type {Coordinate, MapCamera, MapSize} from '../projection';
import type {MapContext, MapOverlay, RenderMapProps} from '../render';
import {
  getMapBatches,
  getMapColors,
  type MapBatch,
  type MapColor,
  type MapPart,
  packPartColors,
  parseMapColor
} from './attributes';
import {COMPARISON_VIEW, PRIMARY_VIEW, toDeckCamera} from './camera';
import {getResidentBindings, getResidentSource, RESIDENT_COLOR_EXTENSIONS} from './resident';

export const MAP_COLORS = {
  Light: ['#dbeaf2', '#f4f4ef', '#c6cfd3', '#596b7b', '#ffffff'],
  Dark: ['#121d2e', '#233249', '#42526b', '#d1daea', '#172234'],
  Paper: ['#e8e7e2', '#fffdf5', '#cfccbd', '#756b5f', '#fffdf5'],
  None: ['#ffffff', '#ffffff', '#ffffff', '#848b95', '#ffffff']
} as const;

export const PAINT_PARAMETERS = {depthCompare: 'always', depthWriteEnabled: false} as const;
const NO_COLOR: MapColor = [0, 0, 0, 0];
const PICK_COLOR: MapColor = [0, 0, 0, 255];
// The picking pass has one byte for layer identity, with zero reserved.
const MAX_PICKING_LAYERS = 255;

type Paint = {
  fill: MapColor | Uint8Array;
  stroke: MapColor | Uint8Array;
  lineColor?: MapColor | Uint8Array;
  radius: number;
  lineWidth: number;
  polygonOutline: number;
  pointOutline: number;
  resident?: {
    workspaceResident: ReturnType<typeof getResidentBindings>;
    retainAnalysis: () => () => void;
  };
  pickable?: boolean;
  filled?: boolean;
};

function buildData<Geometry>(
  parts: MapPart<Geometry>[],
  attributes: Record<string, MapColor | Uint8Array>
) {
  const binary: Record<string, Uint8Array> = {};
  for (const [name, color] of Object.entries(attributes)) {
    if (color instanceof Uint8Array) binary[name] = packPartColors(parts, color);
  }
  return Object.keys(binary).length ? Object.assign(parts.slice(), {attributes: binary}) : parts;
}

function getConstant(color: Paint['fill']) {
  return color instanceof Uint8Array ? NO_COLOR : color;
}

function buildLayers(
  id: string,
  batches: readonly MapBatch[],
  paint: Paint,
  included?: ReadonlySet<number>
): Layer[] {
  const common = {
    positionFormat: 'XY' as const,
    parameters: PAINT_PARAMETERS,
    pickable: paint.pickable ?? false
  };
  const resident = paint.resident ? {...paint.resident, extensions: RESIDENT_COLOR_EXTENSIONS} : {};
  const accept = ({row}: {row: number}) => included?.has(row) ?? true;
  const result: Layer[] = [];

  function path(
    identifier: string,
    parts: MapPart<Coordinate[]>[],
    color: Paint['fill'],
    width: number,
    useResident = false
  ) {
    const data = buildData(included ? parts.filter(accept) : parts, {getColor: color});
    if (width <= 0 || !data.length) return;
    result.push(
      new PathLayer<MapPart<Coordinate[]>>({
        ...common,
        ...(useResident ? resident : {}),
        id: identifier,
        data,
        getPath: ({geometry}) => geometry,
        getColor: getConstant(color),
        getWidth: width,
        widthUnits: 'pixels',
        capRounded: true,
        jointRounded: true,
        billboard: true
      })
    );
  }

  for (const [index, batch] of batches.entries()) {
    const identifier = `${id}-${index}-${batch.kind}`;
    if (batch.kind === 'line') {
      path(
        `${identifier}-stroke`,
        batch.parts,
        paint.lineColor ?? paint.fill,
        paint.lineWidth,
        true
      );
    } else if (batch.kind === 'point') {
      const parts = included ? batch.parts.filter(accept) : batch.parts;
      if (!parts.length) continue;
      const pointProps = {
        ...common,
        radiusUnits: 'pixels' as const,
        lineWidthUnits: 'pixels' as const,
        getPosition: ({geometry}: MapPart<Coordinate>) => geometry,
        getRadius: paint.radius,
        getLineWidth: paint.pointOutline,
        getFillColor: getConstant(paint.fill),
        getLineColor: getConstant(paint.stroke)
      };
      result.push(
        new ScatterplotLayer<MapPart<Coordinate>>({
          ...pointProps,
          ...resident,
          id: `${identifier}-fill`,
          data: buildData(parts, {getFillColor: paint.fill, getLineColor: paint.stroke}),
          filled: paint.filled ?? true,
          stroked: !paint.resident && paint.pointOutline > 0
        })
      );
      if (paint.resident && paint.pointOutline > 0) {
        result.push(
          new ScatterplotLayer<MapPart<Coordinate>>({
            ...pointProps,
            id: `${identifier}-outline`,
            data: buildData(parts, {getLineColor: paint.stroke}),
            filled: false,
            stroked: true
          })
        );
      }
    } else {
      const parts = included ? batch.parts.filter(accept) : batch.parts;
      if (paint.filled !== false && parts.length) {
        result.push(
          new SolidPolygonLayer<MapPart<Coordinate[][]>>({
            ...common,
            ...resident,
            id: `${identifier}-fill`,
            data: buildData(parts, {getFillColor: paint.fill}),
            getPolygon: ({geometry}) => geometry,
            getFillColor: getConstant(paint.fill),
            extruded: false
          })
        );
      }
      path(`${identifier}-outline`, batch.outlines, paint.stroke, paint.polygonOutline);
    }
  }
  return result;
}

type OverlayLayers = {layers: Layer[]; primary: Set<string>; comparison: Set<string>};
type OverlayVariants = {
  batches: readonly MapBatch[];
  primary: Map<string, Layer[]>;
  comparison: Map<string, Layer[]>;
  resident: WeakMap<Device, Map<string, Layer[]>>;
};
const overlayLayers = new WeakMap<MapOverlay, OverlayVariants>();

function getOverlayLayers(
  overlay: MapOverlay,
  halo: string,
  id: string,
  comparison: boolean,
  device: Device | null
) {
  const batches = getMapBatches(overlay.features, overlay);
  let variants = overlayLayers.get(overlay);
  if (variants?.batches !== batches) {
    variants = {batches, primary: new Map(), comparison: new Map(), resident: new WeakMap()};
    overlayLayers.set(overlay, variants);
  }
  const source = comparison ? undefined : getResidentSource(overlay);
  const resident = device && source?.buffer.device === device ? source : undefined;
  let cache = comparison ? variants.comparison : variants.primary;
  if (resident && device) {
    cache = variants.resident.get(device) ?? new Map();
    variants.resident.set(device, cache);
  }
  const key = JSON.stringify([id, halo]);
  const cached = cache.get(key);
  if (cached) {
    return cached;
  }

  const {fills, strokes} = getMapColors(overlay, halo, comparison, Boolean(resident));
  const size = Number.isFinite(overlay.style.size) ? Math.max(0, overlay.style.size) : 0;
  const layers = buildLayers(resident ? `${id}-resident` : id, batches, {
    fill: fills,
    stroke: strokes,
    radius: size,
    lineWidth: size,
    polygonOutline: overlay.style.outline ? 0.45 : 0,
    pointOutline: overlay.style.outline ? 0.7 : 0,
    resident:
      resident && device
        ? {
            workspaceResident: getResidentBindings(device, resident, overlay.features.length),
            retainAnalysis: resident.retain
          }
        : undefined
  });
  cache.set(key, layers);
  return layers;
}

/** Base geometry and binary attributes are independent of hover, camera, and selection. */
export function buildOverlayLayers(
  overlays: readonly MapOverlay[],
  halo: string,
  compare: boolean,
  device: Device | null
): OverlayLayers {
  const result: OverlayLayers = {layers: [], primary: new Set(), comparison: new Set()};
  for (let index = overlays.length - 1; index >= 0; index--) {
    const overlay = overlays[index];
    const id = `workspace-overlay-${index}-${overlay.id}`;
    if (compare && overlay.comparison) {
      const primary = getOverlayLayers(overlay, halo, id, false, device);
      const comparison = getOverlayLayers(overlay, halo, `${id}-comparison`, true, device);
      for (const layer of primary) result.primary.add(layer.id);
      for (const layer of comparison) result.comparison.add(layer.id);
      result.layers.push(...primary, ...comparison);
    } else {
      result.layers.push(...getOverlayLayers(overlay, halo, id, false, device));
    }
  }
  return result;
}

/** Keep filtered-out rows out of the picking pass, even over another selectable row. */
export function buildPickingLayers(overlay: MapOverlay | undefined) {
  if (!overlay) return [];
  const {style, features, included} = overlay;
  const batches = getMapBatches(features, overlay);
  if (batches.length > MAX_PICKING_LAYERS) return [];
  const size = Number.isFinite(style.size) ? Math.max(0, style.size) : 0;
  return buildLayers(
    'workspace-picking',
    batches,
    {
      fill: PICK_COLOR,
      stroke: NO_COLOR,
      radius: size + 4,
      lineWidth: size + 8,
      polygonOutline: 0,
      pointOutline: 0,
      pickable: true
    },
    included
  );
}

export function usesCanvasPicking(overlay: MapOverlay) {
  return getMapBatches(overlay.features, overlay).length > MAX_PICKING_LAYERS;
}

export function buildMapBackground(view: MapCamera, size: MapSize, color: string) {
  const {
    target: [horizontal, vertical],
    zoom
  } = toDeckCamera(view);
  const factor = 2 ** -zoom;
  const halfWidth = (size.width / 2 + 2) * factor;
  const halfHeight = (size.height / 2 + 2) * factor;
  const polygon: [number, number][] = [
    [horizontal - halfWidth, vertical - halfHeight],
    [horizontal + halfWidth, vertical - halfHeight],
    [horizontal + halfWidth, vertical + halfHeight],
    [horizontal - halfWidth, vertical + halfHeight]
  ];
  return new SolidPolygonLayer<{polygon: [number, number][]}>({
    id: 'workspace-basemap-background',
    data: [{polygon}],
    positionFormat: 'XY',
    parameters: PAINT_PARAMETERS,
    getPolygon: row => [row.polygon],
    getFillColor: parseMapColor(color) ?? [255, 255, 255, 255],
    extruded: false
  });
}

export function buildHighlightLayers(overlay: MapOverlay | undefined, rows: readonly number[]) {
  if (!overlay) return [];
  const {style, features, included} = overlay;
  const highlights = [...new Set(rows)]
    .filter(row => features[row] && (!included || included.has(row)))
    .map(row => features[row]);
  const size = Number.isFinite(style.size) ? Math.max(0, style.size) : 0;
  const batches = getMapBatches(highlights);
  return [
    ...buildLayers('workspace-highlight-shadow', batches, {
      fill: NO_COLOR,
      stroke: [23, 34, 56, 255],
      lineColor: [23, 34, 56, 255],
      radius: size + 3,
      lineWidth: size + 4,
      polygonOutline: 4,
      pointOutline: 4,
      filled: false
    }),
    ...buildLayers('workspace-highlight', batches, {
      fill: [255, 220, 80, 58],
      stroke: [255, 225, 91, 255],
      lineColor: [255, 225, 91, 255],
      radius: size + 3,
      lineWidth: size + 2,
      polygonOutline: 2,
      pointOutline: 2
    })
  ];
}

export function buildContextLayers(
  context: MapContext | undefined,
  basemap: RenderMapProps['basemap']
) {
  const result: {background: Layer[]; borders: Layer[]} = {background: [], borders: []};
  if (!context || basemap === 'None') return result;
  const publication = context;
  const [water, land, boundary] = MAP_COLORS[basemap];
  function paint(
    id: string,
    features: readonly MapFeature[] | undefined,
    fill: string,
    stroke: string,
    width: number
  ) {
    if (!features) return [];
    return buildLayers(id, getMapBatches(features, publication), {
      fill: parseMapColor(fill || stroke) ?? NO_COLOR,
      stroke: parseMapColor(stroke) ?? NO_COLOR,
      radius: 0,
      lineWidth: width,
      polygonOutline: width,
      pointOutline: 0,
      filled: Boolean(fill)
    });
  }
  result.background.push(
    ...paint('workspace-land', context.land, land, boundary, 0.85),
    ...paint('workspace-water', context.water, water, boundary, 0.55)
  );
  result.borders.push(
    ...paint(
      'workspace-borders',
      context.borders,
      '',
      basemap === 'Dark' ? '#adbcd1' : '#ffffff',
      1.05
    )
  );
  return result;
}

export function filterLayer(
  {layer, viewport, isPicking}: {layer: Layer; viewport: {id: string}; isPicking: boolean},
  primary: ReadonlySet<string>,
  comparison: ReadonlySet<string>
) {
  if (isPicking) return layer.id.startsWith('workspace-picking-');
  if (layer.id.startsWith('workspace-picking-')) return false;
  if (primary.has(layer.id)) return viewport.id === PRIMARY_VIEW;
  if (comparison.has(layer.id)) return viewport.id === COMPARISON_VIEW;
  return true;
}
