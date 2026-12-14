// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Shared helpers of the raster chapter (B16): the UTM display frame of the Sentinel-2 grids, a
 * raster layer that draws a UTM grid rotated onto the true-north basemap, small formatters and the
 * categorical colors of the severity classes.
 *
 * The Sentinel-2 datasets live on EPSG:32610 grids. UTM grid north differs from true north by the
 * meridian convergence (about 1.3 degrees here), which is 170 m at the edge of a 15 km window, so
 * an axis-aligned quad would visibly slide off the roads. Contributors run on the native grid
 * (no resampling, so the results match the CPU references exactly); only the display rotates.
 */

import type {Buffer} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/api';
import type {LoadedDataset} from '../../data/catalog';
import {getProjectedGrid} from '../../data/remote/sentinel';
import {SpatialAnalysisRasterLayer} from '../../engine/layers';
import type {SpatialAnalysisRasterLayerProps} from '../../engine/layers';
import {LocalMetricProjection} from '../../engine/projection';
import {utmToLngLat} from '../../engine/utm-projection';

export {utmToLngLat} from '../../engine/utm-projection';
export {PATCH_COLORS, SEVERITY_COLORS, SEVERITY_NAMES} from './b16-colors';

/** A UTM grid and the affine transform that places it on the local-meters (deck) frame. */
export type UtmFrame = {
  columns: number;
  rows: number;
  /** Ground meters per cell. */
  cellSize: number;
  /** Half of the grid extent in meters. */
  halfWidth: number;
  halfHeight: number;
  /** `[longitude, latitude]` origin of the local frame (the layer `coordinateOrigin`). */
  origin: [number, number];
  /** Column-major 2x2: local UTM `[x, y]` (east, north, relative to the center) to deck meters. */
  rotation: readonly [number, number, number, number];
  /** Deck meters of the grid center. */
  translation: readonly [number, number];
  /** Grid cell `[column, row]` (fractional) of a longitude and latitude. */
  lngLatToCell: (longitude: number, latitude: number) => [number, number];
  /** Deck meters of local UTM `[x, y]` (east, north, relative to the grid center). */
  localToMeters: (x: number, y: number) => [number, number];
  /** Deck meters `[x, y]` of a grid cell center (`row` 0 is north). */
  cellToMeters: (column: number, row: number) => [number, number];
  /** Longitude and latitude of a grid cell center. */
  cellToLngLat: (column: number, row: number) => [number, number];
};

/**
 * Builds the display frame of a UTM raster: the center and the two axis vectors are mapped through
 * the true inverse projection, so rotation and scale are measured, not assumed.
 */
export function createUtmFrame(
  origin: readonly [number, number],
  spec: {
    boundsProjected: readonly [number, number, number, number];
    cellSizeM: number;
    width: number;
    height: number;
  },
  zone = 10
): UtmFrame {
  const [minE, minN, maxE, maxN] = spec.boundsProjected;
  const centerE = (minE + maxE) / 2;
  const centerN = (minN + maxN) / 2;
  const projection = new LocalMetricProjection(origin);
  const centerMeters = projection.project(...utmToLngLat(centerE, centerN, zone));
  const eastMeters = projection.project(...utmToLngLat(centerE + 1000, centerN, zone));
  const northMeters = projection.project(...utmToLngLat(centerE, centerN + 1000, zone));
  const ax = (eastMeters[0] - centerMeters[0]) / 1000;
  const ay = (eastMeters[1] - centerMeters[1]) / 1000;
  const bx = (northMeters[0] - centerMeters[0]) / 1000;
  const by = (northMeters[1] - centerMeters[1]) / 1000;
  const determinant = ax * by - bx * ay;
  const halfWidth = (spec.width * spec.cellSizeM) / 2;
  const halfHeight = (spec.height * spec.cellSizeM) / 2;
  const toMeters = (x: number, y: number): [number, number] => [
    centerMeters[0] + ax * x + bx * y,
    centerMeters[1] + ay * x + by * y
  ];
  return {
    columns: spec.width,
    rows: spec.height,
    cellSize: spec.cellSizeM,
    halfWidth,
    halfHeight,
    origin: [origin[0], origin[1]],
    rotation: [ax, ay, bx, by],
    translation: centerMeters,
    lngLatToCell(longitude, latitude) {
      const [mx, my] = projection.project(longitude, latitude);
      const dx = mx - centerMeters[0];
      const dy = my - centerMeters[1];
      const x = (by * dx - bx * dy) / determinant;
      const y = (-ay * dx + ax * dy) / determinant;
      return [(x + halfWidth) / spec.cellSizeM, (halfHeight - y) / spec.cellSizeM];
    },
    localToMeters: toMeters,
    cellToMeters(column, row) {
      return toMeters(
        (column + 0.5) * spec.cellSizeM - halfWidth,
        halfHeight - (row + 0.5) * spec.cellSizeM
      );
    },
    cellToLngLat(column, row) {
      const [mx, my] = toMeters(
        (column + 0.5) * spec.cellSizeM - halfWidth,
        halfHeight - (row + 0.5) * spec.cellSizeM
      );
      return projection.unproject(mx, my);
    }
  };
}

/** Props of {@link UtmRasterLayer}. */
export type UtmRasterLayerProps = Omit<SpatialAnalysisRasterLayerProps, 'bounds' | 'gridSize'> & {
  frame: UtmFrame;
  /** Cell values, one per grid cell, row 0 north. */
  values: Buffer;
};

/**
 * Draws a UTM grid rotated onto the basemap. It reuses the spatial-analysis raster layer (cell
 * lookup, ramps, categories, discards) and only patches the vertex stage so the quad corners go
 * through the frame's rotation and translation; the fragment stage keeps reading cells in the
 * native, unrotated grid coordinates.
 */
export class UtmRasterLayer extends SpatialAnalysisRasterLayer {
  /** Typed view of the layer props, including the props this layer adds. */
  declare props: SpatialAnalysisRasterLayer['props'] & UtmRasterLayerProps;

  static override layerName = 'UtmRasterLayer';

  constructor(props: UtmRasterLayerProps & Record<string, unknown>) {
    const {frame} = props;
    super({
      rowOrigin: 'north',
      coordinateOrigin: [frame.origin[0], frame.origin[1], 0],
      ...props,
      gridSize: [frame.columns, frame.rows],
      bounds: [-frame.halfWidth, -frame.halfHeight, frame.halfWidth, frame.halfHeight]
    } as never);
  }

  protected override getShaderSource(): string {
    const {frame} = this.props;
    const source = super.getShaderSource();
    const [a, b, c, d] = frame.rotation;
    const constants = `const UTM_ROTATION = mat2x2<f32>(vec2<f32>(${a.toFixed(9)}, ${b.toFixed(9)}), vec2<f32>(${c.toFixed(9)}, ${d.toFixed(9)}));
const UTM_TRANSLATION = vec2<f32>(${frame.translation[0].toFixed(4)}, ${frame.translation[1].toFixed(4)});
`;
    const anchor = '@group(0) @binding(auto) var<storage, read> rasterBounds';
    const projectCall = 'output.position = projectSpatialAnalysisPosition(worldPosition);';
    if (!source.includes(anchor) || !source.includes(projectCall)) {
      throw new Error('UtmRasterLayer: the raster shader changed; update the patch');
    }
    return source
      .replace(anchor, `${constants}${anchor}`)
      .replace(
        projectCall,
        'output.position = projectSpatialAnalysisPosition(UTM_ROTATION * worldPosition + UTM_TRANSLATION);'
      );
  }
}

const DIXIE_RASTER_NAMES = {
  redBefore: 'red_before',
  nirBefore: 'nir_before',
  swirBefore: 'swir22_before',
  redAfter: 'red_after',
  nirAfter: 'nir_after',
  swirAfter: 'swir22_after',
  sclAfter: 'scl_after',
  worldCover: 'worldcover'
} as const;

/** Load only the input bands and classification rasters needed by the current scene. */
export async function loadDixieRasters<Name extends keyof typeof DIXIE_RASTER_NAMES>(
  dataset: LoadedDataset,
  names: readonly Name[],
  signal?: AbortSignal,
  onProgress?: (complete: number, total: number) => void
) {
  const grid = getProjectedGrid(dataset.manifest, dataset.raster?.spec);
  const elevation = dataset.raster?.values;
  if (!(elevation instanceof Float32Array)) {
    throw new Error('dixie-fire needs its Terrarium DEM');
  }
  let complete = 0;
  const decoded = await Promise.all(
    names.map(async name => {
      const raster = await dataset.loadRaster(DIXIE_RASTER_NAMES[name], signal);
      onProgress?.(++complete, names.length);
      return [name, Float32Array.from(raster.values)] as const;
    })
  );
  return {
    ...(Object.fromEntries(decoded) as Record<Name, Float32Array>),
    width: grid.width,
    height: grid.height,
    cellCount: grid.width * grid.height,
    elevation,
    frame: createUtmFrame(dataset.defaultOrigin, {
      boundsProjected: grid.bounds,
      cellSizeM: grid.cellSize,
      width: grid.width,
      height: grid.height
    })
  };
}
/** Formats a number with fixed digits and a typographic minus. */
export function formatFixed(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return 'n/a';
  return value.toFixed(digits).replace('-', '−');
}

/** Formats a fraction as a percentage. */
export function formatPercent(fraction: number, digits = 1): string {
  return Number.isFinite(fraction) ? `${(fraction * 100).toFixed(digits)}%` : 'n/a';
}

/** Formats hectares with thousands separators. */
export function formatHectares(hectares: number): string {
  if (!Number.isFinite(hectares)) return 'n/a';
  return `${hectares.toLocaleString('en-US', {maximumFractionDigits: hectares < 100 ? 1 : 0})} ha`;
}

/**
 * Returns a function that makes typed views of application buffers in one graph. A graph rejects
 * the same physical buffer imported twice, so the import is made once per buffer and every later
 * view (any format or length) shares its handle.
 */
export function createGraphViewer(graph: GPUCommandGraph<void>) {
  const handles = new Map<Buffer, ReturnType<GPUCommandGraph<void>['importBuffer']>>();
  return <Format extends GPUVectorFormat>(
    name: string,
    buffer: Buffer,
    format: Format,
    length?: number
  ): GraphDataView<Format> => {
    let handle = handles.get(buffer);
    if (!handle) {
      handle = graph.importBuffer(
        {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      handles.set(buffer, handle);
    }
    return graph.createDataView(handle, {
      format,
      length: length ?? Math.floor(buffer.byteLength / getGPUVectorFormatInfo(format).byteLength)
    });
  };
}
