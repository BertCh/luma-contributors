// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EPSG3857_UNITS_PER_METER, lngLatToWorld} from '@math.gl/geospatial/web-mercator';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {clipTileRing, sameTilePosition, type TilePosition} from './tile-feature-merge-clipping';

const MERGE_ID = 'tile-feature-merge';
// Bound hosted preparation and the number of independent dissolve jobs in one plan.
const MAXIMUM_TILE_COUNT = 4096;
const MAXIMUM_FEATURE_COUNT = 16384;
const MAXIMUM_INPUT_VERTEX_COUNT = 262144;
const MAXIMUM_CLIPPED_VERTEX_COUNT = 262144;
// Leave 28 bits of binary64 precision below one snap cell when differencing buffered coordinates.
const MAXIMUM_BUFFERED_COORDINATE_CELLS = 2 ** 24;
// Keep the shared snap cell and the allowed coordinate domain in the normal float32 range.
const MINIMUM_VERTEX_TOLERANCE = 2 ** -100;
const MAXIMUM_VERTEX_TOLERANCE = 2 ** 70;
// math.gl's lngLatToWorld reports a 512-unit world with its origin at the lower left.
const MERCATOR_WORLD_CENTER = 256;

export type TileFeatureId = string | number;

/** Structural GeoJSON feature emitted by either vector tile source. */
export type DecodedTileFeature = {
  readonly id?: unknown;
  readonly properties?: Readonly<Record<string, unknown>> | null;
  readonly geometry: {readonly type: string; readonly coordinates?: unknown} | null;
};

export type TileFeatureMergeTile = {
  readonly provider: string;
  /** Unique tile key within this provider and batch. Use a key such as z/x/y. */
  readonly tileId: string;
  /** Min X, min Y, max X, max Y in the declared decoded coordinates, excluding the tile buffer. */
  readonly coreBounds: readonly [number, number, number, number];
  /** 'planar' for loader-local XY or projected XY. 'wgs84' first projects to Web Mercator metres. */
  readonly coordinates: 'planar' | 'wgs84';
  /** The provider guarantees that the decoded top-level ID is stable across tiles in this layer. */
  readonly featureIdIsStable?: boolean;
  /** Apply per-axis scale and translation after projection into the common planar frame. */
  readonly transform?: {
    readonly scale: TilePosition;
    readonly translation: TilePosition;
  };
  readonly data: readonly DecodedTileFeature[] | {readonly features: readonly DecodedTileFeature[]};
};

export type TileFeatureMergePlanProps = {
  readonly id?: string;
  readonly tiles: readonly TileFeatureMergeTile[];
  /** Planar context of the normalized result coordinates. */
  readonly spatialContext?: GPUSpatialContext;
  /** Power-of-two cell in normalized units. Coordinates must lie within 2^21 cells of zero. */
  readonly vertexTolerance: number;
  /** Property set by the decoder, by default layerName. */
  readonly layerProperty?: string;
  /** A caller-selected, cross-tile-stable property used in place of the decoded top-level ID. */
  readonly featureIdProperty?: string;
};

export type TileFeatureIdentity = Readonly<{
  provider: string;
  layer: string;
  featureId: TileFeatureId;
}>;

export type TileFeatureSource = Readonly<{
  provider: string;
  tileId: string;
  sourceFeatureRow: number;
  layer: string | null;
  /** The selected decoded value, which can be tile-local when the group has no stable identity. */
  featureId: TileFeatureId | null;
}>;

export type TileFeatureMergeGroup = Readonly<{
  /** Null when the layer or feature ID was unavailable. This group contains only one fragment. */
  identity: TileFeatureIdentity | null;
  /** Rows with a retained clipped shell walk, including duplicates covered by another row. */
  sources: readonly TileFeatureSource[];
  /** One if a vertex moved or an oblique edge could be rerouted by snap rounding. */
  approximation: number;
  /** Normalized, clipped and pre-snapped input walks. Rings close implicitly. */
  geometry: Readonly<{
    positions: readonly number[];
    featureOffsets: readonly number[];
    polygonOffsets: readonly number[];
    ringOffsets: readonly number[];
  }>;
}>;

type GroupBuilder = {
  identity: TileFeatureIdentity | null;
  sources: TileFeatureSource[];
  movedVertex: boolean;
  hasObliqueEdge: boolean;
  geometry: {
    positions: number[];
    featureOffsets: number[];
    polygonOffsets: number[];
    ringOffsets: number[];
  };
};

function readTileFeatures(
  id: string,
  name: string,
  data: TileFeatureMergeTile['data']
): readonly DecodedTileFeature[] {
  const features = data && typeof data === 'object' && 'features' in data ? data.features : data;
  validateRequirement(
    id,
    Array.isArray(features),
    `${name}.data must be a decoded feature array or GeoJSON table`
  );
  return features;
}

function getDecodedId(value: unknown): TileFeatureId | null {
  if (typeof value === 'string') return value.trim().length ? value : null;
  return typeof value === 'number' && Number.isSafeInteger(value) ? value : null;
}

function makeGroup(identity: TileFeatureIdentity | null): GroupBuilder {
  return {
    identity,
    sources: [],
    movedVertex: false,
    hasObliqueEdge: false,
    geometry: {positions: [], featureOffsets: [0], polygonOffsets: [0], ringOffsets: [0]}
  };
}

function snapTileOrdinate(value: number, cell: number): number {
  // Match the noder's half-up test before binary32 can round onto the tie. Dividing by a
  // power of two preserves the fraction, and the bounded integer lattice fits in float32.
  const scaled = value / cell;
  const base = Math.floor(scaled);
  return (base + Number(scaled - base >= 0.5)) * cell;
}

/** One immutable batch of decoded tiles. CPU work runs once, while these inputs are hosted. */
export class TileFeatureMergePlan {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly vertexTolerance: number;
  readonly groups: readonly TileFeatureMergeGroup[];

  constructor(props: TileFeatureMergePlanProps) {
    const {tiles, vertexTolerance, layerProperty = 'layerName', featureIdProperty} = props;
    const id = props.id ?? MERGE_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext);
    this.vertexTolerance = vertexTolerance;
    validateRequirement(
      id,
      vertexTolerance >= MINIMUM_VERTEX_TOLERANCE &&
        vertexTolerance <= MAXIMUM_VERTEX_TOLERANCE &&
        2 ** Math.round(Math.log2(vertexTolerance)) === vertexTolerance,
      `vertexTolerance must be a power of two in [${MINIMUM_VERTEX_TOLERANCE}, ${MAXIMUM_VERTEX_TOLERANCE}]`
    );
    validateRequirement(
      id,
      typeof layerProperty === 'string' && layerProperty.trim().length > 0,
      'layerProperty must be nonempty'
    );
    validateRequirement(
      id,
      featureIdProperty === undefined ||
        (typeof featureIdProperty === 'string' && featureIdProperty.trim().length > 0),
      'featureIdProperty must be nonempty when supplied'
    );
    validateMaximumCount(id, 'tiles length', tiles.length, MAXIMUM_TILE_COUNT);
    const groups: GroupBuilder[] = [];
    const keyedGroups = new Map<string, GroupBuilder>();
    const tileKeys = new Set<string>();
    const maximumLocalCoordinate = vertexTolerance * 2 ** 21;
    const maximumBufferedCoordinate = vertexTolerance * MAXIMUM_BUFFERED_COORDINATE_CELLS;
    let featureCount = 0;
    let inputVertexCount = 0;
    let clippedVertexCount = 0;

    for (let tileRow = 0; tileRow < tiles.length; tileRow++) {
      const tile = tiles[tileRow];
      const {provider, tileId, coreBounds, coordinates, transform, featureIdIsStable} = tile;
      const name = `tiles[${tileRow}]`;
      validateRequirement(
        id,
        typeof provider === 'string' && provider.trim().length > 0,
        `${name}.provider must be nonempty`
      );
      validateRequirement(
        id,
        typeof tileId === 'string' && tileId.trim().length > 0,
        `${name}.tileId must be nonempty`
      );
      const tileKey = JSON.stringify([provider, tileId]);
      validateRequirement(
        id,
        !tileKeys.has(tileKey),
        `${name}.tileId must be unique within provider`
      );
      tileKeys.add(tileKey);
      validateRequirement(
        id,
        coordinates === 'planar' || coordinates === 'wgs84',
        `${name}.coordinates must be planar or wgs84`
      );
      validateRequirement(
        id,
        featureIdIsStable === undefined || typeof featureIdIsStable === 'boolean',
        `${name}.featureIdIsStable must be boolean when supplied`
      );
      validateRequirement(
        id,
        Array.isArray(coreBounds) &&
          coreBounds.length === 4 &&
          coreBounds.every(Number.isFinite) &&
          coreBounds[0] < coreBounds[2] &&
          coreBounds[1] < coreBounds[3] &&
          (coordinates !== 'wgs84' || coreBounds[2] - coreBounds[0] <= 360),
        `${name}.coreBounds must be four finite ordered XY bounds of positive area (at most 360 degrees wide for wgs84)`
      );

      const scale = transform?.scale ?? [1, 1];
      const translation = transform?.translation ?? [0, 0];
      validateRequirement(
        id,
        scale.length === 2 &&
          Number.isFinite(scale[0]) &&
          Number.isFinite(scale[1]) &&
          scale[0] !== 0 &&
          scale[1] !== 0,
        `${name}.transform.scale must contain two finite nonzero values`
      );
      validateRequirement(
        id,
        translation.length === 2 &&
          Number.isFinite(translation[0]) &&
          Number.isFinite(translation[1]),
        `${name}.transform.translation must contain two finite values`
      );
      function normalize(position: TilePosition, path: string): TilePosition {
        let [x, y] = position;
        if (coordinates === 'wgs84') {
          validateRequirement(id, Math.abs(y) < 90, `${path} latitude must be in (-90, 90)`);
          // Use the unclamped projection so buffered edges still cross polar core boundaries
          // at their original Mercator intersections.
          const world = lngLatToWorld([x, y]);
          x = (world[0] - MERCATOR_WORLD_CENTER) / EPSG3857_UNITS_PER_METER;
          y = (world[1] - MERCATOR_WORLD_CENTER) / EPSG3857_UNITS_PER_METER;
        }
        const localX = x * scale[0] + translation[0];
        const localY = y * scale[1] + translation[1];
        validateRequirement(
          id,
          Math.abs(localX) <= maximumBufferedCoordinate &&
            Math.abs(localY) <= maximumBufferedCoordinate,
          `${path} normalized XY must be finite and within 2^24 vertexTolerance cells of zero`
        );
        return [localX, localY];
      }
      const firstCorner = normalize([coreBounds[0], coreBounds[1]], `${name}.coreBounds`);
      const lastCorner = normalize([coreBounds[2], coreBounds[3]], `${name}.coreBounds`);
      const bounds = [
        Math.min(firstCorner[0], lastCorner[0]),
        Math.min(firstCorner[1], lastCorner[1]),
        Math.max(firstCorner[0], lastCorner[0]),
        Math.max(firstCorner[1], lastCorner[1])
      ] as const;
      validateRequirement(
        id,
        bounds[0] < bounds[2] && bounds[1] < bounds[3],
        `${name}.coreBounds must retain positive area after normalization`
      );
      const features = readTileFeatures(id, name, tile.data);
      featureCount += features.length;
      validateMaximumCount(id, 'tiles total feature count', featureCount, MAXIMUM_FEATURE_COUNT);
      for (let sourceFeatureRow = 0; sourceFeatureRow < features.length; sourceFeatureRow++) {
        const feature = features[sourceFeatureRow];
        const geometry = feature.geometry;
        if (geometry?.type !== 'Polygon' && geometry?.type !== 'MultiPolygon') continue;
        const path = `${name}.data feature ${sourceFeatureRow} geometry.coordinates`;
        validateRequirement(
          id,
          Array.isArray(geometry.coordinates),
          `${path} must be a polygon coordinate array`
        );
        const polygons =
          geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
        const clippedPolygons: TilePosition[][][] = [];
        for (const polygon of polygons) {
          validateRequirement(
            id,
            Array.isArray(polygon),
            `${path} must contain polygon ring arrays`
          );
          const clippedRings: TilePosition[][] = [];
          let shellRetained = false;
          for (let ringRow = 0; ringRow < polygon.length; ringRow++) {
            const ring = polygon[ringRow];
            validateRequirement(
              id,
              Array.isArray(ring) && ring.length >= 3,
              `${path} rings must contain at least three XY positions`
            );
            inputVertexCount += ring.length;
            validateMaximumCount(
              id,
              'tiles input vertex count',
              inputVertexCount,
              MAXIMUM_INPUT_VERTEX_COUNT
            );
            const positions = ring.map((position: unknown) => {
              validateRequirement(
                id,
                Array.isArray(position) &&
                  position.length === 2 &&
                  Number.isFinite(position[0]) &&
                  Number.isFinite(position[1]),
                `${path} positions must contain two finite XY ordinates`
              );
              return normalize([position[0], position[1]], path);
            });
            if (sameTilePosition(positions[0], positions[positions.length - 1])) positions.pop();
            validateRequirement(
              id,
              positions.length >= 3,
              `${path} rings must contain at least three positions before closure`
            );
            const clipped = clipTileRing(positions, bounds);
            if (ringRow === 0) shellRetained = clipped.length > 0;
            if (shellRetained && clipped.length) {
              clippedVertexCount += clipped.length;
              validateMaximumCount(
                id,
                'tiles clipped vertex count',
                clippedVertexCount,
                MAXIMUM_CLIPPED_VERTEX_COUNT
              );
              clippedRings.push(clipped);
            }
          }
          if (clippedRings.length) clippedPolygons.push(clippedRings);
        }
        if (!clippedPolygons.length) continue;

        const layerValue = feature.properties?.[layerProperty];
        const layer =
          typeof layerValue === 'string' && layerValue.trim().length ? layerValue : null;
        const featureId = getDecodedId(
          featureIdProperty === undefined ? feature.id : feature.properties?.[featureIdProperty]
        );
        const identity =
          layer !== null &&
          featureId !== null &&
          (featureIdProperty !== undefined || featureIdIsStable === true)
            ? Object.freeze({provider, layer, featureId})
            : null;
        const key = identity && JSON.stringify([provider, layer, featureId]);
        let group = key !== null ? keyedGroups.get(key) : undefined;
        if (!group) {
          group = makeGroup(identity);
          groups.push(group);
          if (key !== null) keyedGroups.set(key, group);
        }
        group.sources.push(Object.freeze({provider, tileId, sourceFeatureRow, layer, featureId}));
        const {positions, featureOffsets, polygonOffsets, ringOffsets} = group.geometry;
        for (const polygon of clippedPolygons) {
          for (const ring of polygon) {
            for (let vertex = 0; vertex < ring.length; vertex++) {
              const [x, y] = ring[vertex];
              const [previousX, previousY] = ring[vertex === 0 ? ring.length - 1 : vertex - 1];
              validateRequirement(
                id,
                Math.abs(x) <= maximumLocalCoordinate && Math.abs(y) <= maximumLocalCoordinate,
                `${path} clipped XY must be within 2^21 vertexTolerance cells of zero`
              );
              const snappedX = snapTileOrdinate(x, vertexTolerance);
              const snappedY = snapTileOrdinate(y, vertexTolerance);
              group.movedVertex ||= snappedX !== x || snappedY !== y;
              group.hasObliqueEdge ||= previousX !== x && previousY !== y;
              positions.push(snappedX, snappedY);
            }
            ringOffsets.push(positions.length / 2);
          }
          polygonOffsets.push(ringOffsets.length - 1);
        }
        featureOffsets.push(polygonOffsets.length - 1);
      }
    }
    this.groups = Object.freeze(
      groups.map(group =>
        Object.freeze({
          identity: group.identity,
          sources: Object.freeze(group.sources),
          // A hot pixel can reroute an on-grid oblique edge even within a single uncut ring.
          approximation: Number(group.movedVertex || group.hasObliqueEdge),
          geometry: Object.freeze({
            positions: Object.freeze(group.geometry.positions),
            featureOffsets: Object.freeze(group.geometry.featureOffsets),
            polygonOffsets: Object.freeze(group.geometry.polygonOffsets),
            ringOffsets: Object.freeze(group.geometry.ringOffsets)
          })
        })
      )
    );
    Object.freeze(this);
  }
}
