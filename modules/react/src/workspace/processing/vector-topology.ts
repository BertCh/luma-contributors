// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GeometryCollection, Geometry} from 'geojson';
import type {MapFeature} from '../../map/features';
import {crossesAntimeridian} from '../../map/projection';
import type {ToolRun} from './types';

type Shape = MapFeature['geometry'];

// Minimum public surface of JSTS 2.7.1 used by the GIS. Keep its untyped CommonJS
// boundary local and load the geometry engine only when running a topology operation.
export type TopologyGeometry = {
  getEnvelopeInternal(): unknown;
  getGeometryType(): string;
  getNumGeometries(): number;
  getGeometryN(index: number): TopologyGeometry;
  getDimension(): number;
  isEmpty(): boolean;
  isValid(): boolean;
  getInteriorPoint(): TopologyGeometry;
  getCentroid(): TopologyGeometry;
  convexHull(): TopologyGeometry;
  union(): TopologyGeometry;
  intersection(other: TopologyGeometry): TopologyGeometry;
  difference(other: TopologyGeometry): TopologyGeometry;
  intersects(other: TopologyGeometry): boolean;
  relate(other: TopologyGeometry, pattern: string): boolean;
  buffer(distance: number): TopologyGeometry;
};

type TopologyEngine = {
  io: {
    GeoJSONReader: new () => {read(geometry: Geometry): TopologyGeometry};
    GeoJSONWriter: new () => {write(geometry: TopologyGeometry): Shape | GeometryCollection};
  };
  index: {
    strtree: {
      STRtree: new () => {
        insert(envelope: unknown, index: number): void;
        query(envelope: unknown): {toArray(): number[]};
      };
    };
  };
  operation: {
    valid: {
      IsValidOp: new (
        shape: TopologyGeometry
      ) => {
        getValidationError(): {toString(): string} | null;
      };
    };
  };
  simplify: {
    TopologyPreservingSimplifier: {
      simplify(shape: TopologyGeometry, tolerance: number): TopologyGeometry;
    };
  };
};

export function hasCrossingEdges(shape: Shape) {
  if (shape.type === 'Point' || shape.type === 'MultiPoint') return false;
  const lines =
    shape.type === 'LineString'
      ? [shape.coordinates]
      : shape.type === 'MultiPolygon'
        ? shape.coordinates.flat()
        : shape.coordinates;
  return lines.some(crossesAntimeridian);
}

function checkLongitude(shape: Shape) {
  if (hasCrossingEdges(shape))
    throw new Error('Split edges that cross the date line before a planar operation.');
}

export async function loadTopology({signal}: ToolRun) {
  signal.throwIfAborted();
  // @ts-expect-error JSTS 2.7.1 does not publish TypeScript declarations.
  const {default: engine}: {default: TopologyEngine} = await import('jsts');
  signal.throwIfAborted();
  const reader = new engine.io.GeoJSONReader();
  const writer = new engine.io.GeoJSONWriter();

  function read(geometry: Shape, validate = true) {
    checkLongitude(geometry);
    const shape = reader.read(geometry);
    if (validate && !shape.isValid())
      throw new Error('Invalid geometry. Run Check validity and repair the layer first.');
    return shape;
  }

  function collect(features: MapFeature[]) {
    const geometries = features.map(feature => {
      checkLongitude(feature.geometry);
      return feature.geometry;
    });
    return reader.read({type: 'GeometryCollection', geometries});
  }

  // A polygon overlap can contain both area and isolated boundary contacts. Keep
  // components of the requested dimension together as one feature and omit touches.
  function write(shape: TopologyGeometry, dimension = shape.getDimension()): Shape | undefined {
    if (shape.isEmpty() || shape.getDimension() !== dimension) return undefined;
    if (shape.getGeometryType() !== 'GeometryCollection') {
      const geometry = writer.write(shape);
      if (geometry.type === 'GeometryCollection') throw new Error('Unexpected multipart geometry.');
      return geometry;
    }
    const parts: Shape[] = [];
    for (let index = 0; index < shape.getNumGeometries(); index++) {
      const part = write(shape.getGeometryN(index), dimension);
      if (part) parts.push(part);
    }
    if (!parts.length) return undefined;
    if (parts.length === 1) return parts[0];
    if (dimension === 2)
      return {
        type: 'MultiPolygon',
        coordinates: parts.flatMap(part =>
          part.type === 'Polygon'
            ? [part.coordinates]
            : part.type === 'MultiPolygon'
              ? part.coordinates
              : []
        )
      };
    if (dimension === 1)
      return {
        type: 'MultiLineString',
        coordinates: parts.flatMap(part =>
          part.type === 'LineString'
            ? [part.coordinates]
            : part.type === 'MultiLineString'
              ? part.coordinates
              : []
        )
      };
    return {
      type: 'MultiPoint',
      coordinates: parts.flatMap(part =>
        part.type === 'Point'
          ? [part.coordinates]
          : part.type === 'MultiPoint'
            ? part.coordinates
            : []
      )
    };
  }

  function buildIndex(features: readonly MapFeature[]) {
    const tree = new engine.index.strtree.STRtree();
    const shapes = features.map((feature, index) => {
      const shape = read(feature.geometry);
      tree.insert(shape.getEnvelopeInternal(), index);
      return shape;
    });
    return {
      shapes,
      query(shape: TopologyGeometry) {
        return tree
          .query(shape.getEnvelopeInternal())
          .toArray()
          .sort((first, second) => first - second);
      }
    };
  }
  return {engine, read, write, collect, buildIndex};
}

export type Topology = Awaited<ReturnType<typeof loadTopology>>;
