// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PolygonDataset} from '../statistics/types';
import type {MapFeature} from './features';

export function packMapPolygons(features: readonly MapFeature[]): PolygonDataset {
  const vertices: number[] = [];
  const ringOffsets = [0];
  const polygonOffsets = [0];
  const featureOffsets = [0];
  const sourcePositions = new Map<string, readonly [number, number]>();
  for (const [index, {geometry}] of features.entries()) {
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('Spatial weights require polygon features.');
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) {
      for (const ring of polygon) {
        for (const [longitude, latitude] of ring) {
          const packedLongitude = Math.fround(longitude);
          const packedLatitude = Math.fround(latitude);
          const key = `${packedLongitude},${packedLatitude}`;
          const source = sourcePositions.get(key);
          if (source && (source[0] !== longitude || source[1] !== latitude)) {
            throw new RangeError(
              `Float32 coordinate collision in feature ${index + 1}: [${source.join(', ')}] and [${longitude}, ${latitude}] both pack to [${packedLongitude}, ${packedLatitude}].`
            );
          }
          if (!source) sourcePositions.set(key, [longitude, latitude]);
          vertices.push(packedLongitude, packedLatitude);
        }
        ringOffsets.push(vertices.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    featureOffsets.push(polygonOffsets.length - 1);
  }
  return {
    count: features.length,
    vertices: new Float32Array(vertices),
    ringOffsets: new Uint32Array(ringOffsets),
    polygonOffsets: new Uint32Array(polygonOffsets),
    featureOffsets: new Uint32Array(featureOffsets),
    columns: {}
  };
}
