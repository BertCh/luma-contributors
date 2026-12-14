// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {buffer} from '@turf/buffer';
import type {MapFeature} from './features';
import {crossesAntimeridian} from './projection';

/** Load this module on demand to keep Turf's geometry engine out of other map operations. */
export function bufferFeatures(features: readonly MapFeature[], meters: number): MapFeature[] {
  if (!Number.isFinite(meters) || meters <= 0) {
    throw new Error('Buffer distance must be a positive finite number of meters.');
  }
  return features.map((feature, index) => {
    const {bbox: _bounds, ...geometry} = feature.geometry;
    const result = buffer(geometry, meters, {units: 'meters'});
    if (!result) throw new Error(`Could not buffer feature ${index + 1}.`);
    const polygons =
      result.geometry.type === 'Polygon'
        ? [result.geometry.coordinates]
        : result.geometry.coordinates;
    if (polygons.some(polygon => polygon.some(crossesAntimeridian))) {
      throw new Error(
        `The buffer for feature ${index + 1} crosses the antimeridian. Use a smaller buffer or a great-circle distance query for points.`
      );
    }
    const buffered: MapFeature = {
      type: 'Feature',
      geometry: result.geometry,
      properties: {...feature.properties}
    };
    if (feature.id !== undefined) buffered.id = feature.id;
    return buffered;
  });
}
