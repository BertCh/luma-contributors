// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  Field,
  FixedSizeList,
  Float64,
  List,
  makeData,
  RecordBatch,
  Schema,
  Struct,
  Table
} from 'apache-arrow';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {readRasterParameterOrigin} from '../raster-band-utils';
import type {GPURasterMaskPolygonsSettings} from './mask-polygons-parameters';

/** Geometry readback and the live counts from GPURasterMaskPolygons output status. */
export type GPURasterMaskPolygonsReadback = {
  positions: Float32Array;
  ringOffsets: Uint32Array;
  polygonOffsets: Uint32Array;
  count: number;
  ringCount: number;
  vertexCount: number;
};

type PolygonColumn = List<List<FixedSizeList<Float64>>>;

/**
 * Materializes the retained polygons as an Arrow table with one native `geoarrow.polygon`
 * geometry column. Copies only the live prefix and widens interleaved XY to float64.
 * Supply the origin used to pack the GPU parameters to restore absolute coordinates.
 * Omit it to keep the frame of the input positions. Throws if restoring the origin makes
 * an absolute coordinate nonfinite or rounds distinct endpoints of a ring edge to the same XY.
 */
export function materializeGPURasterMaskPolygonsGeoArrow(
  readback: GPURasterMaskPolygonsReadback,
  settings: GPURasterMaskPolygonsSettings = {}
): Table<{geometry: PolygonColumn}> {
  const id = 'materializeGPURasterMaskPolygonsGeoArrow';
  const {positions, polygonOffsets, ringOffsets, count, ringCount, vertexCount} = readback;
  const [originX, originY] = readRasterParameterOrigin(id, settings.localOrigin);
  const maximumOffset = 0x7fffffff; // Native Arrow List uses signed 32-bit offsets.
  validateCapacity(id, 'count', count, 0, Math.min(polygonOffsets.length - 1, maximumOffset));
  validateCapacity(id, 'ringCount', ringCount, 0, Math.min(ringOffsets.length - 1, maximumOffset));
  validateCapacity(
    id,
    'vertexCount',
    vertexCount,
    0,
    Math.min(Math.floor(positions.length / 2), maximumOffset)
  );
  validateRequirement(
    id,
    polygonOffsets[0] === 0 && polygonOffsets[count] === ringCount,
    'polygonOffsets must start at zero and terminate at ringCount'
  );
  validateRequirement(
    id,
    ringOffsets[0] === 0 && ringOffsets[ringCount] === vertexCount,
    'ringOffsets must start at zero and terminate at vertexCount'
  );
  for (let polygon = 0; polygon < count; polygon++) {
    validateRequirement(
      id,
      polygonOffsets[polygon] < polygonOffsets[polygon + 1] &&
        polygonOffsets[polygon + 1] <= ringCount,
      'polygonOffsets must increase within ringCount'
    );
  }
  for (let ring = 0; ring < ringCount; ring++) {
    const start = ringOffsets[ring];
    const end = ringOffsets[ring + 1];
    validateRequirement(
      id,
      end >= start + 4 && end <= vertexCount,
      'ringOffsets must increase by at least four vertices within vertexCount'
    );
    validateRequirement(
      id,
      positions[2 * start] === positions[2 * (end - 1)] &&
        positions[2 * start + 1] === positions[2 * (end - 1) + 1],
      'positions must close each ring with the same XY'
    );
  }
  const coordinates = new Float64Array(2 * vertexCount);
  for (let ring = 0; ring < ringCount; ring++) {
    const startWord = 2 * ringOffsets[ring];
    const endWord = 2 * ringOffsets[ring + 1];
    for (let word = startWord; word < endWord; word += 2) {
      const x = positions[word] + originX;
      const y = positions[word + 1] + originY;
      validateRequirement(
        id,
        Number.isFinite(x) && Number.isFinite(y),
        'positions plus localOrigin must be finite'
      );
      if (word > startWord && x === coordinates[word - 2] && y === coordinates[word - 1]) {
        validateRequirement(
          id,
          positions[word] === positions[word - 2] && positions[word + 1] === positions[word - 1],
          'localOrigin must preserve distinct edge endpoints in float64 absolute coordinates'
        );
      }
      coordinates[word] = x;
      coordinates[word + 1] = y;
    }
  }

  const double = new Float64();
  const pointType = new FixedSizeList(2, new Field('xy', double, false));
  const ringType = new List(new Field('vertices', pointType, false));
  const polygonType = new List(new Field('rings', ringType, false));
  const field = new Field(
    'geometry',
    polygonType,
    false,
    new Map([['ARROW:extension:name', 'geoarrow.polygon']])
  );
  const points = makeData({
    type: pointType,
    length: vertexCount,
    child: makeData({type: double, data: coordinates})
  });
  const rings = makeData({
    type: ringType,
    length: ringCount,
    valueOffsets: Int32Array.from(ringOffsets.subarray(0, ringCount + 1)),
    child: points
  });
  const polygons = makeData({
    type: polygonType,
    length: count,
    valueOffsets: Int32Array.from(polygonOffsets.subarray(0, count + 1)),
    child: rings
  });
  const schema = new Schema<{geometry: PolygonColumn}>([field]);
  const batch = new RecordBatch(
    schema,
    makeData({
      type: new Struct(schema.fields),
      length: count,
      children: [polygons]
    })
  );
  return new Table(schema, [batch]);
}
