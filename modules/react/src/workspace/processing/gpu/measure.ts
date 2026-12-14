// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EARTH_CIRCUMFERENCE_METERS, getGeometryKind} from '../../../map/projection';
import type {MapFeature} from '../../../map/features';
import {getInputKind} from '../../input-kind';
import {requireOutputFields} from '../vector-common';
import type {ToolImplementation, ToolRun} from '../types';
import {selectGeometryBatches, supportsGeometrySelection} from './gv-1-admission';
import {getPreservedFieldSummary} from './gv-7-precision';

const CONTRIBUTOR = 'GPUGeometryMeasures';
const MEASUREMENT_FIELDS = ['lengthMeters', 'areaSquareMeters'];

function hasSlantedPolygonWithHoles(feature: MapFeature | undefined) {
  const geometry = feature?.geometry;
  if (geometry?.type !== 'Polygon' && geometry?.type !== 'MultiPolygon') return false;
  const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
  return polygons.some(
    polygon =>
      polygon.length > 1 &&
      polygon.some(ring =>
        ring.some(
          ([longitude, latitude], index) =>
            index > 0 && longitude !== ring[index - 1][0] && latitude !== ring[index - 1][1]
        )
      )
  );
}

export function publishMeasurements(
  {layer, rows}: ToolRun,
  lengths: readonly (number | null)[],
  areas: readonly (number | null)[]
) {
  return {
    name: `Measurements · ${layer.name}`,
    source: `${layer.name} · ${rows.length.toLocaleString()} features · WebGPU · ${CONTRIBUTOR}`,
    style: {
      ...layer.style,
      field: getInputKind(layer, rows) === 'polygon' ? 'areaSquareMeters' : 'lengthMeters'
    },
    summary: getPreservedFieldSummary(layer, MEASUREMENT_FIELDS),
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      const kind = getGeometryKind(feature);
      const lengthMeters = kind === 'point' ? null : lengths[index];
      const areaSquareMeters = kind === 'polygon' ? areas[index] : null;
      if (lengthMeters !== null && !Number.isFinite(lengthMeters))
        throw new Error(
          `WebGPU produced an incomplete measurement for row ${row + 1}. Choose CPU.`
        );
      if (
        kind === 'polygon' &&
        !(areaSquareMeters !== null && Number.isFinite(areaSquareMeters) && areaSquareMeters > 0)
      )
        throw new Error(`WebGPU could not resolve polygon area at row ${row + 1}. Choose CPU.`);
      return {...feature, properties: {...feature.properties, lengthMeters, areaSquareMeters}};
    })
  };
}

const measure: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU uses float32 spherical measurements and approximates area along slanted edges. Use CPU for polygons with both holes and slanted edges, uncapped polar rings, or ambiguous half-world edges.',
  supports: input =>
    supportsGeometrySelection(input, 'measure') &&
    !input.rows.some(row => hasSlantedPolygonWithHoles(input.layer.features[row])),
  async run(input) {
    const {layer, signal, progress} = input;
    signal.throwIfAborted();
    const [
      {GPUGeometryMeasures},
      {bindGeometry, bindPolygonParts, getGeometryDevice, packGeometryBatch, runGeometryGraph},
      {checkStatusWord, readFloat32Buffer, readUint32Buffer}
    ] = await Promise.all([
      import('@luma-contributors/analysis/gpu-spatial-analysis'),
      import('./gv-1-geometry'),
      import('./pack')
    ]);
    const {limits} = getGeometryDevice(input);
    requireOutputFields(layer, MEASUREMENT_FIELDS);
    const {batches} = selectGeometryBatches(input, 'measure', limits);
    if (batches.polygon.rows.some(row => hasSlantedPolygonWithHoles(layer.features[row])))
      throw new Error('Choose CPU to measure polygons with both holes and slanted edges.');
    const lengths = new Array<number | null>(input.rows.length);
    const areas = new Array<number | null>(input.rows.length);
    let completed = batches.point.rows.length;
    for (const kind of ['line', 'polygon'] as const) {
      const {rows, outputRows} = batches[kind];
      const count = rows.length;
      if (count === 0) continue;
      signal.throwIfAborted();
      progress?.(completed / input.rows.length, `Packing ${kind} coordinates`);
      signal.throwIfAborted();
      const geometry = packGeometryBatch({...input, rows}, kind, 'geographic');
      const result = await runGeometryGraph(input, 'measure', async resources => {
        const {graph, storage, submit} = resources;
        const length = storage('lengths', 'float32', count);
        const area = kind === 'polygon' ? storage('areas', 'float32', count) : undefined;
        const invalid = storage('invalid-count', 'uint32', 1);
        const layout = bindGeometry(resources, geometry);
        const parts =
          layout.geometryType === 'polygons'
            ? bindPolygonParts(resources, layout, geometry.featureOffsets)
            : undefined;
        const partAreas = parts && storage('part-areas', 'float32', parts.groups.length);
        graph.add(
          new GPUGeometryMeasures({
            ...(parts?.polygons ?? layout),
            spatialContext: {
              coordinateSpace: 'longitude-latitude',
              units: 'meters',
              metric: 'great-circle',
              edgeModel: 'linear',
              sphereRadius: EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI)
            },
            output: {
              lengths: parts ? undefined : length.view,
              areas: partAreas?.view ?? area?.view,
              status: {invalidCount: invalid.view}
            },
            ...(parts && {
              groupIds: parts.groupIds,
              groupCount: parts.groupCount,
              groupOutput: {lengths: length.view, areas: area?.view}
            })
          })
        );
        progress?.((completed + count * 0.4) / input.rows.length, 'Measuring geometry on WebGPU');
        await submit();
        checkStatusWord(
          await readUint32Buffer(invalid.buffer, signal, 1),
          `${CONTRIBUTOR} (choose CPU for uncapped polar rings or ambiguous edges)`
        );
        if (parts && partAreas) {
          const sizes = await readFloat32Buffer(partAreas.buffer, signal, parts.groups.length);
          const unresolved = sizes.findIndex(size => !Number.isFinite(size) || size <= 0);
          if (unresolved !== -1)
            throw new Error(
              `WebGPU could not resolve polygon area at row ${rows[parts.groups[unresolved]] + 1}. Choose CPU.`
            );
        }
        return {
          lengths: await readFloat32Buffer(length.buffer, signal, count),
          areas: area && (await readFloat32Buffer(area.buffer, signal, count))
        };
      });
      for (const [index, outputRow] of outputRows.entries()) {
        lengths[outputRow] = result.lengths[index];
        areas[outputRow] = result.areas?.[index] ?? null;
      }
      completed += count;
    }
    getGeometryDevice(input);
    progress?.(1, 'Measurements ready');
    signal.throwIfAborted();
    return publishMeasurements(input, lengths, areas);
  }
};

export default measure;
