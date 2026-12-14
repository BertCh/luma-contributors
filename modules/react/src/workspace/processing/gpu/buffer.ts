// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import {getGeometryChangedFieldSummary} from '../../operations';
import type {ToolImplementation} from '../types';
import {createVectorOutputBudget} from '../vector-rows';
import {
  BUFFER_RING_VERTICES,
  getBufferSelectionIssue,
  getPointBufferSizing,
  supportsBufferSelection,
  type BufferSurfaceGeometry
} from './gv-2-buffer-plan';
import {getPlanarTurn, getSelectedFeatures, getVectorDevice, runVectorGraph} from './gv-2-graph';
import {samePlanarPosition} from './gv-2-limits';
import {readFloat32Buffer} from './pack';

type PointFeature = MapFeature & {geometry: GeoJSON.Point};
type SurfaceFeature = MapFeature & {geometry: BufferSurfaceGeometry};

function buildBufferedFeature(feature: MapFeature, geometry: MapFeature['geometry']): MapFeature {
  return {
    type: 'Feature',
    ...(feature.id === undefined ? {} : {id: feature.id}),
    properties: {...feature.properties},
    geometry
  };
}

export function assemblePointBuffers(features: readonly PointFeature[], offsets: Float32Array) {
  if (offsets.length !== features.length * BUFFER_RING_VERTICES * 2)
    throw new Error('GPUPointBuffer returned an incomplete ring.');
  return features.map((feature, index) => {
    const [longitude, latitude] = feature.geometry.coordinates;
    // GPU bearings advance clockwise from north. Publish an exterior ring counterclockwise.
    const ring: number[][] = [];
    let second: number[] | undefined;
    let noncollinear = false;
    for (let vertex = 0; vertex < BUFFER_RING_VERTICES; vertex++) {
      const offset =
        2 *
        (index * BUFFER_RING_VERTICES + ((BUFFER_RING_VERTICES - vertex) % BUFFER_RING_VERTICES));
      const position = [longitude + offsets[offset], latitude + offsets[offset + 1]];
      if (!Number.isFinite(position[0]) || !Number.isFinite(position[1]))
        throw new Error('GPUPointBuffer returned a non-finite vertex. Choose CPU.');
      if (vertex && !noncollinear) {
        if (second) noncollinear = getPlanarTurn(ring[0], second, position) !== 0;
        else if (!samePlanarPosition(ring[0], position)) second = position;
      }
      ring.push(position);
    }
    if (!noncollinear)
      throw new Error(
        'GPUPointBuffer could not resolve the buffer radius at this point. Choose CPU.'
      );
    return buildBufferedFeature(feature, {
      type: 'Polygon',
      coordinates: [[...ring, [...ring[0]]]]
    });
  });
}

const buffer: ToolImplementation = {
  contributors: ['GPUPointBuffer', 'GPUBufferSurface'],
  difference:
    'Point rings use spherical distances in float32. Line and polygon buffers use a local meter projection with boundaries snapped to a fine grid, so near-edge containment can differ from CPU.',
  supports: supportsBufferSelection,
  async run(input) {
    const device = getVectorDevice(input, 'Buffer');
    const {signal, progress, values, layer} = input;
    const selected = getSelectedFeatures(input, 'Select at least one feature.');
    const meters = Number(values['meters']);
    const radius = Math.fround(meters);
    if (!Number.isFinite(radius) || radius <= 0)
      throw new Error('Buffer distance must be a positive finite number of meters in float32.');
    const selectionIssue = getBufferSelectionIssue(input);
    if (selectionIssue) throw new Error(selectionIssue);
    const points: {index: number; feature: PointFeature}[] = [];
    const surfaces: {index: number; feature: SurfaceFeature}[] = [];
    for (const [index, feature] of selected.entries()) {
      if (feature.geometry.type === 'Point') points.push({index, feature: feature as PointFeature});
      else surfaces.push({index, feature: feature as SurfaceFeature});
    }
    // A buffered feature retains exactly the source feature's attributes, even
    // when the contributor returns several polygons for it.
    const getCells = (fieldCount: number) => selected.length * (1 + 2 * fieldCount);
    createVectorOutputBudget(input).check(selected.length, getCells(layer.keys.length), () => {
      const fields = new Set<string>();
      for (const feature of selected) {
        for (const field of Object.keys(feature.properties)) fields.add(field);
      }
      return getCells(fields.size);
    });
    const {offsetWords} = getPointBufferSizing(points.length);
    const summary = getGeometryChangedFieldSummary(layer, input.rows);
    const {GPUPointBuffer, getGPUPointBufferParameterValues, GPU_POINT_BUFFER_EARTH_RADIUS_METERS} =
      await import('@luma-contributors/analysis/geospatial-analysis');
    const {checkBufferGeometry, planBufferSurface, runBufferSurface} = await import(
      './gv-2-buffer-surface'
    );
    signal.throwIfAborted();
    const plans = surfaces.map(({feature}) => planBufferSurface(device, feature.geometry));
    const packedPoints = new Float32Array(points.length * 2);
    for (const [index, {feature}] of points.entries()) {
      const [longitude, latitude] = feature.geometry.coordinates;
      const poleDistance = Math.fround(
        (((90 - Math.abs(Math.fround(latitude))) * Math.PI) / 180) *
          GPU_POINT_BUFFER_EARTH_RADIUS_METERS
      );
      if (!(radius < poleDistance))
        throw new Error(
          `The buffer for feature ${points[index].index + 1} reaches a pole. Use a smaller buffer or a great-circle distance query.`
        );
      packedPoints.set([longitude, latitude], 2 * index);
    }
    const features = new Array<MapFeature>(selected.length);
    const passes = surfaces.length + Number(points.length > 0);
    let completed = 0;
    if (points.length) {
      progress?.(0, 'Computing point buffers on WebGPU');
      const offsets = await runVectorGraph(
        device,
        signal,
        'workspace-point-buffer',
        async ({graph, storage, submit}) => {
          const output = storage('offsets', 'float32x2', offsetWords);
          graph.add(
            new GPUPointBuffer({
              points: storage('positions', 'float32x2', packedPoints).view,
              parameters: storage('radius', 'float32', getGPUPointBufferParameterValues(radius))
                .view,
              offsets: output.view,
              verticesPerRing: BUFFER_RING_VERTICES,
              spatialContext: {
                coordinateSpace: 'longitude-latitude',
                metric: 'great-circle',
                units: 'meters'
              }
            })
          );
          await submit();
          return readFloat32Buffer(output.buffer, signal, offsetWords);
        }
      );
      const buffered = assemblePointBuffers(
        points.map(({feature}) => feature),
        offsets
      );
      for (const [index, point] of points.entries()) {
        checkBufferGeometry(buffered[index].geometry, point.index);
        features[point.index] = buffered[index];
      }
      completed++;
    }
    for (const [surfaceIndex, {index, feature}] of surfaces.entries()) {
      signal.throwIfAborted();
      progress?.(completed / passes, 'Computing buffer surfaces on WebGPU');
      const geometry = await runBufferSurface(
        input,
        device,
        feature,
        feature.geometry,
        plans[surfaceIndex],
        radius,
        index
      );
      features[index] = buildBufferedFeature(feature, geometry);
      completed++;
    }
    progress?.(1, 'Buffers complete');
    signal.throwIfAborted();
    const contributors = [
      points.length ? 'GPUPointBuffer' : '',
      surfaces.length ? 'GPUBufferSurface' : ''
    ].filter(Boolean);
    return {
      name: `Buffer · ${meters} m`,
      source: `${layer.name} · ${selected.length.toLocaleString()} features · WebGPU ${contributors.join(', ')}`,
      features,
      ...(summary && {summary}),
      style: {field: '', opacity: 0.45, color: '#8659bf'}
    };
  }
};

export default buffer;
