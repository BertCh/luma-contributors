// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import {getGeometryChangedFieldSummary} from '../../operations';
import type {ToolImplementation} from '../types';
import {hasCrossingEdges} from '../vector-topology';
import {getSelectedFeatures, getVectorDevice, runVectorGraph} from './gv-2-graph';
import {getSimplifySelectionIssue, supportsSimplifySelection} from './gv-2-simplify-plan';
import {checkStatusWord, packLineVertices, readUint32Buffer} from './pack';

const EMPTY_SELECTION = 'No features remain. Check the layer extents and selection.';
type LineFeature = MapFeature & {geometry: GeoJSON.LineString};
type PolygonFeature = MapFeature & {geometry: GeoJSON.Polygon};

export function assembleSimplifiedLines(
  features: readonly LineFeature[],
  offsets: Uint32Array,
  kept: Uint32Array
) {
  let cursor = 0;
  const simplified = features.map((feature, index): MapFeature => {
    const begin = offsets[index];
    const end = offsets[index + 1];
    const coordinates: number[][] = [];
    let previous = begin - 1;
    while (cursor < kept.length && kept[cursor] < end) {
      const vertex = kept[cursor++];
      if (vertex <= previous)
        throw new Error('GPULineSimplification returned invalid vertex indices.');
      coordinates.push(feature.geometry.coordinates[vertex - begin]);
      previous = vertex;
    }
    if (
      coordinates.length < 2 ||
      coordinates[0] !== feature.geometry.coordinates[0] ||
      previous !== end - 1
    )
      throw new Error('GPULineSimplification returned a line with missing endpoints.');
    return {...feature, bbox: undefined, geometry: {type: 'LineString', coordinates}};
  });
  if (cursor !== kept.length)
    throw new Error('GPULineSimplification returned invalid vertex indices.');
  return simplified;
}

const simplify: ToolImplementation = {
  contributors: ['GPULineSimplification', 'GPUCoverageSimplification', 'GPUGeometryValidity'],
  difference:
    'WebGPU uses float32 tolerances and can choose different polygon corners at large tolerances. Choose CPU when line shortcuts must avoid creating new intersections.',
  supports: supportsSimplifySelection,
  async run(input) {
    const device = getVectorDevice(input, 'Simplify geometry');
    const {values, signal, progress, layer} = input;
    const selected = getSelectedFeatures(input, EMPTY_SELECTION);
    const selectionIssue = getSimplifySelectionIssue(input);
    if (selectionIssue) throw new Error(selectionIssue);
    const tolerance = Number(values['tolerance']);
    if (!Number.isFinite(tolerance) || tolerance < 0 || tolerance > 180)
      throw new RangeError('Simplification tolerance must be between 0 and 180 degrees.');
    const lines: {index: number; feature: LineFeature}[] = [];
    const polygons: {index: number; feature: PolygonFeature}[] = [];
    let lineVertexCount = 0;
    for (const [index, feature] of selected.entries()) {
      if (hasCrossingEdges(feature.geometry))
        throw new Error('Split edges that cross the date line before a planar operation.');
      if (feature.geometry.type === 'LineString') {
        lines.push({index, feature: feature as LineFeature});
        lineVertexCount += feature.geometry.coordinates.length;
      } else polygons.push({index, feature: feature as PolygonFeature});
    }
    const summary = getGeometryChangedFieldSummary(layer, input.rows);
    const {GPULineSimplification, getGPULineSimplificationParameterValues} = await import(
      '@luma-contributors/analysis/gpu-spatial-analysis'
    );
    const {planPolygonSimplification, runPolygonSimplification} = await import(
      './gv-2-simplify-polygons'
    );
    signal.throwIfAborted();
    const settings = getGPULineSimplificationParameterValues({tolerance: Math.fround(tolerance)});
    const polygonPlans = polygons.map(({feature}) =>
      planPolygonSimplification(device, feature.geometry)
    );
    const features = new Array<MapFeature>(selected.length);
    const passes = polygons.length + Number(lines.length > 0);
    let completed = 0;
    if (lines.length) {
      const data = packLineVertices({...input, rows: lines.map(({index}) => input.rows[index])});
      progress?.(0, 'Simplifying lines on WebGPU');
      const kept = await runVectorGraph(
        device,
        signal,
        'workspace-simplify-lines',
        async ({graph, storage, submit}) => {
          const count = storage('count', 'uint32', 1);
          const overflow = storage('overflow', 'uint32', 1);
          const converged = storage('converged', 'uint32', 1);
          const ids = storage('kept-vertices', 'uint32', lineVertexCount);
          graph.add(
            new GPULineSimplification({
              positions: storage('positions', 'float32x2', data.vertices).view,
              lineOffsets: storage('line-offsets', 'uint32', data.lineOffsets).view,
              importance: storage('importance', 'float32', lineVertexCount).view,
              parameters: storage('parameters', 'float32', settings).view,
              output: {
                ids: ids.view,
                status: {count: count.view, overflow: overflow.view, converged: converged.view}
              }
            })
          );
          await submit();
          checkStatusWord(
            await readUint32Buffer(overflow.buffer, signal, 1),
            'GPULineSimplification vertex capacity'
          );
          const [complete] = await readUint32Buffer(converged.buffer, signal, 1);
          if (complete !== 1)
            throw new Error('GPULineSimplification reached its iteration limit. Choose CPU.');
          const [keptCount] = await readUint32Buffer(count.buffer, signal, 1);
          if (keptCount > lineVertexCount)
            throw new Error('GPULineSimplification exceeded vertex capacity.');
          return readUint32Buffer(ids.buffer, signal, keptCount);
        }
      );
      const simplified = assembleSimplifiedLines(
        lines.map(({feature}) => feature),
        data.lineOffsets,
        kept
      );
      for (const [line, {index}] of lines.entries()) features[index] = simplified[line];
      completed++;
    }
    for (const [polygon, {index, feature}] of polygons.entries()) {
      signal.throwIfAborted();
      progress?.(completed / passes, 'Simplifying polygons on WebGPU');
      const geometry = await runPolygonSimplification(
        input,
        device,
        feature,
        settings,
        polygonPlans[polygon]
      );
      features[index] = {...feature, bbox: undefined, geometry};
      completed++;
    }
    for (const feature of features) {
      if (hasCrossingEdges(feature.geometry))
        throw new Error(
          'Simplification created an edge across the date line. Choose CPU or a smaller tolerance.'
        );
    }
    progress?.(1, 'Simplification complete');
    signal.throwIfAborted();
    const contributors = [
      lines.length ? 'GPULineSimplification' : '',
      polygons.length ? 'GPUCoverageSimplification, GPUGeometryValidity' : ''
    ].filter(Boolean);
    return {
      name: 'Simplify geometry · ' + layer.name,
      source: `${layer.name} · WebGPU ${contributors.join(', ')} · ${values['tolerance']}° · planar longitude/latitude`,
      features,
      ...(summary && {summary}),
      style: {field: layer.style.field}
    };
  }
};

export default simplify;
