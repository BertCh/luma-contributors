// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {ToolImplementation, ToolRun} from '../types';
import {hasCrossingEdges} from '../vector-topology';
import {getPlanarTurn, getSelectedFeatures, getVectorDevice, runVectorGraph} from './gv-2-graph';
import {checkGeometryCapacity, getGeometryPaths} from './gv-2-limits';
import {checkStatusWord, readUint32Buffer} from './pack';

const CONTRIBUTOR = 'GPUGroupConvexHull';
const EMPTY_SELECTION = 'No features remain. Check the layer extents and selection.';

type HullGroup = {value: unknown; featureCount: number; vertexCount: number};
type HullInput = Pick<ToolRun, 'layer' | 'layers' | 'rows' | 'kind' | 'values'>;

export function packHullGroups(
  input: HullInput,
  limits: Parameters<typeof checkGeometryCapacity>[1]
) {
  const selected = getSelectedFeatures(input, EMPTY_SELECTION);
  const field = input.values['field'];
  const groups: HullGroup[] = [];
  const labelsByValue = new Map<unknown, number>();
  let vertexCount = 0;
  const paths = selected.map(feature => {
    if (hasCrossingEdges(feature.geometry))
      throw new Error('Split edges that cross the date line before a planar operation.');
    const value =
      field && Object.hasOwn(feature.properties, String(field))
        ? (feature.properties[String(field)] ?? null)
        : null;
    if (value !== null && typeof value === 'object')
      throw new Error('Choose a grouping field containing simple values.');
    let label = labelsByValue.get(value);
    if (label === undefined) {
      label = groups.length;
      labelsByValue.set(value, label);
      groups.push({value, featureCount: 0, vertexCount: 0});
    }
    const paths = getGeometryPaths(feature.geometry);
    const count = paths.reduce((total, path) => total + path.length, 0);
    groups[label].featureCount++;
    groups[label].vertexCount += count;
    vertexCount += count;
    return {paths, label};
  });
  if (vertexCount > 2 ** 24 - 1)
    throw new RangeError(CONTRIBUTOR + ' exceeds its 16,777,215 vertex row limit. Choose CPU.');
  checkGeometryCapacity(
    CONTRIBUTOR,
    limits,
    8 * (vertexCount + groups.length),
    192 * vertexCount + 96 * groups.length
  );
  const positions = new Float32Array(vertexCount * 2);
  const labels = new Uint32Array(vertexCount);
  const originals: number[][] = [];
  const origin = paths[0]?.paths[0]?.[0];
  if (!origin || groups.some(group => !group.vertexCount))
    throw new Error('Unable to combine the selected geometries.');
  for (const entry of paths) {
    for (const path of entry.paths) {
      for (const position of path) {
        if (!Number.isFinite(position[0]) || !Number.isFinite(position[1]))
          throw new Error('Convex hull requires finite coordinates.');
        const index = originals.length;
        originals.push(position);
        labels[index] = entry.label;
        positions[2 * index] = position[0] - origin[0];
        positions[2 * index + 1] = position[1] - origin[1];
      }
    }
  }
  return {positions, labels, originals, groups, field};
}

function isConvexRing(vertices: readonly number[][]) {
  let directionTurns = 0;
  for (const [index, vertex] of vertices.entries()) {
    const previous = vertices[(index + vertices.length - 1) % vertices.length];
    const next = vertices[(index + 1) % vertices.length];
    if (getPlanarTurn(previous, vertex, next) !== 1) return false;
    const incomingUpper =
      vertex[1] > previous[1] || (vertex[1] === previous[1] && vertex[0] > previous[0]);
    const outgoingUpper = next[1] > vertex[1] || (next[1] === vertex[1] && next[0] > vertex[0]);
    if (!incomingUpper && outgoingUpper) directionTurns++;
  }
  // A convex counterclockwise ring cycles through edge directions exactly once.
  return directionTurns === 1;
}

export function assembleHullGroups(
  {groups, field, labels, originals}: ReturnType<typeof packHullGroups>,
  offsets: Uint32Array,
  vertexIndices: Uint32Array
): MapFeature[] {
  return groups.map((group, label) => {
    const begin = offsets[label];
    const end = offsets[label + 1];
    if (begin >= end || end > vertexIndices.length)
      throw new Error('Unable to combine the selected geometries.');
    const vertices = Array.from(vertexIndices.subarray(begin, end), index => {
      if (labels[index] !== label) throw new Error('WebGPU returned an invalid hull vertex index.');
      return [...originals[index]];
    });
    if (vertices.length > 2 && !isConvexRing(vertices))
      throw new Error('WebGPU could not certify the hull at the original coordinates. Choose CPU.');
    const geometry: MapFeature['geometry'] =
      vertices.length === 1
        ? {type: 'Point', coordinates: vertices[0]}
        : vertices.length === 2
          ? {type: 'LineString', coordinates: vertices}
          : {type: 'Polygon', coordinates: [[...vertices, [...vertices[0]]]]};
    const properties: MapFeature['properties'] = {featureCount: group.featureCount};
    if (field) {
      if (field === 'featureCount') properties['group'] = group.value;
      else Object.defineProperty(properties, String(field), {value: group.value, enumerable: true});
    }
    return {type: 'Feature', geometry, properties};
  });
}

const convexHull: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU selects hull vertices on a float32 grid shared by all groups, so very small or nearly collinear groups can produce a different outline. Filter to a smaller region or choose CPU when small outlines matter.',
  async run(input) {
    const device = getVectorDevice(input, 'Convex hull');
    const {signal, progress, layer} = input;
    const data = packHullGroups(input, device.limits);
    const {positions, labels, groups} = data;
    const {GPUGroupConvexHull} = await import('@luma-contributors/analysis/gpu-spatial-analysis');
    signal.throwIfAborted();
    progress?.(0.15, 'Packed hull groups');
    const features = await runVectorGraph(
      device,
      signal,
      'workspace-convex-hull',
      async ({graph, storage, submit}) => {
        const vertexIndices = storage('hull-vertex-indices', 'uint32', labels.length);
        const offsets = storage('hull-offsets', 'uint32', groups.length + 1);
        const counts = storage('hull-counts', 'uint32', groups.length);
        const overflow = storage('hull-overflow', 'uint32', 1);
        graph.add(
          new GPUGroupConvexHull({
            positions: storage('positions', 'float32x2', positions).view,
            labels: storage('labels', 'uint32', labels).view,
            groupCount: groups.length,
            maximumVerticesPerGroup: groups.reduce(
              (maximum, group) => Math.max(maximum, group.vertexCount),
              3
            ),
            vertexCapacity: labels.length,
            output: {
              vertexIndices: vertexIndices.view,
              offsets: offsets.view,
              counts: counts.view,
              status: {overflow: overflow.view}
            }
          })
        );
        progress?.(0.4, 'Computing convex hulls on WebGPU');
        await submit();
        checkStatusWord(
          await readUint32Buffer(overflow.buffer, signal, 1),
          CONTRIBUTOR + ' vertex capacity'
        );
        const ranges = await readUint32Buffer(offsets.buffer, signal, groups.length + 1);
        const count = ranges[groups.length];
        if (count > labels.length) throw new Error(CONTRIBUTOR + ' exceeded vertex capacity.');
        const indices = await readUint32Buffer(vertexIndices.buffer, signal, count);
        return assembleHullGroups(data, ranges, indices);
      }
    );
    progress?.(1, 'Convex hulls complete');
    signal.throwIfAborted();
    return {
      name: 'Convex hull · ' + layer.name,
      source: layer.name + ' · WebGPU ' + CONTRIBUTOR + ' · planar longitude/latitude',
      features,
      style: {field: 'featureCount'}
    };
  }
};

export default convexHull;
