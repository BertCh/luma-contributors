// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGeometryMeasures} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import type {ToolRun} from '../types';
import {selectGeometryBatches} from './gv-1-admission';
import {
  addGeometryValidity,
  bindGeometry,
  bindPolygonParts,
  getGeometryDevice,
  packGeometryBatch,
  publishGeometryPoints,
  readGeometryPoint,
  runGeometryGraph,
  type GeometryPointReadback
} from './gv-1-geometry';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTOR = 'GPUGeometryMeasures';

export async function runGeometryPoints(input: ToolRun, task: 'centers' | 'centroid') {
  const {limits} = getGeometryDevice(input);
  const {batches, intersectionCapacity} = selectGeometryBatches(input, task, limits);
  const {layer, signal, progress} = input;
  const centers = task === 'centers';
  const name = centers ? 'Centers' : 'Centroids';
  const usesValidity = !centers && Boolean(batches.line.rows.length || batches.polygon.rows.length);
  const contributor = usesValidity ? CONTRIBUTOR + ' · GPUGeometryValidity' : CONTRIBUTOR;
  const readback = new Array<GeometryPointReadback>(input.rows.length);
  let completed = 0;

  for (const kind of ['point', 'line', 'polygon'] as const) {
    const {rows, outputRows} = batches[kind];
    const count = rows.length;
    if (count === 0) continue;
    signal.throwIfAborted();
    progress?.(completed / input.rows.length, `Packing ${kind} coordinates`);
    signal.throwIfAborted();
    const geometry = packGeometryBatch({...input, rows}, kind, centers ? 'planar' : 'topology');
    const coordinates = await runGeometryGraph(input, task, async resources => {
      const {graph, storage, submit} = resources;
      const layout = bindGeometry(resources, geometry);
      const points = storage('points', 'float32x2', 2 * count);
      const status = storage('invalid-count', 'uint32', 1);
      const midpointStatus = centers ? storage('invalid-midpoints', 'uint32', 1) : undefined;
      const checkValidity =
        !centers && layout.geometryType !== 'points'
          ? addGeometryValidity(resources, layout, count, intersectionCapacity)
          : undefined;
      const parts =
        !centers && layout.geometryType === 'polygons'
          ? bindPolygonParts(resources, layout, geometry.featureOffsets)
          : undefined;
      const partAreas =
        !centers && layout.geometryType === 'polygons'
          ? storage('polygon-areas', 'float32', parts?.groups.length ?? count)
          : undefined;
      if (midpointStatus) {
        const bounds = createTransientView(graph, 'bounds', 'float32x4', count);
        graph.add(
          new GPUGeometryMeasures({
            ...layout,
            id: 'feature-bounds',
            output: {bounds, status: {invalidCount: status.view}}
          })
        );
        // Each [minX, minY, maxX, maxY] row is a pair of points. Their centroid
        // yields the midpoint directly on the GPU, with no bounds readback.
        const corners = graph.createDataView(bounds.buffer, {
          format: 'float32x2',
          length: 2 * count
        });
        const offsets = Uint32Array.from({length: count + 1}, (_, index) => 2 * index);
        graph.add(
          new GPUGeometryMeasures({
            geometryType: 'points',
            id: 'bounds-midpoints',
            positions: corners,
            featureOffsets: storage('corner-offsets', 'uint32', offsets).view,
            output: {centroids: points.view, status: {invalidCount: midpointStatus.view}}
          })
        );
      } else {
        graph.add(
          new GPUGeometryMeasures({
            ...(parts?.polygons ?? layout),
            output: {
              centroids: parts ? undefined : points.view,
              status: {invalidCount: status.view},
              areas: partAreas?.view
            },
            ...(parts && {
              groupIds: parts.groupIds,
              groupCount: parts.groupCount,
              groupOutput: {centroids: points.view}
            })
          })
        );
      }

      progress?.(
        (completed + count * 0.4) / input.rows.length,
        `Computing ${name.toLowerCase()} on WebGPU`
      );
      await submit();
      await checkValidity?.(signal, rows);
      checkStatusWord(await readUint32Buffer(status.buffer, signal, 1), CONTRIBUTOR);
      if (midpointStatus)
        checkStatusWord(await readUint32Buffer(midpointStatus.buffer, signal, 1), CONTRIBUTOR);
      if (partAreas) {
        const sizes = await readFloat32Buffer(
          partAreas.buffer,
          signal,
          parts?.groups.length ?? count
        );
        const invalid = sizes.findIndex(size => !Number.isFinite(size) || size <= 0);
        if (invalid !== -1)
          throw new Error(
            `WebGPU could not resolve polygon area at row ${rows[parts?.groups[invalid] ?? invalid] + 1}. Check validity or choose CPU.`
          );
      }
      return await readFloat32Buffer(points.buffer, signal, 2 * count);
    });
    for (const [index, outputRow] of outputRows.entries()) {
      const origin = geometry.geometryType === 'points' ? geometry.origins[index] : geometry.origin;
      readback[outputRow] = {
        position: readGeometryPoint(coordinates, index, origin, rows[index]),
        origin
      };
    }
    completed += count;
  }

  getGeometryDevice(input);
  progress?.(1, `${name} ready`);
  signal.throwIfAborted();
  return publishGeometryPoints(
    input,
    name,
    contributor,
    readback,
    centers ? {...layer.style, size: 3} : {field: layer.style.field},
    task
  );
}
