// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {LABEL_SEARCH, selectGeometryBatches, supportsGeometrySelection} from './gv-1-admission';

const CONTRIBUTOR = 'GPULabelPoint';

const interiorPoint: ToolImplementation = {
  contributors: [CONTRIBUTOR, 'GPUGeometryValidity'],
  difference:
    'WebGPU searches for a label with high clearance and rejects boundaries it cannot resolve in float32. Use CPU for full topology checks on nested rings, disconnected interiors, or rings that leave a shell through boundary vertices.',
  supports: input => supportsGeometrySelection(input, 'interior-point'),
  async run(input) {
    const {layer, signal, progress} = input;
    signal.throwIfAborted();
    const [
      {GPULabelPoint},
      {
        addGeometryValidity,
        bindGeometry,
        getGeometryDevice,
        packGeometryBatch,
        publishGeometryPoints,
        readGeometryPoint,
        runGeometryGraph
      },
      {checkStatusWord, readFloat32Buffer, readUint32Buffer}
    ] = await Promise.all([
      import('@luma-contributors/analysis/gpu-spatial-analysis'),
      import('./gv-1-geometry'),
      import('./pack')
    ]);
    const {limits} = getGeometryDevice(input);
    const {batches, intersectionCapacity} = selectGeometryBatches(input, 'interior-point', limits);
    const {rows} = batches.polygon;
    progress?.(0, 'Packing polygon boundaries');
    signal.throwIfAborted();
    const geometry = packGeometryBatch(input, 'polygon', 'label');
    if (geometry.geometryType !== 'polygons' || !geometry.clearanceLimits)
      throw new Error('Expected packed polygon boundaries.');
    const {clearanceLimits} = geometry;

    const readback = await runGeometryGraph(input, 'interior-point', async resources => {
      const {graph, storage, submit} = resources;
      const layout = bindGeometry(resources, geometry);
      if (layout.geometryType !== 'polygons') throw new Error('Expected a polygon layout.');
      const checkValidity = addGeometryValidity(
        resources,
        layout,
        rows.length,
        intersectionCapacity
      );
      const points = storage('points', 'float32x2', 2 * rows.length);
      const clearance = storage('clearance', 'float32', rows.length);
      const degenerate = storage('degenerate', 'uint32', rows.length);
      graph.add(
        new GPULabelPoint({
          ...layout,
          ...LABEL_SEARCH,
          output: {
            points: points.view,
            publishedCenterClearance: clearance.view,
            degenerate: degenerate.view
          }
        })
      );
      progress?.(0.5, 'Searching for interior labels on WebGPU');
      await submit();
      await checkValidity(signal, rows);
      const status = await readUint32Buffer(degenerate.buffer, signal, rows.length);
      const distances = await readFloat32Buffer(clearance.buffer, signal, rows.length);
      const coordinates = await readFloat32Buffer(points.buffer, signal, 2 * rows.length);
      return rows.map((row, index) => {
        checkStatusWord(
          status[index],
          `${CONTRIBUTOR} at row ${row + 1} (choose CPU or check the geometry)`
        );
        if (!Number.isFinite(distances[index]) || distances[index] <= clearanceLimits[index])
          throw new Error(
            `WebGPU cannot resolve an interior point at row ${row + 1}. Choose CPU or reduce the selection extent.`
          );
        // Clamping to a geographic limit could place a label on the source boundary.
        return {
          position: readGeometryPoint(coordinates, index, geometry.origin, row, false),
          origin: geometry.origin
        };
      });
    });

    getGeometryDevice(input);
    progress?.(1, 'Interior points ready');
    signal.throwIfAborted();
    return publishGeometryPoints(
      input,
      'Interior points',
      CONTRIBUTOR + ' · GPUGeometryValidity',
      readback,
      {
        field: layer.style.field
      },
      'interior-point'
    );
  }
};

export default interiorPoint;
