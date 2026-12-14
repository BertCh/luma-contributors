// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {
  GPURasterConnectedComponents,
  GPURasterPatchMetrics,
  GPURasterZonalStatistics
} from '@luma-contributors/analysis/raster-analysis';
import {getBand, getGrid, type RasterGrid} from '../raster-grid';
import type {ToolImplementation, ToolRun} from '../types';
import {assemblePatches, packPatchClasses, packPatchLabels} from './gr-2-patch-output';
import {
  checkRasterCount,
  checkRasterStorage,
  getTableGrid,
  requireRasterDevice,
  runRasterPass
} from './gr-2-raster-pass';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';
import {gridMetadata} from './raster-graph';

const CONTRIBUTORS = [
  'GPURasterConnectedComponents',
  'GPURasterPatchMetrics',
  'GPURasterZonalStatistics'
];

function labelPatches(
  input: ToolRun,
  grid: RasterGrid,
  classCells: Uint32Array,
  connectivity: 4 | 8
) {
  return runRasterPass(
    input,
    'atlas-label-patches',
    gridMetadata(grid),
    ({graph, column, storage, cellCount, grid: metadata}) => {
      const labels = storage('labels', 'uint32');
      const classes = storage('component-classes', 'uint32');
      const sizes = storage('component-sizes', 'uint32');
      const count = column('count', 'uint32', 1);
      const overflow = column('overflow', 'uint32', 1);
      const complete = column('complete', 'uint32', 1);
      const iterationLimit = column('iteration-limit-reached', 'uint32', 1);
      const scratch = (id: string, length = cellCount) =>
        createTransientView(graph, id, 'uint32', length);
      graph.add(
        new GPURasterConnectedComponents({
          grid: metadata,
          input: {
            id: 'class-cells',
            format: 'uint32',
            storage: {kind: 'buffer', values: storage('class-cells', 'uint32', classCells).view}
          },
          connectivity,
          labelMode: 'dense',
          maximumIterations: 64,
          output: {
            labels: labels.view,
            validity: scratch('validity'),
            components: {
              ids: scratch('component-ids'),
              classValues: classes.view,
              cellCount: sizes.view,
              minimumColumn: scratch('minimum-column'),
              minimumRow: scratch('minimum-row'),
              maximumColumn: scratch('maximum-column'),
              maximumRow: scratch('maximum-row'),
              touchesRasterEdge: scratch('touches-raster-edge'),
              status: {
                count: count.view,
                requiredCount: scratch('required-count', 1),
                componentCount: scratch('component-count', 1),
                iterationCount: scratch('iteration-count', 1),
                converged: scratch('converged', 1),
                overflow: overflow.view,
                iterationLimitReached: iterationLimit.view,
                complete: complete.view
              }
            }
          }
        })
      );
      return {labels, classes, sizes, count, overflow, complete, iterationLimit};
    },
    async ({labels, classes, sizes, count, overflow, complete, iterationLimit}) => {
      const {signal} = input;
      const [[patchCount], capacityLoss, [finished], iterationLoss] = await Promise.all([
        readUint32Buffer(count.buffer, signal, 1),
        readUint32Buffer(overflow.buffer, signal, 1),
        readUint32Buffer(complete.buffer, signal, 1),
        readUint32Buffer(iterationLimit.buffer, signal, 1)
      ]);
      checkStatusWord(capacityLoss, 'GPURasterConnectedComponents patch capacity');
      checkStatusWord(iterationLoss, 'GPURasterConnectedComponents 64-iteration limit');
      if (finished !== 1 || patchCount > classCells.length)
        throw new Error('GPURasterConnectedComponents returned incomplete patches. Choose CPU.');
      const [labelRows, patchClasses, patchSizes] = await Promise.all([
        readUint32Buffer(labels.buffer, signal, classCells.length),
        readUint32Buffer(classes.buffer, signal, patchCount),
        readUint32Buffer(sizes.buffer, signal, patchCount)
      ]);
      return {labelRows, patchClasses, patchSizes};
    }
  );
}

export default {
  contributors: CONTRIBUTORS,
  difference:
    'Patch area and edge length use the WGS84 ellipsoid on WebGPU. CPU estimates them on a sphere.',
  async run(input) {
    const device = requireRasterDevice(input);
    checkRasterCount(input.rows.length, 'Raster selection row count');
    const grid = getGrid(input);
    const connectivity = input.values['diagonal'] ? 8 : 4;
    const cellCount = grid.rows.length;
    checkRasterCount(cellCount, 'Raster cell count');
    const largestBinding = Math.max((cellCount + 1) * 4, cellCount * (connectivity === 8 ? 16 : 8));
    checkRasterStorage(device, largestBinding, cellCount * 256);
    const {cells, classCount} = packPatchClasses(getBand(input.layer, grid, input.values['field']));
    if (!classCount)
      throw new Error(
        'No valid Patch cells values. Check the selected grid cells and missing data.'
      );
    input.progress?.(0.2, 'Labelling patches on WebGPU');
    const {labelRows, patchClasses, patchSizes} = await labelPatches(
      input,
      grid,
      cells,
      connectivity
    );
    input.signal.throwIfAborted();
    if (!patchClasses.length) throw new Error('WebGPU did not return the expected patch table.');
    // The components API publishes zero-based labels; patch metrics takes one-based labels.
    const labels = packPatchLabels(labelRows);
    const patchCount = patchClasses.length;
    input.progress?.(0.65, 'Measuring patches on WebGPU');
    const [areas, edges, classSizes] = await runRasterPass(
      input,
      'atlas-measure-patches',
      gridMetadata(grid),
      ({graph, grid: metadata, column}) => {
        const areas = column('patch-areas', 'float32', patchCount);
        const edges = column('patch-edges', 'float32', patchCount);
        const classSizes = column('class-counts', 'uint32', classCount);
        const overflow = column('class-overflow', 'uint32', 1);
        graph.add(
          new GPURasterPatchMetrics({
            grid: metadata,
            labels: column('patch-labels', 'uint32', labels).view,
            cellSizeMode: 'geographic',
            countRasterBorder: true,
            output: {areas: areas.view, perimeters: edges.view}
          })
        );
        graph.add(
          new GPURasterZonalStatistics({
            grid: getTableGrid(patchCount),
            zones: column('patch-classes', 'uint32', patchClasses).view,
            zoneCapacity: classCount,
            values: {
              id: 'patch-sizes',
              format: 'uint32',
              storage: {kind: 'buffer', values: column('patch-sizes', 'uint32', patchSizes).view}
            },
            output: {cellCount: classSizes.view, status: {overflow: overflow.view}}
          })
        );
        return {areas, edges, classSizes, overflow};
      },
      async ({areas, edges, classSizes, overflow}) => {
        const {signal} = input;
        checkStatusWord(await readUint32Buffer(overflow.buffer, signal, 1), 'Patch class capacity');
        const columns = await Promise.all([
          readFloat32Buffer(areas.buffer, signal, patchCount),
          readFloat32Buffer(edges.buffer, signal, patchCount),
          readUint32Buffer(classSizes.buffer, signal, classCount)
        ]);
        if (!columns[0].every(Number.isFinite) || !columns[1].every(Number.isFinite))
          throw new Error('Patch measurements exceed float32 range. Choose CPU.');
        return columns;
      }
    );
    input.progress?.(1, 'Read patch measurements');
    return assemblePatches(
      input,
      grid,
      labels,
      patchClasses,
      patchSizes,
      areas,
      edges,
      classSizes,
      CONTRIBUTORS
    );
  }
} satisfies ToolImplementation;
