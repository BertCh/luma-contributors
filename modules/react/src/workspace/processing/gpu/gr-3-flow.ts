// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainFlowParameterValues,
  GPUTerrainFlow,
  GPUTerrainStreamNetwork,
  GPUTerrainStreamOrder,
  GPUTerrainWatersheds
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import type {Buffer} from '@luma.gl/core/api';
import type {RasterGrid} from '../raster-grid';
import {
  createRasterOutputCheck,
  getRasterLayout,
  packRasterBand,
  requireRasterDevice,
  runRasterPass,
  validateRasterStorage,
  type RasterDeviceLimits,
  type RasterOutputRun
} from './gr-3-raster';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

export const FLOW_CONTRIBUTORS = [
  'GPUTerrainFlow',
  'GPUTerrainStreamOrder',
  'GPUTerrainWatersheds',
  'GPUTerrainStreamNetwork'
] as const;
export const FLOW_ROUTING_DIFFERENCE =
  'WebGPU uses float32 elevations, breaks equal D8 slopes east-first, and follows outlet-directed gradients on filled flats, where the CPU follows a priority-flood tree.';

type NetworkRows = {
  sources: Uint32Array;
  targets: Uint32Array;
  offsets: Uint32Array;
  positions: Float32Array;
  lengths: Float32Array;
};

export function planFlowStorage(cellCount: number, limits: RasterDeviceLimits, operation: string) {
  // Every stream edge is visited once and adds one vertex beyond its reach's start.
  const reachCapacity = cellCount;
  const vertexCapacity = 2 * cellCount;
  validateCapacity(operation, 'reach capacity', reachCapacity);
  validateCapacity(operation, 'vertex capacity', vertexCapacity);
  // Reserve six pointer-state words per cell and space for the fixed alignment of gate tables.
  // The total allowance includes both accumulation paths, fill/flat scratch, and readback.
  validateRasterStorage(operation, limits, Math.max(2048, 24 * cellCount), 8192 + 768 * cellCount);
  return {reachCapacity, vertexCapacity};
}

async function checkConvergence(
  buffer: Buffer | undefined,
  signal: AbortSignal,
  operation: string
) {
  if (!buffer) return;
  const [word] = await readUint32Buffer(buffer, signal, 1);
  if (word !== 1)
    throw new Error(
      operation +
        ' did not converge within its WebGPU iteration limit. Choose CPU or subset the grid.'
    );
}

export async function runFlow(input: RasterOutputRun, includeArea: boolean) {
  const operation = includeArea ? 'Drainage network' : 'Stream reaches';
  const device = requireRasterDevice(input, operation);
  const layout = getRasterLayout(input, operation);
  // Stream reaches have seven fields. The drainage raster maps one row per source cell.
  const checkReachOutput = includeArea ? undefined : createRasterOutputCheck(input, 7);
  const cellCount = layout.width * layout.height;
  const {reachCapacity, vertexCapacity} = planFlowStorage(cellCount, device.limits, operation);
  const threshold = Math.fround(Number(input.values['threshold']));
  if (!Number.isFinite(threshold) || threshold < 1)
    throw new Error('Enter a finite stream threshold of at least one cell.');
  const fill = Boolean(input.values['fill']);
  const {values, minimum, maximum} = packRasterBand(input, layout);
  if (minimum === Infinity)
    throw new Error(
      includeArea
        ? 'No valid Contributing cells values. Check the selected grid cells and missing data.'
        : 'No stream segments. Reduce the threshold or include more connected cells.'
    );
  if (!Number.isFinite(Math.fround(maximum - minimum)))
    throw new Error('The elevation range exceeds float32. Choose the CPU engine.');
  const {width, height, origin, spacing} = layout;
  if (spacing.some(step => Math.fround(step) < 2 ** -126))
    throw new Error('Grid spacing is too small for WebGPU. Choose the CPU engine.');
  const grid = {
    width,
    height,
    affine: [spacing[0], 0, origin[0], 0, -spacing[1], origin[1]],
    pixelInterpretation: 'area'
  } as const;
  const flowSettings = {
    grid,
    cellSizeMode: 'geographic',
    flowRouting: 'd8',
    resolveFlats: fill
  } as const;

  const result = await runRasterPass(
    input,
    device,
    'workspace-terrain-flow',
    'Routing D8 flow',
    ({graph, storage}) => {
      const elevation = storage('elevation', 'float32', values);
      const parameters = storage(
        'flow-parameters',
        'float32',
        getGPUTerrainFlowParameterValues({fillEpsilon: 0, streamThreshold: threshold}, grid)
      ).view;
      const directions = storage('directions', 'uint32', cellCount);
      const accumulation = storage('accumulation', 'float32', cellCount);
      const streams = storage('streams', 'uint32', cellCount);
      const filled = fill ? storage('filled', 'float32', cellCount) : undefined;
      const fillConverged = fill ? storage('fill-converged', 'uint32', 1) : undefined;
      const flatsConverged = fill ? storage('flats-converged', 'uint32', 1) : undefined;
      const cellsConverged = storage('cells-converged', 'uint32', 1);
      graph.add(
        new GPUTerrainFlow({
          ...flowSettings,
          elevation: makeGPURasterBand(elevation.view, grid),
          parameters,
          fillDepressions: fill,
          output: {
            flowDirections: directions.view,
            accumulation: accumulation.view,
            streams: streams.view,
            filledElevation: filled?.view,
            status: {
              fillConverged: fillConverged?.view,
              flatsConverged: flatsConverged?.view,
              accumulationConverged: cellsConverged.view
            }
          }
        })
      );

      const orders = storage('stream-order', 'uint32', cellCount);
      const orderConverged = storage('order-converged', 'uint32', 1);
      graph.add(
        new GPUTerrainStreamOrder({
          grid,
          flowDirections: directions.view,
          streams: streams.view,
          output: {streamOrder: orders.view, status: {converged: orderConverged.view}}
        })
      );

      const basins = storage('basins', 'uint32', cellCount);
      const basinConverged = storage('basin-converged', 'uint32', 1);
      graph.add(
        new GPUTerrainWatersheds({
          grid,
          flowDirections: directions.view,
          output: {labels: basins.view, status: {converged: basinConverged.view}}
        })
      );

      const sources = storage('sources', 'uint32', reachCapacity);
      const targets = storage('targets', 'uint32', reachCapacity);
      const offsets = storage('vertex-offsets', 'uint32', reachCapacity + 1);
      const positions = storage('positions', 'float32x2', vertexCapacity);
      const lengths = storage('lengths', 'float32', reachCapacity);
      const reachCount = storage('reach-count', 'uint32', 1);
      const vertexCount = storage('vertex-count', 'uint32', 1);
      const overflow = storage('network-overflow', 'uint32', 1);
      const unresolved = storage('network-unresolved', 'uint32', 1);
      graph.add(
        new GPUTerrainStreamNetwork({
          grid,
          flowDirections: directions.view,
          streams: streams.view,
          cellSizeMode: 'geographic',
          localOrigin: origin,
          output: {
            sourceCells: sources.view,
            targetCells: targets.view,
            vertexOffsets: offsets.view,
            positions: positions.view,
            lengths: lengths.view,
            reachCount: reachCount.view,
            vertexCount: vertexCount.view,
            unresolvedCount: unresolved.view,
            status: {overflow: overflow.view}
          }
        })
      );

      const area = includeArea ? storage('area', 'float32', cellCount) : undefined;
      const areaConverged = area ? storage('area-converged', 'uint32', 1) : undefined;
      if (area && areaConverged) {
        // Reuse the exact filled surface so both accumulations follow the same D8 routes.
        graph.add(
          new GPUTerrainFlow({
            ...flowSettings,
            id: 'terrain-flow-area',
            elevation: makeGPURasterBand(filled?.view ?? elevation.view, grid),
            parameters,
            accumulationUnits: 'area',
            maximumAccumulationIterations: 256,
            output: {
              accumulation: area.view,
              status: {accumulationConverged: areaConverged.view}
            }
          })
        );
      }
      return {
        directions,
        accumulation,
        streams,
        filled,
        fillConverged,
        flatsConverged,
        cellsConverged,
        orders,
        orderConverged,
        basins,
        basinConverged,
        sources,
        targets,
        offsets,
        positions,
        lengths,
        reachCount,
        vertexCount,
        overflow,
        unresolved,
        area,
        areaConverged
      };
    },
    async outputs => {
      const {signal} = input;
      await checkConvergence(outputs.fillConverged?.buffer, signal, 'Depression fill');
      await checkConvergence(outputs.flatsConverged?.buffer, signal, 'Flat routing');
      await checkConvergence(outputs.cellsConverged.buffer, signal, 'Cell accumulation');
      await checkConvergence(outputs.areaConverged?.buffer, signal, 'Area accumulation');
      await checkConvergence(outputs.orderConverged.buffer, signal, 'Strahler stream order');
      await checkConvergence(outputs.basinConverged.buffer, signal, 'Watershed labeling');
      checkStatusWord(
        await readUint32Buffer(outputs.overflow.buffer, signal, 1),
        'Stream reach or vertex capacity'
      );
      checkStatusWord(
        await readUint32Buffer(outputs.unresolved.buffer, signal, 1),
        'Unresolved stream cells'
      );
      const [reachCount] = await readUint32Buffer(outputs.reachCount.buffer, signal, 1);
      const [vertexCount] = await readUint32Buffer(outputs.vertexCount.buffer, signal, 1);
      validateCapacity(operation, 'published reach count', reachCount, 0, reachCapacity);
      validateCapacity(operation, 'published vertex count', vertexCount, 0, vertexCapacity);
      checkReachOutput?.(reachCount);
      if (!includeArea && !reachCount)
        throw new Error(
          'No stream segments. Reduce the threshold or include more connected cells.'
        );
      return {
        drainage: outputs.area && {
          directions: await readUint32Buffer(outputs.directions.buffer, signal, cellCount),
          streams: await readUint32Buffer(outputs.streams.buffer, signal, cellCount),
          area: await readFloat32Buffer(outputs.area.buffer, signal, cellCount)
        },
        accumulation: await readFloat32Buffer(outputs.accumulation.buffer, signal, cellCount),
        filled: outputs.filled
          ? await readFloat32Buffer(outputs.filled.buffer, signal, cellCount)
          : values,
        orders: await readUint32Buffer(outputs.orders.buffer, signal, cellCount),
        basins: await readUint32Buffer(outputs.basins.buffer, signal, cellCount),
        network: {
          sources: await readUint32Buffer(outputs.sources.buffer, signal, reachCount),
          targets: await readUint32Buffer(outputs.targets.buffer, signal, reachCount),
          offsets: await readUint32Buffer(outputs.offsets.buffer, signal, reachCount + 1),
          positions: await readFloat32Buffer(outputs.positions.buffer, signal, 2 * vertexCount),
          lengths: await readFloat32Buffer(outputs.lengths.buffer, signal, reachCount)
        }
      };
    }
  );
  input.signal.throwIfAborted();
  return {...result, layout, values, fill, threshold};
}

export function decodeReachRows(grid: RasterGrid, network: NetworkRows) {
  const {sources, targets, offsets, positions, lengths} = network;
  if (offsets[0] !== 0 || offsets[sources.length] * 2 !== positions.length)
    throw new Error('WebGPU stream vertex offsets do not cover the published positions.');
  return Array.from(sources, (source, reach) => {
    const target = targets[reach];
    const start = offsets[reach];
    const end = offsets[reach + 1];
    if (end - start < 2 || 2 * end > positions.length || !Number.isFinite(lengths[reach]))
      throw new Error('Invalid WebGPU stream reach row.');
    const cells: number[] = [];
    for (let vertex = start; vertex < end; vertex++) {
      const column = Math.round(positions[vertex * 2] / grid.spacing[0] - 0.5);
      const row = Math.round(-positions[vertex * 2 + 1] / grid.spacing[1] - 0.5);
      if (!(column >= 0 && column < grid.width && row >= 0 && row < grid.height))
        throw new Error('WebGPU stream vertex is outside the raster grid.');
      cells.push(row * grid.width + column);
    }
    if (cells[0] !== source || cells.at(-1) !== target)
      throw new Error('WebGPU stream vertices do not match the published reach endpoints.');
    return {source, target, cells, length: lengths[reach]};
  });
}

/** Each reach owns its cells up to the shared junction. An isolated stream owns its own cell. */
export function assembleReachIds(
  streams: Uint32Array,
  directions: Uint32Array,
  reaches: ReturnType<typeof decodeReachRows>
) {
  const reachIds = Float64Array.from(streams, (stream, cell) => (stream ? cell + 1 : NaN));
  const terminalCounts = new Uint8Array(streams.length);
  for (const {source, target, cells} of reaches) {
    for (let vertex = 0; vertex < cells.length - 1; vertex++) reachIds[cells[vertex]] = source + 1;
    if (directions[target] === 0)
      reachIds[target] = ++terminalCounts[target] === 1 ? source + 1 : target + 1;
  }
  return reachIds;
}
