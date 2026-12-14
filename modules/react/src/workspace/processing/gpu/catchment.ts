// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {
  getGPUGridIndexMaximumCellCount,
  getGPUNeighborSearchParameterValues,
  GPUOffsetExpansion,
  GPUNeighborSearch
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {ToolImplementation, ToolRun} from '../types';
import {
  addSpatialGroups,
  createSpatialGraph,
  getSpatialPairLimit,
  requireSpatialDevice
} from './gv-5-graph';
import {
  assembleCatchment,
  CENTER_DISTANCE_CONTEXT,
  getRadiusLimit,
  packFeatureCenters,
  prepareProximity,
  proximityResult,
  supportsProximity
} from './gv-5-proximity';
import {checkStatusWord, packNumericColumn} from './pack';

const CONTRIBUTORS = ['GPUNeighborSearch', 'GPUOffsetExpansion', 'GPUGroupStatistics'] as const;
const WORLD_BOUNDS = [-180, -90, 180, 90] as const;
const GRID_SIZE = [64, 32] as const;

async function runCatchment(input: ToolRun) {
  const {layer, rows, signal, progress, values} = input;
  signal.throwIfAborted();
  const device = requireSpatialDevice(input.device, 'Radius catchment');
  const selection = prepareProximity(input, 'catchment');
  const {target, sameLayer, targetCount, field, possiblePairs} = selection;
  const radius = getRadiusLimit(Number(values['meters']));
  progress?.(0, 'Packing feature centers');
  if (!targetCount) {
    const zero = assembleCatchment(
      field ? {count: 0, validCount: 0, sum: null, mean: null, min: null, max: null} : {count: 0}
    );
    progress?.(1, 'Radius catchment');
    return proximityResult(
      input,
      'catchment',
      selection,
      rows.map(() => zero),
      [CONTRIBUTORS[0]]
    );
  }

  if (GRID_SIZE[0] * GRID_SIZE[1] > getGPUGridIndexMaximumCellCount(device))
    throw new RangeError('Radius catchment exceeds the WebGPU grid cell limit. Choose CPU.');
  const maximum = field
    ? Math.min(
        Math.max(1, possiblePairs),
        getSpatialPairLimit(device.limits, 160 * (rows.length + targetCount))
      )
    : 1;
  const queryCenters = sameLayer ? undefined : packFeatureCenters(layer.features, rows);
  const targetCenters = packFeatureCenters(target.features, sameLayer ? rows : undefined);
  const parameters = getGPUNeighborSearchParameterValues({
    mode: 'radius',
    searchRadius: radius,
    bounds: WORLD_BOUNDS,
    spatialContext: CENTER_DISTANCE_CONTEXT
  });
  const contributors = field ? CONTRIBUTORS : [CONTRIBUTORS[0]];
  let samples: Float32Array | undefined;
  if (field) {
    const packed = packNumericColumn(
      {
        layer: target,
        kind: target.kind,
        layers: input.layers,
        rows: sameLayer ? rows : target.features.map((_, row) => row)
      },
      field
    );
    samples = packed.values;
    packed.missing.forEach((missing, index) => {
      if (missing) packed.values[index] = NaN;
    });
  }

  async function search(capacity: number) {
    signal.throwIfAborted();
    const spatial = createSpatialGraph(device, signal, 'atlas-radius-catchment');
    const {graph, output, scratch, upload} = spatial;
    try {
      const neighborCounts = samples ? undefined : output('nearby-counts', 'uint32', rows.length);
      const loss = output('search-loss', 'uint32');
      const candidateLoss = output('candidate-loss', 'uint32');
      const invalid = output('invalid-centers', 'uint32');
      const required = output('required-slots', 'uint32');
      const offsets = scratch('nearby-offsets', rows.length + 1);
      const neighbors = scratch('nearby-rows', capacity);
      graph.add(
        new GPUNeighborSearch({
          mode: 'radius',
          spatialContext: CENTER_DISTANCE_CONTEXT,
          positions: upload('targets', 'float32x2', targetCenters),
          queryPositions: queryCenters && upload('queries', 'float32x2', queryCenters),
          parameters: upload('radius-settings', 'float32', parameters),
          gridSize: GRID_SIZE,
          output: {
            offsets,
            neighbors,
            weights: createTransientView(graph, 'nearby-weights', 'float32', capacity),
            neighborCounts: neighborCounts?.view,
            status: {
              overflow: loss.view,
              candidateOverflow: candidateLoss.view,
              invalidCount: invalid.view,
              requiredCount: required.view
            }
          }
        })
      );

      let expansionLoss: number | undefined;
      let readGroups: ReturnType<typeof addSpatialGroups> | undefined;
      if (samples) {
        const owners = scratch('query-rows', capacity);
        const expansion = output('expansion-loss', 'uint32');
        expansionLoss = expansion.offset;
        graph.add(
          new GPUOffsetExpansion({
            offsets,
            output: {owners, status: {count: scratch('expanded-count'), overflow: expansion.view}}
          })
        );
        const observations = createTransientView(graph, 'nearby-values', 'float32', capacity);
        graph.add(
          new GPUGather({
            source: upload('target-values', 'float32', samples),
            indices: neighbors,
            output: observations
          })
        );
        readGroups = addSpatialGroups(spatial, owners, observations, rows.length);
      }

      const readback = await spatial.submit();
      const {integers} = readback;
      checkStatusWord(integers[invalid.offset], 'GPUNeighborSearch invalid centers');
      checkStatusWord(integers[candidateLoss.offset], 'GPUNeighborSearch candidate capacity');
      const storageOverflow = integers[required.offset] > capacity;
      if (integers[loss.offset] !== Number(storageOverflow))
        throw new Error('GPUNeighborSearch returned inconsistent storage status.');
      if (samples && storageOverflow) return {required: integers[required.offset]} as const;
      if (expansionLoss !== undefined)
        checkStatusWord(integers[expansionLoss], 'GPUOffsetExpansion');
      if (readGroups) return {summaries: readGroups(readback).map(assembleCatchment)} as const;
      return {
        summaries: rows.map((_, index) =>
          assembleCatchment({count: integers[neighborCounts!.offset + index]})
        )
      } as const;
    } finally {
      spatial.destroy();
    }
  }

  progress?.(0.35, 'Searching the radius on WebGPU');
  let result = await search(Math.min(maximum, rows.length * 8));
  if (result.required !== undefined) {
    if (result.required > maximum)
      throw new RangeError(
        `Radius catchment exceeds its ${maximum.toLocaleString()} pair limit. Choose CPU.`
      );
    progress?.(0.65, 'Reserving slots for all nearby features');
    result = await search(result.required);
  }
  if (!result.summaries) throw new Error('Radius catchment returned incomplete WebGPU output.');
  progress?.(1, 'Radius catchment');
  return proximityResult(input, 'catchment', selection, result.summaries, contributors);
}

const catchment: ToolImplementation = {
  supports: input => supportsProximity(input, 'catchment'),
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 centers and an inclusive float32 radius, so a target very close to the radius can change membership. Numeric summaries use float32.',
  run: runCatchment
};

export default catchment;
