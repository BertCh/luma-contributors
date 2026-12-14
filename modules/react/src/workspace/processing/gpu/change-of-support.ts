// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  addChangeOfSupportRecipe,
  GPUSpatialLag
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {getGPUPolygonRasterizationParameterValues} from '@luma-contributors/analysis/raster-analysis';
import {getFeatureBounds} from '../../../map/features';
import type {ToolImplementation, ToolRun} from '../types';
import {getTarget} from '../vector-common';
import {
  bindStorage,
  checkCapacity,
  checkMemory,
  createExecutionPreflight,
  getAllRows,
  type PreflightInput,
  requireGpu,
  runGraph
} from './gv-8-graph';
import {
  addArithmetic,
  addResidualSum,
  bindPolygons,
  checkPartitionOnGpu,
  checkTransferOutputBudget,
  checkTransferPartitions,
  getResultValue,
  packRowAreas,
  packTransferPolygons,
  prepareTransfer,
  readZeroStatus
} from './gv-8-transfer';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readFloat32Buffer} from './pack';

const OPERATION = 'Areal interpolation';
const GRID_RESOLUTION = 256;
const MAXIMUM_CROSSINGS = 500_000;
const CONTRIBUTORS = [
  'GPUGeometryValidity',
  'GPUSpatialPredicateJoin',
  'addChangeOfSupportRecipe',
  'GPUPolygonRasterization',
  'GPUArealInterpolation',
  'GPUSpatialLag',
  'GPURasterArithmetic',
  'GPUReduction'
] as const;

export function getChangeGrid(
  bounds: readonly [number, number, number, number]
): GPURasterMetadata {
  const [west, south, east, north] = bounds;
  const longitudeSpan = east - west;
  const latitudeSpan = north - south;
  if (
    !(longitudeSpan > 0 && latitudeSpan > 0 && longitudeSpan <= 180 && south >= -90 && north <= 90)
  )
    throw new Error(
      'Choose a regional area spanning both axes and at most 180° of longitude. Use CPU for larger extents.'
    );
  const scale = GRID_RESOLUTION / Math.max(longitudeSpan, latitudeSpan);
  const width = Math.max(1, Math.round(longitudeSpan * scale));
  const height = Math.max(1, Math.round(latitudeSpan * scale));
  const spacingX = longitudeSpan / width;
  const spacingY = latitudeSpan / height;
  if (!(Math.fround(spacingX) > 0 && Math.fround(spacingY) > 0))
    throw new Error('Areal interpolation grid spacing is below float32 precision. Choose CPU.');
  return {
    width,
    height,
    affine: [spacingX, 0, 0, 0, -spacingY, latitudeSpan],
    pixelInterpretation: 'area'
  };
}

type ChangeColumns = {
  amounts: Float32Array;
  coverage: Float32Array;
  allocated: Float32Array;
  unallocated: Float32Array;
  residual: number;
};

export function assembleChange(
  input: ToolRun,
  transfer: ReturnType<typeof prepareTransfer>,
  columns: ChangeColumns,
  grid?: GPURasterMetadata
) {
  const {layer, rows} = input;
  const {target, field, rate, ledger} = transfer;
  const method = rate ? 'share-weighted rate' : 'area share';
  const provenance = grid
    ? `${grid.width} × ${grid.height} raster cells · WebGPU (${CONTRIBUTORS.join(', ')})`
    : 'empty selection · WebGPU (addChangeOfSupportRecipe)';
  return {
    name: (ledger ? 'Allocation ledger' : 'Transferred') + ' · ' + field,
    source:
      `${layer.name} → ${target.name} · ${method} · spherical raster cell areas` +
      (rate ? '' : ' · unallocated ' + getResultValue(columns.residual).toLocaleString()) +
      ' · ' +
      provenance,
    features: ledger
      ? rows.map((row, index) => {
          const feature = layer.features[row];
          return {
            ...feature,
            properties: {
              ...feature.properties,
              coverage: getResultValue(columns.coverage[index]),
              allocated: getResultValue(columns.allocated[index]),
              unallocated: getResultValue(columns.unallocated[index])
            }
          };
        })
      : target.features.map((feature, index) => {
          const coverage = getResultValue(columns.coverage[index]);
          return {
            ...feature,
            properties: {
              ...feature.properties,
              transferred: rate && coverage === 0 ? null : getResultValue(columns.amounts[index]),
              coverage
            }
          };
        }),
    style: {field: ledger ? 'unallocated' : 'transferred'},
    summary: getPreservedFieldSummary(
      ledger ? layer : target,
      ledger ? ['coverage', 'allocated', 'unallocated'] : ['transferred', 'coverage']
    )
  };
}

const preflight = createExecutionPreflight((input: PreflightInput) => {
  const {layer, rows, values} = input;
  const target = getTarget(input, values);
  checkTransferPartitions(rows.length, target.count);
  const bounds = getFeatureBounds([...rows.map(row => layer.features[row]), ...target.features]);
  const grid = getChangeGrid(bounds);
  const cellCount = grid.width * grid.height;
  const packed = packTransferPolygons(input, getAllRows(input, target), [bounds[0], bounds[1]]);
  const sourceCrossings = Math.max(
    2,
    Math.min(MAXIMUM_CROSSINGS, (packed.sources.vertices.length / 2) * grid.height)
  );
  const targetCrossings = Math.max(
    2,
    Math.min(MAXIMUM_CROSSINGS, (packed.targets.vertices.length / 2) * grid.height)
  );
  const pairCapacity = Math.min(cellCount, rows.length * target.count);
  checkCapacity(OPERATION, 'grid cells', cellCount, GRID_RESOLUTION ** 2);
  const memory = [
    Math.max(
      sourceCrossings,
      targetCrossings,
      cellCount,
      packed.vertices,
      rows.length ** 2,
      target.count ** 2
    ) * 32,
    (sourceCrossings + targetCrossings) * 64 +
      cellCount * 192 +
      packed.vertices * 192 +
      (rows.length ** 2 + target.count ** 2) * 128
  ] as const;
  checkMemory(input.device, OPERATION, ...memory);
  return {bounds, grid, packed, sourceCrossings, targetCrossings, pairCapacity, memory};
});

const changeOfSupport: ToolImplementation = {
  contributors: CONTRIBUTORS,
  supports: input => !input.rows.length || preflight.supports(input),
  difference:
    'WebGPU transfers values at float32 precision and estimates spherical overlap using half-open cell-center membership on a raster up to 256 cells per axis, so narrow overlaps can disappear. Choose CPU for holes, multipart areas or sources containing no cell center.',
  async run(input) {
    const device = requireGpu(input, OPERATION);
    const {layer, rows, signal} = input;
    input.progress?.(0, 'Packing source and target zones');
    const transfer = prepareTransfer(input, false);
    const {target, totals, rate, ledger} = transfer;
    checkTransferOutputBudget(input, target, ledger);
    if (!rows.length) {
      const zeroes = new Float32Array(target.count);
      input.progress?.(1, 'No source areas selected');
      return assembleChange(input, transfer, {
        amounts: zeroes,
        coverage: zeroes,
        allocated: zeroes,
        unallocated: zeroes,
        residual: 0
      });
    }

    const {bounds, grid, packed, sourceCrossings, targetCrossings, pairCapacity, memory} =
      preflight.take(input);
    checkMemory(device, OPERATION, ...memory);
    const cellWeights = packRowAreas(grid, bounds[3]);
    input.progress?.(0.35, 'Rasterizing zones and transferring values on WebGPU');
    const columns = await runGraph(
      input,
      device,
      'workspace-change-of-support',
      context => {
        const {graph} = context;
        const source = bindPolygons(context, 'source', packed.sources);
        const recipient = bindPolygons(context, 'recipient', packed.targets);
        const checkSource = checkPartitionOnGpu(context, 'source', source);
        const checkTarget = checkPartitionOnGpu(context, 'recipient', recipient);
        const pairLoss = bindStorage(context, 'transfer-pair-loss', 'uint32', 1);
        const noSourceArea = bindStorage(context, 'unrasterized-sources', 'uint32', 1);
        const sourceRasterLoss = bindStorage(context, 'source-raster-loss', 'uint32', 1);
        const targetRasterLoss = bindStorage(context, 'target-raster-loss', 'uint32', 1);
        const result = addChangeOfSupportRecipe(graph, {
          grid,
          parameters: bindStorage(
            context,
            'zone-raster-parameters',
            'float32',
            getGPUPolygonRasterizationParameterValues(grid)
          ).view,
          source: {...source, crossingCapacity: sourceCrossings},
          target: {...recipient, crossingCapacity: targetCrossings},
          pairCapacity,
          cellWeights: bindStorage(context, 'spherical-area-weights', 'float32', cellWeights).view,
          denominator: 'zone',
          output: {
            status: {
              overflow: pairLoss.view,
              invalidCount: noSourceArea.view,
              rasterOverflow: [sourceRasterLoss.view, targetRasterLoss.view]
            }
          }
        });
        const clampCoverage = {
          operation: 'add',
          constantB: 0,
          clampMinimum: 0,
          clampMaximum: 1
        } as const;
        const sourceCoverage = addArithmetic(
          context,
          'source-coverage',
          result.sourceTransferredFractions,
          clampCoverage
        );
        const values = bindStorage(context, 'source-values', 'float32', totals).view;
        const allocated = rate
          ? undefined
          : addArithmetic(
              context,
              'allocated-by-source',
              values,
              {operation: 'multiply'},
              sourceCoverage.view
            );
        const unallocated =
          allocated &&
          addArithmetic(
            context,
            'unallocated-by-source',
            values,
            {operation: 'subtract'},
            allocated.view
          );
        const sum = unallocated && addResidualSum(context, unallocated.view);
        const amounts = ledger
          ? undefined
          : bindStorage(context, 'amounts', 'float32', target.count);
        const rawTargetCoverage = ledger
          ? undefined
          : bindStorage(context, 'target-coverage', 'float32', target.count);
        if (amounts && rawTargetCoverage) {
          graph.add(
            new GPUSpatialLag({
              id: 'source-share-transfer',
              weights: result.extensiveWeights,
              values,
              normalize: rate,
              output: amounts.view
            })
          );
          graph.add(
            new GPUSpatialLag({
              id: 'target-area-coverage',
              weights: result.intensiveWeights,
              values: bindStorage(
                context,
                'unit-source-values',
                'float32',
                new Float32Array(rows.length).fill(1)
              ).view,
              output: rawTargetCoverage.view
            })
          );
        }
        const targetCoverage =
          rawTargetCoverage &&
          addArithmetic(context, 'bounded-target-coverage', rawTargetCoverage.view, clampCoverage);

        return {
          checkSource,
          checkTarget,
          pairLoss,
          noSourceArea,
          sourceRasterLoss,
          targetRasterLoss,
          sourceCoverage,
          amounts,
          targetCoverage,
          allocated,
          unallocated,
          sum
        };
      },
      async output => {
        await output.checkSource(signal, layer.name);
        await output.checkTarget(signal, target.name);
        await readZeroStatus(
          output.sourceRasterLoss,
          signal,
          `Source raster crossing capacity (${sourceCrossings})`
        );
        await readZeroStatus(
          output.targetRasterLoss,
          signal,
          `Target raster crossing capacity (${targetCrossings})`
        );
        await readZeroStatus(
          output.pairLoss,
          signal,
          `Areal interpolation pair capacity (${pairCapacity})`
        );
        await readZeroStatus(
          output.noSourceArea,
          signal,
          'A source area contains no WebGPU raster cell center. Choose CPU. WebGPU raster support'
        );
        input.progress?.(0.85, 'Reading transferred values');
        const [amounts, coverage, allocated, unallocated, residual] = await Promise.all([
          output.amounts
            ? readFloat32Buffer(output.amounts.buffer, signal, target.count)
            : new Float32Array(),
          readFloat32Buffer(
            (output.targetCoverage ?? output.sourceCoverage).buffer,
            signal,
            ledger ? rows.length : target.count
          ),
          ledger
            ? readFloat32Buffer(output.allocated!.buffer, signal, rows.length)
            : new Float32Array(),
          ledger
            ? readFloat32Buffer(output.unallocated!.buffer, signal, rows.length)
            : new Float32Array(),
          output.sum ? readFloat32Buffer(output.sum.buffer, signal, 1) : [0]
        ]);
        return {amounts, coverage, allocated, unallocated, residual: residual[0]};
      }
    );
    const result = assembleChange(input, transfer, columns, grid);
    input.progress?.(1, 'Areal interpolation ready');
    return result;
  }
};

export default changeOfSupport;
