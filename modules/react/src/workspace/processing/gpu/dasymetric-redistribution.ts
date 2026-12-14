// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  addDasymetricRedistributionRecipe,
  GPUPointInPolygonJoin,
  GPUSpatialLag
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterFractionalCoverageParameterValues,
  GPURasterFractionalCoverage
} from '@luma-contributors/analysis/raster-analysis';
import {getGrid} from '../raster-grid';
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
  addResidualSum,
  bindPolygons,
  checkPartitionOnGpu,
  checkTransferOutputBudget,
  checkTransferPartitions,
  getResultValue,
  packDensity,
  packTransferPolygons,
  prepareTransfer,
  readZeroStatus
} from './gv-8-transfer';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readFloat32Buffer, readUint32Buffer} from './pack';

const OPERATION = 'Dasymetric redistribution';
const MAXIMUM_ZONE_TUPLE_PRODUCT = 4_194_304;
const MAXIMUM_TUPLES = 100_000;
const MAXIMUM_CELL_TARGET_PAIRS = 1_000_000;
const CONTRIBUTORS = [
  'GPUGeometryValidity',
  'GPUSpatialPredicateJoin',
  'GPUPointInPolygonJoin',
  'GPURasterFractionalCoverage',
  'addDasymetricRedistributionRecipe',
  'GPUArealInterpolation',
  'GPUSpatialLag',
  'GPUReduction'
] as const;

type DensityColumns = {
  amounts: Float32Array;
  shares: Float32Array;
  allocated: Float32Array;
  unallocated: Float32Array;
  residual: number;
};

export function assembleRedistribution(
  input: ToolRun,
  transfer: ReturnType<typeof prepareTransfer>,
  densityName: string,
  columns: DensityColumns
) {
  const {layer, rows, values} = input;
  const {target, field, ledger} = transfer;
  return {
    name: (ledger ? 'Allocation ledger' : 'Redistributed') + ' · ' + field,
    source:
      `${layer.name} → ${target.name} · density from ${densityName} · ${values['density']} · fractional cell coverage · unallocated ${getResultValue(columns.residual).toLocaleString()}` +
      ` · WebGPU (${CONTRIBUTORS.join(', ')})` +
      (rows.length ? '' : ' · empty selection'),
    features: ledger
      ? rows.map((row, index) => {
          const feature = layer.features[row];
          return {
            ...feature,
            properties: {
              ...feature.properties,
              coverage: 1,
              allocated: getResultValue(columns.allocated[index]),
              unallocated: getResultValue(columns.unallocated[index])
            }
          };
        })
      : target.features.map((feature, index) => ({
          ...feature,
          properties: {
            ...feature.properties,
            transferred: getResultValue(columns.amounts[index]),
            sourceShares: getResultValue(columns.shares[index])
          }
        })),
    style: {field: ledger ? 'unallocated' : 'transferred'},
    summary: getPreservedFieldSummary(
      ledger ? layer : target,
      ledger ? ['allocated', 'unallocated'] : ['transferred', 'sourceShares']
    )
  };
}

const preflight = createExecutionPreflight((input: PreflightInput) => {
  const {rows, values} = input;
  const target = getTarget(input, values);
  const ancillary = getTarget(input, values, 'ancillary');
  if (target === ancillary) throw new Error('Choose a separate density grid and target layer.');
  checkTransferPartitions(rows.length, target.count);
  checkCapacity(OPERATION, 'density grid rows', ancillary.count, 65_536);
  const raster = getGrid(getAllRows(input, ancillary));
  const cellCount = raster.width * raster.height;
  const candidateCapacity = cellCount * target.count;
  const sourceCellPairs = cellCount * rows.length;
  const tupleCapacity = Math.min(
    sourceCellPairs,
    MAXIMUM_TUPLES,
    Math.floor(MAXIMUM_ZONE_TUPLE_PRODUCT / target.count)
  );
  const pairCapacity = Math.min(tupleCapacity, rows.length * target.count);
  checkCapacity(OPERATION, 'density grid cells', cellCount, 65_536);
  checkCapacity(
    OPERATION,
    'cell–target candidate pairs',
    candidateCapacity,
    MAXIMUM_CELL_TARGET_PAIRS
  );
  checkCapacity(
    OPERATION,
    'fractional coverage candidate pairs',
    sourceCellPairs,
    MAXIMUM_ZONE_TUPLE_PRODUCT
  );
  const packed = packTransferPolygons(input, getAllRows(input, target), raster.origin);
  const memory = [
    Math.max(
      candidateCapacity,
      tupleCapacity,
      packed.vertices,
      cellCount,
      rows.length ** 2,
      target.count ** 2
    ) * 16,
    candidateCapacity * 48 +
      tupleCapacity * 224 +
      packed.vertices * 192 +
      cellCount * 64 +
      (rows.length ** 2 + target.count ** 2) * 128
  ] as const;
  checkMemory(input.device, OPERATION, ...memory);
  const density = packDensity(input, raster, ancillary);
  return {
    cellCount,
    candidateCapacity,
    sourceCellPairs,
    tupleCapacity,
    pairCapacity,
    density,
    packed,
    memory
  };
});

const dasymetricRedistribution: ToolImplementation = {
  contributors: CONTRIBUTORS,
  supports: input => !input.rows.length || preflight.supports(input),
  difference:
    'WebGPU applies spherical cell-area weights to float32 planar overlaps, so partial cells and centers near a target boundary can change the shares. Choose CPU for holes, multipart areas, sources extending outside the grid, or grids with missing or negative densities.',
  async run(input) {
    const device = requireGpu(input, OPERATION);
    const {layer, rows, values, signal} = input;
    input.progress?.(0, 'Packing zones and the density grid');
    const transfer = prepareTransfer(input, true);
    const {target, totals, ledger} = transfer;
    checkTransferOutputBudget(input, target, ledger);
    const ancillary = getTarget(input, values, 'ancillary');
    if (target === ancillary) throw new Error('Choose a separate density grid and target layer.');
    if (!rows.length) {
      const zeroes = new Float32Array(target.count);
      input.progress?.(1, 'No source areas selected');
      return assembleRedistribution(input, transfer, ancillary.name, {
        amounts: zeroes,
        shares: zeroes,
        allocated: zeroes,
        unallocated: zeroes,
        residual: 0
      });
    }
    const {
      cellCount,
      candidateCapacity,
      sourceCellPairs,
      tupleCapacity,
      pairCapacity,
      density,
      packed,
      memory
    } = preflight.take(input);
    checkMemory(device, OPERATION, ...memory);
    input.progress?.(0.35, 'Assigning density cells and transferring source totals on WebGPU');
    const columns = await runGraph(
      input,
      device,
      'workspace-dasymetric-redistribution',
      context => {
        const {graph} = context;
        const source = bindPolygons(context, 'source', packed.sources);
        const recipient = bindPolygons(context, 'recipient', packed.targets);
        const checkSource = checkPartitionOnGpu(context, 'source', source);
        const checkTarget = checkPartitionOnGpu(context, 'recipient', recipient);
        const ownerLoss = bindStorage(context, 'cell-owner-loss', 'uint32', 1);
        const ownerUncertain = bindStorage(context, 'cell-owner-uncertain', 'uint32', 1);
        const owners = createTransientView(graph, 'cell-owners', 'uint32', cellCount);
        graph.add(
          new GPUPointInPolygonJoin({
            id: 'density-cell-owners',
            polygons: recipient,
            points: {
              kind: 'points',
              positions: bindStorage(context, 'cell-centers', 'float32x2', density.positions).view
            },
            candidateCapacity,
            boundaryRule: 'closed',
            output: {
              pointFeatureRows: owners,
              status: {overflow: ownerLoss.view, uncertainCount: ownerUncertain.view}
            }
          })
        );

        const coverageCount = bindStorage(context, 'coverage-tuple-count', 'uint32', 1);
        const coverageRequired = bindStorage(context, 'coverage-required-count', 'uint32', 1);
        const coverageLoss = bindStorage(context, 'coverage-tuple-loss', 'uint32', 1);
        const coverageCandidateLoss = bindStorage(context, 'coverage-candidate-loss', 'uint32', 1);
        const coverageValidity = bindStorage(
          context,
          'coverage-zone-validity',
          'uint32',
          rows.length
        );
        const coverage = {
          zoneIds: createTransientView(graph, 'coverage-zones', 'uint32', tupleCapacity),
          cellIds: createTransientView(graph, 'coverage-cells', 'uint32', tupleCapacity),
          fractions: createTransientView(graph, 'coverage-fractions', 'float32', tupleCapacity),
          zoneValidity: coverageValidity.view,
          status: {
            count: coverageCount.view,
            requiredCount: coverageRequired.view,
            overflow: coverageLoss.view,
            candidateOverflow: coverageCandidateLoss.view
          }
        };
        graph.add(
          new GPURasterFractionalCoverage({
            id: 'density-fractional-coverage',
            grid: density.metadata,
            zones: source,
            parameters: bindStorage(
              context,
              'fractional-coverage-parameters',
              'float32',
              getGPURasterFractionalCoverageParameterValues(density.metadata)
            ).view,
            candidateCapacity: sourceCellPairs,
            output: coverage
          })
        );

        const amounts = bindStorage(context, 'target-transfers', 'float32', target.count);
        const allocated = bindStorage(context, 'source-allocated', 'float32', rows.length);
        const unallocated = bindStorage(context, 'source-unallocated', 'float32', rows.length);
        const result = addDasymetricRedistributionRecipe(graph, {
          grid: density.metadata,
          source: {kind: 'coverage', coverage},
          sourceTotals: bindStorage(context, 'source-totals', 'float32', totals).view,
          targetZones: owners,
          targetZoneCount: target.count,
          ancillary: {
            id: 'spherical-area-weighted-density',
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: bindStorage(context, 'density', 'float32', density.density).view
            }
          },
          denominator: 'zone',
          pairCapacity,
          output: {
            targetTotals: amounts.view,
            sourceAllocatedTotals: allocated.view,
            sourceUnallocatedTotals: unallocated.view
          }
        });
        const shares = bindStorage(context, 'target-source-shares', 'float32', target.count);
        if (!ledger)
          graph.add(
            new GPUSpatialLag({
              id: 'sum-source-shares',
              weights: result.intermediates.weights,
              values: bindStorage(
                context,
                'unit-source-shares',
                'float32',
                new Float32Array(rows.length).fill(1)
              ).view,
              output: shares.view
            })
          );
        const sum = addResidualSum(context, unallocated.view);

        const statuses = [
          {name: 'redistribution completeness', view: result.status.complete, expected: 1},
          ...Object.entries({
            'invalid coverage tuples': result.status.invalidTupleCount,
            'invalid source totals': result.status.invalidSourceCount,
            'arithmetic errors': result.status.arithmeticInvalidCount,
            'weighted pair overflow': result.intermediates.weights.status.overflow
          }).map(([name, view]) => ({name, view, expected: 0}))
        ].map(({name, view, expected}, index) => {
          const status = bindStorage(context, 'redistribution-status-' + index, 'uint32', 1);
          graph.add(
            new GPUReduction({
              id: 'publish-redistribution-status-' + index,
              operation: 'max',
              input: view!,
              output: status.view
            })
          );
          return {name, expected, status};
        });
        return {
          checkSource,
          checkTarget,
          ownerLoss,
          ownerUncertain,
          coverageCount,
          coverageRequired,
          coverageLoss,
          coverageCandidateLoss,
          coverageValidity,
          statuses,
          amounts,
          shares,
          allocated,
          unallocated,
          sum
        };
      },
      async output => {
        await output.checkSource(signal, layer.name);
        await output.checkTarget(signal, target.name);
        await readZeroStatus(
          output.ownerLoss,
          signal,
          `Density cell–target capacity (${candidateCapacity})`
        );
        await readZeroStatus(output.ownerUncertain, signal, 'Uncertain density cell ownership');
        await readZeroStatus(
          output.coverageCandidateLoss,
          signal,
          `Density fractional coverage candidate capacity (${sourceCellPairs})`
        );
        await readZeroStatus(
          output.coverageLoss,
          signal,
          `Density fractional coverage tuple capacity (${tupleCapacity})`
        );
        const [count] = await readUint32Buffer(output.coverageCount.buffer, signal, 1);
        const [required] = await readUint32Buffer(output.coverageRequired.buffer, signal, 1);
        if (count !== required || count > tupleCapacity)
          throw new Error('WebGPU fractional coverage returned incomplete tuples. Choose CPU.');
        const validity = await readUint32Buffer(
          output.coverageValidity.buffer,
          signal,
          rows.length
        );
        if (validity.some(flag => !flag))
          throw new Error(
            'WebGPU could not compute fractional coverage for a source area. Choose CPU.'
          );
        for (const {name, expected, status} of output.statuses) {
          const [word] = await readUint32Buffer(status.buffer, signal, 1);
          if (word !== expected)
            throw new Error(
              `WebGPU ${name} check returned ${word}; expected ${expected}. Choose CPU.`
            );
        }
        input.progress?.(0.85, 'Reading redistributed values');
        const [amounts, shares, allocated, unallocated, residual] = await Promise.all([
          ledger
            ? new Float32Array()
            : readFloat32Buffer(output.amounts.buffer, signal, target.count),
          ledger
            ? new Float32Array()
            : readFloat32Buffer(output.shares.buffer, signal, target.count),
          ledger
            ? readFloat32Buffer(output.allocated.buffer, signal, rows.length)
            : new Float32Array(),
          ledger
            ? readFloat32Buffer(output.unallocated.buffer, signal, rows.length)
            : new Float32Array(),
          readFloat32Buffer(output.sum.buffer, signal, 1)
        ]);
        return {amounts, shares, allocated, unallocated, residual: residual[0]};
      }
    );
    const result = assembleRedistribution(input, transfer, ancillary.name, columns);
    input.progress?.(1, 'Density redistribution ready');
    return result;
  }
};

export default dasymetricRedistribution;
