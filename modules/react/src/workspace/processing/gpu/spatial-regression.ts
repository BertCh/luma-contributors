// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPermutationParameterValues,
  GPU_GLOBAL_PERMUTATION_SUMMARY,
  GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RESIDUAL_SUM_OF_SQUARES,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_TOTAL_SUM_OF_SQUARES,
  GPUContiguityWeights,
  GPUGlobalPermutationTest,
  GPUGlobalSpatialStatistics,
  GPUSpatialWeightsTransform
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {GPUGraphDataView} from '@luma.gl/graph/api';
import {asNumber, getPermutations} from '../statistics-input';
import type {ToolImplementation, ToolRun} from '../types';
import {
  bind,
  type ColumnGraph,
  getColumnCapacityIssue,
  requireColumnDevice,
  runColumnGraph
} from './column-graph';
import {addLinearFit, assembleLinearFit, LINEAR_CONTRIBUTOR, readLinearFit} from './gs-2-linear';
import {checkModelCapacity, createModelStorage, getModelFields, packModel} from './gs-2-model';
import {
  checkStatusWord,
  isAtMostFloat32,
  packPolygonRings,
  readFloat32Buffer,
  readUint32Buffer
} from './pack';

const CONTRIBUTORS = [
  LINEAR_CONTRIBUTOR,
  'GPUContiguityWeights',
  'GPUSpatialWeightsTransform',
  'GPUGlobalPermutationTest',
  'GPUGlobalSpatialStatistics'
] as const;
const MAXIMUM_VERTICES = 125_000;
const MAXIMUM_NEIGHBOR_SLOTS = 100_000;
const MAXIMUM_CANDIDATE_PAIRS = 400_000;
const MAXIMUM_PERMUTATION_SLOT_VISITS = 24_000_000;

function planSpatial({
  layer,
  rows,
  values,
  device
}: Pick<ToolRun, 'layer' | 'rows' | 'values' | 'device'>) {
  const rowCount = rows.length;
  const slotCapacity = Math.min(rowCount * Math.min(32, rowCount - 1), MAXIMUM_NEIGHBOR_SLOTS);
  const permutations = getPermutations(values);
  // The pass includes the observed statistic and requires at least one shuffle.
  const drawCount = Math.max(permutations, 1);
  if (slotCapacity * (drawCount + 1) > MAXIMUM_PERMUTATION_SLOT_VISITS)
    throw new Error(
      'WebGPU spatial regression exceeds the 24 million permutation neighbor-visit budget. Use fewer permutations, filter the selection or choose the CPU engine.'
    );

  let vertexCount = 0;
  for (const row of rows) {
    const geometry = layer.features[row]?.geometry;
    if (geometry?.type !== 'Polygon' && geometry?.type !== 'MultiPolygon')
      throw new Error('Spatial regression requires polygon features.');
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) for (const ring of polygon) vertexCount += ring.length;
    if (vertexCount > MAXIMUM_VERTICES)
      throw new Error(
        'WebGPU spatial regression exceeds the 125,000 vertex limit. Filter the selection or choose the CPU engine.'
      );
  }
  if (!vertexCount) throw new Error('Include polygons with shared boundaries.');
  const pairCapacity = Math.min(Math.max(slotCapacity * 4, vertexCount), MAXIMUM_CANDIDATE_PAIRS);
  const batchSize = Math.min(drawCount + 1, 8);
  const issue = getColumnCapacityIssue(
    device,
    'WebGPU spatial regression',
    rowCount,
    20_000,
    Math.max(4096, pairCapacity * 16, vertexCount * 16, batchSize * rowCount * 4),
    pairCapacity * 128 + vertexCount * 192 + slotCapacity * 16 + 4096 + rowCount * 768
  );
  if (issue) throw new Error(issue);
  return {slotCapacity, pairCapacity, permutations, drawCount, batchSize};
}

function supportsSpatialRegression(
  input: Pick<ToolRun, 'kind' | 'rows' | 'layer' | 'values' | 'engine' | 'device'>
) {
  if (input.kind !== 'polygon') return false;
  // Explicit runs report the exact limit from the planner before packing.
  if (input.engine === 'WebGPU') return true;
  try {
    planSpatial(input);
    return true;
  } catch {
    return false;
  }
}

function prepareSpatial(input: ToolRun) {
  const plan = planSpatial(input);
  input.signal.throwIfAborted();
  // Match the CPU's absolute float32 coordinates and exact vertex/edge equality.
  return {
    ...plan,
    data: packPolygonRings(input, [0, 0]),
    criterion: input.values['criterion'] === 'rook' ? ('rook' as const) : ('queen' as const)
  };
}

function addSpatialTest(
  context: ColumnGraph,
  prepared: ReturnType<typeof prepareSpatial>,
  residuals: GPUGraphDataView<'float32'>
) {
  const {graph, storage} = context;
  const {float, unsigned} = createModelStorage(context);
  const {data, criterion, slotCapacity, pairCapacity, drawCount, batchSize} = prepared;
  const overflow = unsigned('neighbor-overflow');
  const candidateOverflow = unsigned('candidate-overflow');
  const requiredCount = unsigned('required-neighbors');
  const topology = new GPUContiguityWeights({
    criterion,
    pairCapacity,
    polygons: {
      kind: 'polygons',
      positions: bind(graph, storage('vertices', data.vertices), 'float32x2'),
      ringOffsets: unsigned('ring-offsets', data.ringOffsets).view,
      polygonOffsets: unsigned('polygon-offsets', data.polygonOffsets).view,
      featureOffsets: unsigned('feature-offsets', data.featureOffsets).view
    },
    output: {
      offsets: unsigned('neighbor-offsets', data.count + 1).view,
      neighbors: unsigned('neighbors', slotCapacity).view,
      weights: float('weights', slotCapacity).view,
      status: {
        overflow: overflow.view,
        candidateOverflow: candidateOverflow.view,
        requiredCount: requiredCount.view
      }
    }
  });
  graph.add(topology);
  // Join counts give exact directed links across finite residuals, even when their
  // magnitude is zero. Binarized links use the same endpoint and island rules as Moran's I.
  const activeJoins = unsigned('active-residual-joins', 3);
  graph.add(
    new GPUGlobalSpatialStatistics({
      weights: topology.outputWeights,
      values: residuals,
      statistics: ['joinCount'],
      islands: 'exclude',
      output: {
        summary: float('active-join-summary', GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.length).view,
        joinCounts: activeJoins.view
      }
    })
  );
  const rowWeights = new GPUSpatialWeightsTransform({
    weights: topology.outputWeights,
    operation: 'row'
  });
  graph.add(rowWeights);
  const summary = float('residual-moran-summary', GPU_GLOBAL_PERMUTATION_SUMMARY.length);
  const count = unsigned('connected-residuals');
  const complete = unsigned('permutations-complete');
  const permutationOverflow = unsigned('permutation-overflow');
  graph.add(
    new GPUGlobalPermutationTest({
      weights: rowWeights.outputWeights,
      values: residuals,
      statistic: 'moran',
      islands: 'exclude',
      alternative: 'folded',
      maximumPermutations: drawCount,
      permutationBatchSize: batchSize,
      parameters: unsigned(
        'permutation-settings',
        getGPUPermutationParameterValues({seed: 1, permutationCount: drawCount})
      ).view,
      output: {
        summary: summary.view,
        analysisCount: count.view,
        status: {complete: complete.view, overflow: permutationOverflow.view}
      }
    })
  );
  return {
    summary,
    count,
    activeJoins,
    overflow,
    candidateOverflow,
    requiredCount,
    complete,
    permutationOverflow
  };
}

async function readSpatialTest(
  {signal}: ToolRun,
  output: ReturnType<typeof addSpatialTest>,
  fitSummary: Float32Array,
  {
    criterion,
    slotCapacity,
    pairCapacity,
    permutations,
    drawCount
  }: ReturnType<typeof prepareSpatial>
) {
  const [overflow, candidateOverflow, requiredCount, count, complete, permutationOverflow] =
    await Promise.all(
      [
        output.overflow,
        output.candidateOverflow,
        output.requiredCount,
        output.count,
        output.complete,
        output.permutationOverflow
      ].map(({buffer}) => readUint32Buffer(buffer, signal, 1).then(words => words[0]))
    );
  checkStatusWord(
    candidateOverflow,
    `WebGPU contiguity (${pairCapacity.toLocaleString()} candidate pair limit, filter the selection or choose the CPU engine)`
  );
  checkStatusWord(
    overflow,
    `WebGPU contiguity (${slotCapacity.toLocaleString()} neighbor slot limit, filter the selection or choose the CPU engine)`
  );
  checkStatusWord(permutationOverflow, 'WebGPU residual permutation test');
  if (requiredCount === 0)
    throw new Error('No neighbors found. Choose polygons sharing vertices or edges.');
  const [summary, activeJoins] = await Promise.all([
    readFloat32Buffer(output.summary.buffer, signal, GPU_GLOBAL_PERMUTATION_SUMMARY.length),
    readUint32Buffer(output.activeJoins.buffer, signal, 3)
  ]);
  const activeLinkCount = activeJoins[0] + activeJoins[1] + activeJoins[2];
  if (activeLinkCount < count || activeLinkCount > requiredCount)
    throw new Error(
      'WebGPU returned inconsistent residual neighbor counts. Choose the CPU engine.'
    );
  const diagnosis = assembleResidualDiagnosis({
    criterion,
    permutations,
    count,
    fitSummary,
    permutationSummary: summary,
    activeLinkCount
  });
  if (
    summary[GPU_GLOBAL_PERMUTATION_SUMMARY.permutationCount] !== drawCount ||
    (diagnosis.statistic !== null && complete !== 1)
  )
    throw new Error(
      'WebGPU residual permutation test returned incomplete results. Choose the CPU engine.'
    );
  return diagnosis;
}

// A centered fitted value involves the solve, rounded differences, and a short dot
// product. Use eight float32 unit roundoffs of the centered response RMS as the local
// noise floor. Compare squared norms because R² rounds much sooner than RSS/TSS.
const MINIMUM_RESIDUAL_ENERGY_FRACTION = (8 * 2 ** -24) ** 2;

export function assembleResidualDiagnosis({
  criterion,
  permutations,
  count,
  activeLinkCount,
  fitSummary,
  permutationSummary
}: {
  criterion: 'queen' | 'rook';
  permutations: number;
  count: number;
  activeLinkCount: number;
  fitSummary: Float32Array;
  permutationSummary: Float32Array;
}) {
  const residualSumSquares = fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RESIDUAL_SUM_OF_SQUARES];
  const totalSumSquares = fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_TOTAL_SUM_OF_SQUARES];
  const unresolvedVariation =
    !Number.isFinite(residualSumSquares) ||
    !Number.isFinite(totalSumSquares) ||
    totalSumSquares <= 0 ||
    isAtMostFloat32(residualSumSquares / totalSumSquares, MINIMUM_RESIDUAL_ENERGY_FRACTION);
  const statistic =
    count >= 3 && !unresolvedVariation
      ? asNumber(permutationSummary[GPU_GLOBAL_PERMUTATION_SUMMARY.observed])
      : null;
  // On a complete row-standardized graph every relabeling ties in exact arithmetic.
  const completeGraph = activeLinkCount === count * (count - 1);
  return {
    statistic,
    permutation:
      permutations && statistic !== null
        ? completeGraph
          ? 1
          : asNumber(permutationSummary[GPU_GLOBAL_PERMUTATION_SUMMARY.pseudoPValue])
        : null,
    count,
    detail:
      'Residual Moran’s I uses ' +
      criterion +
      ' neighbors.' +
      (count >= 3 && unresolvedVariation
        ? ' The float32 fit cannot resolve residual variation for this test. Choose the CPU engine for higher precision.'
        : permutations
          ? ' The two-sided permutation p-value measures distance from the mean of ' +
            permutations +
            ' residual shuffles, seed 1.'
          : '') +
      ' Exploratory diagnostic.'
  };
}

const spatialRegression: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU can reject nearly collinear predictors or withhold Moran’s I when float32 cannot resolve residual variation. Permutation p-values use different shuffles and reference values (the simulated mean for WebGPU and the theoretical expectation for CPU).',
  supports: supportsSpatialRegression,
  async run(input) {
    const device = requireColumnDevice(input);
    const names = getModelFields(input.values);
    checkModelCapacity(device, input.rows.length, names.length, 'linear');
    const spatial = prepareSpatial(input);
    const packed = packModel(input, names, 'linear');
    return runColumnGraph(input, 'spatial-regression', async context => {
      const linear = addLinearFit(context, packed, names.length);
      const residualTest = addSpatialTest(context, spatial, linear.residuals.view);
      await context.submit();
      const fit = await readLinearFit(input, linear, packed.completeCount);
      const diagnosis = await readSpatialTest(input, residualTest, fit.summary, spatial);
      return assembleLinearFit(input, names, fit, CONTRIBUTORS, diagnosis);
    });
  }
};

export default spatialRegression;
