// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUReduction,
  GPUSegmentedReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSortedSegmentSumNodes} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  getRegressionTileLayout,
  getRowTileSumNodes,
  REGRESSION_TILE_WORKGROUP_SIZE
} from './regression-row-tiles';
import {getCholeskyWGSL} from './spatial-regression-solve';

const OPERATION = 'GPUSpatialPanelErrorMaximumLikelihood';
// Covers GPUSort's radix/scan plan for up to 24 key bits and 2^24 scalar keys.
const CLUSTER_SORT_NODE_ALLOWANCE = 512;
// At most three 256-way levels plus scalar publication for the largest supported panel axis.
const CLUSTER_ID_REDUCTION_NODE_ALLOWANCE = 4;

export function validatePanelErrorClusterAxis(
  id: string,
  axis: 'entity' | 'time',
  name = 'output.clusteredCovariance.axis'
): void {
  validateRequirement(
    id,
    axis === 'entity' || axis === 'time',
    `${name} must be 'entity' or 'time'`
  );
}

function getClusterLayout(
  entityCount: number,
  periodCount: number,
  designWidth: number,
  predictorCount: number,
  axis: 'entity' | 'time'
) {
  const clusterCount = axis === 'entity' ? entityCount : periodCount;
  const clusterSize = axis === 'entity' ? periodCount : entityCount;
  const scoreLayout = getRegressionTileLayout(clusterSize);
  const gramLayout = getRegressionTileLayout(entityCount * periodCount);
  const covarianceLayout = getRegressionTileLayout(clusterCount);
  return {
    clusterCount,
    clusterSize,
    scoreLayout,
    gramLayout,
    covarianceLayout,
    gramTermCount: (designWidth * (designWidth + 1)) / 2,
    covarianceTermCount: (predictorCount * (predictorCount + 1)) / 2,
    scoreCount: clusterCount * designWidth
  };
}

export function getPanelErrorClusteredCovarianceAllocationLengths(
  entityCount: number,
  periodCount: number,
  designWidth: number,
  predictorCount: number,
  axis: 'entity' | 'time'
) {
  const layout = getClusterLayout(entityCount, periodCount, designWidth, predictorCount, axis);
  return {
    'clustered covariance filtered rows': entityCount * periodCount * (designWidth + 1),
    'clustered covariance profile residuals': entityCount * periodCount,
    'clustered covariance Gram partials': layout.gramLayout.tileCount * layout.gramTermCount,
    'clustered covariance Gram': layout.gramTermCount,
    'clustered covariance bread': 1 + predictorCount * designWidth,
    'clustered covariance score partials': layout.scoreCount * layout.scoreLayout.tileCount,
    'clustered covariance scores': layout.scoreCount,
    'clustered covariance score offsets': layout.scoreCount + 1,
    'clustered covariance group sum offsets': layout.clusterCount + 1,
    'clustered covariance partials':
      layout.covarianceLayout.tileCount * layout.covarianceTermCount,
    'clustered covariance triangle': layout.covarianceTermCount
  };
}

export function getPanelErrorClusteredCovarianceNodeCount(
  designWidth: number,
  withClusterIds: boolean
): number {
  // Three two-pass tiled reductions at most (including the score tile plus segmented reduction),
  // plus filtering, the score offsets, the small bread solve and final publication.
  return (
    10 +
    (withClusterIds
      ? 2 + CLUSTER_SORT_NODE_ALLOWANCE + 2 * designWidth + CLUSTER_ID_REDUCTION_NODE_ALLOWANCE
      : 0)
  );
}

/**
 * Conditional slope CR0 on the fitted panel design. F = I - lambda W acts on both the transformed
 * design D (including any profiled nuisance columns) and its residual u. For each cluster, we
 * reduce s_g = sum((FD)_row * (Fu)_row). Only slope rows of B = ((FD)'(FD))^-1 are needed.
 * Accumulating outer products of B s_g gives the symmetric slope block of the sandwich.
 */
export function getPanelErrorClusteredCovarianceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    entityCount: number;
    periodCount: number;
    predictorCount: number;
    designWidth: number;
    axis: 'entity' | 'time';
    clusterIds?: GraphDataView<'uint32'>;
    offsets: GraphDataView<'uint32'>;
    neighbors: GraphDataView<'uint32'>;
    weights: GraphDataView<'float32'>;
    predictors: GraphDataView<'float32'>;
    profileResiduals: GraphDataView<'float32'>;
    summary: GraphDataView<'float32'>;
    code: GraphDataView<'uint32'>;
    matrix: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, entityCount, periodCount, predictorCount, designWidth, axis, clusterIds} = props;
  const rowCount = entityCount * periodCount;
  const {
    clusterCount,
    clusterSize,
    scoreLayout,
    gramLayout,
    covarianceLayout,
    gramTermCount,
    covarianceTermCount,
    scoreCount
  } = getClusterLayout(entityCount, periodCount, designWidth, predictorCount, axis);
  const prefix = `${id}-clustered-covariance`;
  const view = (name: string, length: number) =>
    createTransientView(graph, `${prefix}-${name}`, 'float32', length);
  const filtered = view('filtered', rowCount * (designWidth + 1));
  const gram = view('gram', gramTermCount);
  const bread = view('bread', 1 + predictorCount * designWidth);
  const scorePartials = view('score-partials', scoreCount * scoreLayout.tileCount);
  const scores = view('scores', scoreCount);
  const scoreOffsets = createTransientView(graph, `${prefix}-score-offsets`, 'uint32', scoreCount + 1);
  const covariance = view('triangle', covarianceTermCount);
  const read = getWGSLKernelBinding;
  const write = (name: string, destination: GraphDataView) =>
    getWGSLKernelBinding(name, destination, 'read_write');
  const width = `const WIDTH: u32 = ${designWidth}u;
const ROW_WIDTH: u32 = WIDTH + 1u;`;
  const triangleIndex = `fn triangleIndex(first: u32, second: u32) -> u32 {
  let high = max(first, second);
  return high * (high + 1u) / 2u + min(first, second);
}`;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${prefix}-filter`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        read('offsets', props.offsets),
        read('neighbors', props.neighbors),
        read('weights', props.weights),
        read('design', props.predictors),
        read('profileResiduals', props.profileResiduals),
        read('summary', props.summary),
        read('code', props.code),
        write('filtered', filtered)
      ],
      declarations: `${width}
fn designValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  if (column == WIDTH) { return profileResiduals[profileResidualsOffset + row]; }
  return design[designOffset + row * (WIDTH - 1u) + column - 1u];
}`,
      body: `let destination = filteredOffset + index * ROW_WIDTH;
  let lambda = summary[summaryOffset + 1u];
  if (code[codeOffset] != 0u) {
    for (var column = 0u; column < ROW_WIDTH; column++) {
      filtered[destination + column] = 0.0;
    }
    return;
  }
  var lagged: array<f32, ${designWidth + 1}>;
  let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var edge = begin; edge < end; edge++) {
    let neighbor = neighbors[neighborsOffset + edge];
    if (neighbor >= ${rowCount}u) { continue; }
    let weight = weights[weightsOffset + edge];
    for (var column = 0u; column < ROW_WIDTH; column++) {
      lagged[column] += weight * designValue(neighbor, column);
    }
  }
  for (var column = 0u; column < ROW_WIDTH; column++) {
    filtered[destination + column] = designValue(index, column) - lambda * lagged[column];
  }`
    }),
    ...getRowTileSumNodes(graph, {
      id: `${prefix}-gram`,
      operation: OPERATION,
      variant: 'filtered-gram',
      rowCount,
      layout: gramLayout,
      sumCount: gramTermCount,
      partial: view('gram-partials', gramLayout.tileCount * gramTermCount),
      output: gram,
      bindings: [read('filtered', filtered)],
      declarations: `${width}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let base = filteredOffset + row * ROW_WIDTH;
  for (var first = 0u; first < WIDTH; first++) {
    for (var second = 0u; second <= first; second++) {
      (*terms)[first * (first + 1u) / 2u + second] += filtered[base + first] * filtered[base + second];
    }
  }
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${prefix}-bread`,
      operation: OPERATION,
      // contract-allow: single-invocation -- the panel predictor and period contrast limits bound the solve to 16 design columns.
      invocationCount: 1,
      bindings: [read('gram', gram), read('code', props.code), write('bread', bread)],
      declarations: `${width}
${triangleIndex}
${IS_FINITE_VALUE_WGSL}
${getCholeskyWGSL(designWidth)}`,
      body: `bread[breadOffset] = 0.0;
  if (code[codeOffset] != 0u) { return; }
  var scales: array<f32, ${designWidth}>;
  for (var column = 0u; column < WIDTH; column++) {
    let diagonal = gram[gramOffset + triangleIndex(column, column)];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) { return; }
    scales[column] = sqrt(diagonal);
  }
  var factor: array<f32, ${designWidth ** 2}>;
  for (var first = 0u; first < WIDTH; first++) {
    for (var second = 0u; second <= first; second++) {
      factor[first * WIDTH + second] = (gram[gramOffset + triangleIndex(first, second)] / scales[first]) / scales[second];
    }
  }
  if (!choleskyFactor_${designWidth}(&factor)) { return; }
  for (var slope = 0u; slope < ${predictorCount}u; slope++) {
    var direction: array<f32, ${designWidth}>;
    direction[slope + 1u] = 1.0;
    choleskySolve_${designWidth}(&factor, &direction);
    for (var column = 0u; column < WIDTH; column++) {
      let value = (direction[column] / scales[column]) / scales[slope + 1u];
      // An overflowing unscaled inverse leaves validity zero even if the sandwich could fit.
      if (!isFiniteValue(value)) { return; }
      bread[breadOffset + 1u + slope * WIDTH + column] = value;
    }
  }
  bread[breadOffset] = 1.0;`
    }),
    createWGSLKernelNode(graph, {
      id: `${prefix}-score-tiles`,
      operation: OPERATION,
      invocationCount: clusterCount * scoreLayout.tileCount,
      workgroupSize: REGRESSION_TILE_WORKGROUP_SIZE,
      bindings: [read('filtered', filtered), write('scorePartials', scorePartials)],
      declarations: width,
      body: `let cluster = index / ${scoreLayout.tileCount}u;
  let first = (index % ${scoreLayout.tileCount}u) * ${scoreLayout.tileRowCount}u;
  let last = min(first + ${scoreLayout.tileRowCount}u, ${clusterSize}u);
  var terms: array<f32, ${designWidth}>;
  for (var observation = first; observation < last; observation++) {
    let row = ${axis === 'entity' ? `observation * ${entityCount}u + cluster` : `cluster * ${entityCount}u + observation`};
    let base = filteredOffset + row * ROW_WIDTH;
    let innovation = filtered[base + WIDTH];
    for (var column = 0u; column < WIDTH; column++) {
      terms[column] += filtered[base + column] * innovation;
    }
  }
  for (var column = 0u; column < WIDTH; column++) {
    scorePartials[scorePartialsOffset + column * ${clusterCount * scoreLayout.tileCount}u + index] = terms[column];
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${prefix}-score-offsets`,
      operation: OPERATION,
      invocationCount: scoreCount + 1,
      bindings: [write('scoreOffsets', scoreOffsets)],
      body: `scoreOffsets[scoreOffsetsOffset + index] = index * ${scoreLayout.tileCount}u;`
    }),
    ...new GPUSegmentedReduction({
      id: `${prefix}-score-merge`,
      input: scorePartials,
      segmentOffsets: scoreOffsets,
      output: scores,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
  let clusterScores = scores;
  let largestClusterId: GraphDataView<'uint32'> | undefined;
  if (clusterIds) {
    clusterScores = view('grouped-scores', scoreCount);
    largestClusterId = createTransientView(graph, `${prefix}-largest-cluster-id`, 'uint32', 1);
    const columnView = (source: GraphDataView<'float32'>, column: number) =>
      graph.createDataView(source.buffer, {
        format: 'float32',
        length: clusterCount,
        byteOffset: column * clusterCount * 4
      });
    nodes.push(
      ...new GPUReduction({
        id: `${prefix}-check-cluster-ids`,
        input: clusterIds,
        output: largestClusterId,
        operation: 'max'
      }).getCommandNodes(graph),
      ...getSortedSegmentSumNodes(graph, {
        id: `${prefix}-group-scores`,
        operation: OPERATION,
        segmentCount: clusterCount,
        segmentKeys: clusterIds,
        reductions: Array.from({length: designWidth}, (_, column) => ({
          name: `column-${column}`,
          contributions: columnView(scores, column),
          output: columnView(clusterScores, column)
        }))
      })
    );
  }
  nodes.push(
    ...getRowTileSumNodes(graph, {
      id: `${prefix}-sandwich`,
      operation: OPERATION,
      variant: 'cluster-influence-outer-products',
      rowCount: clusterCount,
      layout: covarianceLayout,
      sumCount: covarianceTermCount,
      partial: view('partials', covarianceLayout.tileCount * covarianceTermCount),
      output: covariance,
      bindings: [read('score', clusterScores), read('bread', bread)],
      declarations: `${width}
fn accumulateRow(cluster: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (bread[breadOffset] == 0.0) { return; }
  var influence: array<f32, ${predictorCount}>;
  for (var slope = 0u; slope < ${predictorCount}u; slope++) {
    for (var column = 0u; column < WIDTH; column++) {
      influence[slope] += bread[breadOffset + 1u + slope * WIDTH + column] * score[scoreOffset + column * ROW_COUNT + cluster];
    }
  }
  for (var first = 0u; first < ${predictorCount}u; first++) {
    for (var second = 0u; second <= first; second++) {
      (*terms)[first * (first + 1u) / 2u + second] += influence[first] * influence[second];
    }
  }
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${prefix}-publish`,
      operation: OPERATION,
      // contract-allow: single-invocation -- the 15-slope limit bounds the scan to 120 triangle entries and the copy to 225 output words.
      invocationCount: 1,
      bindings: [
        read('bread', bread),
        read('covariance', covariance),
        ...(largestClusterId ? [read('largestClusterId', largestClusterId)] : []),
        write('matrix', props.matrix),
        write('validity', props.validity)
      ],
      declarations: `${triangleIndex}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}`,
      body: `var usable = bread[breadOffset] == 1.0;
  ${largestClusterId ? `usable = usable && largestClusterId[largestClusterIdOffset] < ${clusterCount}u;` : ''}
  for (var slot = 0u; slot < ${covarianceTermCount}u; slot++) {
    usable = usable && isFiniteValue(covariance[covarianceOffset + slot]);
  }
  validity[validityOffset] = select(0u, 1u, usable);
  for (var first = 0u; first < ${predictorCount}u; first++) {
    for (var second = 0u; second < ${predictorCount}u; second++) {
      matrix[matrixOffset + first * ${predictorCount}u + second] =
        select(getNaN(), covariance[covarianceOffset + triangleIndex(first, second)], usable);
    }
  }`
    })
  );
  return nodes;
}
