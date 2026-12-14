// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {createStableLexicographicIndexSortNodes} from '../../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';

const OPERATION = 'addRegressionKrigingRecipe';
const COORDINATE_WORD_WGSL = /* wgsl */ `
fn canonicalWord(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`;

/** Index eligible sample coordinates and attach an exact response to each matching trend row. @internal */
export function createRegressionKrigingExactResponseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  predictorCount: number,
  neighborCount: number,
  views: {
    positions: GraphDataView<'float32x2'>;
    queries: GraphDataView<'float32x2'>;
    predictors: GraphDataView<'float32'>;
    queryPredictors: GraphDataView<'float32'>;
    response: GraphDataView<'float32'>;
    residuals: GraphDataView<'float32'>;
    trend: GraphDataView<'float32'>;
    /** [Trend value, matching original response or NaN]. */
    output: GraphDataView<'float32x2'>;
  }
) {
  const sampleCount = views.positions.length;
  const east = createTransientView(graph, `${id}-east`, 'uint32', sampleCount);
  const north = createTransientView(graph, `${id}-north`, 'uint32', sampleCount);
  const rows = createTransientView(graph, `${id}-rows`, 'uint32', sampleCount);
  const pack = createWGSLKernelNode(graph, {
    id: `${id}-pack`,
    operation: OPERATION,
    variant: 'encode-sample-site-keys',
    invocationCount: sampleCount,
    bindings: [
      getWGSLKernelBinding('positions', views.positions),
      getWGSLKernelBinding('residuals', views.residuals),
      getWGSLKernelBinding('east', east, 'read_write'),
      getWGSLKernelBinding('north', north, 'read_write'),
      getWGSLKernelBinding('rows', rows, 'read_write')
    ],
    declarations: `${IS_FINITE_VALUE_WGSL}${COORDINATE_WORD_WGSL}`,
    body: `let base = positionsOffset + 2u * index;
let usable = isFiniteValue(residuals[residualsOffset + index]);
east[eastOffset + index] = select(0xffffffffu, canonicalWord(positions[base]), usable);
north[northOffset + index] = select(0xffffffffu, canonicalWord(positions[base + 1u]), usable);
rows[rowsOffset + index] = index;`
  });
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-sort`,
    operation: OPERATION,
    indices: rows,
    indicesAreIdentity: true,
    keys: [{view: east}, {view: north}]
  });
  const sortedKeys = createTransientView(graph, `${id}-sorted-sites`, 'uint32x2', sampleCount);
  const packSorted = createWGSLKernelNode(graph, {
    id: `${id}-pack-sorted`,
    operation: OPERATION,
    variant: 'pack-sorted-sample-sites',
    invocationCount: sampleCount,
    bindings: [
      getWGSLKernelBinding('east', sorted.sortedPrimaryKeys),
      getWGSLKernelBinding('north', north),
      getWGSLKernelBinding('rows', sorted.sortedIndices),
      getWGSLKernelBinding('sortedKeys', sortedKeys, 'read_write')
    ],
    body: `let base = sortedKeysOffset + 2u * index;
sortedKeys[base] = north[northOffset + rows[rowsOffset + index]];
sortedKeys[base + 1u] = east[eastOffset + index];`
  });
  const lookup = createWGSLKernelNode(graph, {
    id: `${id}-lookup`,
    operation: OPERATION,
    variant: 'lookup-exact-sample-response',
    invocationCount: views.queries.length,
    bindings: [
      getWGSLKernelBinding('queries', views.queries),
      getWGSLKernelBinding('sortedKeys', sortedKeys),
      getWGSLKernelBinding('rows', sorted.sortedIndices),
      getWGSLKernelBinding('predictors', views.predictors),
      getWGSLKernelBinding('queryPredictors', views.queryPredictors),
      getWGSLKernelBinding('response', views.response),
      getWGSLKernelBinding('trend', views.trend),
      getWGSLKernelBinding('pairedTrend', views.output, 'read_write')
    ],
    declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}${COORDINATE_WORD_WGSL}
${getBinarySearchWGSL('sortedKeys', 'u64')}`,
    body: `let outputBase = pairedTrendOffset + 2u * index;
let trendValue = trend[trendOffset + index];
pairedTrend[outputBase] = trendValue;
pairedTrend[outputBase + 1u] = getNaN();
if (!isFiniteValue(trendValue)) { return; }
let queryBase = queriesOffset + 2u * index;
let site = vec2u(canonicalWord(queries[queryBase]), canonicalWord(queries[queryBase + 1u]));
let first = lowerBoundSortedKeys(0u, ${sampleCount}u, site);
let end = upperBoundSortedKeys(first, ${sampleCount}u, site);
if (end == first${neighborCount === 1 ? '' : ' || end - first != 1u'}) { return; }
// A one-neighbor solve breaks coincident ties by original row. The stable index does the same.
let sampleRow = rows[rowsOffset + first];
for (var column = 0u; column < ${predictorCount}u; column++) {
  let sampleDrift = predictors[predictorsOffset + sampleRow * ${predictorCount}u + column];
  let queryDrift = queryPredictors[queryPredictorsOffset + index * ${predictorCount}u + column];
  if (canonicalWord(sampleDrift) != canonicalWord(queryDrift)) { return; }
}
pairedTrend[outputBase + 1u] = response[responseOffset + sampleRow];`
  });
  return [pack, ...sorted.nodes, packSorted, lookup];
}
