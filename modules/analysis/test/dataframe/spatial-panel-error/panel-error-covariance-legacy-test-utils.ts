// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  getRegressionTileLayout,
  getRowTileSumNodes
} from '../../../src/gpu-spatial-analysis/spatial-regression/regression-row-tiles';
import {getCholeskyWGSL} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-regression-solve';

/** Same-adapter reference for the previous inverse-times-score route on the two-slope fixture. */
export function addLegacyPanelCovariance(
  graph: GPUCommandGraph,
  prefix: string,
  clusterCount: number,
  matrix: GraphDataView<'float32'>,
  covarianceMode: GraphDataView<'float32'>
): void {
  const getBinding = (suffix: string, name: string) => {
    const record = getWGSLKernelNodeRecord(graph, `${prefix}-${suffix}`);
    const binding = record?.bindings.find(candidate => candidate.name === name);
    if (!binding) throw new Error(`Missing ${name} binding on ${prefix}-${suffix}`);
    return binding;
  };
  // Share the test submission's filtered Gram and cluster scores. The kernels below retain
  // the previous arithmetic from factorization through matrix publication.
  const gram = getBinding('bread', 'gram');
  const code = getBinding('bread', 'code');
  const actualBread = getBinding('bread', 'bread').view;
  const score = getBinding('sandwich-tiles', 'score');
  const operation = 'LegacyPanelCovariance';
  const view = (name: string, length: number) =>
    createTransientView(graph, `legacy-panel-covariance-${name}`, 'float32', length);
  const bread = view('bread', 7);
  const covariance = view('triangle', 3);
  const layout = getRegressionTileLayout(clusterCount);
  const width = 'const WIDTH: u32 = 3u;';
  const triangleIndex = `fn triangleIndex(first: u32, second: u32) -> u32 {
  let high = max(first, second);
  return high * (high + 1u) / 2u + min(first, second);
}`;
  const read = getWGSLKernelBinding;
  const write = (name: string, destination: GraphDataView) =>
    getWGSLKernelBinding(name, destination, 'read_write');
  const nodes = [
    createWGSLKernelNode(graph, {
      id: 'legacy-panel-covariance-bread',
      operation,
      invocationCount: 1,
      bindings: [gram, code, write('bread', bread)],
      declarations: `${width}
${triangleIndex}
${IS_FINITE_VALUE_WGSL}
${getCholeskyWGSL(3)}`,
      body: `bread[breadOffset] = 0.0;
  if (code[codeOffset] != 0u) { return; }
  var scales: array<f32, 3>;
  for (var column = 0u; column < WIDTH; column++) {
    let diagonal = gram[gramOffset + triangleIndex(column, column)];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) { return; }
    scales[column] = sqrt(diagonal);
  }
  var factor: array<f32, 9>;
  for (var first = 0u; first < WIDTH; first++) {
    for (var second = 0u; second <= first; second++) {
      factor[first * WIDTH + second] = (gram[gramOffset + triangleIndex(first, second)] / scales[first]) / scales[second];
    }
  }
  if (!choleskyFactor_3(&factor)) { return; }
  for (var slope = 0u; slope < 2u; slope++) {
    var direction: array<f32, 3>;
    direction[slope + 1u] = 1.0;
    choleskySolve_3(&factor, &direction);
    for (var column = 0u; column < WIDTH; column++) {
      let value = (direction[column] / scales[column]) / scales[slope + 1u];
      if (!isFiniteValue(value)) { return; }
      bread[breadOffset + 1u + slope * WIDTH + column] = value;
    }
  }
  bread[breadOffset] = 1.0;`
    }),
    ...getRowTileSumNodes(graph, {
      id: 'legacy-panel-covariance-sandwich',
      operation,
      variant: 'cluster-influence-outer-products',
      rowCount: clusterCount,
      layout,
      sumCount: 3,
      partial: view('partials', layout.tileCount * 3),
      output: covariance,
      bindings: [score, read('bread', bread)],
      declarations: `${width}
fn accumulateRow(cluster: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (bread[breadOffset] == 0.0) { return; }
  var influence: array<f32, 2>;
  for (var slope = 0u; slope < 2u; slope++) {
    for (var column = 0u; column < WIDTH; column++) {
      influence[slope] += bread[breadOffset + 1u + slope * WIDTH + column] * score[scoreOffset + column * ROW_COUNT + cluster];
    }
  }
  for (var first = 0u; first < 2u; first++) {
    for (var second = 0u; second <= first; second++) {
      (*terms)[first * (first + 1u) / 2u + second] += influence[first] * influence[second];
    }
  }
}`
    }),
    createWGSLKernelNode(graph, {
      id: 'legacy-panel-covariance-publish',
      operation,
      invocationCount: 4,
      bindings: [
        read('bread', bread),
        read('covariance', covariance),
        read('actualBread', actualBread),
        write('matrix', matrix),
        write('covarianceMode', covarianceMode)
      ],
      declarations: `${triangleIndex}
${GET_NAN_WGSL}`,
      body: `if (index == 0u) { covarianceMode[covarianceModeOffset] = actualBread[actualBreadOffset]; }
  let value = covariance[covarianceOffset + triangleIndex(index / 2u, index % 2u)];
  matrix[matrixOffset + index] = select(getNaN(), value, bread[breadOffset] == 1.0);`
    })
  ];
  graph.add({getCommandNodes: () => nodes});
}
