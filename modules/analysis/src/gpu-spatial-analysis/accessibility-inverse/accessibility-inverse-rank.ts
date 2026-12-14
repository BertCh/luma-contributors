// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bindView,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ACCESSIBILITY_INVERSE_OPERATION} from './accessibility-inverse-dispatch';
import {ACCESSIBILITY_INVERSE_STATE_WGSL} from './accessibility-inverse-wgsl';
import type {GPUAccessibilityInverseStatus} from './gpu-accessibility-inverse';

export function getAccessibilityRankNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  observationCount: number,
  coordinateCount: number,
  forwardBindings: readonly WGSLKernelBinding[],
  forwardDeclarations: string,
  state: GraphDataView<'uint32'>,
  status: GPUAccessibilityInverseStatus
): GPUCommandNode<Parameters>[] {
  const matrixLength = coordinateCount ** 2;
  const jacobian = createTransientView(
    graph,
    `${id}-jacobian`,
    'float32',
    coordinateCount * observationCount
  );
  const gram = createTransientView(graph, `${id}-gram`, 'float32', matrixLength);
  const coordinateDeclaration = `const COORDINATE_COUNT: u32 = ${coordinateCount}u;`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-prediction-jacobian`,
      operation: ACCESSIBILITY_INVERSE_OPERATION,
      invocationCount: observationCount,
      bindings: [...forwardBindings, bindView('jacobian', jacobian, 'read_write')],
      declarations: forwardDeclarations,
      body: `var evaluation: AccessibilityEvaluation;
  if (state[stateOffset + VALIDITY] != 0u &&
      observationKinds[observationKindsOffset + index] == OBSERVATION_USABLE) {
    evaluation = evaluateAccessibilityObservation(index);
  }
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let derivative = evaluation.derivatives[facility];
    let column = 2u * facility;
    jacobian[jacobianOffset + column * INVOCATION_COUNT + index] = derivative.x;
    jacobian[jacobianOffset + (column + 1u) * INVOCATION_COUNT + index] = derivative.y;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prediction-gram`,
      operation: ACCESSIBILITY_INVERSE_OPERATION,
      invocationCount: matrixLength * SEGMENT_WORKGROUP_SIZE,
      workgroupSize: SEGMENT_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [bindView('jacobian', jacobian), bindView('gram', gram, 'read_write')],
      declarations: `${coordinateDeclaration}
const OBSERVATION_COUNT: u32 = ${observationCount}u;
${SEGMENT_PARTIAL_SUMS_WGSL}`,
      body: `let matrixRow = workgroupIndex / COORDINATE_COUNT;
  let matrixColumn = workgroupIndex % COORDINATE_COUNT;
  // Each lower-triangle entry is a workgroup. The exit is uniform across every barrier.
  if (matrixRow >= COORDINATE_COUNT || matrixColumn > matrixRow) { return; }
  let rowBegin = jacobianOffset + matrixRow * OBSERVATION_COUNT;
  let columnBegin = jacobianOffset + matrixColumn * OBSERVATION_COUNT;
  var partialSum = 0.0;
  for (var observation = localInvocationIndex; observation < OBSERVATION_COUNT; observation += ${SEGMENT_WORKGROUP_SIZE}u) {
    partialSum += jacobian[rowBegin + observation] * jacobian[columnBegin + observation];
  }
  ${getSegmentTreeSumWGSL()}
  if (localInvocationIndex == 0u) { gram[gramOffset + workgroupIndex] = partialSums[0]; }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-identifiability`,
      operation: ACCESSIBILITY_INVERSE_OPERATION,
      // contract-allow: single-invocation -- At most 24 Jacobi sweeps of a 32 by 32 matrix.
      invocationCount: 1,
      bindings: [
        bindView('state', state),
        bindView('gram', gram),
        bindView('invalidCountOut', status.invalidCount, 'read_write'),
        bindView('unresolvedCountOut', status.unresolvedCount, 'read_write'),
        bindView('approximationOut', status.approximation, 'read_write')
      ],
      declarations:
        ACCESSIBILITY_INVERSE_STATE_WGSL +
        coordinateDeclaration +
        IS_FINITE_VALUE_WGSL +
        getSymmetricEigenWGSL(coordinateCount, false),
      body: `let valid = state[stateOffset + VALIDITY] != 0u;
  invalidCountOut[invalidCountOutOffset] = state[stateOffset + INVALID_COUNT];
  approximationOut[approximationOutOffset] = u32(valid);
  unresolvedCountOut[unresolvedCountOutOffset] = 0u;
  if (!valid) { return; }
  var matrix: array<f32, ${matrixLength}>;
  for (var row = 0u; row < COORDINATE_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      let entry = row * COORDINATE_COUNT + column;
      matrix[entry] = gram[gramOffset + entry];
    }
  }
  var spectrum = getSymmetricEigen_${coordinateCount}(&matrix, COORDINATE_COUNT, 24u, 1e-6);
  var rank = 0u;
  if (spectrum.status == 0u) {
    let threshold = 1e-5 * max(0.0, spectrum.values[COORDINATE_COUNT - 1u]);
    for (var coordinate = 0u; coordinate < COORDINATE_COUNT; coordinate++) {
      rank += u32(spectrum.values[coordinate] > threshold);
    }
  }
  unresolvedCountOut[unresolvedCountOutOffset] = COORDINATE_COUNT - rank;`
    })
  ];
}
