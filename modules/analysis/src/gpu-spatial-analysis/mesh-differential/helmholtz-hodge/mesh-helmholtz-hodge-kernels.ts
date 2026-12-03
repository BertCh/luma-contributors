// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {MESH_FIELD_GRADIENT_WGSL} from '../mesh-differential-kernels';
import {MESH_HODGE_CODE} from './mesh-helmholtz-hodge-parameters';

export const MESH_HODGE_CODES_WGSL = Object.entries(MESH_HODGE_CODE)
  .map(([name, code]) => `const ${name}: u32 = ${code}u;\n`)
  .join('');

export const MESH_HODGE_EVIDENCE_WGSL = /* wgsl */ `
const INVALID_RIGHT_HAND_SIDE: u32 = 0u;
const INVALID_RESULT: u32 = 1u;
const RIGHT_HAND_SIDE_OUT_OF_RANGE: u32 = 2u;
`;

export const MESH_HODGE_SUMMARY_WGSL = /* wgsl */ `
const RESULT_CODE: u32 = 0u;
const RESULT_CONVERGED: u32 = 1u;
const RESULT_SQUARED_NORM: u32 = 2u;
`;

export const MESH_HODGE_VALIDATE_RIGHT_HAND_SIDE_WGSL = /* wgsl */ `
  // Check every vertex before grounding, including the equations dropped from the solve.
  let value = rightHandSide[rightHandSideOffset + index];
  if (!isFiniteValue(value)) {
    atomicStore(&evidence[evidenceOffset + INVALID_RIGHT_HAND_SIDE], 1u);
  } else if (labels[labelsOffset + index] != index && abs(value) > MAXIMUM_RIGHT_HAND_SIDE) {
    atomicStore(&evidence[evidenceOffset + RIGHT_HAND_SIDE_OUT_OF_RANGE], 1u);
  }
`;

export const MESH_HODGE_GROUNDED_MATRIX_WGSL = /* wgsl */ `
  let row = entryRows[entryRowsOffset + index];
  let column = columns[columnsOffset + index];
  var value = 0.0;
  if (row < VERTEX_COUNT) {
    // The CSR includes explicit diagonals and topological edges with a zero cotangent.
    // On failure use identity so the mandatory PCG setup has a finite, zero-RHS system.
    value = select(0.0, 1.0, row == column);
    if (inputCode[inputCodeOffset] == SUCCESS &&
        labels[labelsOffset + row] != row && labels[labelsOffset + column] != column) {
      value = stiffness[stiffnessOffset + index];
    }
  }
  groundedValues[groundedValuesOffset + index] = value;
`;

export const MESH_HODGE_INITIALIZE_SOLVE_WGSL = /* wgsl */ `
  if (inputCode[inputCodeOffset] != SUCCESS ||
      labels[labelsOffset + index] == index || mass[massOffset + index] == 0.0) {
    rightHandSide[rightHandSideOffset + index] = 0.0;
  }
  solution[solutionOffset + index] = 0.0;
`;

export const MESH_HODGE_PROJECT_DECLARATIONS_WGSL =
  MESH_HODGE_CODES_WGSL + MESH_HODGE_EVIDENCE_WGSL + MESH_FIELD_GRADIENT_WGSL;

export const MESH_HODGE_PROJECT_WGSL = /* wgsl */ `
  var gradientValue = vec3f(0.0);
  var residualValue = vec3f(0.0);
  if (solveCode[solveCodeOffset] == SUCCESS) {
    let first = faceVectorsOffset + 3u * index;
    let faceVector = vec3f(faceVectors[first], faceVectors[first + 1u], faceVectors[first + 2u]);
    let evaluatedGradient = getGradient(index);
    let evaluatedResidual = faceVector - evaluatedGradient;
    if (finiteVector(evaluatedGradient) && finiteVector(evaluatedResidual)) {
      gradientValue = evaluatedGradient;
      residualValue = evaluatedResidual;
    } else {
      atomicStore(&evidence[evidenceOffset + INVALID_RESULT], 1u);
    }
  }
  let gradientFirst = gradientCandidateOffset + 3u * index;
  let residualFirst = residualCandidateOffset + 3u * index;
  gradientCandidate[gradientFirst] = gradientValue.x;
  gradientCandidate[gradientFirst + 1u] = gradientValue.y;
  gradientCandidate[gradientFirst + 2u] = gradientValue.z;
  residualCandidate[residualFirst] = residualValue.x;
  residualCandidate[residualFirst + 1u] = residualValue.y;
  residualCandidate[residualFirst + 2u] = residualValue.z;
`;

export const MESH_HODGE_SQUARE_RESIDUAL_WGSL = /* wgsl */ `
  let value = residualAdjoint[residualAdjointOffset + index];
  let square = value * value;
  var contribution = 0.0;
  if (!isFiniteValue(square) || !isFiniteValue(solution[solutionOffset + index])) {
    atomicStore(&evidence[evidenceOffset + INVALID_RESULT], 1u);
  } else {
    contribution = square;
  }
  squaredResiduals[squaredResidualsOffset + index] = contribution;
`;

export const MESH_HODGE_CLASSIFY_DECLARATIONS_WGSL =
  MESH_HODGE_CODES_WGSL +
  MESH_HODGE_EVIDENCE_WGSL +
  MESH_HODGE_SUMMARY_WGSL +
  IS_FINITE_VALUE_WGSL +
  GET_NAN_WGSL;

export const MESH_HODGE_CLASSIFY_WGSL = /* wgsl */ `
  var resultCode = solveCode[solveCodeOffset];
  let weakNormSquared = measuredResidualSquared[measuredResidualSquaredOffset];
  let recursiveNormSquared = solverResidualSquared[solverResidualSquaredOffset];
  if (resultCode == SUCCESS) {
    if (evidence[evidenceOffset + INVALID_RESULT] != 0u || !isFiniteValue(weakNormSquared)) {
      resultCode = NONFINITE_PROJECTION;
    } else if (weakNormSquared > TOLERANCE_SQUARED &&
               recursiveNormSquared <= SOLVER_TOLERANCE_SQUARED) {
      resultCode = RESIDUAL_CHECK_FAILED;
    }
  }
  summary[summaryOffset + RESULT_CODE] = resultCode;
  summary[summaryOffset + RESULT_CONVERGED] =
    u32(resultCode == SUCCESS && weakNormSquared <= TOLERANCE_SQUARED);
  summary[summaryOffset + RESULT_SQUARED_NORM] =
    bitcast<u32>(select(getNaN(), weakNormSquared, resultCode == SUCCESS));
`;

export const MESH_HODGE_PUBLISH_DECLARATIONS_WGSL =
  MESH_HODGE_CODES_WGSL + MESH_HODGE_SUMMARY_WGSL + GET_NAN_WGSL;

export const MESH_HODGE_PUBLISH_FACES_WGSL = /* wgsl */ `
  let usable = summary[summaryOffset + RESULT_CODE] == SUCCESS;
  let gradientFirst = gradientCandidateOffset + 3u * index;
  let residualFirst = residualCandidateOffset + 3u * index;
  let gradientDestination = gradientOffset + 3u * index;
  let residualDestination = residualOffset + 3u * index;
  gradient[gradientDestination] = select(getNaN(), gradientCandidate[gradientFirst], usable);
  gradient[gradientDestination + 1u] = select(getNaN(), gradientCandidate[gradientFirst + 1u], usable);
  gradient[gradientDestination + 2u] = select(getNaN(), gradientCandidate[gradientFirst + 2u], usable);
  residual[residualDestination] = select(getNaN(), residualCandidate[residualFirst], usable);
  residual[residualDestination + 1u] = select(getNaN(), residualCandidate[residualFirst + 1u], usable);
  residual[residualDestination + 2u] = select(getNaN(), residualCandidate[residualFirst + 2u], usable);
`;
