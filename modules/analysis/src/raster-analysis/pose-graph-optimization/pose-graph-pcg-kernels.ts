// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_QUATERNION_POSE_RECORD_LAYOUT,
  MAXIMUM_GPU_POSE_INVERSION_TRANSLATION
} from '../../analysis-core/contracts/camera-geometry';
import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {POSE_GRAPH_LIE_WGSL} from './pose-graph-lie-wgsl';
import {
  EDGE_BLOCK_WORDS,
  loadPoseWGSL,
  NODE_ITERATE_WORDS,
  NODE_SYSTEM_WORDS,
  NODE_TERM_WORDS,
  POSE_GRAPH_CONTROL_WGSL,
  POSE_GRAPH_FINITE_WGSL
} from './pose-graph-optimization-kernels';
import {
  POSE_GRAPH_MAXIMUM_DAMPING,
  POSE_GRAPH_MINIMUM_DAMPING
} from './pose-graph-optimization-parameters';

export const POSE_GRAPH_PCG_LAYOUT_WGSL = /* wgsl */ `
const SOLUTION: u32 = 0u;
const RESIDUAL: u32 = 6u;
const DIRECTION: u32 = 12u;
const PRODUCT: u32 = 18u;
const PRECONDITIONED: u32 = 24u;
const SYSTEM_WORDS: u32 = ${NODE_SYSTEM_WORDS}u;
const ITERATE_WORDS: u32 = ${NODE_ITERATE_WORDS}u;
const EDGE_WORDS: u32 = ${EDGE_BLOCK_WORDS}u;
const NODE_TERMS: u32 = ${NODE_TERM_WORDS}u;
`;

export const POSE_GRAPH_PCG_WGSL = POSE_GRAPH_CONTROL_WGSL + POSE_GRAPH_PCG_LAYOUT_WGSL;

export const POSE_GRAPH_FACTOR_WGSL =
  POSE_GRAPH_PCG_WGSL + POSE_GRAPH_FINITE_WGSL + getDenseCholeskyWGSL(6);

export const POSE_GRAPH_ASSEMBLE_WGSL = POSE_GRAPH_FACTOR_WGSL + COMPENSATED_SUM_WGSL;

export const POSE_GRAPH_ASSEMBLE_BODY = /* wgsl */ `
  let systemBase = systemOffset + index * SYSTEM_WORDS;
  let vectorBase = vectorsOffset + index * ITERATE_WORDS;
  let metrics = nodeTermsOffset + index * NODE_TERMS;
  for (var word = 0u; word < 6u; word++) {
    vectors[vectorBase + SOLUTION + word] = 0.0;
    vectors[vectorBase + DIRECTION + word] = 0.0;
  }
  for (var word = 0u; word < NODE_TERMS; word++) { nodeTerms[metrics + word] = 0.0; }
  // The fixed node has no unknowns. It contributes through edge residuals and the free
  // endpoint's diagonal and right-hand side, with all anchor columns omitted.
  if (index == 0u) { return; }

  var matrix: array<f32, 36>;
  var rightSum: array<vec2f, 6>;
  let first = rowOffsets[rowOffsetsOffset + index];
  let end = rowOffsets[rowOffsetsOffset + index + 1u];
  // An exclusive row owner sums its bounded CSR segment in increasing incidence order.
  for (var slot = first; slot < end; slot++) {
    let incidence = incidences[incidencesOffset + slot];
    let base = edgeBlocksOffset + (incidence / 2u) * EDGE_WORDS;
    if (!isFiniteValue(edgeBlocks[base + 120u])) {
      nodeTerms[metrics + 2u] = 1.0;
      return;
    }
    let side = incidence & 1u;
    for (var word = 0u; word < 36u; word++) {
      matrix[word] += edgeBlocks[base + side * 36u + word];
    }
    for (var word = 0u; word < 6u; word++) {
      let high = edgeBlocks[base + 108u + side * 6u + word];
      let low = edgeBlocks[base + 127u + side * 6u + word];
      rightSum[word] = addCompensatedValue(addCompensatedValue(rightSum[word], high), low);
    }
  }

  // Publish the gradient independently of the preconditioner. A stationary
  // connected problem requires no solve, even if its normal blocks lose a pivot.
  var right: array<f32, 6>;
  var squared = 0.0;
  for (var word = 0u; word < 6u; word++) {
    right[word] = getCompensated(rightSum[word]);
    squared += right[word] * right[word];
  }
  nodeTerms[metrics] = squared;
  if (!isFiniteValue(squared)) {
    nodeTerms[metrics + 2u] = 1.0;
    return;
  }

  // Check the undamped block for a nonpositive pivot before adding damping.
  // A small, positive equilibrated pivot is still usable.
  var factor = matrix;
  var decomposition = factorDenseCholesky_6(&factor, 6u, true, 0.0);
  if (decomposition.status != 0u) {
    nodeTerms[metrics + 3u] = select(0.0, 1.0, decomposition.status == 2u);
    nodeTerms[metrics + 4u] = select(1.0, 0.0, decomposition.status == 2u);
    return;
  }
  let damping = controlFloat(DAMPING);
  if (damping > 0.0) {
    for (var word = 0u; word < 6u; word++) { matrix[word * 7u] *= 1.0 + damping; }
    factor = matrix;
    decomposition = factorDenseCholesky_6(&factor, 6u, true, 0.0);
    if (decomposition.status != 0u) {
      nodeTerms[metrics + 4u] = 1.0;
      return;
    }
  }
  for (var word = 0u; word < 36u; word++) {
    system[systemBase + word] = matrix[word];
    system[systemBase + 36u + word] = factor[word];
  }

  // x0 = 0, r0 = b, z0 = D^-1 r0, p0 = z0.
  var preconditioned = right;
  if (!solveDenseCholesky_6(&factor, &decomposition, &preconditioned)) {
    nodeTerms[metrics + 4u] = 1.0;
    return;
  }
  var rho = 0.0;
  for (var word = 0u; word < 6u; word++) {
    system[systemBase + 72u + word] = decomposition.scale[word];
    vectors[vectorBase + RESIDUAL + word] = right[word];
    vectors[vectorBase + DIRECTION + word] = preconditioned[word];
    rho += right[word] * preconditioned[word];
  }
  if (!isFiniteValue(rho)) {
    nodeTerms[metrics + 4u] = 1.0;
    return;
  }
  nodeTerms[metrics + 1u] = rho;
`;

export const POSE_GRAPH_PRODUCT_BODY = /* wgsl */ `
  let vectorBase = vectorsOffset + index * ITERATE_WORDS;
  let metrics = nodeTermsOffset + index * NODE_TERMS;
  for (var word = 0u; word < NODE_TERMS; word++) { nodeTerms[metrics + word] = 0.0; }
  if (index == 0u) { return; }
  let systemBase = systemOffset + index * SYSTEM_WORDS;
  var product: array<f32, 6>;
  for (var row = 0u; row < 6u; row++) {
    for (var column = 0u; column < 6u; column++) {
      product[row] += system[systemBase + row * 6u + column] *
        vectors[vectorBase + DIRECTION + column];
    }
  }
  let first = rowOffsets[rowOffsetsOffset + index];
  let end = rowOffsets[rowOffsetsOffset + index + 1u];
  for (var slot = first; slot < end; slot++) {
    let incidence = incidences[incidencesOffset + slot];
    let neighbor = edgeNodes[edgeNodesOffset + (incidence ^ 1u)];
    if (neighbor == 0u) { continue; }
    let crossBase = edgeBlocksOffset + (incidence / 2u) * EDGE_WORDS + 72u;
    let neighborBase = vectorsOffset + neighbor * ITERATE_WORDS + DIRECTION;
    for (var row = 0u; row < 6u; row++) {
      for (var column = 0u; column < 6u; column++) {
        let word = select(row * 6u + column, column * 6u + row, (incidence & 1u) != 0u);
        product[row] += edgeBlocks[crossBase + word] * vectors[neighborBase + column];
      }
    }
  }
  var curvature = 0.0;
  for (var word = 0u; word < 6u; word++) {
    vectors[vectorBase + PRODUCT + word] = product[word];
    curvature += vectors[vectorBase + DIRECTION + word] * product[word];
  }
  nodeTerms[metrics] = curvature;
`;

export const POSE_GRAPH_LINEAR_UPDATE_BODY = /* wgsl */ `
  if (control[controlOffset + LINEAR_OUTCOME] != WORKING || index == 0u) { return; }
  let systemBase = systemOffset + index * SYSTEM_WORDS;
  let vectorBase = vectorsOffset + index * ITERATE_WORDS;
  let metrics = nodeTermsOffset + index * NODE_TERMS;
  for (var word = 0u; word < NODE_TERMS; word++) { nodeTerms[metrics + word] = 0.0; }
  let alpha = controlFloat(ALPHA);
  var factor: array<f32, 36>;
  var decomposition: DenseCholesky_6;
  decomposition.size = 6u;
  for (var word = 0u; word < 36u; word++) {
    factor[word] = system[systemBase + 36u + word];
  }
  var residual: array<f32, 6>;
  var valid = true;
  for (var word = 0u; word < 6u; word++) {
    let solution = vectors[vectorBase + SOLUTION + word] +
      alpha * vectors[vectorBase + DIRECTION + word];
    residual[word] = vectors[vectorBase + RESIDUAL + word] -
      alpha * vectors[vectorBase + PRODUCT + word];
    vectors[vectorBase + SOLUTION + word] = solution;
    vectors[vectorBase + RESIDUAL + word] = residual[word];
    decomposition.scale[word] = system[systemBase + 72u + word];
    valid = valid && isFiniteValue(solution);
  }
  var preconditioned = residual;
  valid = solveDenseCholesky_6(&factor, &decomposition, &preconditioned) && valid;
  var squared = 0.0;
  var rho = 0.0;
  for (var word = 0u; word < 6u; word++) {
    vectors[vectorBase + PRECONDITIONED + word] = preconditioned[word];
    squared += residual[word] * residual[word];
    rho += residual[word] * preconditioned[word];
  }
  nodeTerms[metrics] = squared;
  nodeTerms[metrics + 1u] = rho;
  nodeTerms[metrics + 2u] = select(1.0, 0.0, valid);
`;

export const POSE_GRAPH_NEXT_DIRECTION_BODY = /* wgsl */ `
  if (control[controlOffset + LINEAR_OUTCOME] != WORKING || index == 0u) { return; }
  let base = vectorsOffset + index * ITERATE_WORDS;
  let beta = controlFloat(BETA);
  for (var word = 0u; word < 6u; word++) {
    vectors[base + DIRECTION + word] = vectors[base + PRECONDITIONED + word] +
      beta * vectors[base + DIRECTION + word];
  }
`;

export const POSE_GRAPH_DECISION_WGSL = POSE_GRAPH_CONTROL_WGSL + POSE_GRAPH_FINITE_WGSL;

export const POSE_GRAPH_NODE_TOTALS_BODY = /* wgsl */ `
  let totals = vec4f(terms[termsOffset], terms[termsOffset + 1u], terms[termsOffset + 2u], terms[termsOffset + 3u]);
`;

export const POSE_GRAPH_BEGIN_BODY = /* wgsl */ `
  control[controlOffset + ITERATION_COUNT] += 1u;
  control[controlOffset + ACCEPTED] = 0u;
  control[controlOffset + LINEAR_OUTCOME] = WORKING;
  if (totals.z > 0.0 || !isFiniteValue(totals.x)) {
    control[controlOffset + OUTCOME] = DIVERGED;
  } else if (totals.x <= parameter(3u) * parameter(3u)) {
    control[controlOffset + OUTCOME] = CONVERGED;
  } else if (terms[termsOffset + 4u] > 0.0 || !isFiniteValue(totals.y)) {
    control[controlOffset + OUTCOME] = DIVERGED;
  } else if (totals.w > 0.0 || !(totals.y > 0.0)) {
    control[controlOffset + OUTCOME] = SINGULAR;
  } else {
    control[controlOffset + INITIAL_RESIDUAL_SQUARED] = bitcast<u32>(totals.x);
    control[controlOffset + RHO] = bitcast<u32>(totals.y);
  }
`;

export const POSE_GRAPH_CURVATURE_BODY = /* wgsl */ `
  if (!isFiniteValue(totals.x)) {
    control[controlOffset + LINEAR_OUTCOME] = DIVERGED;
  } else if (!(totals.x > 0.0)) {
    control[controlOffset + LINEAR_OUTCOME] = SINGULAR;
  } else {
    let alpha = controlFloat(RHO) / totals.x;
    if (!isFiniteValue(alpha) || !(alpha > 0.0)) {
      control[controlOffset + LINEAR_OUTCOME] = DIVERGED;
    } else {
      control[controlOffset + ALPHA] = bitcast<u32>(alpha);
    }
  }
`;

export const POSE_GRAPH_ADVANCE_BODY = /* wgsl */ `
  if (control[controlOffset + LINEAR_OUTCOME] != WORKING) { return; }
  let tolerance = parameter(4u);
  if (totals.z > 0.0 || !isFiniteValue(totals.x) || !isFiniteValue(totals.y)) {
    control[controlOffset + LINEAR_OUTCOME] = DIVERGED;
  } else if (totals.x <= controlFloat(INITIAL_RESIDUAL_SQUARED) * (tolerance * tolerance)) {
    control[controlOffset + LINEAR_OUTCOME] = CONVERGED;
  } else if (!(totals.y > 0.0)) {
    control[controlOffset + LINEAR_OUTCOME] = SINGULAR;
  } else {
    let beta = totals.y / controlFloat(RHO);
    if (!isFiniteValue(beta)) {
      control[controlOffset + LINEAR_OUTCOME] = DIVERGED;
    } else {
      control[controlOffset + RHO] = bitcast<u32>(totals.y);
      control[controlOffset + BETA] = bitcast<u32>(beta);
    }
  }
`;

export const POSE_GRAPH_PROPOSAL_WGSL =
  POSE_GRAPH_PCG_WGSL + POSE_GRAPH_LIE_WGSL + GPU_CAMERA_GEOMETRY_WGSL + loadPoseWGSL('poses');

export const POSE_GRAPH_PROPOSAL_BODY = /* wgsl */ `
  let poseBase = posesOffset + index * ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}u;
  let trialBase = trialPosesOffset + index * ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}u;
  if (index == 0u) {
    for (var word = 0u; word < ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}u; word++) {
      trialPoses[trialBase + word] = poses[poseBase + word];
    }
    return;
  }
  let first = vectorsOffset + index * ITERATE_WORDS + SOLUTION;
  let direction = PoseTwist(
    vec3f(vectors[first], vectors[first + 1u], vectors[first + 2u]),
    vec3f(vectors[first + 3u], vectors[first + 4u], vectors[first + 5u])
  );
  let pose = applyRightPoseStep(load_poses(index), direction);
  // Reject a step if its public world-to-local record cannot be represented.
  // Every free node belongs to an edge, so the trial loss sees this invalid row.
  let limit = vec3f(${MAXIMUM_GPU_POSE_INVERSION_TRANSLATION});
  let worldToLocal = invertPoseRecord(makePoseRecord(quaternionToRotation(pose.rotation), pose.translation));
  let inverseTranslation = poseRecordTranslation(worldToLocal);
  let usable = poseIsValid(pose) && finiteVec3(inverseTranslation) &&
    all(abs(pose.translation) <= limit) && all(abs(inverseTranslation) <= limit);
  for (var word = 0u; word < 4u; word++) {
    trialPoses[trialBase + word] = select(0x7fc00000u, bitcast<u32>(pose.rotation[word]), usable);
  }
  for (var word = 0u; word < 3u; word++) {
    trialPoses[trialBase + 4u + word] = select(0x7fc00000u, bitcast<u32>(pose.translation[word]), usable);
  }
`;

export const POSE_GRAPH_TRIAL_DECISION_BODY = /* wgsl */ `
  if (control[controlOffset + OUTCOME] != WORKING) { return; }
  let linearOutcome = control[controlOffset + LINEAR_OUTCOME];
  if (linearOutcome == SINGULAR) {
    control[controlOffset + OUTCOME] = SINGULAR;
    return;
  }
  let damping = controlFloat(DAMPING);
  // A partial PCG solve can still provide a useful inexact step. Require a strict actual
  // reduction of the robust objective before publishing any proposal.
  let objective = terms[termsOffset];
  let invalidCount = terms[termsOffset + 1u];
  if (linearOutcome != DIVERGED && invalidCount == 0.0 &&
      isFiniteValue(objective) && hasCertifiedPoseGraphDecrease()) {
    control[controlOffset + ACCEPTED] = 1u;
    control[controlOffset + HAS_ACCEPTED] = 1u;
    control[controlOffset + OBJECTIVE] = bitcast<u32>(objective);
    if (damping > 0.0) {
      control[controlOffset + DAMPING] = bitcast<u32>(max(${POSE_GRAPH_MINIMUM_DAMPING}, 0.5 * damping));
    }
  } else if (damping == 0.0 || damping >= ${POSE_GRAPH_MAXIMUM_DAMPING}) {
    control[controlOffset + OUTCOME] = DIVERGED;
  } else {
    control[controlOffset + DAMPING] = bitcast<u32>(min(${POSE_GRAPH_MAXIMUM_DAMPING}.0, 4.0 * damping));
  }
`;
