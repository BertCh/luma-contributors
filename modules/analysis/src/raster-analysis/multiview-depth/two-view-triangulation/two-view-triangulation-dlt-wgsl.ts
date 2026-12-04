// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DENSE_SOLVE_STATUS_WGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {getSymmetricEigenWGSL} from '../../../analysis-core/kernels/symmetric-eigen-wgsl';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DLT_EIGEN_TOLERANCE,
  MINIMUM_DLT_HOMOGENEOUS_SCALE,
  MINIMUM_DLT_RELATIVE_EIGENGAP
} from './two-view-triangulation-parameters';

export const NORMALIZED_DLT_WGSL = /* wgsl */ `
${DENSE_SOLVE_STATUS_WGSL}
${getSymmetricEigenWGSL(4)}
override MAXIMUM_ITERATIONS: u32;

struct NormalizedDltResult {
  point: vec3<f32>,
  iterationLimitReached: bool,
}

fn normalizedDltEquations(
  camera: TriangulationCamera, normalizedPixel: vec2<f32>, centerOffset: vec3<f32>
) -> mat2x4<f32> {
  let rows = transpose(camera.rotation);
  // In the normalized world frame, the translation is R times the offset from this camera
  // center to the rig midpoint. Form it directly to avoid subtracting large translations.
  let translation = camera.rotation * centerOffset;
  let depthRow = vec4<f32>(rows[2], translation.z);
  return mat2x4<f32>(
    normalizedPixel.x * depthRow - vec4<f32>(rows[0], translation.x),
    normalizedPixel.y * depthRow - vec4<f32>(rows[1], translation.y)
  );
}

fn solveNormalizedDlt(
  left: TriangulationCamera, right: TriangulationCamera,
  leftPixel: vec2<f32>, rightPixel: vec2<f32>, halfBaseline: vec3<f32>
) -> NormalizedDltResult {
  let missing = vec3<f32>(getNaN());
  let leftNormalized = normalizedTriangulationPixel(left, leftPixel);
  let rightNormalized = normalizedTriangulationPixel(right, rightPixel);
  let leftEquations = normalizedDltEquations(left, leftNormalized, halfBaseline);
  let rightEquations = normalizedDltEquations(right, rightNormalized, -halfBaseline);
  // One common positive scale keeps the Gram matrix finite without weighting the equations.
  let equationScale = max(
    maximumComponentMagnitude(vec3<f32>(leftNormalized, 1.0)),
    maximumComponentMagnitude(vec3<f32>(rightNormalized, 1.0))
  );
  // Matrix constructors take columns, so the four equation rows form A^T here.
  let transposedEquations = mat4x4<f32>(
    leftEquations[0] / equationScale, leftEquations[1] / equationScale,
    rightEquations[0] / equationScale, rightEquations[1] / equationScale
  );
  let normalMatrix = transposedEquations * transpose(transposedEquations);
  // The shared eigensolver takes a symmetric row-major array, using its lower triangle.
  var entries = array<f32, 16>(
    normalMatrix[0].x, normalMatrix[1].x, normalMatrix[2].x, normalMatrix[3].x,
    normalMatrix[0].y, normalMatrix[1].y, normalMatrix[2].y, normalMatrix[3].y,
    normalMatrix[0].z, normalMatrix[1].z, normalMatrix[2].z, normalMatrix[3].z,
    normalMatrix[0].w, normalMatrix[1].w, normalMatrix[2].w, normalMatrix[3].w
  );
  var vectors: array<f32, 16>;
  let decomposition = getSymmetricEigen_4(
    &entries, &vectors, 4u, MAXIMUM_ITERATIONS, ${getWGSLFloatLiteral(DLT_EIGEN_TOLERANCE)}
  );
  let limitReached = decomposition.status == DENSE_SOLVE_NOT_CONVERGED;
  if (decomposition.status != DENSE_SOLVE_OK && !limitReached) {
    return NormalizedDltResult(missing, false);
  }
  let largest = decomposition.values[3];
  let gap = decomposition.values[1] - max(0.0, decomposition.values[0]);
  // At the budget limit the sorted diagonal is provisional. Keep a finite diagnostic
  // estimate when possible without certifying its spectrum or admitting it to the seed.
  if (!limitReached &&
      (!(largest > 0.0) || !(gap > ${getWGSLFloatLiteral(MINIMUM_DLT_RELATIVE_EIGENGAP)} * largest))) {
    return NormalizedDltResult(missing, false);
  }
  // The first column belongs to the smallest eigenvalue. Its sign is immaterial.
  let homogeneous = vec4<f32>(vectors[0], vectors[4], vectors[8], vectors[12]);
  if (!(abs(homogeneous.w) > ${getWGSLFloatLiteral(MINIMUM_DLT_HOMOGENEOUS_SCALE)})) {
    return NormalizedDltResult(missing, limitReached);
  }
  return NormalizedDltResult(homogeneous.xyz / homogeneous.w, limitReached);
}
`;
