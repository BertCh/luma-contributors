// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Eight sweeps cover 48 four-axis pair rotations.
export const POINT_CLOUD_ICP_MAXIMUM_EIGEN_SWEEPS = 8;

/** Horn's symmetric quaternion system for a covariance whose columns are source times target. */
export const POINT_CLOUD_ICP_HORN_MATRIX_WGSL = /* wgsl */ `let trace = covariance[0][0] + covariance[1][1] + covariance[2][2];
let difference = vec3f(covariance[2][1]-covariance[1][2], covariance[0][2]-covariance[2][0], covariance[1][0]-covariance[0][1]);
var system = mat4x4f(vec4f(trace,difference),
 vec4f(difference.x, covariance[0][0]-covariance[1][1]-covariance[2][2], covariance[1][0]+covariance[0][1], covariance[2][0]+covariance[0][2]),
 vec4f(difference.y, covariance[1][0]+covariance[0][1], -covariance[0][0]+covariance[1][1]-covariance[2][2], covariance[2][1]+covariance[1][2]),
 vec4f(difference.z, covariance[2][0]+covariance[0][2], covariance[2][1]+covariance[1][2], -covariance[0][0]-covariance[1][1]+covariance[2][2]));
var matrix: array<f32, 16>;
for (var row = 0u; row < 4u; row++) {
  for (var column = 0u; column < 4u; column++) { matrix[row * 4u + column] = system[column][row]; }
}
var vectors: array<f32, 16>;
let decomposition = getSymmetricEigen_4(&matrix, &vectors, 4u, ${POINT_CLOUD_ICP_MAXIMUM_EIGEN_SWEEPS}u, 1e-6);`;

/** Proper rotation from the largest Horn eigenvector (last column of row-major vectors). */
export const POINT_CLOUD_ICP_HORN_ROTATION_WGSL = /* wgsl */ `let quaternion = normalize(vec4f(vectors[3], vectors[7], vectors[11], vectors[15]));
let scalar = quaternion.x; let first = quaternion.y; let second = quaternion.z; let third = quaternion.w;
let deltaRotation = mat3x3f(
 vec3f(1.0-2.0*(second*second+third*third), 2.0*(first*second+scalar*third), 2.0*(first*third-scalar*second)),
 vec3f(2.0*(first*second-scalar*third), 1.0-2.0*(first*first+third*third), 2.0*(second*third+scalar*first)),
 vec3f(2.0*(first*third+scalar*second), 2.0*(second*third-scalar*first), 1.0-2.0*(first*first+second*second)));`;
