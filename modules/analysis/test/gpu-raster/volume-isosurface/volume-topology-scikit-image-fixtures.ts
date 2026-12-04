// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Measured with scikit-image 0.24.0, marching_cubes(volume, 0, method='lewiner',
 * gradient_direction='ascent', allow_degenerate=False). Input arrays were reshaped
 * to (nz, ny, nx), and returned coordinate columns were reversed before measuring
 * signed volume in our x/y/z coordinates. Only output measurements are recorded.
 */
export const SCIKIT_IMAGE_TOPOLOGY = {
  separatedPositiveBody: {euler: 4, components: 2, boundaryEdges: 0, signedVolumeSign: -1},
  joinedPositiveBody: {euler: 2, components: 1, boundaryEdges: 0, signedVolumeSign: -1},
  joinedNegativeBody: {euler: 2, components: 1, boundaryEdges: 0, signedVolumeSign: 1},
  // Documented differential cases. The analytic/corrected MC33 topology wins here.
  separatedNegativeBodyLewiner: {euler: 2, components: 1, boundaryEdges: 0},
  caseThirteenLewiner: {euler: 3, components: 3, boundaryEdges: 12},
  sphere: {euler: 2, components: 1, boundaryEdges: 0, signedVolumeSign: 1},
  torus: {euler: 0, components: 1, boundaryEdges: 0, signedVolumeSign: 1},
  sharedFace: {
    euler: 2,
    components: 2,
    boundaryEdges: 8,
    // The x coordinate is 1 for all four endpoints, stored here in y/z order.
    segments: [
      [
        [0, 0.3333333432674408],
        [0.3333333432674408, 0]
      ],
      [
        [0.6666666865348816, 1],
        [1, 0.6666666865348816]
      ]
    ]
  }
} as const;
