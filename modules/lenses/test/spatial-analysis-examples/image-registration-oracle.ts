// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Closed-form oracle for the synthetic scene. No matching, fitting or projection code is shared. */
export const REGISTRATION_ORACLE = {
  coefficients: [1, 0.25, 5, -0.125, 1, 7],
  leftRows: [0, 2, 3, 4, 5, 6],
  rightRows: [3, 6, 2, 5, 1, 0],
  scores: [1, 1, 1, 0.8, 1, 1],
  firstValidity: [1, 0, 1, 1, 1, 1, 1, 1, 1],
  secondValidity: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
  controls: [
    [20, 17.5],
    [65, 24.25],
    [74, 68.5],
    [44, 64]
  ],
  // The correct fit projects first row 5 to (42, 39.5); its descriptor points to (63, 65).
  outlierResidual: Math.sqrt(1091.25),
  inlierCount: 5,
  classifications: [
    'Host inlier',
    'Host inlier',
    'Host inlier',
    'Host inlier',
    'Host outlier',
    'Host inlier'
  ],
  unmatched: [
    ['First', 1, 'Invalid feature'],
    ['First', 7, 'Unmatched'],
    ['First', 8, 'Unmatched'],
    ['Second', 4, 'Unmatched'],
    ['Second', 7, 'Unmatched'],
    ['Second', 8, 'Invalid feature'],
    ['Second', 9, 'Invalid feature']
  ]
};
