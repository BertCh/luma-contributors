// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const ACCESS_COLORS = {
  suitabilityLow: [242, 242, 219],
  suitabilityHigh: [59, 149, 132],
  approachLow: [248, 245, 222],
  approachHigh: [186, 120, 78],
  barrier: [207, 222, 232],
  road: [74, 81, 92],
  oneWay: [46, 66, 128],
  staging: [119, 55, 91],
  eligible: [101, 68, 35],
  screenedOut: [103, 106, 109],
  selected: [119, 56, 7],
  reachable: [13, 111, 135],
  outside: [231, 231, 231]
} as const;

export const ACCESS_APPROACH_LEGEND_MAXIMUM_SECONDS = 900;

/** Display coordinates near the equator. Analysis positions stay in the synthetic metre frame. */
export const METERS_PER_DISPLAY_DEGREE = 111_320;
