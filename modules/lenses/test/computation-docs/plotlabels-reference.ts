// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LOG_RECTANGLE = [32, 32, 224, 80] as const;
export const LOG_RANGE = [1, 64] as const;

// 64 = 2^6. The chosen powers are 0, 1, 3 and 6 of the six equal intervals on x.
// On y, powers 0, 3, 5 and 6 start at 32 and step by 8 world units per exponent.
export const LOG_X_POSITIONS = [32, 64, 128, 224];
export const LOG_Y_POSITIONS = [32, 56, 72, 80];
export const LOG_REFERENCE_POSITION = 48; // 4 = 2^2.

// Published atlas rows before this change, including the glyph cell and advance.
export const BASE_GLYPHS = [
  [39, 128, 156, 16, 19, -0.1875, 0.9688, 0.278],
  [50, 413, 38, 23, 30, -0.2292, 0.9479, 0.5],
  [65, 45, 69, 28, 30, -0.25, 0.9688, 0.667],
  [94, 190, 156, 22, 18, -0.1979, 0.9688, 0.5]
] as const;

export const PICTURE_WIDTH = 256;
export const PICTURE_HEIGHT = 128;

// At display width 128 the scale is 1.7, so the label em is 17 device pixels. The label starts
// at x = 32 and its rounded baseline is y = 32. A advances 11.34 px, a space 4.25 px.
export const RED_WINDOW = [31, 18, 46, 34] as const;
export const GREEN_WINDOW = [46, 18, 56, 30] as const;
export const LINEAR_MID_TICK_COLUMN = 53; // 32 + (8 − 1) / (64 − 1) × 192, snapped to 53.5.
export const TICK_INK_ROW = 99; // Three device pixels below the plot baseline, y = 96.
