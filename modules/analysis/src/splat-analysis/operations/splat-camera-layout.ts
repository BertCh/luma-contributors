// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Camera parameter words after the column-major view matrix. @internal */
export const SPLAT_CAMERA_LAYOUT = {
  scaleX: 16,
  scaleY: 17,
  principalPointX: 18,
  principalPointY: 19,
  near: 20,
  far: 21,
  hasNadirBottomElevation: 22,
  nadirBottomElevation: 23
} as const;
