// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** A 17×17 window caps per-cell visits at 289 and leaves each binary scanline in one uint32. */
export const MAXIMUM_LANDSCAPE_WINDOW_RADIUS = 8;
/** A 16-entry private histogram keeps the per-invocation class table at 64 bytes. */
export const LANDSCAPE_WINDOW_CLASS_COUNT = 16;
