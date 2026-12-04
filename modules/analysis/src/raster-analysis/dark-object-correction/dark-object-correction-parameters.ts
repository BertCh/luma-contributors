// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DARK_OBJECT_CORRECTION_OPERATION = 'GPURasterDarkObjectCorrection';

/** Width and height of the published raster statistics preparation workgroup in luma.gl 10.0.0. */
export const DARK_OBJECT_STATISTICS_WORKGROUP_SIDE = 8;

/** Three uint32-sized reduction hierarchies (up to four 256-way levels plus publication each),
 * two statistics passes, and three correction passes. */
export const DARK_OBJECT_CORRECTION_NODE_ALLOWANCE = 3 * (4 + 1) + 2 + 3;
