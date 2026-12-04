// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Plane} from './plane-segmentation-reference';

export type Open3DRoofCapture = {
  version: '0.19.0';
  coefficients: Plane;
  sourceRows: readonly number[];
};

/** Central verification fills this with the observed versioned Open3D result. */
export const OPEN3D_ROOF_CAPTURE: Open3DRoofCapture | null = null;
