// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Offsets added to the two origin coefficients of destinationGrid.affine.
export const parameters: GpuSceneParameter[] = [
  {id: 'east', label: 'destinationGrid east', min: -24, max: 24, step: 1, default: 0},
  {id: 'north', label: 'destinationGrid north', min: -24, max: 24, step: 1, default: 0}
];
