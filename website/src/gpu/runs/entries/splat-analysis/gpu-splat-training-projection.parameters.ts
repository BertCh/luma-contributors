// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// The two components of camera.focalLength in the packed perspective camera view.
export const parameters: GpuSceneParameter[] = [
  {id: 'focalLengthX', label: 'focalLength[0]', min: 28, max: 64, step: 1, default: 43, unit: 'px'},
  {id: 'focalLengthY', label: 'focalLength[1]', min: 22, max: 46, step: 1, default: 34, unit: 'px'}
];
