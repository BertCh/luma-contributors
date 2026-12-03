// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'compactness', label: 'compactness', min: 0.25, max: 2, step: 0.05, default: 0.25},
  {id: 'seedSpacing', label: 'seedSpacing', min: 3, max: 9, step: 3, default: 9, unit: 'px'}
];
