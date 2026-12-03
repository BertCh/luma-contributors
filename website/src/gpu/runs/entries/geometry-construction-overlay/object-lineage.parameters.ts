// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumMatchScore',
    label: 'minimumMatchScore',
    min: 0.25,
    max: 0.99,
    step: 0.01,
    default: 0.35
  },
  {id: 'minimumGroupIoU', label: 'minimumGroupIoU', min: 0.1, max: 0.8, step: 0.01, default: 0.15}
];
