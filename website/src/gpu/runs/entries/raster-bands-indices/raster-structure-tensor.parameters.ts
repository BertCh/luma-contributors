// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'integrationSigma',
    label: 'integrationSigma',
    min: 0,
    max: 4,
    step: 0.25,
    default: 1.5,
    unit: 'px'
  },
  {id: 'harrisK', label: 'harrisK', min: 0, max: 0.25, step: 0.01, default: 0.05}
];
