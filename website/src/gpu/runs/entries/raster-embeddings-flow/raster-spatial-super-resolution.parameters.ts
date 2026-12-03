// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'coefficients', label: 'coefficients', min: -1, max: 1, step: 0.05, default: 0.65},
  {
    id: 'maximumAbsoluteResidual',
    label: 'maximumAbsoluteResidual',
    min: 0,
    max: 1.5,
    step: 0.05,
    default: 0.55
  }
];
