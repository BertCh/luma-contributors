// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'isovalue', label: 'isovalue', min: 0.18, max: 0.66, step: 0.02, default: 0.36},
  {id: 'supportSigma', label: 'supportSigma', min: 1.1, max: 2.05, step: 0.05, default: 1.4}
];
