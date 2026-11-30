// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumAlpha', label: 'minimumAlpha', min: 0, max: 0.5, step: 0.001, default: 1 / 255},
  {id: 'minimumOpacity', label: 'minimumOpacity', min: 0, max: 0.95, step: 0.001, default: 1 / 255}
];
