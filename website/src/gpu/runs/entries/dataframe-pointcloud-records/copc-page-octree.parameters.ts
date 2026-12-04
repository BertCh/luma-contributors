// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumDepth', label: 'maximumDepth', min: 0, max: 5, step: 1, default: 3},
  {id: 'nodePointLimit', label: 'nodePointLimit', min: 1, max: 24, step: 1, default: 6}
];
