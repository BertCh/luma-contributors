// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumGroupSize', label: 'minimumGroupSize', min: 2, max: 4, step: 1, default: 2},
  {id: 'minimumBucketCount', label: 'minimumBucketCount', min: 1, max: 3, step: 1, default: 2}
];
