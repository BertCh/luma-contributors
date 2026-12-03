// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// The two sliders use disjoint pairs of bits in the synthetic four-bit source words.
export const parameters: GpuSceneParameter[] = [
  {id: 'requiredBits', label: 'requiredBits', min: 0, max: 3, step: 1, default: 1},
  {id: 'rejectedBits', label: 'rejectedBits', min: 0, max: 12, step: 4, default: 4}
];
