// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumMatchScore',
    label: 'minimumMatchScore',
    min: 0.25,
    max: 0.99,
    step: 0.01,
    default: 0.35
  },
  {id: 'minimumGroupIoU', label: 'minimumGroupIoU', min: 0.05, max: 0.85, step: 0.01, default: 0.15}
];

// In GPU_FEATURE_CONFLATION_CHANGE code order.
export const legend: RunLegendItem[] = [
  {label: 'Unchanged', color: '#8490a3'},
  {label: 'Moved', color: '#4f9aeb'},
  {label: 'Reshaped', color: '#dc7a38'},
  {label: 'Added', color: '#25a78f'},
  {label: 'Removed', color: '#d55f7a'},
  {label: 'Split', color: '#c6a524'},
  {label: 'Merged', color: '#a37acc'}
];
