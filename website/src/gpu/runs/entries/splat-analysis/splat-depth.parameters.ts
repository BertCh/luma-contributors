// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatDepthStatistic} from '@luma-contributors/analysis/splat-analysis';
import type {GpuSceneParameter} from '../../../types';

export const DEPTH_STATISTICS = [
  'expected',
  'median',
  'first-surface',
  'maximum-weight'
] satisfies GPUSplatDepthStatistic[];

// Bound to GPUSplatDepth. `output` picks which of the four requested products is drawn;
// `firstSurfaceOpacity` and `minimumOpacity` are per-frame settings (the `parameters` view).
export const parameters: GpuSceneParameter[] = [
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 3,
    step: 1,
    default: 2,
    options: DEPTH_STATISTICS
  },
  {
    id: 'firstSurfaceOpacity',
    label: 'firstSurfaceOpacity',
    min: 0.05,
    max: 0.95,
    step: 0.05,
    default: 0.5
  },
  {id: 'minimumOpacity', label: 'minimumOpacity', min: 0, max: 0.95, step: 0.05, default: 0}
];
