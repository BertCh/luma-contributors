// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// All three settings are packed per frame with the scanner pose.
export const parameters: GpuSceneParameter[] = [
  {id: 'minimumRange', label: 'minimumRange', min: 0, max: 180, step: 5, default: 0, unit: 'm'},
  {
    id: 'maximumElevationDegrees',
    label: 'maximumElevationDegrees',
    min: 8,
    max: 60,
    step: 2,
    default: 36,
    unit: '°'
  },
  {
    id: 'firstSurfaceOpacity',
    label: 'firstSurfaceOpacity',
    min: 0.1,
    max: 0.95,
    step: 0.05,
    default: 0.5
  }
];
