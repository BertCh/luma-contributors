// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'histogramEdges.1', label: 'histogramEdges[1]', min: 3, max: 13, step: 1, default: 9},
  {id: 'histogramEdges.2', label: 'histogramEdges[2]', min: 16, max: 28, step: 1, default: 22}
];
