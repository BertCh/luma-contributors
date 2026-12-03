// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Both settings are packed into GPUSplatTrainingStep's optimizerParameters view.
export const parameters: GpuSceneParameter[] = [
  {id: 'learningRate', label: 'learningRate', min: 0.04, max: 0.28, step: 0.01, default: 0.12},
  {id: 'epsilon', label: 'epsilon', min: 0.0001, max: 0.008, step: 0.0001, default: 0.0005}
];
