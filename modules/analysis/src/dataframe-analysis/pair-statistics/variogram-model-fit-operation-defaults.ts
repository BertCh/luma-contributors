// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VariogramModelType} from './variogram-model';

/** Model families fitted when `models` is omitted, in output row order. */
export const VARIOGRAM_MODEL_FIT_DEFAULT_MODELS: readonly VariogramModelType[] = [
  'spherical',
  'exponential',
  'gaussian'
];
