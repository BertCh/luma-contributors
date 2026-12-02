// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

// Share the registered LiDAR purpose. The existing splat stage uses (beam, 0, 0, 0).
// This stage exclusively uses (pulseId, rangeGroup, 1, 0); the counter domains are disjoint.
export const LIDAR_NOISE_RANDOM_PURPOSE = PHILOX_PURPOSES.splatSimulateLiDAR.id;
export const LIDAR_NOISE_RANDOM_STAGE = 1;
