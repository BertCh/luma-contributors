// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_LIDAR_CASES} from './kernel-audit/cases-splat-lidar';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-lidar', SPLAT_LIDAR_CASES);
