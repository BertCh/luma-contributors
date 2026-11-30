// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_DEPTH_CASES} from './kernel-audit/cases-splat-depth';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-depth', SPLAT_DEPTH_CASES);
