// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_AXES_CASES} from './kernel-audit/cases-splat-axes';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-axes', SPLAT_AXES_CASES);
