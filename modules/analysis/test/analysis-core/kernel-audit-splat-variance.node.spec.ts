// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_VARIANCE_CASES} from './kernel-audit/cases-splat-variance';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-variance', SPLAT_VARIANCE_CASES);
