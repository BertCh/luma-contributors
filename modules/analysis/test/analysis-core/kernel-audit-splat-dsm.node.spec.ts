// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_DSM_CASES} from './kernel-audit/cases-splat-dsm';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-dsm', SPLAT_DSM_CASES);
