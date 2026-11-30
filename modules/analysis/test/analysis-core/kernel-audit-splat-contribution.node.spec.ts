// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_CONTRIBUTION_CASES} from './kernel-audit/cases-splat-contribution';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-contribution', SPLAT_CONTRIBUTION_CASES);
