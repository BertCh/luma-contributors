// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_CHANGE_CASES} from './kernel-audit/cases-splat-change';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-change', SPLAT_CHANGE_CASES);
