// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SIMPLIFY_CASES} from './kernel-audit/cases-splat-simplify';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-simplify', SPLAT_SIMPLIFY_CASES);
