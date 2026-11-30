// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_COMPOSITE_CASES} from './kernel-audit/cases-splat-composite';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-composite', SPLAT_COMPOSITE_CASES);
