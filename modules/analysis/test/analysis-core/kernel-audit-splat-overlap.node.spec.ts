// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_OVERLAP_CASES} from './kernel-audit/cases-splat-overlap';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-overlap', SPLAT_OVERLAP_CASES);
