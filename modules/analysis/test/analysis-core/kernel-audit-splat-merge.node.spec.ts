// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_MERGE_CASES} from './kernel-audit/cases-splat-merge';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-merge', SPLAT_MERGE_CASES);
