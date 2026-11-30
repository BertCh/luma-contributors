// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_UNPROJECT_CASES} from './kernel-audit/cases-splat-unproject';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-unproject', SPLAT_UNPROJECT_CASES);
