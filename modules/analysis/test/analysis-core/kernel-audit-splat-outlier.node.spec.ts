// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_OUTLIER_CASES} from './kernel-audit/cases-splat-outlier';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-outlier', SPLAT_OUTLIER_CASES);
