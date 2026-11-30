// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SAMPLE_CASES} from './kernel-audit/cases-splat-sample';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-sample', SPLAT_SAMPLE_CASES);
