// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SKYVIEW_CASES} from './kernel-audit/cases-splat-skyview';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-skyview', SPLAT_SKYVIEW_CASES);
