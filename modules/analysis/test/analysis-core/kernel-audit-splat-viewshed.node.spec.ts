// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_VIEWSHED_CASES} from './kernel-audit/cases-splat-viewshed';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-viewshed', SPLAT_VIEWSHED_CASES);
