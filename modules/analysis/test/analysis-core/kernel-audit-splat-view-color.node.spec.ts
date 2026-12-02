// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_VIEW_COLOR_CASES} from './kernel-audit/cases-splat-view-color';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-view-color', SPLAT_VIEW_COLOR_CASES);
