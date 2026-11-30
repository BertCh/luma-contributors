// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_DENSITY_CASES} from './kernel-audit/cases-splat-density';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-density', SPLAT_DENSITY_CASES);
