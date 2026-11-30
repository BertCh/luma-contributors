// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SOLAR_CASES} from './kernel-audit/cases-splat-solar';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-solar', SPLAT_SOLAR_CASES);
