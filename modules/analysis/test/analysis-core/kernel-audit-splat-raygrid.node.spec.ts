// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_RAYGRID_CASES} from './kernel-audit/cases-splat-raygrid';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-raygrid', SPLAT_RAYGRID_CASES);
