// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_MEASUREMENT_CASES} from './kernel-audit/cases-splat-measurement';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-measurement', SPLAT_MEASUREMENT_CASES);
