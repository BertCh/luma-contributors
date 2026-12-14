// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {HYDROCLIMATE_AUDIT_CASES} from './kernel-audit/cases-hydroclimate';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('hydroclimate', HYDROCLIMATE_AUDIT_CASES);
