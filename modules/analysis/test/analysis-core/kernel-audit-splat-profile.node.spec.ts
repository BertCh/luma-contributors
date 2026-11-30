// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_PROFILE_CASES} from './kernel-audit/cases-splat-profile';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-profile', SPLAT_PROFILE_CASES);
