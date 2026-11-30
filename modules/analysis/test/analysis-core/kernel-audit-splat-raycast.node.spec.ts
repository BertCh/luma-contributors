// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_RAYCAST_CASES} from './kernel-audit/cases-splat-raycast';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-raycast', SPLAT_RAYCAST_CASES);
