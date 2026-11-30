// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_TRANSFORM_CASES} from './kernel-audit/cases-splat-transform';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-transform', SPLAT_TRANSFORM_CASES);
