// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_DEPTH_ANCHOR_CASES} from './kernel-audit/cases-splat-depth-anchor';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-depth-anchor', SPLAT_DEPTH_ANCHOR_CASES);
