// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SHAPE_CASES} from './kernel-audit/cases-splat-shape';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-shape', SPLAT_SHAPE_CASES);
