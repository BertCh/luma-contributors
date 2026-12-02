// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_COLLISION_CASES} from './kernel-audit/cases-splat-collision';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-collision', SPLAT_COLLISION_CASES);
