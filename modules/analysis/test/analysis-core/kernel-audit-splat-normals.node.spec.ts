// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_NORMALS_CASES} from './kernel-audit/cases-splat-normals';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-normals', SPLAT_NORMALS_CASES);
