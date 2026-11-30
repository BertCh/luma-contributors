// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_MESH_CASES} from './kernel-audit/cases-splat-mesh';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-mesh', SPLAT_MESH_CASES);
