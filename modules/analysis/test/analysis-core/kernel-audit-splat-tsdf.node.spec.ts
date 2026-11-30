// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_TSDF_CASES} from './kernel-audit/cases-splat-tsdf';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-tsdf', SPLAT_TSDF_CASES);
