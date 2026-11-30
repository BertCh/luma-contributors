// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_ORTHOMOSAIC_CASES} from './kernel-audit/cases-splat-orthomosaic';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-orthomosaic', SPLAT_ORTHOMOSAIC_CASES);
