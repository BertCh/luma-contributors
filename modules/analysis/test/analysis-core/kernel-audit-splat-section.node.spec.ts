// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_SECTION_CASES} from './kernel-audit/cases-splat-section';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-section', SPLAT_SECTION_CASES);
