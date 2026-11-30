// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_ATTRIBUTE_CASES} from './kernel-audit/cases-splat-attribute';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-attribute', SPLAT_ATTRIBUTE_CASES);
