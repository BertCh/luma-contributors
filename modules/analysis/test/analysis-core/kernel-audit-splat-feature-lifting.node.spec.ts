// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FEATURE_LIFTING_CASES} from './kernel-audit/cases-splat-feature-lifting';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-feature-lifting', SPLAT_FEATURE_LIFTING_CASES);
