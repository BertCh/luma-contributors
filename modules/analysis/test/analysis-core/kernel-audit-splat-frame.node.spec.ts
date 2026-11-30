// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FRAME_CASES} from './kernel-audit/cases-splat-frame';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-frame', SPLAT_FRAME_CASES);
