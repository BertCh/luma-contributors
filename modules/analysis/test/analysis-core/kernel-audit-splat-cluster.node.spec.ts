// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_CLUSTER_CASES} from './kernel-audit/cases-splat-cluster';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('splat-cluster', SPLAT_CLUSTER_CASES);
