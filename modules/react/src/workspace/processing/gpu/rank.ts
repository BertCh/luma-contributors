// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {RANK_CONTRIBUTORS, runRank, runResidentRank} from './column-rank';

export default {
  contributors: RANK_CONTRIBUTORS,
  difference:
    'Ranks preserve the complete binary64 ordering of finite values. Ties share the average rank.',
  resident: runResidentRank,
  run: runRank
} satisfies ToolImplementation;
