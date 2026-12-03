// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUClassBreaks,
  getGPUClassBreaksParameterLength
} from '../../../src/dataframe-analysis/column-classification/index';
import type {KernelAuditCase} from './kernel-audit-context';

/** Exact storage strategies and the full-data monotone solver at their declared limits. */
export const EXACT_NATURAL_BREAKS_AUDIT_CASES: readonly KernelAuditCase[] = (
  [
    {mode: 'exact', storage: undefined, rowCount: 1024, maximumClassCount: 64},
    {mode: 'exact', storage: 'recompute', rowCount: 8192, maximumClassCount: 64},
    {mode: 'exact', storage: 'divide-and-conquer', rowCount: 16384, maximumClassCount: 128},
    {mode: 'monotone', storage: undefined, rowCount: 262144, maximumClassCount: 64}
  ] as const
).map(({mode, storage, rowCount, maximumClassCount}) => ({
  exportName: 'GPUClassBreaks',
  name: `${mode}-natural-breaks-${storage ?? 'default'}-${rowCount}-rows`,
  build: ({graph, view, construct}) => {
    graph.add(
      construct(GPUClassBreaks, {
        values: view('float32', rowCount),
        mask: view('uint32', rowCount),
        parameters: view('float32', getGPUClassBreaksParameterLength(maximumClassCount)),
        maximumClassCount,
        methods: ['natural-breaks'],
        naturalBreaksMode: mode,
        naturalBreaksExactStorage: storage,
        output: {
          breaks: view('float32', maximumClassCount + 1),
          classCount: view('uint32', 1),
          classCounts: view('uint32', maximumClassCount)
        }
      })
    );
  }
}));
