// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolRun} from './types';

export async function reportProgress(
  {signal, progress}: ToolRun,
  fraction: number,
  message: string
) {
  signal.throwIfAborted();
  progress?.(fraction, message);
  // Let a click on Cancel reach the controller even during CPU-only analysis.
  await new Promise(resolve => setTimeout(resolve, 0));
  signal.throwIfAborted();
}
