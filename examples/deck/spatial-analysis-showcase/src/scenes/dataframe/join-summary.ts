// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCoreDefaultBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUGraphDataView} from '@luma.gl/graph/api';

/** Borrow one graph-owned count or flag for the scene's summary reader. */
export function getJoinSummaryWord(view: GPUGraphDataView<'uint32'>) {
  const buffer = view.buffer.defaultBuffer;
  if (!buffer || view.byteOffset !== 0 || view.length !== 1) {
    throw new Error('Join summary requires a persistent, zero-offset uint32 word');
  }
  return {buffer: getCoreDefaultBuffer(buffer), size: 4};
}
