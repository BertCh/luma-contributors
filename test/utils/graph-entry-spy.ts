// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphEntry} from '@luma.gl/graph/api';
import {vi} from 'vitest';

/** Select the single-entry overload for fixtures that intercept declared nodes and producers. */
export function spyOnGraphEntries<Parameters>(graph: {
  add(entry: GPUCommandGraphEntry<Parameters>): void;
}) {
  return vi.spyOn(graph, 'add');
}
