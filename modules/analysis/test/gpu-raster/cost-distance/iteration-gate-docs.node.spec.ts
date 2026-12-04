// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, it} from 'vitest';
import * as iterationGate from '../../../src/analysis-core/kernels/iteration-gate/index';

const GATE_ENTRY = '../modules/analysis/src/analysis-core/kernels/iteration-gate/index.ts';

it.each([
  {
    page: 'upstream-first-plan.md',
    section: 'Other split outcomes',
    topic: '`createGPUGraphAlgorithmsIterationGate`',
    helper: 'createIterationGateNode'
  },
  {
    page: 'upstream-workarounds.md',
    section: '2. Local workarounds',
    topic: 'Indirect-dispatch geometry/gating',
    helper: 'createGatedLoopNodes'
  }
] as const)('$page points to the current iteration gate helper', ({
  page,
  section,
  topic,
  helper
}) => {
  const document = readFileSync(
    new URL(`../../../../../dev-docs/${page}`, import.meta.url),
    'utf8'
  );
  const sectionText = document.split(/^## /m).find(text => text.startsWith(`${section}\n`));
  const rows = sectionText?.split('\n').filter(line => line.startsWith(`| ${topic} |`));
  expect(rows).toHaveLength(1);
  const row = rows?.[0];
  expect(iterationGate[helper]).toBeTypeOf('function');
  expect(row).toContain(`[\`${helper}\`](${GATE_ENTRY})`);
  expect(row).not.toMatch(/createRaster(?:IterationGateNode|GatedLoopNodes)/);
});
