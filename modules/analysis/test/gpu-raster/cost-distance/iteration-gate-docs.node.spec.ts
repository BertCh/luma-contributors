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
    topic: '`createGPUGraphAlgorithmsIterationGate`',
    helper: 'createIterationGateNode'
  },
  {
    page: 'upstream-workarounds.md',
    topic: 'Indirect-dispatch geometry/gating',
    helper: 'createGatedLoopNodes'
  }
] as const)('$page points to the current iteration gate helper', ({page, topic, helper}) => {
  const document = readFileSync(new URL(`../../../../../dev-docs/${page}`, import.meta.url), 'utf8');
  const row = document.split('\n').find(line => line.startsWith(`| ${topic} |`));
  expect(iterationGate[helper]).toBeTypeOf('function');
  expect(row).toContain(`[\`${helper}\`](${GATE_ENTRY})`);
  expect(row).not.toMatch(/createRaster(?:IterationGateNode|GatedLoopNodes)/);
});
