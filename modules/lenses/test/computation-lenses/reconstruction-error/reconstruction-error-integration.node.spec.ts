// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {expect, test, vi} from 'vitest';
import apiSource from '../../../../../docs/api/gpu-raster/representation-error.md?raw';
import {scanLensDirectives} from '../../computation-docs/lens-directives';

const SCENARIO_ID = 'gpu-raster.representation-error-report';
const API_PATH = 'docs/api/gpu-raster/representation-error.md';
const LENS_MARKER = '{/* lens:GPURepresentationErrorReport */}';
const [handoff] = Object.values(
  import.meta.glob<string>('../../../../../.typecheck/bl/streams/codeclens/registry.md', {
    eager: true,
    query: '?raw',
    import: 'default'
  })
);
const hasAuthoredDirective = apiSource
  .split(/\r?\n/)
  .some(line => /^\s*:{2,}lens\{/.test(line) && line.includes(SCENARIO_ID));

test.skipIf(handoff === undefined && !hasAuthoredDirective)(
  'recognizes the reconstruction error result directive under its API marker',
  () => {
    const sources = [];
    if (handoff !== undefined) {
      const block = /^```md\r?\n([\s\S]*?)^```[ \t]*\r?$/m.exec(handoff)?.[1];
      if (!block) throw new Error('Missing Markdown directive in the reconstruction error handoff');
      sources.push({path: 'registry.md', text: `${LENS_MARKER}\n\n${block}`});
    }
    if (hasAuthoredDirective) sources.push({path: API_PATH, text: apiSource});
    for (const {path, text} of sources) {
      const matches = scanLensDirectives(path, text).filter(
        directive => directive.attributes['scenario'] === SCENARIO_ID
      );
      expect(matches, path).toContainEqual(
        expect.objectContaining({
          attributes: {scenario: SCENARIO_ID, rung: 'result'},
          sectionClasses: ['GPURepresentationErrorReport']
        })
      );
    }
  }
);

test('importing the raster pack exports leaves scenario registration to the descriptor', async () => {
  // The Node project shares its module cache. Start with a fresh registry to observe import order.
  vi.resetModules();
  try {
    const {getLensScenario, listLensScenarios} = await import(
      '../../../src/computation-lenses/registry-implementation'
    );
    const before = listLensScenarios();
    expect(getLensScenario(SCENARIO_ID)).toBeUndefined();

    const {createViewPack} = await import('../../../src/gpu-raster/computation-pack/index');
    const {RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID} = await import(
      '../../../src/gpu-raster/computation-pack/reconstruction-error/index'
    );
    expect(createViewPack).toBeTypeOf('function');
    expect(RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID).toBe(SCENARIO_ID);
    expect(listLensScenarios()).toEqual(before);

    await import(
      '../../../src/gpu-raster/computation-pack/reconstruction-error/reconstruction-error.lens'
    );
    expect(getLensScenario(SCENARIO_ID)).toMatchObject({element: 'GPURepresentationErrorReport'});
  } finally {
    vi.resetModules();
  }
});
