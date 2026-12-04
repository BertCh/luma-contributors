// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {expect, it} from 'vitest';
import apiSource from '../../../../../docs/api/splat-analysis.md?raw';
import scenarioBarrelSource from '../../../src/computation-lenses/scenarios/index.ts?raw';
import {scanLensDirectives} from '../../computation-docs/lens-directives';

const [draft] = Object.values(
  import.meta.glob<string>('../../../../../.typecheck/bl/streams/splatpack/registry.md', {
    eager: true,
    query: '?raw',
    import: 'default'
  })
);

const scenarios = [
  ['splat-analysis.splat-relight', 'GPUSplatRelight', ['result', 'formula', 'kernel', 'graph']],
  ['splat-analysis.splat-walkable-surface', 'GPUSplatWalkableSurface', ['result', 'graph']],
  ['splat-analysis.splat-training-step', 'GPUSplatTrainingStep', ['result', 'graph']],
  [
    'splat-analysis.splat-training-step.candidate-overflow',
    'GPUSplatTrainingStep',
    ['result', 'table']
  ],
  ['splat-analysis.splat-collision-query', 'GPUSplatCollisionQuery', ['result', 'formula', 'graph']]
] as const;
// Other specs register this pack directly, so check the central barrel independently of their state.
const hasCentralRegistration =
  /^[ \t]*import[ \t]+['"]\.\/splat-analysis\/index(?:\.js)?['"]/m.test(scenarioBarrelSource);
const hasAuthoredBlocks = apiSource
  .split(/\r?\n/)
  .some(line => /^\s*:{2,}lens\{/.test(line) && scenarios.some(([id]) => line.includes(id)));

function expectSplatDirectives(path: string, source: string): void {
  const directives = scanLensDirectives(path, source);
  for (const [id, element, rungs] of scenarios) {
    const matching = directives.filter(directive => directive.attributes['scenario'] === id);
    expect(matching.map(directive => directive.attributes['rung']).sort(), `${path} ${id}`).toEqual(
      [...rungs].sort()
    );
    for (const directive of matching) {
      expect(directive.sectionClasses, `${path} ${id}`).toEqual([element]);
      if (element === 'GPUSplatRelight' && directive.attributes['rung'] === 'formula') {
        expect(directive.attributes['datum']).toBe('1');
      }
    }
  }
}

it.skipIf(draft === undefined)(
  'recognizes the staging draft directives and section markers',
  () => {
    const source = draft.replace(/^```md\r?\n([\s\S]*?)^```[ \t]*\r?$/gm, '$1');
    expectSplatDirectives('registry.md', source);
  }
);

it.skipIf(!hasCentralRegistration && !hasAuthoredBlocks)(
  'requires every authored splat API block after central registration',
  () => {
    expect(hasCentralRegistration, 'register splat-analysis in the central scenario barrel').toBe(
      true
    );
    expectSplatDirectives('docs/api/splat-analysis.md', apiSource);
  }
);
