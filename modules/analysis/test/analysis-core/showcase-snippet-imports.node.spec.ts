// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, it} from 'vitest';

const REPOSITORY_ROOT = fileURLToPath(new URL('../../../../', import.meta.url));
const SHOWCASE = 'examples/deck/spatial-analysis-showcase';
const CHECKER = join(SHOWCASE, 'scripts/check-snippet-imports.mjs');

it('documents the snippet checker and published analysis entries in the Showcase README', () => {
  const readme = readFileSync(join(REPOSITORY_ROOT, SHOWCASE, 'README.md'), 'utf8');
  const section = readme.split('## Authoring and verification\n')[1]?.split('\n## ')[0];
  expect(section).toContain(
    '`node examples/deck/spatial-analysis-showcase/scripts/check-snippet-imports.mjs`'
  );
  expect(section?.replace(/\s+/g, ' ')).toContain(
    "Analysis imports must use an entry listed in the package's `exports` map."
  );
});

it('accepts published analysis entries and rejects an existing private source barrel', () => {
  const fixture = mkdtempSync(join(tmpdir(), 'showcase-snippet-imports-'));
  const writeFixture = (path: string, source: string) => {
    const destination = join(fixture, path);
    mkdirSync(dirname(destination), {recursive: true});
    writeFileSync(destination, source);
  };
  try {
    mkdirSync(dirname(join(fixture, CHECKER)), {recursive: true});
    copyFileSync(join(REPOSITORY_ROOT, CHECKER), join(fixture, CHECKER));
    symlinkSync(join(REPOSITORY_ROOT, 'node_modules'), join(fixture, 'node_modules'), 'dir');
    writeFixture(
      'modules/analysis/package.json',
      JSON.stringify({
        name: '@luma-contributors/analysis',
        exports: {
          '.': './dist/index.js',
          './catalog': {import: './dist/family/discovery/index.js'},
          './computation-record': './dist/computation-record/index.js',
          './family/public': './dist/family/public/index.js'
        }
      })
    );
    writeFixture('modules/analysis/src/index.ts', 'export const searchGPUAnalysisTasks = 1;');
    writeFixture(
      'modules/analysis/src/family/discovery/index.ts',
      'export const describeOutputs = 1;'
    );
    writeFixture('modules/analysis/src/computation-record/index.ts', 'export const Recorder = 1;');
    writeFixture('modules/analysis/src/family/public/index.ts', 'export const PublicOperator = 1;');
    writeFixture(
      'modules/analysis/src/family/private/index.ts',
      'export const PrivateOperator = 1;'
    );
    writeFixture(
      `${SHOWCASE}/README.md`,
      [
        "import {searchGPUAnalysisTasks} from '@luma-contributors/analysis';",
        "import {describeOutputs} from '@luma-contributors/analysis/catalog';",
        "import {Recorder} from '@luma-contributors/analysis/computation-record';",
        "import {PublicOperator} from '@luma-contributors/analysis/family/public';",
        "import {PrivateOperator} from '@luma-contributors/analysis/family/private';"
      ].join('\n')
    );

    const result = spawnSync(process.execPath, [join(fixture, CHECKER)], {
      cwd: fixture,
      encoding: 'utf8'
    });
    expect(result.status).toBe(1);
    expect(result.stdout).toContain('Checked 5 import statements (4 names)');
    expect(result.stderr.trim().split('\n')).toEqual([
      '1 problems:',
      `  ${SHOWCASE}/README.md:5  module '@luma-contributors/analysis/family/private' does not resolve`
    ]);
  } finally {
    rmSync(fixture, {recursive: true, force: true});
  }
});
