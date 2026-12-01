// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, it} from 'vitest';

const repository = fileURLToPath(new URL('../../../../', import.meta.url));

it('passes --no-cache to the contributor-contract step in verification', () => {
  const fixture = mkdtempSync(join(tmpdir(), 'verify-contributor-contract-'));
  try {
    const bin = join(fixture, 'node_modules/.bin');
    mkdirSync(bin, {recursive: true});
    mkdirSync(join(fixture, 'scripts/test-selection'), {recursive: true});
    for (const file of [
      'verify.mjs',
      'verification-policy.mjs',
      'test-selection/headless-lock.mjs',
      'test-selection/tiers.mjs'
    ]) {
      copyFileSync(join(repository, 'scripts', file), join(fixture, 'scripts', file));
    }
    writeFileSync(join(bin, 'ps'), '#!/bin/sh\nexit 0\n', {mode: 0o755});
    writeFileSync(
      join(bin, 'yarn'),
      `#!/bin/sh
if [ "$1" = "--version" ]; then
  printf '1.22.22\\n'
  exit 0
fi
printf '%s\\n' "$@" > .typecheck/checker-arguments
`,
      {mode: 0o755}
    );
    const result = spawnSync(
      process.execPath,
      ['scripts/verify.mjs', '--only', 'check-contributor-contract'],
      {
        cwd: fixture,
        encoding: 'utf8',
        env: {...process.env, PATH: `${bin}:${process.env['PATH'] ?? ''}`},
        timeout: 10_000
      }
    );
    expect(result.status, `${result.stdout}\n${result.stderr}`).toBe(0);
    expect(readFileSync(join(fixture, '.typecheck/checker-arguments'), 'utf8')).toBe(
      'check-contributor-contract\n--no-cache\n'
    );
  } finally {
    rmSync(fixture, {recursive: true, force: true});
  }
});
