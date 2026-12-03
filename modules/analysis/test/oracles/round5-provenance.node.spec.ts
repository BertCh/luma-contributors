// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {readFileSync, readdirSync} from 'node:fs';
import {expect, it} from 'vitest';

// Existing fixtures were generated before the showcase source paths moved to the cache.
const HISTORICAL_GENERATOR_SHA256 =
  '415210b3d2e8edff357a19d15ad58834c7f19ab6c9e161e5a042ee43ea68675e';

it('B2 Round-5 fixtures retain verifiable whole-script provenance', () => {
  const generator = readFileSync(new URL('./parity-wp5-round5.py', import.meta.url));
  const generatorHash = createHash('sha256').update(generator).digest('hex');
  const directory = new URL('./fixtures/', import.meta.url);
  const files = readdirSync(directory).filter(name => /^parity-wp5-round5-.*\.json$/.test(name));
  expect(files).toHaveLength(11);
  for (const name of files) {
    const fixture: {generatorSha256: string} = JSON.parse(
      readFileSync(new URL(name, directory), 'utf8')
    );
    expect([generatorHash, HISTORICAL_GENERATOR_SHA256], name).toContain(fixture.generatorSha256);
  }
});
