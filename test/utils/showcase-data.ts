// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import typescript from 'typescript';
import {expect} from 'vitest';
import {
  getShowcaseFixtureFileLock,
  hashShowcasePng,
  isManagedShowcaseDataset,
  resolveShowcaseDataPath
} from './showcase-fixtures.mjs';

const SHOWCASE_SOURCE =
  /^examples\/deck\/spatial-analysis-showcase\/public\/data\/([^/]+)\/([^/]+)$/;

export {resolveShowcaseDataPath};

/** Preserve the recorded source name while resolving the local test file. */
export function resolveShowcaseSourcePath(path: string): string {
  const source = SHOWCASE_SOURCE.exec(path);
  return source ? resolveShowcaseDataPath(source[1], source[2]) : resolve(path);
}

/** Accept historical encoded digests as references to the same locked image pixels. */
export function expectShowcaseSourceHash(path: string, ...expectedDigests: string[]) {
  const resolved = resolveShowcaseSourcePath(path);
  const source = SHOWCASE_SOURCE.exec(path);
  const locked = source && getShowcaseFixtureFileLock(source[1], source[2]);
  const bytes = readFileSync(resolved);
  const fileDigest = createHash('sha256').update(bytes).digest('hex');
  if (locked?.pixels) {
    const decodedDigest =
      fileDigest === locked.sha256 ? locked.pixels.sha256 : hashShowcasePng(bytes);
    for (const expected of expectedDigests) {
      expect(decodedDigest, path).toBe(
        expected === locked.sha256 ? locked.pixels.sha256 : expected
      );
    }
    return;
  }

  const actualDigests = [fileDigest];
  if (source?.[2] === 'manifest.json' && isManagedShowcaseDataset(source[1])) {
    // Older fixtures fingerprinted the committed manifest before the browser recipe was added.
    const contents = bytes.toString('utf8');
    const manifest = typescript.parseJsonText(resolved, contents);
    const statement = manifest.statements[0];
    if (
      statement &&
      typescript.isExpressionStatement(statement) &&
      typescript.isObjectLiteralExpression(statement.expression)
    ) {
      const {properties} = statement.expression;
      const index = properties.findIndex(
        property =>
          typescript.isPropertyAssignment(property) &&
          typescript.isStringLiteral(property.name) &&
          property.name.text === 'remote'
      );
      if (index !== -1) {
        const property = properties[index];
        const next = properties[index + 1];
        const start = next
          ? property.getFullStart()
          : (properties[index - 1]?.end ?? property.getFullStart());
        const end = next ? next.getFullStart() : property.end;
        const historical = (contents.slice(0, start) + contents.slice(end)).trimEnd();
        for (const variant of [historical, historical + '\n']) {
          actualDigests.push(createHash('sha256').update(variant).digest('hex'));
        }
      }
    }
  }
  for (const expected of expectedDigests) expect(actualDigests, path).toContain(expected);
}
