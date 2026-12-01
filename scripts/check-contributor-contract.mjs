// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';

// Report departures from dev-docs/contributor-contract.md across modules/analysis/src.
//
//   node scripts/check-contributor-contract.mjs                  new findings only; exit 1 if any
//   node scripts/check-contributor-contract.mjs --all            every finding
//   node scripts/check-contributor-contract.mjs --rule <id>      one rule only
//   node scripts/check-contributor-contract.mjs --all --paths <file-or-directory> [...]
//   node scripts/check-contributor-contract.mjs --no-cache      recompute file-local findings
//   node scripts/check-contributor-contract.mjs --update-baseline
//   node scripts/check-contributor-contract.mjs --update-baseline --reason '<reviewed departure>'
//   node scripts/check-contributor-contract.mjs --check-stale   read-only expired-site audit

function readImplementationFingerprint() {
  try {
    const implementationFiles = [
      import.meta.url,
      './contributor-contract-rules.mjs',
      './contributor-contract-result-cache.mjs',
      './contributor-contract-catalog.mjs',
      './contributor-contract-public-surface.mjs',
      './contributor-contract-source-inventory.mjs',
      './luma-binding-origins.mjs',
      './public-declaration-inventory.mjs',
      import.meta.resolve('typescript')
    ];
    const fileHashes = implementationFiles.map(file =>
      createHash('sha256')
        .update(fs.readFileSync(new URL(file, import.meta.url)))
        .digest('hex')
    );
    return createHash('sha256').update(fileHashes.join('\n')).digest('hex');
  } catch {
    return null;
  }
}

if (
  process.argv[1] &&
  fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url))
) {
  const arguments_ = process.argv.slice(2);
  const bypassCache = [
    '--no-cache',
    '--update-baseline',
    '--migrate-baseline',
    '--check-stale'
  ].some(option => arguments_.includes(option));
  // The fingerprint must describe the implementation about to load, including its dependencies.
  const implementationFingerprint = bypassCache ? null : readImplementationFingerprint();
  const {runContributorContract} = await import('./contributor-contract-rules.mjs');
  runContributorContract({implementationFingerprint, readImplementationFingerprint});
}
