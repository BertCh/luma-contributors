// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash, randomUUID} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import typeScript from 'typescript';

const CACHE_DIRECTORY = '.typecheck/contributor-contract';
const CACHE_VERSION = 1;
const hash = contents => createHash('sha256').update(contents).digest('hex');

function readEntries(cachePath, context) {
  try {
    const record = JSON.parse(fs.readFileSync(cachePath, 'utf8'));
    if (record.context === context && record.checksum === hash(JSON.stringify(record.entries))) {
      return new Map(Object.entries(record.entries));
    }
  } catch {
    // Developer caches are optional. Unreadable or corrupt records are misses.
  }
  return new Map();
}

export function openContributorContractCache({
  sourceHashes,
  sourceTrees,
  resolveModule,
  manifestBytes,
  baselineBytes,
  selectedRule,
  implementationFingerprint,
  readImplementationFingerprint
}) {
  const selection = selectedRule ? `rule-${selectedRule}` : 'all';
  const cachePath = path.join(CACHE_DIRECTORY, `v${CACHE_VERSION}-${selection}.json`);
  const context = hash(
    JSON.stringify({
      node: process.version,
      platform: process.platform,
      implementation: implementationFingerprint,
      manifest: hash(manifestBytes),
      baseline: baselineBytes === null ? null : hash(baselineBytes),
      selectedRule,
      // A new or removed candidate can change the result of an import even when the previous
      // target's bytes are unchanged. Include the entire resolver inventory by path.
      inventory: [...sourceHashes.keys()].sort()
    })
  );

  const entries = readEntries(cachePath, context);
  const dependencies = new Map();
  let dirty = false;
  const getModuleDependencies = file => {
    if (!dependencies.has(file)) {
      const targets = new Set();
      // Export resolution can consult every top-level import or re-export along a barrel chain,
      // including branches where it fails to find the requested name.
      for (const statement of sourceTrees.get(file).statements) {
        if (
          !typeScript.isImportDeclaration(statement) &&
          !typeScript.isExportDeclaration(statement)
        )
          continue;
        const specifier = statement.moduleSpecifier?.text;
        const target = specifier && resolveModule(file, specifier);
        if (target) targets.add(target);
      }
      dependencies.set(file, targets);
    }
    return dependencies.get(file);
  };
  const getFileFingerprint = (file, observedSources) => {
    const visited = new Set([file, ...observedSources]);
    for (const dependency of visited) {
      for (const target of getModuleDependencies(dependency)) visited.add(target);
    }
    return hash(
      JSON.stringify([...visited].sort().map(source => [source, sourceHashes.get(source)]))
    );
  };
  return {
    getFindings(file) {
      const entry = entries.get(file);
      if (
        Array.isArray(entry?.observedSources) &&
        entry.observedSources.every(source => sourceHashes.has(source)) &&
        Array.isArray(entry.findings) &&
        entry.fingerprint === getFileFingerprint(file, entry.observedSources)
      ) {
        return entry.findings;
      }
      return null;
    },
    recordFindings(file, observedSources, findings) {
      const sources = [...observedSources].sort();
      entries.set(file, {
        observedSources: sources,
        fingerprint: getFileFingerprint(file, sources),
        findings
      });
      dirty = true;
    },
    publish() {
      if (!dirty) return;
      const temporaryPath = `${cachePath}.${randomUUID()}.tmp`;
      try {
        fs.mkdirSync(CACHE_DIRECTORY, {recursive: true});
        const recordedEntries = Object.fromEntries(entries);
        const checksum = hash(JSON.stringify(recordedEntries));
        fs.writeFileSync(
          temporaryPath,
          JSON.stringify({context, checksum, entries: recordedEntries}),
          {flag: 'wx'}
        );
        // Only publish findings under the implementation that was fingerprinted before loading.
        if (readImplementationFingerprint() === implementationFingerprint) {
          fs.renameSync(temporaryPath, cachePath);
        } else {
          fs.rmSync(temporaryPath, {force: true});
        }
      } catch {
        // A failed cache write cannot change the checker result.
        try {
          fs.rmSync(temporaryPath, {force: true});
        } catch {
          // The temporary file is never read by the checker.
        }
      }
    }
  };
}
