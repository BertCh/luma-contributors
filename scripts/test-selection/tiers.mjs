// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {listTestFiles, readNodeDurations} from '../verification-policy.mjs';

export const TEST_TIERS_FILE = 'test/test-tiers.json';
const PROJECTS = ['node', 'headless'];
const SPEC_FILE = /^modules\/.+\.spec\.(?:ts|js)$/;

/** Validate the slow-tier manifest shape; the guard spec checks file existence and membership. */
export function validateTestTiers(manifest) {
  const problems = [];
  if (!manifest || typeof manifest !== 'object') return ['manifest must be an object'];
  if (manifest.schemaVersion !== 1) problems.push('schemaVersion must be 1');
  for (const name of ['slowThresholdSeconds', 'leaveThresholdSeconds']) {
    if (!Number.isFinite(manifest[name]) || manifest[name] <= 0)
      problems.push(`${name} must be a positive number`);
  }
  if (manifest.leaveThresholdSeconds > manifest.slowThresholdSeconds)
    problems.push('leaveThresholdSeconds must not exceed slowThresholdSeconds');
  if (!Array.isArray(manifest.slow)) return [...problems, 'slow must be an array'];
  const seen = new Set();
  manifest.slow.forEach((entry, index) => {
    const label = `slow[${index}]`;
    if (!entry || typeof entry !== 'object') {
      problems.push(`${label} must be an object`);
      return;
    }
    if (typeof entry.file !== 'string' || !SPEC_FILE.test(entry.file))
      problems.push(`${label}.file must be a modules/**/*.spec.ts path`);
    if (!PROJECTS.includes(entry.project))
      problems.push(`${label}.project must be one of ${PROJECTS.join(', ')}`);
    if (!Number.isFinite(entry.seconds) || entry.seconds <= 0)
      problems.push(`${label}.seconds must be a positive number`);
    // Two-run removal rule: a retained entry measured at or below leaveThresholdSeconds records
    // belowLeaveRuns: 1; a second consecutive such run means the entry must be removed.
    // "Below" means at or under leaveThresholdSeconds (exactly 5 s counts as below).
    // A missing Node measurement breaks the streak without changing the last measured seconds.
    if (entry.belowLeaveRuns !== undefined && ![0, 1].includes(entry.belowLeaveRuns))
      problems.push(
        `${label}.belowLeaveRuns must be 0 or 1; after two consecutive runs at or below leaveThresholdSeconds, remove the entry`
      );
    else if (
      Number.isFinite(entry.seconds) &&
      Number.isFinite(manifest.leaveThresholdSeconds) &&
      entry.seconds <= manifest.leaveThresholdSeconds &&
      entry.belowLeaveRuns !== 1 &&
      !(entry.project === 'node' && entry.belowLeaveRuns === 0)
    )
      problems.push(
        `${label} measured ${entry.seconds} s (at or below leaveThresholdSeconds): record belowLeaveRuns: 1 for the first such run, or remove the entry after the second`
      );
    if (
      entry.belowLeaveRuns === 1 &&
      Number.isFinite(entry.seconds) &&
      entry.seconds > manifest.leaveThresholdSeconds
    )
      problems.push(
        `${label}.belowLeaveRuns is 1 but ${entry.seconds} s exceeds leaveThresholdSeconds; reset it to 0 or remove it`
      );
    if (typeof entry.reason !== 'string' || !entry.reason.trim())
      problems.push(`${label}.reason must be a nonempty string`);
    if (seen.has(entry.file)) problems.push(`${label}.file is a duplicate: ${entry.file}`);
    seen.add(entry.file);
  });
  return problems;
}

/** Read test/test-tiers.json; an absent file is an empty manifest, a malformed one throws. */
export function readTestTiers(root) {
  const path = join(root, TEST_TIERS_FILE);
  if (!existsSync(path))
    return {schemaVersion: 1, slowThresholdSeconds: 8, leaveThresholdSeconds: 5, slow: []};
  const manifest = JSON.parse(readFileSync(path, 'utf8'));
  const problems = validateTestTiers(manifest);
  if (problems.length)
    throw new Error(`${TEST_TIERS_FILE} is invalid:\n- ${problems.join('\n- ')}`);
  return manifest;
}

/** Repository-relative slow spec paths for one Vitest project. */
export function getSlowFiles(root, project) {
  if (!PROJECTS.includes(project))
    throw new Error(`getSlowFiles project must be one of ${PROJECTS.join(', ')}: ${project}`);
  return new Set(
    readTestTiers(root)
      .slow.filter(entry => entry.project === project)
      .map(entry => entry.file)
  );
}

/**
 * Suggest Node slow-tier changes using receipts in chronological order after the
 * manifest's measurements. Count each full run once. A full run without a positive
 * measurement breaks the file's leave streak. Suggestions are advisory and never write the manifest.
 */
export function suggestNodeSlowSpecs(root, receipts, manifest = readTestTiers(root)) {
  const initiallySlow = new Map(manifest.slow.map(entry => [entry.file, entry]));
  const classifications = new Map(
    manifest.slow
      .filter(entry => entry.project === 'node')
      .map(({file, belowLeaveRuns = 0, seconds}) => [
        file,
        {slow: true, belowLeaveRuns, seconds, updated: false}
      ])
  );
  const seenRuns = new Set();
  for (const receipt of receipts) {
    if (receipt?.qualification !== 'full' || !receipt.id || seenRuns.has(receipt.id)) continue;
    seenRuns.add(receipt.id);
    const durations = readNodeDurations(root, receipt);
    for (const [file, classification] of classifications) {
      if (classification.belowLeaveRuns === 1 && (durations[file] ?? 0) === 0) {
        classification.belowLeaveRuns = 0;
        classification.updated = true;
      }
    }
    for (const [file, seconds] of Object.entries(durations)) {
      if (seconds <= 0 || !SPEC_FILE.test(file) || initiallySlow.get(file)?.project === 'headless')
        continue;
      const previous = classifications.get(file);
      const belowLeaveThreshold = seconds <= manifest.leaveThresholdSeconds;
      const slow = previous?.slow
        ? !belowLeaveThreshold || previous.belowLeaveRuns === 0
        : seconds > manifest.slowThresholdSeconds;
      if (slow || previous?.slow)
        classifications.set(file, {
          slow,
          seconds,
          belowLeaveRuns: slow && belowLeaveThreshold ? 1 : 0,
          updated: true
        });
    }
  }
  const ordinaryNodeFiles = new Set(listTestFiles(root, 'node', {}));
  return [...classifications]
    .filter(
      ([file, classification]) =>
        classification.updated &&
        (classification.slow ? ordinaryNodeFiles.has(file) : initiallySlow.has(file))
    )
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([file, {slow, seconds, belowLeaveRuns}]) => ({
      file,
      seconds,
      belowLeaveRuns,
      action: slow ? (initiallySlow.has(file) ? 'retain' : 'enter') : 'leave'
    }));
}
