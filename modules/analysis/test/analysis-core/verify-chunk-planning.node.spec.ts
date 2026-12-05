// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  statSync,
  symlinkSync,
  unlinkSync,
  utimesSync,
  writeFileSync
} from 'node:fs';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterEach, expect, it} from 'vitest';
import {
  captureQualificationIdentity,
  listCommandGroupProcesses,
  listTestFiles,
  NODE_TEST_AREAS,
  parseProcessTable,
  planHeadlessChunks,
  planNodeChunks,
  readHeadlessDurations,
  readTreeRSS,
  signalMatchingProcesses
} from '../../../../scripts/verification-policy.mjs';

const directories: string[] = [];

function fixture() {
  const directory = mkdtempSync(join(tmpdir(), 'verify-planning-'));
  directories.push(directory);
  return directory;
}

function write(directory: string, file: string, contents: string) {
  const path = join(directory, file);
  mkdirSync(dirname(path), {recursive: true});
  writeFileSync(path, contents);
}

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

it('checks the recorded start time against a fresh table before each signal', () => {
  const [first, second, unverified] = parseProcessTable(
    '10 1 10 200 Fri Nov 20 09:30:15 2026\n23 10 10 400 Fri Nov 20 09:30:16 2026\n31 10 50'
  );
  expect(second).toEqual({
    pid: 23,
    ppid: 10,
    pgid: 10,
    rss: 400,
    startTime: 'Fri Nov 20 09:30:16 2026'
  });
  let table = [first, second, unverified];
  const signals: [number, string][] = [];
  const targets = [first, second, unverified].map(({pid, startTime}) => ({pid, startTime}));
  const signalled = signalMatchingProcesses(
    targets,
    () => table,
    (pid: number, signal: string) => {
      signals.push([pid, signal]);
      table = [first, {...second, ppid: 1, startTime: 'Fri Nov 20 09:31:00 2026'}, unverified];
    }
  );
  expect(signals).toEqual([[10, 'SIGKILL']]);
  expect(signalled).toEqual([targets[0]]);
});

it('finds original group members after exit and rejects a reused group leader', () => {
  const [leader, member, laterMember] = parseProcessTable(
    '10 1 10 200 Fri Nov 20 09:30:15 2026\n23 1 10 400 Fri Nov 20 09:30:16 2026\n25 1 10 300 Fri Nov 20 09:31:00 2026'
  );
  const exitedAt = Date.parse('2026-11-20T09:30:17Z');
  expect(listCommandGroupProcesses([member, laterMember], leader, exitedAt)).toEqual([
    member,
    laterMember
  ]);
  expect(listCommandGroupProcesses([laterMember], leader, exitedAt)).toEqual([]);
  const reused = {...leader, startTime: 'Fri Nov 20 09:31:00 2026'};
  expect(listCommandGroupProcesses([reused, laterMember], leader, exitedAt)).toEqual([]);
});

it('counts overlapping process trees once and follows the full reparented subtree', () => {
  const records = parseProcessTable(
    [
      '23 1 23 400 Fri Nov 20 09:30:16 2026',
      '31 25 23 200 Fri Nov 20 09:30:18 2026',
      '10 1 10 100 Fri Nov 20 09:30:15 2026',
      '25 23 23 300 Fri Nov 20 09:30:17 2026',
      '20 10 20 500 Fri Nov 20 09:30:15 2026',
      '42 1 42 900 Fri Nov 20 09:30:18 2026'
    ].join('\n')
  );
  const sampled = new Set<number>();
  expect(readTreeRSS(10, sampled, records, [20, 23, 25, 23])).toBe(1500 * 1024);
  expect(sampled).toEqual(new Set([20, 23, 25, 31]));
});

it('packs random inventories within caps and appends sorted slow singles', () => {
  let seed = 20261120;
  function draw(maximum: number) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed % maximum;
  }
  for (let example = 0; example < 50; example++) {
    const files = Array.from({length: draw(95)}, (_, index) => {
      const category = draw(7);
      const nested = draw(3) ? '' : 'nested/';
      return `tests/category-${category}/${nested}file-${index}.spec.ts`;
    }).sort();
    const maximumFiles = 1 + draw(25);
    const maximumSeconds = 1 + draw(50);
    const durations = Object.fromEntries(files.map(file => [file, draw(70)]));
    const slowFiles = new Set(files.filter(() => draw(13) === 0));
    const options = {maximumFiles, maximumSeconds, durations, slowFiles};
    const plan = planHeadlessChunks(files, options);
    const ordinaryFiles = files.filter(file => !slowFiles.has(file));
    const slow = files.filter(file => slowFiles.has(file));
    const plannedFiles = plan.flatMap(chunk => chunk.files);
    expect(plannedFiles).toEqual([...ordinaryFiles, ...slow]);
    expect([...plannedFiles].sort()).toEqual(files);
    expect(new Set(plan.map(chunk => chunk.label)).size).toBe(plan.length);
    expect(planHeadlessChunks(files, options)).toEqual(plan);
    for (const chunk of plan) {
      expect(chunk.files.length).toBeGreaterThan(0);
      expect(chunk.files.length).toBeLessThanOrEqual(maximumFiles);
      expect(chunk.directories).toEqual([...new Set(chunk.files.map(dirname))].sort());
      const seconds = chunk.files.reduce((total, file) => total + durations[file], 0);
      expect(chunk.predictedSeconds).toBe(seconds);
      if (seconds > maximumSeconds || chunk.files.some(file => slowFiles.has(file)))
        expect(chunk.files).toHaveLength(1);
    }
  }
});

it('fills bins across directories and defers slow files without a bin break', () => {
  const files = [
    'first/one.spec.ts',
    'second/one.spec.ts',
    'second/two.spec.ts',
    'third/a.spec.ts',
    'third/b.spec.ts',
    'third/c.spec.ts',
    'third/d.spec.ts',
    'third/e.spec.ts',
    'third/f.spec.ts',
    'third/g.spec.ts'
  ];
  const plan = planHeadlessChunks(files, {
    maximumFiles: 2,
    maximumSeconds: 4,
    slowFiles: new Set([files[6], files[1]]),
    durations: {[files[7]]: 20, [files[8]]: 4, [files[9]]: 0}
  });
  expect(plan.map(chunk => chunk.files)).toEqual([
    [files[0], files[2]],
    files.slice(3, 5),
    files.slice(5, 6),
    files.slice(7, 8),
    files.slice(8),
    [files[1]],
    [files[6]]
  ]);
  expect(plan.map(chunk => chunk.predictedSeconds)).toEqual([2, 2, 1, 20, 4, 1, 1]);
  expect(plan[0]).toMatchObject({
    label: 'packed 1: first .. second (2 files)',
    directories: ['first', 'second']
  });
  expect(plan.slice(-2).map(chunk => chunk.label)).toEqual([
    `slow 1: ${files[1]}`,
    `slow 2: ${files[6]}`
  ]);
});

it('splits on the time cap while packing across directories', () => {
  const files = ['first/a.spec.ts', 'second/a.spec.ts', 'second/b.spec.ts', 'third/a.spec.ts'];
  const plan = planHeadlessChunks(files, {
    maximumSeconds: 5,
    durations: {[files[0]]: 3, [files[1]]: 2, [files[2]]: 3, [files[3]]: 3}
  });
  expect(plan.map(chunk => chunk.files)).toEqual([files.slice(0, 2), [files[2]], [files[3]]]);
});

it('uses one second for invalid or absent durations and keeps zero-length timings', () => {
  const files = ['a.spec.ts', 'b.spec.ts', 'c.spec.ts', 'd.spec.ts', 'e.spec.ts'];
  const [chunk] = planHeadlessChunks(files, {
    durations: {[files[0]]: 0, [files[1]]: -1, [files[2]]: Number.NaN, [files[3]]: '30'}
  });
  expect(chunk.predictedSeconds).toBe(4);
});

it('uses legacy Map.groupBy in directory mode including interleaved parent files', () => {
  const files = ['parent/a.spec.ts', 'parent/nested/b.spec.ts', 'parent/z.spec.ts'];
  // Map.groupBy is not in the test projects' TypeScript lib; group in first-occurrence order by hand.
  const groups = new Map<string, string[]>();
  for (const file of files) groups.set(dirname(file), [...(groups.get(dirname(file)) ?? []), file]);
  const expected = [...groups].map(([label, group]) => ({
    label,
    files: group,
    directories: [label],
    predictedSeconds: group.length
  }));
  expect(planHeadlessChunks(files, {mode: 'directory'})).toEqual(expected);
  expect(planHeadlessChunks(files, {maximumFiles: 1}).flatMap(chunk => chunk.files)).toEqual(files);
});

it.each([
  ['b.spec.ts', 'a.spec.ts'],
  ['a.spec.ts', 'a.spec.ts']
])('rejects unordered or duplicate inventory entries (%s, %s)', (first, second) => {
  expect(() => planHeadlessChunks([first, second])).toThrow('sorted and unique');
  expect(() => planHeadlessChunks([first, second], {mode: 'directory'})).toThrow(
    'sorted and unique'
  );
  expect(() => planNodeChunks([first, second])).toThrow('sorted and unique');
});

it('partitions Node files by lower bounds and skips empty areas', () => {
  const files = [
    'modules/analysis/test/example.node.spec.ts',
    'modules/analysis/test/gpu-spatial-analysis/rectangle-clip/example.node.spec.ts',
    'modules/lenses/test/example.node.spec.js'
  ];
  const plan = planNodeChunks(files);
  expect(plan.map(chunk => chunk.name)).toEqual([
    'analysis-core-dataframe',
    'spatial-analysis-b',
    'lenses'
  ]);
  expect(plan.flatMap(chunk => chunk.files)).toEqual(files);
  expect(plan.map(chunk => chunk.maxWorkers)).toEqual([1, 1, 2]);
  expect(NODE_TEST_AREAS.filter(area => area.maxWorkers === 2).map(area => area.name)).toEqual([
    'lenses'
  ]);
  expect(planNodeChunks([])).toEqual([]);
  expect(
    planNodeChunks(
      ['area/first', 'area/second', 'other/first'],
      [
        {name: 'first area', from: '', maxWorkers: 1},
        {name: 'second area', from: 'area/second', maxWorkers: 2}
      ]
    )
  ).toEqual([
    {name: 'first area', files: ['area/first'], maxWorkers: 1},
    {name: 'second area', files: ['area/second', 'other/first'], maxWorkers: 2}
  ]);
});

it('includes the perception example suites in the ordinary verification plans', () => {
  const root = fileURLToPath(new URL('../../../..', import.meta.url));
  const perceptionDirectory = 'examples/perception/';
  const nodeFiles = [
    'ask-the-scene/test/ask-the-scene.node.spec.ts',
    'camera-rig/live-publication.node.spec.ts',
    'camera-rig/media.node.spec.ts',
    'camera-rig/replay.node.spec.ts',
    'molmo-reference/ap3d-box-adapter.node.spec.ts',
    'molmo-reference/reference-loader.node.spec.ts',
    'shared/weights/perception-weight-cache.node.spec.ts',
    'shared/weights/weight-preflight.node.spec.ts',
    'walkaround/walkaround.node.spec.ts'
  ].map(file => perceptionDirectory + file);
  const headlessFiles = [
    'ask-the-scene/test/ask-the-scene.spec.ts',
    'ask-the-scene/test/startup.spec.ts',
    'camera-rig/replay.spec.ts',
    'molmo-reference/ap3d-box-adapter.spec.ts',
    'molmo-reference/ap3d-composition.spec.ts',
    'molmo-reference/reference-loader.spec.ts',
    'shared/weights/perception-weight-cache.spec.ts',
    'walkaround/walkaround.spec.ts'
  ].map(file => perceptionDirectory + file);

  const [perceptionChunk] = planNodeChunks(listTestFiles(root, 'node', {}));
  expect(perceptionChunk).toMatchObject({
    name: 'perception-examples',
    files: expect.arrayContaining(nodeFiles),
    maxWorkers: 1
  });
  expect(perceptionChunk.files.every(file => file.startsWith(perceptionDirectory))).toBe(true);
  const headlessPlan = planHeadlessChunks(listTestFiles(root, 'headless', {}));
  expect(headlessPlan.flatMap(chunk => chunk.files)).toEqual(expect.arrayContaining(headlessFiles));
});

it.each([
  [{from: 'a'}],
  [{}, {from: ''}],
  [{}, {from: 'b'}, {from: 'a'}],
  [{name: 'same'}, {name: 'same'}],
  [{maxWorkers: 0}],
  [{maxWorkers: 3}],
  [{maxWorkers: 1.5}]
])('rejects an invalid Node area table (%j)', (...areas) => {
  const table = areas.map((area, index) => ({...NODE_TEST_AREAS[index], ...area}));
  expect(() => planNodeChunks([], table)).toThrow(/Node test area/);
});

it('reads suite durations from available reports and ignores invalid receipts, reports, and entries', () => {
  const directory = fixture();
  const latest = '.typecheck/verify/latest.json';
  expect(readHeadlessDurations(directory)).toEqual({});
  write(directory, latest, 'broken');
  expect(readHeadlessDurations(directory)).toEqual({});
  const valid = '.typecheck/verify/valid.json';
  const invalid = '.typecheck/verify/invalid.json';
  const outside = join(fixture(), 'outside-report.json');
  const sibling = '.typecheck/verify-copy/outside-report.json';
  const link = '.typecheck/verify/outside-link.json';
  const outsideReport = JSON.stringify({
    testResults: [{name: 'modules/imported-from-outside.spec.ts', startTime: 0, endTime: 1000}]
  });
  writeFileSync(outside, outsideReport);
  write(directory, sibling, outsideReport);
  mkdirSync(join(directory, '.typecheck/verify'), {recursive: true});
  symlinkSync(outside, join(directory, link));
  write(
    directory,
    latest,
    JSON.stringify({
      inventories: {
        headless: {
          reports: [
            {file: join(directory, valid)},
            {file: invalid},
            {file: outside},
            {file: sibling},
            {file: link},
            {file: '.typecheck/verify/missing.json'},
            null
          ]
        }
      }
    })
  );
  write(
    directory,
    valid,
    JSON.stringify({
      testResults: [
        {name: join(directory, 'modules/a.spec.ts'), startTime: 1000, endTime: 3500},
        {name: 'modules/b.spec.ts', startTime: 44, endTime: 44},
        {name: 'modules/reversed.spec.ts', startTime: 100, endTime: 10},
        {name: 'modules/missing-time.spec.ts', startTime: 100},
        {name: '../outside.spec.ts', startTime: 0, endTime: 1000}
      ]
    })
  );
  write(directory, invalid, 'broken');
  expect(readHeadlessDurations(directory)).toEqual({
    'modules/a.spec.ts': 2.5,
    'modules/b.spec.ts': 0
  });
});

it('binds sorted headless slow paths and identifies an invalid manifest shape', () => {
  const directory = fixture();
  const hash = (files: string[]) =>
    createHash('sha256').update(JSON.stringify(files)).digest('hex');
  expect(captureQualificationIdentity(directory).slowHeadlessFilesSha256).toBe(hash([]));
  const file = 'test/test-tiers.json';
  const slow = ['modules/z.spec.ts', 'modules/a.spec.ts'].map(file => ({
    file,
    project: 'headless',
    seconds: 12,
    reason: 'fixture'
  }));
  const manifest = {
    schemaVersion: 1,
    slowThresholdSeconds: 8,
    leaveThresholdSeconds: 5,
    slow: [
      ...slow,
      {file: 'modules/only.node.spec.ts', project: 'node', seconds: 12, reason: 'fixture'}
    ]
  };
  write(directory, file, JSON.stringify(manifest));
  expect(captureQualificationIdentity(directory).slowHeadlessFilesSha256).toBe(
    hash(['modules/a.spec.ts', 'modules/z.spec.ts'])
  );
  write(directory, file, JSON.stringify({...manifest, slow: [...manifest.slow, slow[0]]}));
  expect(captureQualificationIdentity(directory).slowHeadlessFilesSha256).toBe('invalid');
  write(directory, file, '{');
  expect(captureQualificationIdentity(directory).slowHeadlessFilesSha256).toBe('invalid');
});

it('matches the exact identity with its memo and detects edits with a restored mtime', () => {
  const directory = fixture();
  const path = join(directory, 'input.ts');
  const originalTime = new Date('2026-11-01T00:00:00Z');
  writeFileSync(path, 'before');
  utimesSync(path, originalTime, originalTime);
  const originalStat = statSync(path, {bigint: true});
  const memo = new Map();
  const before = captureQualificationIdentity(directory, {mode: 'exact', memo});
  expect(captureQualificationIdentity(directory, {mode: 'memo', memo})).toEqual(before);
  writeFileSync(path, 'edited');
  utimesSync(path, originalTime, originalTime);
  const editedStat = statSync(path, {bigint: true});
  expect(editedStat.mtimeNs).toBe(originalStat.mtimeNs);
  expect(editedStat.size).toBe(originalStat.size);
  expect(editedStat.ctimeNs).not.toBe(originalStat.ctimeNs);
  const after = captureQualificationIdentity(directory, {mode: 'memo', memo});
  expect(after.identitySha256).not.toBe(before.identitySha256);
  expect(captureQualificationIdentity(directory)).toEqual(after);
});

it('reads bytes in exact mode even when a current stat key has a stale memo digest', () => {
  const directory = fixture();
  const file = 'input.ts';
  const memo = new Map<string, {statKey: string; byteLength: number; sha256: string}>();
  write(directory, file, 'before');
  const before = captureQualificationIdentity(directory, {memo});
  const staleDigest = memo.get(file)!;
  write(directory, file, 'edited');
  const current = captureQualificationIdentity(directory, {memo});
  expect(current.identitySha256).not.toBe(before.identitySha256);
  memo.set(file, {...staleDigest, statKey: memo.get(file)!.statKey});
  expect(captureQualificationIdentity(directory, {mode: 'memo', memo})).toEqual(before);
  expect(captureQualificationIdentity(directory)).toEqual(current);
  expect(captureQualificationIdentity(directory, {mode: 'exact', memo})).toEqual(current);
  expect(() => captureQualificationIdentity(directory, {mode: 'memo', memo: undefined})).toThrow(
    'Memo identity mode requires a memo Map'
  );
});

it.each([
  'other',
  'first'
])('detects retargeted symlinks with target bytes %s in both modes', contents => {
  const directory = fixture();
  const targets = fixture();
  const firstTarget = join(targets, 'first');
  const secondTarget = join(targets, 'second');
  const symlink = join(directory, 'input.ts');
  writeFileSync(firstTarget, 'first');
  writeFileSync(secondTarget, contents);
  symlinkSync(firstTarget, symlink);
  const memo = new Map();
  const before = captureQualificationIdentity(directory, {memo});
  unlinkSync(symlink);
  symlinkSync(secondTarget, symlink);
  const after = captureQualificationIdentity(directory, {mode: 'memo', memo});
  expect(after.identitySha256).not.toBe(before.identitySha256);
  expect(after).toEqual(captureQualificationIdentity(directory));
});

it('binds eligible inventory to the qualification environment independently of file bytes', () => {
  const directory = fixture();
  write(
    directory,
    'modules/analysis/test/gpu-spatial-analysis/delaunay-tessellation/ab/delaunay-ab.spec.ts',
    ''
  );
  const excluded = captureQualificationIdentity(directory, {environment: {}});
  const included = captureQualificationIdentity(directory, {environment: {A5_AB: '1'}});
  expect(included.contentSha256).toBe(excluded.contentSha256);
  expect(included.testInventorySha256).not.toBe(excluded.testInventorySha256);
  expect(included.identitySha256).not.toBe(excluded.identitySha256);
});
