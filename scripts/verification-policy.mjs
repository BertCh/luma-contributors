// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {execFileSync, spawnSync} from 'node:child_process';
import {
  existsSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  realpathSync,
  lstatSync,
  statSync
} from 'node:fs';
import {dirname, isAbsolute, join, relative, resolve, sep} from 'node:path';
import {isDeepStrictEqual} from 'node:util';

export function parseProcessTable(output) {
  return output
    .trim()
    .split('\n')
    .filter(line => line.trim())
    .map(line => {
      const fields = line.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+(\d+)(?:\s+(.+))?$/);
      if (fields) {
        const [, pid, ppid, pgid, rss, startTime] = fields;
        return {
          pid: Number(pid),
          ppid: Number(ppid),
          pgid: Number(pgid),
          rss: Number(rss),
          startTime: startTime ?? null
        };
      }
      // Older RSS-only stand-ins have no process identity and can never supply a signal target.
      const rssOnly = line.trim().match(/^(\d+)\s+(\d+)\s+(\d+)$/);
      if (!rssOnly) throw new Error('Unexpected ps process table row');
      const [, pid, ppid, rss] = rssOnly;
      return {pid: Number(pid), ppid: Number(ppid), pgid: null, rss: Number(rss), startTime: null};
    });
}

export function readProcessTable() {
  const snapshot = spawnSync('ps', ['-axo', 'pid=,ppid=,pgid=,rss=,lstart='], {
    encoding: 'utf8',
    env: {...process.env, LC_ALL: 'C', TZ: 'UTC'}
  });
  if (snapshot.error) throw snapshot.error;
  if (snapshot.status !== 0) throw new Error(`ps failed: ${snapshot.stderr.trim()}`);
  return parseProcessTable(snapshot.stdout).filter(({pid}) => pid !== snapshot.pid);
}

export function listProcessTrees(rootProcessIds, records) {
  const children = new Map();
  for (const {pid, ppid} of records) {
    if (pid <= 0) continue;
    if (!children.has(ppid)) children.set(ppid, []);
    children.get(ppid).push(pid);
  }
  const selected = new Set(rootProcessIds);
  // Set iteration visits newly added entries, so each live subtree is walked to completion.
  for (const parent of selected)
    for (const child of children.get(parent) ?? []) selected.add(child);
  return records.filter(({pid}) => selected.has(pid));
}

export function listDescendantProcesses(processId, records = readProcessTable()) {
  return listProcessTrees([processId], records).filter(({pid}) => pid !== processId);
}

export function listDescendantProcessIds(processId) {
  return listDescendantProcesses(processId).map(({pid}) => pid);
}

/** Sample resident bytes for the process trees, counting shared members once. */
export function readTreeRSS(
  processId,
  observedDescendants,
  records = readProcessTable(),
  additionalRoots = []
) {
  const processes = listProcessTrees([processId, ...additionalRoots], records);
  if (observedDescendants) {
    for (const {pid} of processes) if (pid !== processId) observedDescendants.add(pid);
  }
  return processes.reduce((total, {rss}) => total + rss, 0) * 1024;
}

export function matchProcessIdentities(targets, records) {
  const starts = new Map(records.map(({pid, startTime}) => [pid, startTime]));
  return targets.filter(
    ({pid, startTime}) => pid > 0 && startTime && starts.get(pid) === startTime
  );
}

export function signalMatchingProcesses(targets, readTable, signal) {
  const signalled = [];
  for (const target of targets) {
    if (
      matchProcessIdentities([target], readTable()).length &&
      signal(target.pid, 'SIGKILL') !== false
    )
      signalled.push(target);
  }
  return signalled;
}

export function listCommandGroupProcesses(records, leader, exitedAt) {
  if (!leader?.startTime) return [];
  const currentLeader = records.find(({pid}) => pid === leader.pid);
  if (currentLeader) {
    if (currentLeader.startTime !== leader.startTime || currentLeader.pgid !== leader.pid)
      return [];
    return records.filter(({pgid}) => pgid === leader.pid);
  }
  if (exitedAt === undefined) return [];
  const leaderStart = Date.parse(`${leader.startTime} GMT`);
  const members = records.filter(({pgid}) => pgid === leader.pid);
  // A member born during this command establishes group continuity after the leader exits.
  // A reused group cannot contain such a member at ps's one-second precision.
  const originalGroup = members.some(({startTime}) => {
    if (!startTime) return false;
    const startedAt = Date.parse(`${startTime} GMT`);
    return startedAt >= leaderStart && startedAt <= exitedAt;
  });
  return originalGroup ? members : [];
}

export const REACT_SPATIAL_ANALYSIS_EXAMPLE = 'examples/deck/react-spatial-analysis';
const NODE_SPEC_PATTERN = /\.node\.spec\.[jt]sx?$/;
export const isReactSpatialAnalysisNodeSpec = file =>
  file.startsWith(`${REACT_SPATIAL_ANALYSIS_EXAMPLE}/src/`) && NODE_SPEC_PATTERN.test(file);
export const NODE_TEST_PATTERNS = [
  'modules/**/*.node.spec.{ts,tsx,js,jsx}',
  'examples/perception/**/*.node.spec.{ts,tsx,js,jsx}',
  `${REACT_SPATIAL_ANALYSIS_EXAMPLE}/src/**/*.node.spec.{ts,tsx,js,jsx}`
];
export const BROWSER_TEST_PATTERNS = [
  'modules/**/*.spec.{ts,tsx,js,jsx}',
  'examples/perception/**/*.spec.{ts,tsx,js,jsx}'
];
export const BENCHMARK_PATTERNS = [
  'modules/**/*-bench.spec.{ts,tsx,js,jsx}',
  'modules/**/*-benchmark.spec.{ts,tsx,js,jsx}',
  'examples/perception/**/*-bench.spec.{ts,tsx,js,jsx}',
  'examples/perception/**/*-benchmark.spec.{ts,tsx,js,jsx}'
];
export const isBenchmark = file => /-(?:bench|benchmark)\.spec\.[jt]sx?$/.test(file);

const OPT_IN_TEST_JOBS = [
  {
    file: 'modules/analysis/test/gpu-spatial-analysis/delaunay-tessellation/ab/delaunay-ab.spec.ts',
    flag: 'A5_AB',
    value: '1'
  },
  {
    file: 'modules/analysis/test/gpu-spatial-analysis/polygon-overlay/ab/overlay-ab.spec.ts',
    flag: 'A5_AB',
    value: '1'
  },
  {
    file: 'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/vecchia-float32-gpu-study.spec.ts',
    flag: 'VITE_VECCHIA_FLOAT32_STUDY'
  },
  {
    file: 'modules/lenses/test/computation-lenses/capture-records.spec.ts',
    flag: 'VITE_CAPTURE_LENS_RECORDS',
    value: '1'
  },
  {
    file: 'modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm-checkpoint.spec.ts',
    flag: 'VITE_SMOLVLM_WEIGHTS'
  },
  {
    file: 'modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm-checkpoint.node.spec.ts',
    flag: 'VITE_SMOLVLM_WEIGHTS'
  },
  {
    file: 'modules/analysis/test/gpu-raster/florence2/gpu-florence2-generation.spec.ts',
    flag: 'VITE_FLORENCE2_WEIGHTS'
  },
  {
    file: 'modules/analysis/test/gpu-raster/florence2/gpu-florence2-checkpoint.spec.ts',
    flag: 'VITE_FLORENCE2_WEIGHTS'
  },
  {
    file: 'modules/analysis/test/gpu-raster/florence2/gpu-florence2-checkpoint.node.spec.ts',
    flag: 'VITE_FLORENCE2_WEIGHTS'
  }
];

/** Eligibility mirrors each job's explicit entry gate; ordinary correctness files never opt out. */
export function getOptInTestExclusions(environment = process.env) {
  return OPT_IN_TEST_JOBS.filter(job =>
    job.value ? environment[job.flag] !== job.value : !environment[job.flag]
  ).map(job => job.file);
}

export function getOptInBrowserDefines(environment = process.env) {
  return {'import.meta.env.LUMA_A5_AB': JSON.stringify(environment.A5_AB ?? '')};
}

function readNodeHeapOptions(callerOptions) {
  const tokens = [];
  let token = '';
  let quoted = false;
  for (let index = 0; index < callerOptions.length; index++) {
    const character = callerOptions[index];
    if (character === '"') quoted = !quoted;
    else if (character === '\\' && quoted && index + 1 < callerOptions.length)
      token += callerOptions[++index];
    else if (/\s/.test(character) && !quoted) {
      if (token) tokens.push(token);
      token = '';
    } else token += character;
  }
  if (token) tokens.push(token);
  const heapOptions = [];
  for (let index = 0; index < tokens.length; index++) {
    const separator = tokens[index].indexOf('=');
    const rawName = separator < 0 ? tokens[index] : tokens[index].slice(0, separator);
    const inlineValue = separator < 0 ? undefined : tokens[index].slice(separator + 1);
    const name = rawName.replaceAll('_', '-');
    if (!['--max-old-space-size', '--max-old-space-size-percentage'].includes(name)) continue;
    const value = Number(inlineValue ?? tokens[index + 1]);
    heapOptions.push({name, value});
  }
  return heapOptions;
}

/** Preserve Node's original option text; normalize only for heap-policy decisions. */
export function resolveNodeHeapOptions(callerOptions = '', maximumHeapMegabytes) {
  const heapOptions = readNodeHeapOptions(callerOptions);
  // Callers list NODE_OPTIONS before command-line options and Node applies the last heap option,
  // so only the effective limit meets the ceiling. A lower command-line limit overrides a larger
  // environment value. Percentage and malformed limits are refused wherever they appear.
  const effectiveHeapOption = heapOptions.at(-1);
  for (const heapOption of heapOptions) {
    const {name, value} = heapOption;
    if (
      maximumHeapMegabytes !== undefined &&
      (name.endsWith('-percentage') ||
        !Number.isSafeInteger(value) ||
        value < 1 ||
        (heapOption === effectiveHeapOption && value > maximumHeapMegabytes))
    ) {
      throw new Error(
        `verify allows a V8 heap of at most ${maximumHeapMegabytes} MiB; use an absolute heap limit in NODE_OPTIONS`
      );
    }
  }
  return heapOptions.length ? callerOptions : `${callerOptions} --max-old-space-size=8192`.trim();
}

/** Keep only a validated numeric heap argument when isolating a worker from loader options. */
export function getIsolatedNodeHeapArguments(callerOptions = '') {
  const validatedOptions = resolveNodeHeapOptions(callerOptions, 8192);
  const heap = readNodeHeapOptions(validatedOptions).at(-1);
  return [`--max-old-space-size=${heap.value}`];
}

/** Forward the effective wrapper heap, retaining environment options and CLI heap precedence. */
export function getChildNodeOptions(
  environmentOptions = process.env.NODE_OPTIONS ?? '',
  executableArguments = process.execArgv
) {
  const callerOptions = [
    environmentOptions,
    ...executableArguments.map(argument => JSON.stringify(argument))
  ].join(' ');
  return [environmentOptions, ...getIsolatedNodeHeapArguments(callerOptions)]
    .filter(Boolean)
    .join(' ');
}

/** Same exclusions as vitest.config.ts, without starting Vite or a browser. */
export function listTestFiles(rootDirectory, kind = 'headless', environment = process.env) {
  const exclusionFile = join(rootDirectory, 'test/spec-exclusions.json');
  const excluded = [
    ...getOptInTestExclusions(environment),
    ...(environment.LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS === 'true' || !existsSync(exclusionFile)
      ? []
      : Object.keys(JSON.parse(readFileSync(exclusionFile, 'utf8')).excludedFromRuns ?? {}))
  ];
  function visit(directory) {
    if (!existsSync(join(rootDirectory, directory))) return [];
    return readdirSync(join(rootDirectory, directory), {withFileTypes: true}).flatMap(entry => {
      const path = `${directory}/${entry.name}`;
      if (['node_modules', 'dist', '.git'].includes(entry.name)) return [];
      if (entry.isDirectory()) return visit(path);
      if (!/\.spec\.[jt]sx?$/.test(path) || path.includes('.disabled.') || excluded.includes(path))
        return [];
      if (kind === 'benchmarks') return isBenchmark(path) ? [path] : [];
      const isNodeSpec = NODE_SPEC_PATTERN.test(path);
      if (kind === 'node') return isNodeSpec ? [path] : [];
      return !isNodeSpec && !isBenchmark(path) ? [path] : [];
    });
  }
  return [
    ...visit('modules'),
    ...visit('examples/perception'),
    ...(kind === 'node' ? visit(`${REACT_SPATIAL_ANALYSIS_EXAMPLE}/src`) : [])
  ].sort();
}

// Bound renderer memory across files sharing a Chromium page.
const MAXIMUM_HEADLESS_CHUNK_FILES = 16;

// Use 2 only where the measured single-worker peak is under about 4 GiB. Source: r19 final
// area runs 2026-11-20: GSA 4.6, raster + network 5.8, analysis rest 4.8, lenses 3.7 GiB.
export const NODE_TEST_AREAS = [
  {name: 'perception-examples', from: '', maxWorkers: 1},
  {name: 'analysis-core-dataframe', from: 'modules/', maxWorkers: 1},
  {name: 'analysis-network-raster', from: 'modules/analysis/test/gpu-network/', maxWorkers: 1},
  {name: 'spatial-analysis-a', from: 'modules/analysis/test/gpu-spatial-analysis/', maxWorkers: 1},
  {
    name: 'spatial-analysis-b',
    from: 'modules/analysis/test/gpu-spatial-analysis/rectangle-clip/',
    maxWorkers: 1
  },
  {name: 'analysis-terrain-utils', from: 'modules/analysis/test/gpu-terrain/', maxWorkers: 1},
  {name: 'lenses', from: 'modules/lenses/', maxWorkers: 2},
  {
    name: 'react',
    from: 'modules/react/',
    additionalRoot: `${REACT_SPATIAL_ANALYSIS_EXAMPLE}/`,
    maxWorkers: 1
  }
];

function validateSortedFiles(files) {
  for (const [index, file] of files.entries()) {
    if (typeof file !== 'string' || (index > 0 && file <= files[index - 1]))
      throw new Error('Test files must be sorted and unique');
  }
}

/**
 * Partition the sorted Node inventory by source range and any additional root in an area.
 * @param {string[]} files
 * @returns {{name: string, files: string[], maxWorkers: number}[]}
 */
export function planNodeChunks(files, areas = NODE_TEST_AREAS) {
  validateSortedFiles(files);
  if (areas[0]?.from !== '') throw new Error('The first Node test area must start at ""');
  const names = new Set();
  for (const [index, area] of areas.entries()) {
    if (
      typeof area?.name !== 'string' ||
      !area.name ||
      names.has(area.name) ||
      typeof area.from !== 'string' ||
      (index > 0 && area.from <= areas[index - 1].from) ||
      !Number.isInteger(area.maxWorkers) ||
      area.maxWorkers < 1 ||
      area.maxWorkers > 2
    )
      throw new Error('Invalid Node test area table');
    names.add(area.name);
  }
  const filesByArea = areas.map(() => []);
  for (const file of files) {
    const additionalArea = areas.findIndex(
      ({additionalRoot}) => additionalRoot && file.startsWith(additionalRoot)
    );
    const area =
      additionalArea >= 0 ? additionalArea : areas.findLastIndex(({from}) => file >= from);
    filesByArea[area].push(file);
  }
  return areas.flatMap(({name, maxWorkers}, index) =>
    filesByArea[index].length ? [{name, files: filesByArea[index], maxWorkers}] : []
  );
}

function getHeadlessChunkDirectories(files) {
  return [...new Set(files.map(file => dirname(file)))].sort();
}

/**
 * Pack files in order across directories, then append isolated slow files.
 * Directory mode retains the legacy one-command-per-directory grouping.
 * @param {string[]} files
 * @param {{mode?: 'packed' | 'directory', maximumFiles?: number, maximumSeconds?: number,
 *          durations?: Record<string, unknown>, slowFiles?: ReadonlySet<string>}} [options]
 * @returns {{label: string, files: string[], directories: string[], predictedSeconds: number}[]}
 */
export function planHeadlessChunks(
  files,
  {
    mode = 'packed',
    maximumFiles = MAXIMUM_HEADLESS_CHUNK_FILES,
    maximumSeconds = 120,
    durations = {},
    slowFiles = new Set()
  } = {}
) {
  validateSortedFiles(files);
  function predictSeconds(file) {
    const seconds = durations[file];
    return Number.isFinite(seconds) && seconds >= 0 ? seconds : 1;
  }
  if (mode === 'directory')
    return Array.from(
      Map.groupBy(files, file => dirname(file)),
      ([label, group]) => ({
        label,
        files: group,
        directories: [label],
        predictedSeconds: group.reduce((seconds, file) => seconds + predictSeconds(file), 0)
      })
    );
  if (mode !== 'packed') throw new Error(`Unknown headless chunking mode: ${mode}`);
  if (
    !Number.isSafeInteger(maximumFiles) ||
    maximumFiles < 1 ||
    !Number.isFinite(maximumSeconds) ||
    maximumSeconds <= 0
  )
    throw new Error('Headless chunk caps must be positive');

  const chunks = [];
  const slowChunks = [];
  let chunk = [];
  let predictedSeconds = 0;
  function closeChunk() {
    if (!chunk.length) return;
    const directories = getHeadlessChunkDirectories(chunk);
    const firstDirectory = dirname(chunk[0]);
    const location =
      directories.length === 1 ? firstDirectory : `${firstDirectory} .. ${dirname(chunk.at(-1))}`;
    const label = `packed ${chunks.length + 1}: ${location} (${chunk.length} files)`;
    chunks.push({label, files: chunk, directories, predictedSeconds});
    chunk = [];
    predictedSeconds = 0;
  }
  for (const file of files) {
    const seconds = predictSeconds(file);
    if (slowFiles.has(file)) {
      slowChunks.push({
        label: `slow ${slowChunks.length + 1}: ${file}`,
        files: [file],
        directories: [dirname(file)],
        predictedSeconds: seconds
      });
      continue;
    }
    if (chunk.length === maximumFiles || predictedSeconds + seconds > maximumSeconds) closeChunk();
    chunk.push(file);
    predictedSeconds += seconds;
  }
  closeChunk();
  return chunks.concat(slowChunks);
}

function readOptionalJson(file) {
  try {
    return JSON.parse(readFileSync(file, 'utf8'));
  } catch {
    return null;
  }
}

export function readLatestVerificationReceipt(rootDirectory) {
  return readOptionalJson(join(rootDirectory, '.typecheck/verify/latest.json'));
}

function* readDurationReports(rootDirectory, reports) {
  if (!Array.isArray(reports)) return;
  const reportDirectory = resolve(rootDirectory, '.typecheck/verify');
  let canonicalReportDirectory;
  try {
    canonicalReportDirectory = join(realpathSync(rootDirectory), '.typecheck/verify');
  } catch {
    return;
  }
  for (const evidence of reports) {
    if (typeof evidence?.file !== 'string') continue;
    const reportPath = resolve(rootDirectory, evidence.file);
    if (
      !reportPath.startsWith(reportDirectory + sep) &&
      !reportPath.startsWith(canonicalReportDirectory + sep)
    )
      continue;
    let resolvedFile;
    try {
      resolvedFile = realpathSync(reportPath);
    } catch {
      continue;
    }
    if (!resolvedFile.startsWith(canonicalReportDirectory + sep)) continue;
    const report = readOptionalJson(resolvedFile);
    if (Array.isArray(report?.testResults)) yield {evidence, report};
  }
}

function getSuiteDurationSeconds(suite) {
  if (
    typeof suite?.name !== 'string' ||
    !Number.isFinite(suite.startTime) ||
    !Number.isFinite(suite.endTime) ||
    suite.endTime < suite.startTime
  )
    return undefined;
  const seconds = (suite.endTime - suite.startTime) / 1000;
  return Number.isFinite(seconds) ? seconds : undefined;
}

function getRepositoryRelativeFile(rootDirectory, absolutePath) {
  const file = relative(rootDirectory, absolutePath);
  if (!file || isAbsolute(file) || file === '..' || file.startsWith(`..${sep}`)) return undefined;
  return file.split(sep).join('/');
}

/** Past suite durations are planning hints. Missing and invalid reports are ignored. */
export function readHeadlessDurations(
  rootDirectory,
  receipt = readLatestVerificationReceipt(rootDirectory)
) {
  const durations = new Map();
  for (const {report} of readDurationReports(
    rootDirectory,
    receipt?.inventories?.headless?.reports
  )) {
    for (const suite of report.testResults) {
      const seconds = getSuiteDurationSeconds(suite);
      if (seconds === undefined) continue;
      const file = getRepositoryRelativeFile(rootDirectory, resolve(rootDirectory, suite.name));
      if (file) durations.set(file, seconds);
    }
  }
  return Object.fromEntries(durations);
}

function getNodeDurationFile(rootDirectory, canonicalRoot, name) {
  if (!isAbsolute(name)) return undefined;
  const file =
    getRepositoryRelativeFile(rootDirectory, name) ??
    getRepositoryRelativeFile(canonicalRoot, name);
  if (!file) return undefined;
  try {
    return getRepositoryRelativeFile(canonicalRoot, realpathSync(name));
  } catch (error) {
    // A historical receipt can include files that have since been removed.
    return error.code === 'ENOENT' ? file : undefined;
  }
}

/** Read measured Node suites in a verify receipt's inventory, skipping unavailable evidence. */
export function readNodeDurations(
  rootDirectory,
  receipt = readLatestVerificationReceipt(rootDirectory)
) {
  const inventory = receipt?.inventories?.node;
  if (!Array.isArray(inventory?.selected)) return {};
  let canonicalRoot;
  try {
    canonicalRoot = realpathSync(rootDirectory);
  } catch {
    return {};
  }
  const selected = new Set(inventory.selected);
  const seen = new Set();
  const durations = new Map();
  for (const {evidence, report} of readDurationReports(rootDirectory, inventory.reports)) {
    if (
      evidence.outcome === 'failed' ||
      report.success !== true ||
      report.numFailedTests > 0 ||
      report.numFailedTestSuites > 0
    )
      continue;
    for (const suite of report.testResults) {
      const seconds = getSuiteDurationSeconds(suite);
      if (seconds === undefined) continue;
      const file = getNodeDurationFile(rootDirectory, canonicalRoot, suite.name);
      if (!file || !selected.has(file)) continue;
      if (seen.has(file)) {
        durations.delete(file);
        continue;
      }
      seen.add(file);
      if (
        suite.status === 'passed' &&
        Array.isArray(suite.assertionResults) &&
        suite.assertionResults.every(assertion =>
          ['passed', 'skipped', 'todo'].includes(assertion?.status)
        ) &&
        suite.assertionResults.some(assertion => assertion?.status === 'passed')
      )
        durations.set(file, seconds);
    }
  }
  return Object.fromEntries(durations);
}

/** A fixed-size queue: at most concurrency transforms/read/write groups are in flight. */
export async function mapWithConcurrency(values, concurrency, callback) {
  if (!Number.isSafeInteger(concurrency) || concurrency < 1)
    throw new Error('concurrency must be a positive integer');
  let nextIndex = 0;
  await Promise.all(
    Array.from({length: Math.min(concurrency, values.length)}, async () => {
      while (nextIndex < values.length) {
        const index = nextIndex++;
        await callback(values[index], index);
      }
    })
  );
}

export const VERIFICATION_STEPS = [
  'lint',
  'check-upstream-first',
  'check-format-parser-imports',
  'check-contributor-contract',
  'check-contributor-chart-fields',
  'typecheck',
  'typecheck-tests',
  'build',
  'verify-package-exports',
  'check-packed-consumer',
  'test-node',
  'test-headless'
];

export const PARTIAL_TIER_RECEIPT_KIND = 'partial-tier';
export const MINIMUM_FREE_DISK_GIBIBYTES = 8;
export const MAXIMUM_RSS_GIBIBYTES = 12;
export const RSS_SAMPLING_MILLISECONDS = 1000;
export const VITEST_WORKER_ENV_OVERRIDES = ['VITEST_MAX_WORKERS', 'VITEST_MIN_WORKERS'];
export const HEADLESS_DISCOVERY_PROJECT = `headless (${getVerificationBrowserConfiguration().browser})`;

export function buildTestChunkArguments({kind, files, maxWorkers, reportFile}) {
  return [
    `test-${kind}`,
    ...files,
    `--maxWorkers=${maxWorkers}`,
    '--reporter=default',
    '--reporter=json',
    `--outputFile.json=${reportFile}`
  ];
}

export function buildTestDiscoveryArguments(kind, file) {
  return ['vitest', 'list', '--project', kind, '--filesOnly', `--json=${file}`];
}

export function buildTypecheckTestsArguments(summaryFile) {
  return ['typecheck-tests', '--summary-file', summaryFile, '--no-skip'];
}

export function buildVerificationStepArguments(step) {
  if (step === 'check-contributor-chart-fields')
    return ['exec', 'node', 'scripts/generate-contributor-chart-fields.mjs', '--check'];
  return step === 'check-contributor-contract' ? [step, '--no-cache'] : [step];
}

function testKindLabel(kind) {
  return kind === 'node' ? 'Node' : 'Headless';
}

/** Normalize Vitest's independent file discovery and compare its set to the disk inventory. */
export function reconcileTestDiscovery(rootDirectory, files, discovery, kind) {
  const label = testKindLabel(kind);
  const projectName = kind === 'node' ? 'node' : HEADLESS_DISCOVERY_PROJECT;
  if (
    !Array.isArray(discovery) ||
    discovery.some(
      entry =>
        typeof entry?.file !== 'string' ||
        !isAbsolute(entry.file) ||
        entry.projectName !== projectName
    )
  )
    throw new Error(`Invalid ${label} discovery report`);
  const actual = new Set();
  for (const {file} of discovery) {
    const normalized = relative(rootDirectory, file).split(sep).join('/');
    if (actual.has(normalized)) throw new Error(`${label} discovery duplicate file: ${normalized}`);
    actual.add(normalized);
  }
  const expected = new Set(files);
  const vitestOnly = [...actual].filter(file => !expected.has(file)).sort();
  const inventoryOnly = [...expected].filter(file => !actual.has(file)).sort();
  if (vitestOnly.length || inventoryOnly.length)
    throw new Error(
      `${label} discovery mismatch: vitest-only [${vitestOnly.join(', ')}]; inventory-only [${inventoryOnly.join(', ')}]`
    );
  return actual.size;
}

export function getTestReportSummary(report) {
  return {
    success: report.success ?? null,
    failedTests: report.numFailedTests ?? null,
    failedSuites: report.numFailedTestSuites ?? null,
    reportedFiles: (report.testResults ?? []).map(suite => ({
      name: suite.name,
      status: suite.status ?? null
    }))
  };
}

/** Reconcile a fresh Vitest JSON report. Node permits explicit skips; headless needs a pass/file. */
export function reconcileTestReport(
  rootDirectory,
  files,
  report,
  kind,
  {requirePassingAssertion = false, area = ''} = {}
) {
  const label = testKindLabel(kind);
  if (report.success !== true || report.numFailedTests > 0 || report.numFailedTestSuites > 0)
    throw new Error(`${label} report records a failed run`);
  const actual = new Set();
  const suites = [];
  for (const suite of report.testResults ?? []) {
    const file = relative(rootDirectory, realpathSync(resolve(rootDirectory, suite.name)))
      .split(sep)
      .join('/');
    if (actual.has(file)) throw new Error(`${label} duplicate suite: ${file}`);
    actual.add(file);
    if (suite.status === 'failed')
      throw new Error(`${label} report records a failed suite: ${file}`);
    const assertions = suite.assertionResults ?? [];
    if (!assertions.length) throw new Error(`${label} unexplained empty suite: ${file}`);
    const skipped = [];
    let passed = 0;
    for (const assertion of assertions) {
      if (assertion.status === 'passed') passed++;
      else if (['skipped', 'todo'].includes(assertion.status))
        skipped.push({
          name: [
            ...(assertion.ancestorTitles ?? []),
            assertion.title ?? assertion.fullName ?? 'unnamed'
          ].join(' > '),
          status: assertion.status,
          reason: assertion.failureMessages ?? []
        });
      else throw new Error(`${label} nonpassing assertion in ${file}: ${assertion.status}`);
    }
    if (kind === 'headless' && !passed) throw new Error(`No passing test executed in ${file}`);
    if (passed && suite.status === 'pending')
      throw new Error(`${label} pending suite records passed tests: ${file}`);
    suites.push({file, passed, skipped, status: suite.status ?? 'unknown'});
  }
  const missing = files.filter(file => !actual.has(file));
  const unexpected = [...actual].filter(file => !files.includes(file));
  if (!files.length || missing.length || unexpected.length)
    throw new Error(
      `${label} inventory mismatch: missing [${missing.join(', ')}]; unexpected [${unexpected.join(', ')}]`
    );
  let passed = 0;
  let skipped = 0;
  let todo = 0;
  for (const suite of suites) {
    passed += suite.passed;
    for (const assertion of suite.skipped) {
      if (assertion.status === 'todo') todo++;
      else skipped++;
    }
  }
  if (report.numPassedTests !== passed)
    throw new Error(`${label} report passed count does not match its assertions`);
  if (
    report.numFailedTests !== 0 ||
    // Vitest counts a todo test in numTodoTests and, when its result state is 'skip', in
    // numPendingTests as well, so pending lies between the skipped count and skipped + todo.
    !Number.isSafeInteger(report.numPendingTests) ||
    report.numPendingTests < skipped ||
    report.numPendingTests > skipped + todo ||
    report.numTodoTests !== todo
  )
    throw new Error(`${label} report status counts do not match its assertions`);
  if (report.numTotalTests !== passed + skipped + todo)
    throw new Error(`${label} report total test count does not match its assertions`);
  if (kind === 'node' && requirePassingAssertion && !passed)
    throw new Error(`Node report for ${area} has no passing assertion`);
  // numTotalTestSuites counts nested describe blocks as well as files, so it cannot be tied to file rows.
  return {
    selected: files,
    suites,
    deviceEvidence: report.deviceEvidence ?? null,
    backendEvidence: report.backendEvidence ?? null
  };
}

const IDENTITY_PACKAGES = [
  '@luma.gl/core',
  '@luma.gl/graph',
  '@luma.gl/shaders',
  '@luma.gl/engine',
  'apache-arrow',
  'typescript',
  'ts-patch',
  '@vis.gl/ts-plugins',
  '@vis.gl/dev-tools',
  'esbuild',
  'vite',
  'vitest',
  '@vitest/browser',
  '@vitest/browser-playwright',
  'playwright',
  'playwright-core',
  '@biomejs/biome',
  'markdown-it',
  'semver'
];

/** Resolve package metadata with the same package-local lookup as the invoking module. */
function readResolvedPackage(rootDirectory, packageName) {
  const require = createRequire(join(rootDirectory, 'package.json'));
  const direct = join(rootDirectory, 'node_modules', packageName, 'package.json');
  if (existsSync(direct))
    return {directory: dirname(direct), metadata: JSON.parse(readFileSync(direct, 'utf8'))};
  try {
    let directory = dirname(require.resolve(packageName));
    while (dirname(directory) !== directory) {
      const file = join(directory, 'package.json');
      if (existsSync(file)) {
        const metadata = JSON.parse(readFileSync(file, 'utf8'));
        if (metadata.name === packageName) return {directory, metadata};
      }
      directory = dirname(directory);
    }
  } catch {
    /* Missing installations stay explicit, never replaced by accepted ranges. */
  }
  return null;
}
function readResolvedVersion(rootDirectory, packageName) {
  return readResolvedPackage(rootDirectory, packageName)?.metadata.version ?? null;
}

/** Peers actually resolved by each package, including package-local installations. */
export function captureResolvedWorkspaceDependencies(rootDirectory) {
  return Object.fromEntries(
    ['analysis', 'acoustics', 'lenses']
      .filter(name => existsSync(join(rootDirectory, 'modules', name, 'package.json')))
      .map(name => [
        name,
        Object.fromEntries(
          IDENTITY_PACKAGES.slice(0, 5).map(packageName => [
            packageName,
            readResolvedVersion(join(rootDirectory, 'modules', name), packageName)
          ])
        )
      ])
  );
}

function findInstalledPackageManifest(require, name) {
  // Look up metadata even when the package has only an ESM entry point.
  return require.resolve
    .paths(name)
    ?.map(directory => join(directory, name, 'package.json'))
    .find(manifest => existsSync(manifest));
}

function readInstalledVersion(manifest) {
  return manifest ? (readOptionalJson(manifest)?.version ?? null) : null;
}

// Source consumers have their own resolution identity. Release staging compares only the
// workspaces returned by captureResolvedWorkspaceDependencies.
function captureResolvedReactDependencies(rootDirectory) {
  /** @type {Record<string, Record<string, string | null>>} */
  const resolvedReactDependencies = {};
  /** @type {Record<string, string | null>} */
  const resolvedReactRasterGeoTIFF = {};
  for (const workspace of ['modules/react', REACT_SPATIAL_ANALYSIS_EXAMPLE]) {
    const workspaceManifest = join(rootDirectory, workspace, 'package.json');
    const metadata = readOptionalJson(workspaceManifest);
    if (!metadata) continue;
    const runtimeDependencies = {...metadata.dependencies, ...metadata.peerDependencies};
    const names = [...new Set([...Object.keys(runtimeDependencies), 'geotiff'])]
      .filter(name => !name.startsWith('@types/'))
      .sort();
    const require = createRequire(workspaceManifest);
    resolvedReactDependencies[workspace] = Object.fromEntries(
      names.map(name => [name, readInstalledVersion(findInstalledPackageManifest(require, name))])
    );
    // Loaders.gl imports the compatibility decoder's peer from its own installed package.
    const rasterManifest = findInstalledPackageManifest(require, '@loaders.gl/raster');
    const decoderPeer = rasterManifest
      ? findInstalledPackageManifest(createRequire(realpathSync(rasterManifest)), 'geotiff')
      : undefined;
    resolvedReactRasterGeoTIFF[workspace] = readInstalledVersion(decoderPeer);
  }
  return {resolvedReactDependencies, resolvedReactRasterGeoTIFF};
}

function readExecutableVersion(executable, rootDirectory) {
  try {
    const output = execFileSync(executable, ['--version'], {
      cwd: rootDirectory,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 5000
    }).trim();
    return /^\d+\.\d+\.\d+(?:[-+].*)?$/.test(output) ? output : null;
  } catch {
    return null;
  }
}

function captureBrowserDriver(rootDirectory) {
  const adapter = readResolvedPackage(rootDirectory, '@vitest/browser-playwright');
  const playwright = adapter ? readResolvedPackage(adapter.directory, 'playwright') : null;
  const core = playwright ? readResolvedPackage(playwright.directory, 'playwright-core') : null;
  const browsersFile = core ? join(core.directory, 'browsers.json') : null;
  return {
    playwright: playwright?.metadata.version ?? null,
    playwrightCore: core?.metadata.version ?? null,
    chromiumBuilds:
      browsersFile && existsSync(browsersFile)
        ? (JSON.parse(readFileSync(browsersFile, 'utf8')).browsers?.filter(browser =>
            browser.name.startsWith('chromium')
          ) ?? [])
        : null
  };
}

/** Matches vitest.config.ts's configured launch request; this is not observed adapter evidence. */
export function getVerificationBrowserConfiguration(
  environment = process.env,
  platform = process.platform
) {
  return {
    provider: 'playwright',
    browser: 'chromium',
    channel: 'chromium',
    launchArguments: [
      '--enable-unsafe-webgpu',
      '--ignore-gpu-blocklist',
      ...(environment.CI && platform === 'linux'
        ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
        : [])
    ],
    observedAdapter: null
  };
}

function listInputFiles(rootDirectory, directory = '') {
  const absolute = join(rootDirectory, directory);
  if (!existsSync(absolute)) return [];
  return readdirSync(absolute, {withFileTypes: true}).flatMap(entry => {
    if (
      ['.git', '.typecheck', 'node_modules', 'dist'].includes(entry.name) ||
      entry.name.endsWith('.tsbuildinfo')
    )
      return [];
    const file = join(directory, entry.name);
    return entry.isDirectory() ? listInputFiles(rootDirectory, file) : [file];
  });
}

function readInputDigest(absolute, mode, cached, recordStat) {
  let linkText;
  try {
    const entry = lstatSync(absolute, {bigint: true});
    if (!entry.isFile() && !entry.isSymbolicLink()) return null;
    if (entry.isSymbolicLink()) linkText = readlinkSync(absolute);
    const target =
      recordStat || entry.isSymbolicLink() ? statSync(absolute, {bigint: true}) : entry;
    const statKey = recordStat
      ? [
          target.dev,
          target.ino,
          target.size,
          target.mtimeNs,
          target.ctimeNs,
          entry.ino,
          entry.mtimeNs,
          entry.ctimeNs
        ].join(':')
      : undefined;
    if (mode === 'memo' && cached?.statKey === statKey && cached.linkText === linkText)
      return cached;
    const contents = readFileSync(absolute);
    return {
      statKey,
      linkText,
      byteLength: contents.byteLength,
      sha256: createHash('sha256').update(contents).digest('hex')
    };
  } catch (error) {
    if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return {missing: true, linkText};
    throw error;
  }
}

function hashTestInventory(node, headless) {
  return createHash('sha256').update(JSON.stringify({node, headless})).digest('hex');
}

function hashSlowHeadlessFiles(files) {
  return createHash('sha256').update(JSON.stringify(files)).digest('hex');
}

function captureSlowHeadlessFilesSha256(rootDirectory) {
  const manifestPath = join(rootDirectory, 'test/test-tiers.json');
  if (!existsSync(manifestPath)) return hashSlowHeadlessFiles([]);
  // Keep the identity usable in standalone fixtures that copy this file without tiers.mjs.
  const manifest = readOptionalJson(manifestPath);
  if (
    manifest?.schemaVersion !== 1 ||
    !Number.isFinite(manifest.slowThresholdSeconds) ||
    !Number.isFinite(manifest.leaveThresholdSeconds) ||
    manifest.leaveThresholdSeconds <= 0 ||
    manifest.leaveThresholdSeconds > manifest.slowThresholdSeconds ||
    !Array.isArray(manifest.slow)
  )
    return 'invalid';
  const seen = new Set();
  const files = [];
  for (const entry of manifest.slow) {
    if (
      typeof entry?.file !== 'string' ||
      !/^modules\/.+\.spec\.[jt]sx?$/.test(entry.file) ||
      !['headless', 'node'].includes(entry.project) ||
      !Number.isFinite(entry.seconds) ||
      entry.seconds <= 0 ||
      typeof entry.reason !== 'string' ||
      !entry.reason.trim() ||
      seen.has(entry.file)
    )
      return 'invalid';
    seen.add(entry.file);
    if (entry.project === 'headless') files.push(entry.file);
  }
  return hashSlowHeadlessFiles(files.sort());
}

/**
 * Hash tested working-tree bytes (including untracked inputs), the lockfile and resolved tools.
 * @param {string} rootDirectory
 * @param {{mode?: 'exact' | 'memo', environment?: NodeJS.ProcessEnv, memo?: Map<string, {
 *          statKey: string, byteLength: number, sha256: string, linkText?: string
 *        }>}} [options]
 */
export function captureQualificationIdentity(
  rootDirectory,
  {mode = 'exact', memo, environment = process.env} = {}
) {
  if (mode !== 'exact' && mode !== 'memo') throw new Error(`Unknown identity mode: ${mode}`);
  if (mode === 'memo' && !memo) throw new Error('Memo identity mode requires a memo Map');
  let revision = null;
  let files;
  try {
    const checkout = execFileSync('git', ['rev-parse', '--show-toplevel'], {
      cwd: rootDirectory,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore']
    }).trim();
    if (realpathSync(checkout) !== realpathSync(rootDirectory))
      throw new Error('not checkout root');
    revision = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd: rootDirectory,
      encoding: 'utf8'
    }).trim();
    files = execFileSync('git', ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], {
      cwd: rootDirectory,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024
    })
      .split('\0')
      .filter(Boolean);
  } catch {
    // Exported trees have no Git inventory. Still include all ordinary inputs.
    files = listInputFiles(rootDirectory);
  }
  // Git ignores are not a test-input policy. Include source/spec/fixture trees regardless of
  // local excludes.
  for (const directory of ['modules', 'examples', 'test', 'scripts', 'website'])
    files.push(...listInputFiles(rootDirectory, directory));
  files = [...new Set(files)]
    .filter(
      file =>
        !file
          .split('/')
          .some(part => ['.git', '.typecheck', 'node_modules', 'dist'].includes(part)) &&
        !file.endsWith('.tsbuildinfo')
    )
    .sort();
  const hash = createHash('sha256');
  for (const file of files) {
    const absolute = join(rootDirectory, file);
    // Collect target and link metadata before reading so a later edit invalidates the entry.
    const digest = readInputDigest(absolute, mode, mode === 'memo' ? memo.get(file) : null, !!memo);
    if (digest) {
      const record = digest.missing ? [file, 'missing'] : [file, digest.byteLength, digest.sha256];
      if (digest.linkText !== undefined) record.push(digest.linkText);
      hash.update(JSON.stringify(record));
    }
    if (digest && !digest.missing) memo?.set(file, digest);
    else memo?.delete(file);
  }
  const resolvedDependencies = Object.fromEntries(
    IDENTITY_PACKAGES.map(name => [name, readResolvedVersion(rootDirectory, name)])
  );
  const lockfile = join(rootDirectory, 'yarn.lock');
  const lockfileSha256 = existsSync(lockfile)
    ? createHash('sha256').update(readFileSync(lockfile)).digest('hex')
    : null;
  const resolvedWorkspaceDependencies = captureResolvedWorkspaceDependencies(rootDirectory);
  const {resolvedReactDependencies, resolvedReactRasterGeoTIFF} =
    captureResolvedReactDependencies(rootDirectory);
  const yarnVersion = readExecutableVersion('yarn', rootDirectory);
  const npmVersion = readExecutableVersion('npm', rootDirectory);
  const browserDriver = captureBrowserDriver(rootDirectory);
  const identity = {
    revision,
    resolvedWorkspaceDependencies,
    resolvedReactDependencies,
    resolvedReactRasterGeoTIFF,
    yarnVersion,
    npmVersion,
    browserDriver,
    contentSha256: hash.digest('hex'),
    testInventorySha256: hashTestInventory(
      listTestFiles(rootDirectory, 'node', environment),
      listTestFiles(rootDirectory, 'headless', environment)
    ),
    slowHeadlessFilesSha256: captureSlowHeadlessFilesSha256(rootDirectory),
    lockfileSha256,
    resolvedDependencies,
    nodeVersion: process.version,
    platform: process.platform,
    architecture: process.arch
  };
  return {
    ...identity,
    rootDirectory: realpathSync(rootDirectory),
    identitySha256: hashQualificationIdentity(identity)
  };
}

function hashQualificationIdentity({identitySha256, rootDirectory, ...fields}) {
  // The canonical root anchors local evidence; it is metadata outside the content digest.
  return createHash('sha256').update(JSON.stringify(fields)).digest('hex');
}

function hasMatchingQualificationIdentities(receipt, identity) {
  return (
    typeof identity?.identitySha256 === 'string' &&
    isDeepStrictEqual(receipt.startedIdentity, identity) &&
    isDeepStrictEqual(receipt.finishedIdentity, identity) &&
    [identity, receipt.startedIdentity, receipt.finishedIdentity].every(
      captured => captured.identitySha256 === hashQualificationIdentity(captured)
    )
  );
}

function validateHeadlessPlan(inventory, mode, identity) {
  const {selected, plan, planSource} = inventory;
  const sortedFiles = [...selected].sort();
  let expected;
  if (mode === 'packed') {
    const {slowFiles, durations} = planSource ?? {};
    if (
      !Array.isArray(slowFiles) ||
      !durations ||
      !isDeepStrictEqual(Object.keys(durations).sort(), sortedFiles) ||
      Object.values(durations).some(seconds => !Number.isFinite(seconds) || seconds < 0)
    )
      return false;
    validateSortedFiles(slowFiles);
    if (hashSlowHeadlessFiles(slowFiles) !== identity.slowHeadlessFilesSha256) return false;
    expected = planHeadlessChunks(sortedFiles, {durations, slowFiles: new Set(slowFiles)});
  } else if (mode === 'directory') {
    expected = planHeadlessChunks(sortedFiles, {mode});
  } else {
    return false;
  }
  return (
    isDeepStrictEqual(plan, expected) &&
    isDeepStrictEqual(
      selected,
      expected.flatMap(chunk => chunk.files)
    )
  );
}

/** Shared count checks for the runner's summary and for the evidence retained in a receipt. */
export function hasValidTypecheckTestsCounts(summary, noSkip) {
  return (
    typeof noSkip === 'boolean' &&
    summary?.noSkip === noSkip &&
    Number.isSafeInteger(summary.total) &&
    summary.total >= 1 &&
    Number.isSafeInteger(summary.skipped) &&
    summary.skipped >= 0 &&
    Number.isSafeInteger(summary.passed) &&
    summary.passed >= 0 &&
    summary.skipped + summary.passed === summary.total &&
    (!noSkip || summary.skipped === 0)
  );
}

function readTypecheckSupplementalRoots(rootDirectory, configuration, helper) {
  const configurationFile = join(rootDirectory, configuration);
  const {include} = JSON.parse(readFileSync(configurationFile, 'utf8'));
  if (
    !Array.isArray(include) ||
    include.some(file => typeof file !== 'string') ||
    !include.includes(helper)
  )
    throw new Error(`invalid typecheck-tests stage include list: ${configuration}`);
  return include
    .filter(file => file !== helper)
    .map(file =>
      relative(rootDirectory, resolve(dirname(configurationFile), file))
        .split(sep)
        .join('/')
    );
}

function readExpectedTypecheckStages(rootDirectory) {
  const inventoryFile = join(rootDirectory, '.typecheck/test-family-stages.json');
  let inventory;
  try {
    inventory = JSON.parse(readFileSync(inventoryFile, 'utf8'));
  } catch (error) {
    throw new Error(
      `cannot read typecheck-tests stage inventory ${inventoryFile}: ${error.message}`
    );
  }
  if (
    !Array.isArray(inventory) ||
    inventory.some(
      stage =>
        typeof stage?.label !== 'string' ||
        !stage.label ||
        typeof stage.configuration !== 'string' ||
        !stage.configuration ||
        !Array.isArray(stage.files) ||
        stage.files.some(file => typeof file !== 'string' || !file)
    )
  )
    throw new Error('invalid typecheck-tests stage inventory');
  const stages = new Map(inventory.map(({label, configuration}) => [label, configuration]));
  if (stages.size !== inventory.length)
    throw new Error('invalid typecheck-tests stage inventory: duplicate stage names');
  const roots = new Set(inventory.flatMap(({files}) => files));
  // The full inventory currently lists only ordinary families. The supplemental stage configs
  // retain the explicit root paths and one compiler helper that is outside W4's accounting.
  for (const [label, configuration, helper] of [
    ['example-backed specs', '.typecheck/tsconfig.example-specs.json', '../website/src/env.d.ts'],
    ['website-backed specs', '.typecheck/tsconfig.website-specs.json', '../website/src/env.d.ts']
  ]) {
    if (stages.has(label)) {
      if (stages.get(label) !== configuration)
        throw new Error(
          'invalid typecheck-tests stage inventory: supplemental configuration changed'
        );
      continue;
    }
    stages.set(label, configuration);
    for (const file of readTypecheckSupplementalRoots(rootDirectory, configuration, helper))
      roots.add(file);
  }
  return {stages, roots: [...roots].sort()};
}

function validateTypecheckRootAccounting(summary, expectedRoots, rootDirectory) {
  const {acceptedRoots, acceptedSourceRoots, droppedRoots} = summary;
  if (
    !Array.isArray(acceptedRoots) ||
    !acceptedRoots.length ||
    !Array.isArray(acceptedSourceRoots) ||
    acceptedSourceRoots.length ||
    !Array.isArray(droppedRoots)
  )
    throw new Error('invalid typecheck-tests root accounting');
  validateSortedFiles(acceptedRoots);
  if (!isDeepStrictEqual(acceptedRoots, expectedRoots))
    throw new Error('typecheck-tests accepted roots do not match the stage inventory');
  const exclusionFile = join(rootDirectory, 'test/spec-exclusions.json');
  const accepted = new Set(acceptedRoots);
  const exclusions = existsSync(exclusionFile)
    ? Object.keys(JSON.parse(readFileSync(exclusionFile, 'utf8')).excludedFromTypecheck ?? {})
    : [];
  const expectedDrops = new Set(exclusions);
  for (const entry of droppedRoots) {
    if (
      typeof entry?.path !== 'string' ||
      !entry.path ||
      entry.reason !== 'excluded from typecheck' ||
      accepted.has(entry.path) ||
      !expectedDrops.delete(entry.path)
    )
      throw new Error('invalid typecheck-tests dropped root accounting');
  }
  if (expectedDrops.size)
    throw new Error('typecheck-tests dropped roots do not match the exclusions');
}

export function readTypecheckTestsEvidence(summaryFile, rootDirectory) {
  let contents;
  let summary;
  try {
    contents = readFileSync(summaryFile);
    summary = JSON.parse(contents.toString('utf8'));
  } catch (error) {
    throw new Error(`cannot read typecheck-tests summary ${summaryFile}: ${error.message}`);
  }
  if (
    !hasValidTypecheckTestsCounts(summary, true) ||
    summary.schemaVersion !== 1 ||
    summary.mode !== 'full' ||
    summary.skipEnabled !== false ||
    summary.exitCode !== 0 ||
    summary.failed !== 0 ||
    summary.notRun !== 0 ||
    !Array.isArray(summary.stages) ||
    summary.stages.length !== summary.total ||
    summary.stages.some(
      stage =>
        typeof stage?.name !== 'string' ||
        !stage.name ||
        stage.status !== 'passed' ||
        typeof stage.configuration !== 'string' ||
        !Number.isFinite(stage.seconds) ||
        stage.seconds < 0 ||
        (stage.reason !== null && typeof stage.reason !== 'string')
    )
  )
    throw new Error('invalid typecheck-tests summary: expected complete passing stage evidence');
  if (new Set(summary.stages.map(stage => stage.name)).size !== summary.total)
    throw new Error('invalid typecheck-tests summary: duplicate stage names');
  const {stages: expected, roots} = readExpectedTypecheckStages(rootDirectory);
  if (
    summary.total !== expected.size ||
    summary.stages.some(stage => expected.get(stage.name) !== stage.configuration)
  )
    throw new Error(
      'typecheck-tests stage inventory mismatch: expected all full stage names and configurations'
    );
  validateTypecheckRootAccounting(summary, roots, rootDirectory);
  const {total, skipped, passed, noSkip} = summary;
  return {
    summaryFile,
    sha256: createHash('sha256').update(contents).digest('hex'),
    byteLength: contents.byteLength,
    noSkip,
    total,
    skipped,
    passed,
    skippedStages: []
  };
}

function qualificationFileMatches(file, expectedFile) {
  const directory = dirname(expectedFile);
  return (
    file === expectedFile &&
    realpathSync(directory) === directory &&
    lstatSync(expectedFile).isFile()
  );
}

function readQualificationReport(evidence, expectedFile) {
  if (!qualificationFileMatches(evidence.file, expectedFile))
    throw new Error('Invalid qualification report path');
  const contents = readFileSync(expectedFile);
  if (createHash('sha256').update(contents).digest('hex') !== evidence.sha256)
    throw new Error('Qualification report digest changed');
  return {contents, report: JSON.parse(contents.toString('utf8'))};
}

function validateVerificationOptions(options) {
  if (
    options?.maxWorkers !== 1 ||
    options.typecheckNoSkip !== true ||
    !isDeepStrictEqual(options.clearedVitestWorkerOverrides, VITEST_WORKER_ENV_OVERRIDES) ||
    !isDeepStrictEqual(options.nodeAreas, NODE_TEST_AREAS) ||
    !Number.isFinite(options.minimumFreeDiskGiB) ||
    options.minimumFreeDiskGiB < MINIMUM_FREE_DISK_GIBIBYTES ||
    options.maximumRSSGiB !== MAXIMUM_RSS_GIBIBYTES ||
    options.rssSamplingMilliseconds !== RSS_SAMPLING_MILLISECONDS ||
    typeof options.nodeOptions !== 'string'
  )
    return false;
  resolveNodeHeapOptions(options.nodeOptions, 8192);
  return true;
}

function validateHeadlessLock(lock) {
  return (
    typeof lock?.path === 'string' &&
    Boolean(lock.path) &&
    Number.isFinite(lock.waitedSeconds) &&
    lock.waitedSeconds >= 0
  );
}

/** Validate every command/chunk and reject malformed nested evidence without blocking builds. */
export function isFullQualificationReceipt(receipt, identity) {
  try {
    if (
      receipt?.schemaVersion !== 1 ||
      typeof receipt.id !== 'string' ||
      !/^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(receipt.id) ||
      receipt.kind === PARTIAL_TIER_RECEIPT_KIND ||
      Object.hasOwn(receipt, 'tier') ||
      receipt.qualification !== 'full' ||
      receipt.failure ||
      !receipt.finishedAt ||
      !hasMatchingQualificationIdentities(receipt, identity) ||
      JSON.stringify(receipt.requestedSteps) !== JSON.stringify(VERIFICATION_STEPS) ||
      JSON.stringify(receipt.executedSteps) !== JSON.stringify(VERIFICATION_STEPS) ||
      JSON.stringify(receipt.attemptedSteps) !== JSON.stringify(VERIFICATION_STEPS) ||
      !Array.isArray(receipt.commands) ||
      !receipt.commands.length ||
      !Array.isArray(receipt.inputChanges) ||
      receipt.inputChanges.length ||
      !validateVerificationOptions(receipt.options)
    )
      return false;
    const {rootDirectory} = identity;
    if (typeof rootDirectory !== 'string' || !isAbsolute(rootDirectory)) return false;
    const reportDirectory = join(rootDirectory, '.typecheck/verify');
    for (const kind of ['node', 'headless']) {
      const inventory = receipt.inventories?.[kind];
      if (
        !Array.isArray(inventory?.selected) ||
        !inventory.selected.length ||
        inventory.selected.some(file => typeof file !== 'string') ||
        new Set(inventory.selected).size !== inventory.selected.length ||
        !Array.isArray(inventory.suites) ||
        inventory.suites.length !== inventory.selected.length ||
        inventory.suites.some(
          suite =>
            !suite ||
            typeof suite.file !== 'string' ||
            suite.status === 'failed' ||
            !Number.isSafeInteger(suite.passed) ||
            suite.passed < 0 ||
            !Array.isArray(suite.skipped) ||
            suite.skipped.some(skip => !['skipped', 'todo'].includes(skip?.status)) ||
            (kind === 'headless' ? suite.passed < 1 : suite.passed < 1 && !suite.skipped.length)
        ) ||
        JSON.stringify(inventory.suites.map(suite => suite.file).sort()) !==
          JSON.stringify([...inventory.selected].sort())
      )
        return false;
    }
    const {node, headless} = receipt.inventories;
    if (
      hashTestInventory(node.selected, [...headless.selected].sort()) !==
        identity.testInventorySha256 ||
      !validateHeadlessPlan(headless, receipt.options.headlessChunking, identity)
    )
      return false;
    const nodeChunks = planNodeChunks(node.selected);
    const passingNodeFiles = new Set(
      node.suites.filter(suite => suite.passed > 0).map(suite => suite.file)
    );
    if (
      !isDeepStrictEqual(node.plan, nodeChunks) ||
      nodeChunks.some(chunk => !chunk.files.some(file => passingNodeFiles.has(file))) ||
      node.reports?.length !== nodeChunks.length ||
      headless.reports?.length !== headless.plan.length
    )
      return false;
    const expectedCommands = [
      ...VERIFICATION_STEPS.slice(0, -2).map(step => ({label: step})),
      {label: 'test-node discovery', discoveryKind: 'node'},
      ...nodeChunks.map(({name, files, maxWorkers}, index) => ({
        label: `test-node ${name}`,
        area: name,
        kind: 'node',
        files,
        maxWorkers,
        reportNumber: index + 1
      })),
      {label: 'test-headless discovery', discoveryKind: 'headless'},
      ...headless.plan.map(({label, files}, index) => ({
        label: `test-headless ${label}`,
        kind: 'headless',
        files,
        maxWorkers: 1,
        reportNumber: index + 1
      }))
    ];
    if (receipt.commands.length !== expectedCommands.length) return false;
    const actualSuites = {node: [], headless: []};
    for (const [index, expected] of expectedCommands.entries()) {
      const command = receipt.commands[index];
      if (
        !command ||
        command.label !== expected.label ||
        command.outcome !== 'passed' ||
        command.failure !== null ||
        command.sweepFailure !== null ||
        command.lockRetained !== false ||
        command.lockRetainUnsupported === true ||
        command.exitCode !== 0 ||
        !Number.isFinite(command.durationSeconds) ||
        command.durationSeconds < 0 ||
        !Number.isFinite(command.peakRSSBytes) ||
        command.peakRSSBytes < 0 ||
        command.peakRSSBytes > MAXIMUM_RSS_GIBIBYTES * 1024 ** 3 ||
        !Array.isArray(command.arguments) ||
        command.inputIdentityBefore !== identity.identitySha256 ||
        command.inputIdentityAfter !== identity.identitySha256
      )
        return false;
      if (expected.discoveryKind) {
        const kind = expected.discoveryKind;
        const inventory = receipt.inventories[kind];
        const evidence = inventory.discovery;
        const file = join(reportDirectory, `${receipt.id}-${kind}-discovery.json`);
        if (
          !evidence ||
          evidence.count !== inventory.selected.length ||
          JSON.stringify(command.arguments) !==
            JSON.stringify(buildTestDiscoveryArguments(kind, file))
        )
          return false;
        const {report} = readQualificationReport(evidence, file);
        if (
          reconcileTestDiscovery(rootDirectory, inventory.selected, report, kind) !== evidence.count
        )
          return false;
      } else if (expected.kind) {
        const {kind, files, maxWorkers, reportNumber} = expected;
        const reportFile = join(reportDirectory, `${receipt.id}-${kind}-${reportNumber}.json`);
        if (
          JSON.stringify(command.selectedFiles) !== JSON.stringify(files) ||
          command.reportFile !== reportFile ||
          (kind === 'headless' && !validateHeadlessLock(command.headlessLock)) ||
          JSON.stringify(command.arguments) !==
            JSON.stringify(buildTestChunkArguments({kind, files, maxWorkers, reportFile}))
        )
          return false;
        const evidence = receipt.inventories[kind].reports.find(item => item?.file === reportFile);
        if (evidence?.outcome !== 'passed') return false;
        const {contents, report} = readQualificationReport(evidence, reportFile);
        const result = reconcileTestReport(rootDirectory, files, report, kind, {
          requirePassingAssertion: kind === 'node',
          area: expected.area
        });
        if (
          contents.byteLength !== evidence.byteLength ||
          !isDeepStrictEqual(getTestReportSummary(report), evidence.summary) ||
          !isDeepStrictEqual(result.deviceEvidence, evidence.deviceEvidence) ||
          !isDeepStrictEqual(result.backendEvidence, evidence.backendEvidence)
        )
          return false;
        actualSuites[kind].push(...result.suites);
      } else if (expected.label === 'typecheck-tests') {
        const summaryFile = join(reportDirectory, `${receipt.id}-typecheck-tests-summary.json`);
        if (
          !qualificationFileMatches(receipt.typecheckTests?.summaryFile, summaryFile) ||
          JSON.stringify(command.arguments) !==
            JSON.stringify(buildTypecheckTestsArguments(summaryFile)) ||
          !isDeepStrictEqual(
            receipt.typecheckTests,
            readTypecheckTestsEvidence(summaryFile, rootDirectory)
          )
        )
          return false;
      } else if (
        !isDeepStrictEqual(command.arguments, buildVerificationStepArguments(expected.label))
      )
        return false;
    }
    return (
      isDeepStrictEqual(node.suites, actualSuites.node) &&
      isDeepStrictEqual(headless.suites, actualSuites.headless)
    );
  } catch {
    return false;
  }
}

/** Bind the stage archive bytes to full matching input evidence, leaving independent builds usable. */
export function associateReleaseQualification(receipt, identity, tarball) {
  if (!isFullQualificationReceipt(receipt, identity)) return {kind: 'build-package'};
  return {
    kind: 'full',
    receiptId: receipt.id,
    identitySha256: identity.identitySha256,
    tarballSha256: tarball.sha256,
    tarballByteLength: tarball.byteLength
  };
}
