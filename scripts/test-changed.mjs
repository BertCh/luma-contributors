// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFileSync, spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {
  appendFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statfsSync,
  statSync,
  writeFileSync
} from 'node:fs';
import {dirname, isAbsolute, join, relative, resolve, sep} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {stripVTControlCharacters} from 'node:util';
import {equalExportSignatures, isCodeFile, listExportSignature} from './test-selection/graph.mjs';
import {
  acquireHeadlessLock,
  CLEAR_STALE_LOCK_COMMAND,
  clearStaleHeadlessLock,
  getHeadlessLockPath
} from './test-selection/headless-lock.mjs';
import {getSlowFiles} from './test-selection/tiers.mjs';
import {
  getChildNodeOptions,
  isReactSpatialAnalysisNodeSpec,
  listCommandGroupProcesses,
  listTestFiles,
  matchProcessIdentities,
  readProcessTable,
  readTreeRSS,
  reconcileTestReport,
  signalMatchingProcesses
} from './verification-policy.mjs';

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const TIERS = ['static', 'focused', 'affected', 'broad'];
const PROJECTS = ['node', 'headless'];
const SPEC_PATTERN = /\.spec\.[jt]sx?$/;
const TEST_FAMILY_PATTERN = /^(?:modules\/[^/]+\/)?test\//;
const PERCEPTION_EXAMPLE_PATTERN = /^examples\/perception\//;
const MODULE_TEST_HELPER_PATTERN = /^modules\/[^/]+\/test\//;
// The scoped source project in typecheck-tests only accepts module implementation files.
const MODULE_SOURCE_PATTERN = /^modules\/[^/]+\/src\/.+\.tsx?$/;
const CONTRIBUTOR_CONTRACT_CHECK = 'check-contributor-contract';
const CONTRIBUTOR_CONTRACT_INPUTS =
  /^(?:scripts\/(?:check-contributor-contract\.mjs|contributor-contract-[^/]+\.mjs|contributor-contract-baseline\.json|luma-binding-origins\.mjs)|dev-docs\/contributor-contract\.md)$/;
const SCOPED_CONTRACT_NOTE =
  'scoped: cross-file findings outside the changed files are not checked; run the unscoped check (tier affected or yarn verify)';
const NODE_CHUNK_SIZE = 150;
const HEADLESS_CHUNK_SIZE = 60;
const GIBIBYTE = 1024 ** 3;
const MAXIMUM_RSS_GIBIBYTES = 12;
const MINIMUM_FREE_DISK_GIBIBYTES = 8;
const REPORT_DIRECTORY = '.typecheck/tiers';
const SELECTION_MISSING = 'selection library or rules missing; run yarn verify or restore them';
const TYPECHECK_RETRY_MILLISECONDS = 10_000;
const TYPECHECK_RETRY_LIMIT_MILLISECONDS = 10 * 60_000;

const FLAGS = new Map([
  ['--staged', 'staged'],
  ['--node-only', 'nodeOnly'],
  ['--headless-only', 'headlessOnly'],
  ['--no-lint', 'noLint'],
  ['--no-typecheck', 'noTypecheck'],
  ['--dry-run', 'dryRun'],
  ['--json', 'json'],
  ['--slow', 'slow'],
  ['--no-lock-wait', 'noLockWait'],
  ['--clear-stale-lock', 'clearStaleLock'],
  ['--force', 'force'],
  ['--require-headless', 'requireHeadless'],
  ['--run-full', 'runFull'],
  ['--help', 'help']
]);
const VALUES = new Map([
  ['--tier', 'tier'],
  ['--base', 'base'],
  ['--explain', 'explain'],
  ['--family', 'family'],
  ['--root', 'root'],
  ['--max-headless', 'maximumHeadless'],
  ['--max-node', 'maximumNode'],
  ['--budget', 'headlessSeconds'],
  ['--lock-wait', 'lockWaitMilliseconds'],
  ['--max-rss-gib', 'maximumRSS'],
  ['--minimum-free-disk-gib', 'minimumDisk']
]);

class UsageError extends Error {
  exitCode = 64;
}

export function parseDuration(value) {
  const match = /^(\d+(?:\.\d+)?)([sm]?)$/.exec(value);
  const seconds = match && Number(match[1]) * (match[2] === 'm' ? 60 : 1);
  if (seconds === null || !Number.isFinite(seconds))
    throw new UsageError(`Invalid duration: ${value}; use seconds or minutes (e.g. 90s or 10m)`);
  return seconds;
}

function parseNumber(value, option, {minimum = 0, maximum, integer = false} = {}) {
  const number = Number(value);
  if (
    !/^\d+(?:\.\d+)?$/.test(value) ||
    !Number.isFinite(number) ||
    number < minimum ||
    (maximum !== undefined && (number <= 0 || number > maximum)) ||
    (integer && !Number.isSafeInteger(number))
  ) {
    const range =
      maximum !== undefined ? `at most ${maximum} and greater than zero` : `at least ${minimum}`;
    throw new UsageError(`${option} must be a ${integer ? 'whole ' : ''}number ${range}: ${value}`);
  }
  return number;
}

export function parseArguments(arguments_) {
  const options = {
    tier: 'focused',
    root: ROOT,
    maximumRSS: MAXIMUM_RSS_GIBIBYTES,
    minimumDisk: MINIMUM_FREE_DISK_GIBIBYTES,
    lockWaitMilliseconds: Infinity,
    timingDirectories: []
  };
  const seen = new Set();
  for (let index = 0; index < arguments_.length; index++) {
    const option = arguments_[index] === '--plan' ? '--dry-run' : arguments_[index];
    if (option !== '--timings' && seen.has(option))
      throw new UsageError(`Duplicate option: ${option}`);
    seen.add(option);
    if (FLAGS.has(option)) {
      options[FLAGS.get(option)] = true;
      continue;
    }
    if (option === '--files') {
      const files = [];
      while (arguments_[index + 1] && !arguments_[index + 1].startsWith('--'))
        files.push(arguments_[++index]);
      if (!files.length) throw new UsageError('Missing paths for --files');
      options.files = files;
      continue;
    }
    if (option !== '--timings' && !VALUES.has(option))
      throw new UsageError(`Unknown option: ${option}`);
    const value = arguments_[index + 1];
    if (!value || value.startsWith('--')) throw new UsageError(`Missing value for ${option}`);
    if (option === '--timings') options.timingDirectories.push(value);
    else options[VALUES.get(option)] = value;
    index++;
  }

  if (options.force && !options.clearStaleLock)
    throw new UsageError('--force requires --clear-stale-lock');
  if (
    options.clearStaleLock &&
    [...seen].some(
      option => !['--clear-stale-lock', '--force', '--root', '--help'].includes(option)
    )
  )
    throw new UsageError(
      '--clear-stale-lock cannot be combined with test selection or run options'
    );
  if (!TIERS.includes(options.tier)) throw new UsageError(`Unknown tier: ${options.tier}`);
  for (const exclusive of [
    ['--files', '--staged', '--slow', '--family'],
    ['--base', '--staged', '--slow', '--family'],
    ['--node-only', '--headless-only'],
    ['--lock-wait', '--no-lock-wait']
  ]) {
    const used = exclusive.filter(option => seen.has(option));
    if (used.length > 1) throw new UsageError(`Options cannot be combined: ${used.join(', ')}`);
  }
  if (
    (options.slow || options.family) &&
    ['--max-node', '--max-headless', '--budget'].some(option => seen.has(option))
  )
    throw new UsageError(
      '--max-node, --max-headless and --budget cannot be used with --slow or --family'
    );
  if (seen.has('--budget')) options.headlessSeconds = parseDuration(options.headlessSeconds);
  if (seen.has('--lock-wait')) {
    options.lockWaitMilliseconds = parseDuration(options.lockWaitMilliseconds) * 1000;
    if (!Number.isFinite(options.lockWaitMilliseconds))
      throw new UsageError('--lock-wait is too large');
  }
  if (options.noLockWait) options.lockWaitMilliseconds = 0;
  if (seen.has('--max-node'))
    options.maximumNode = parseNumber(options.maximumNode, '--max-node', {integer: true});
  if (seen.has('--max-headless'))
    options.maximumHeadless = parseNumber(options.maximumHeadless, '--max-headless', {
      integer: true
    });
  if (seen.has('--max-rss-gib'))
    options.maximumRSS = parseNumber(options.maximumRSS, '--max-rss-gib', {
      maximum: MAXIMUM_RSS_GIBIBYTES
    });
  if (seen.has('--minimum-free-disk-gib'))
    options.minimumDisk = parseNumber(options.minimumDisk, '--minimum-free-disk-gib', {
      minimum: MINIMUM_FREE_DISK_GIBIBYTES
    });
  return options;
}

function sortChanges(changed) {
  return [...new Map(changed.map(change => [change.path, change])).values()].sort((left, right) =>
    comparePaths(left.path, right.path)
  );
}

export function parseNameStatus(contents) {
  // Git's NUL format preserves whitespace, tabs and newlines in paths.
  const records = contents.includes('\0')
    ? contents.split('\0')
    : contents.split(/\r?\n/).flatMap(line => line.split('\t'));
  const changed = [];
  for (let index = 0; index < records.length && records[index]; ) {
    const status = records[index++][0];
    const path = records[index++];
    if (status === 'R') changed.push({path: records[index++], status, previousPath: path});
    else if (status === 'C') changed.push({path: records[index++], status: 'A'});
    else changed.push({path, status: status === 'A' || status === 'D' ? status : 'M'});
  }
  return sortChanges(changed);
}

function comparePaths(left, right) {
  return left < right ? -1 : Number(left > right);
}

function toRepositoryPath(root, file) {
  return relative(root, resolve(root, file)).split(sep).join('/');
}

function isOutsideRepository(path) {
  return path === '..' || path.startsWith('../') || isAbsolute(path);
}

function normalizePath(root, file) {
  const path = toRepositoryPath(root, file);
  if (!path || isOutsideRepository(path))
    throw new UsageError(`Expected a path inside the repository: ${file}`);
  // For a missing file, validate the nearest existing parent as well.
  let existing = resolve(root, path);
  while (!existsSync(existing) && existing !== root) existing = dirname(existing);
  if (isOutsideRepository(toRepositoryPath(root, realpathSync(existing))))
    throw new UsageError(`Path resolves outside the repository: ${file}`);
  return path;
}

function getOutsidePathReason(root, path) {
  try {
    normalizePath(root, path);
    return undefined;
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    return error.message;
  }
}

function isDirectory(path) {
  return statSync(path, {throwIfNoEntry: false})?.isDirectory() ?? false;
}

export function resolveFamilyDirectory(root, family) {
  root = realpathSync(resolve(root));
  if (family.includes('/') || family.includes(sep) || isAbsolute(family)) {
    const path = normalizePath(root, family);
    if (
      (/^modules\/[^/]+\/test(?:\/|$)/.test(path) || PERCEPTION_EXAMPLE_PATTERN.test(path)) &&
      isDirectory(join(root, path))
    )
      return path;
    throw new UsageError(`Unknown test family directory: ${family}`);
  }
  const modules = join(root, 'modules');
  const candidates = isDirectory(modules)
    ? readdirSync(modules, {withFileTypes: true})
        .filter(entry => entry.isDirectory())
        .flatMap(entry => [
          `modules/${entry.name}/test/${family}`,
          ...(entry.name === family ? [`modules/${entry.name}/test`] : [])
        ])
        .filter(path => isDirectory(join(root, path)))
        .sort(comparePaths)
    : [];
  if (candidates.length === 1) return normalizePath(root, candidates[0]);
  if (candidates.length > 1)
    throw new UsageError(`Ambiguous test family ${family}: ${candidates.join(', ')}`);
  throw new UsageError(`Unknown test family: ${family}`);
}

function readGit(root, arguments_) {
  return execFileSync('git', arguments_, {
    cwd: root,
    encoding: 'utf8',
    env: {...process.env, GIT_OPTIONAL_LOCKS: '0'},
    stdio: ['ignore', 'pipe', 'pipe'],
    maxBuffer: 32 * 1024 * 1024
  });
}

function readMergeBase(root, reference) {
  try {
    return readGit(root, ['merge-base', '--', reference, 'HEAD']).trim();
  } catch {
    throw new UsageError(`Cannot find a merge base with HEAD for ${reference}`);
  }
}

function readTrackedPaths(root) {
  try {
    if (readGit(root, ['rev-parse', '--is-inside-work-tree']).trim() === 'true')
      return new Set(readGit(root, ['ls-files', '-z']).split('\0').filter(Boolean));
  } catch {
    // Explicit file selection also works in staging directories without Git.
  }
  return undefined;
}

function discoverChanges(root, options) {
  if (options.slow) return {base: {mode: 'slow'}, changed: []};
  if (options.family) return {base: {mode: 'family'}, changed: []};
  if (options.files) {
    const changed = options.files.map(file => {
      const path = normalizePath(root, file);
      const information = statSync(join(root, path), {throwIfNoEntry: false});
      if (information?.isDirectory()) throw new UsageError(`Expected a file: ${file}`);
      return {path, status: information ? 'M' : 'D'};
    });
    const trackedPaths = readTrackedPaths(root);
    const base =
      options.base && trackedPaths
        ? {mode: 'files', ref: options.base, mergeBase: readMergeBase(root, options.base)}
        : {mode: 'files'};
    return {base, changed: sortChanges(changed), trackedPaths};
  }

  const git = arguments_ => readGit(root, arguments_);
  const head = git(['rev-parse', 'HEAD']).trim();
  const diff = ['diff', '--name-status', '-z', '-M'];
  const ignoredGitPaths = [];
  function markOutsidePath(change) {
    const reason = getOutsidePathReason(root, change.path);
    if (!reason) return change;
    ignoredGitPaths.push({path: change.path, reason});
    return {...change, outsideRepository: true};
  }
  if (options.staged) {
    return {
      base: {mode: 'staged', head},
      changed: parseNameStatus(git([...diff, '--cached'])).map(markOutsidePath),
      ignoredGitPaths
    };
  }

  let base = {mode: 'head', head};
  if (options.base) {
    base = {mode: 'base', head, ref: options.base, mergeBase: readMergeBase(root, options.base)};
  }
  const changed = parseNameStatus(git([...diff, base.mergeBase ?? 'HEAD', '--']));
  const tracked = new Set(changed.map(change => change.path));
  const untracked = new Set(
    git(['ls-files', '--others', '--exclude-standard', '-z']).split('\0').filter(Boolean)
  );
  const merged = [
    ...changed,
    ...[...untracked].filter(path => !tracked.has(path)).map(path => ({path, status: 'A'}))
  ];
  // Check containment before touching the working file, including recreated staged deletions.
  return {
    base,
    changed: sortChanges(
      merged
        .map(markOutsidePath)
        .map(change =>
          change.status === 'D' &&
          !change.outsideRepository &&
          untracked.has(change.path) &&
          existsSync(join(root, change.path))
            ? {...change, status: 'M'}
            : change
        )
    ),
    ignoredGitPaths
  };
}

function addExportChanges(root, base, changed, readExportSignature, trackedPaths) {
  if (typeof readExportSignature !== 'function') return changed;
  const explicit = base.mode === 'files';
  return changed.map(change => {
    const {path, status, previousPath, outsideRepository} = change;
    // An explicit deletion may already be staged and missing from the index. Check its baseline.
    if (
      outsideRepository ||
      (explicit
        ? !trackedPaths || (status !== 'D' && !trackedPaths.has(path))
        : !['M', 'R', 'D'].includes(status))
    )
      return change;
    if (!isCodeFile(path))
      return explicit && trackedPaths.has(path)
        ? {...change, exportsChanged: false, previousExportNames: []}
        : change;

    const oldPath = explicit ? `./${path}` : (previousPath ?? path);
    const oldObject = `${base.mergeBase ?? 'HEAD'}:${oldPath}`;
    let oldText;
    try {
      oldText = readGit(root, ['show', oldObject]);
    } catch (error) {
      if (!explicit || status === 'D' || error.status !== 128) return change;
      // A tracked file can have no entry in the baseline, for example a staged addition.
      oldText = '';
    }
    const before = readExportSignature(oldText, previousPath ?? path);
    const previousExportNames = [...before.keys()].sort(comparePaths);
    if (status === 'D') return {...change, exportsChanged: true, previousExportNames};
    let newText;
    try {
      newText =
        base.mode === 'staged'
          ? readGit(root, ['show', `:${path}`])
          : readFileSync(join(root, path), 'utf8');
    } catch {
      return change;
    }
    const exportsChanged = !equalExportSignatures(before, readExportSignature(newText, path));
    return {...change, exportsChanged, previousExportNames};
  });
}

export function chunkFiles(files, maximumFiles, directoryOrder = false) {
  if (!Number.isSafeInteger(maximumFiles) || maximumFiles < 1)
    throw new RangeError('Chunk size must be a positive integer');
  const sorted = [...files].sort(
    (left, right) =>
      (directoryOrder ? comparePaths(dirname(left), dirname(right)) : 0) ||
      comparePaths(left, right)
  );
  const chunks = [];
  for (let index = 0; index < sorted.length; index += maximumFiles)
    chunks.push(sorted.slice(index, index + maximumFiles));
  return chunks;
}

function mapReportedSuite(root, name) {
  const absolute = resolve(root, name);
  let canonical = absolute;
  try {
    canonical = realpathSync(absolute);
  } catch (error) {
    if (error.code !== 'ENOENT' && error.code !== 'ENOTDIR') throw error;
    // Historical reports can outlive their checkout or the source file.
  }
  const path = toRepositoryPath(root, canonical);
  if (!isOutsideRepository(path)) return path;
  const components = canonical.split(sep);
  const modulesIndex = components.lastIndexOf('modules');
  return modulesIndex < 0 ? undefined : components.slice(modulesIndex).join('/');
}

export function readHeadlessDurations(root, additionalDirectories = []) {
  const directories = [
    ...new Set(
      ['.typecheck/verify', ...additionalDirectories]
        .map(directory => resolve(root, directory))
        .filter(isDirectory)
        .map(directory => realpathSync(directory))
    )
  ];
  const reports = directories
    .flatMap(directory =>
      readdirSync(directory, {withFileTypes: true})
        .filter(
          entry => entry.isFile() && entry.name.includes('headless') && entry.name.endsWith('.json')
        )
        .map(entry => {
          const file = join(directory, entry.name);
          return {file, modified: statSync(file, {throwIfNoEntry: false})?.mtimeMs ?? 0};
        })
    )
    .sort((left, right) => right.modified - left.modified || comparePaths(left.file, right.file));
  const durations = new Map();
  let reportCount = 0;
  for (const {file} of reports) {
    let report;
    try {
      report = JSON.parse(readFileSync(file, 'utf8'));
    } catch {
      // A viewer can run alongside verify while a report is being written.
      continue;
    }
    if (!Array.isArray(report?.testResults)) continue;
    reportCount++;
    for (const suite of report.testResults) {
      if (typeof suite?.name !== 'string') continue;
      const path = mapReportedSuite(root, suite.name);
      if (!path || durations.has(path)) continue;
      if (
        Number.isFinite(suite.startTime) &&
        Number.isFinite(suite.endTime) &&
        suite.endTime >= suite.startTime
      ) {
        durations.set(path, (suite.endTime - suite.startTime) / 1000);
        continue;
      }
      if (!Array.isArray(suite.assertionResults)) continue;
      const measured = suite.assertionResults
        .map(assertion => assertion?.duration)
        .filter(duration => Number.isFinite(duration) && duration >= 0);
      if (measured.length)
        durations.set(path, measured.reduce((total, duration) => total + duration, 0) / 1000);
    }
  }
  return {durations, reportCount, directories};
}

function selectDirectly(testFiles, matches, reason) {
  const node = testFiles.node.filter(file => matches(file, 'node'));
  const headless = testFiles.headless.filter(file => matches(file, 'headless'));
  return {
    node,
    headless,
    reasons: [reason],
    escalation: null,
    deferredSlow: [],
    dropped: [],
    typecheckRoots: [],
    lintFiles: [],
    checks: [],
    steps: [],
    uncovered: [],
    explanations: Object.fromEntries([...node, ...headless].map(file => [file, [reason]]))
  };
}

function getSelectionFiles(root, environment) {
  const override = environment.LUMA_CONTRIBUTORS_TEST_SELECTOR;
  const selectorPath = override
    ? resolve(root, override)
    : join(root, 'scripts/test-selection/select.mjs');
  const rulesPath = join(root, 'scripts/test-selection-rules.json');
  if (!existsSync(selectorPath) || (!override && !existsSync(rulesPath)))
    throw new Error(SELECTION_MISSING);
  return {override, selectorPath, rulesPath};
}

async function loadSelector(root, {override, selectorPath, rulesPath}, base, changed) {
  const graphPath = join(root, 'scripts/test-selection/graph.mjs');
  const graphModule =
    !override || ((base.head || base.mode === 'files') && existsSync(graphPath))
      ? await import(pathToFileURL(graphPath).href)
      : {};
  let readExportSignature = graphModule.listExportSignature;
  if (!readExportSignature && graphModule.listExportNames) {
    // A selector override may still provide the names-only reader.
    readExportSignature = (text, path) => {
      const signature = listExportSignature(text, path);
      return new Map(
        graphModule.listExportNames(text, path).map(name => [name, signature.get(name) ?? 'static'])
      );
    };
  }

  const selector = await import(pathToFileURL(selectorPath).href);
  const loadDependencyGraph = override
    ? selector.loadDependencyGraph
    : graphModule.loadDependencyGraph;
  const readSelectionRules = selector.readSelectionRules ?? selector.loadSelectionRules;
  const rules = !existsSync(rulesPath)
    ? {}
    : readSelectionRules
      ? await readSelectionRules(root)
      : JSON.parse(readFileSync(rulesPath, 'utf8'));
  const graph = loadDependencyGraph
    ? await loadDependencyGraph({
        root,
        cacheFile: join(root, '.typecheck/selection/graph-cache.json'),
        changedPaths: [
          ...new Set(
            changed.flatMap(({path, previousPath, outsideRepository}) => [
              ...(!outsideRepository ? [path] : []),
              ...(previousPath && !getOutsidePathReason(root, previousPath) ? [previousPath] : [])
            ])
          )
        ]
      })
    : undefined;
  return {
    source: override ? 'override' : 'library',
    selectTests: selector.selectTests,
    readExportSignature,
    rules,
    graph
  };
}

async function selectTypecheckRoots(root, specFiles, ruleRoots, changed) {
  const candidates = [
    ...new Set([
      ...specFiles,
      ...ruleRoots,
      ...changed.filter(change => change.status !== 'D').map(change => change.path)
    ])
  ].sort(comparePaths);
  const plannedSpecs = new Set([...specFiles, ...ruleRoots]);
  const selectorRoots = new Set(ruleRoots);
  const script = 'scripts/typecheck-tests.mjs';
  const content = existsSync(join(root, script)) ? readFileSync(join(root, script), 'utf8') : '';
  const supportsRoots = /['"]--roots['"]/.test(content);
  const supportsSourceRoots = /['"]--source-roots['"]/.test(content);
  const supportsSummaryFile = /['"]--summary-file['"]/.test(content);
  const supportsWait = /['"]--wait['"]/.test(content);
  const specs = [];
  const sources = [];
  const helperFiles = [];
  const exclusions = [];
  const crossTreeRoots = [];
  for (const file of candidates) {
    if (getOutsidePathReason(root, file)) {
      exclusions.push({file, reason: 'resolves outside the repository'});
    } else if (MODULE_SOURCE_PATTERN.test(file) && !file.endsWith('.d.ts')) {
      if (supportsRoots && !supportsSourceRoots)
        exclusions.push({file, reason: 'typecheck-tests --source-roots not available'});
      else sources.push(file);
    } else if (
      isReactSpatialAnalysisNodeSpec(file) ||
      ((TEST_FAMILY_PATTERN.test(file) || PERCEPTION_EXAMPLE_PATTERN.test(file)) &&
        SPEC_PATTERN.test(file))
    ) {
      if (plannedSpecs.has(file)) specs.push(file);
    } else if (MODULE_TEST_HELPER_PATTERN.test(file)) {
      helperFiles.push(file);
    } else if (selectorRoots.has(file) && /^(?:examples|website)\//.test(file)) {
      crossTreeRoots.push(file);
    } else {
      exclusions.push({file, reason: 'outside spec and module source roots'});
    }
  }
  const owedSteps = [];
  if (crossTreeRoots.length) {
    const projects = await findTypecheckProjects(root, crossTreeRoots);
    for (const file of crossTreeRoots) {
      const command = projects.get(file);
      const detail = command ?? 'not compiled by any gate';
      owedSteps.push(`${file}: ${detail}`);
      exclusions.push({file, reason: command ? `requires ${command}` : detail});
    }
    exclusions.sort((left, right) => comparePaths(left.file, right.file));
  }
  return {
    script,
    specs,
    sources,
    helperFiles,
    exclusions,
    owedSteps,
    supportsRoots,
    supportsSourceRoots,
    supportsSummaryFile,
    supportsWait
  };
}

async function findTypecheckProjects(root, files) {
  const {default: typescript} = await import('typescript');
  const configPaths = typescript.sys
    .readDirectory(
      root,
      ['.json'],
      ['**/node_modules/**', '**/dist/**', '**/.typecheck/**'],
      [
        'tsconfig*.json',
        'examples/**/tsconfig*.json',
        'website/**/tsconfig*.json',
        'modules/**/tsconfig*.json'
      ]
    )
    .map(file => toRepositoryPath(root, file))
    .sort(
      (left, right) => right.split('/').length - left.split('/').length || comparePaths(left, right)
    );
  const projects = new Map();
  const pending = new Set(files);
  for (const configPath of configPaths) {
    if (!pending.size) break;
    if (getOutsidePathReason(root, configPath)) continue;
    const parsed = typescript.getParsedCommandLineOfConfigFile(
      join(root, configPath),
      {},
      {
        ...typescript.sys,
        onUnRecoverableConfigFileDiagnostic: () => {}
      }
    );
    if (!parsed || parsed.errors.length || parsed.options.noCheck) continue;
    const argument = /^[\w./-]+$/.test(configPath)
      ? configPath
      : `'${configPath.replaceAll("'", "'\\''")}'`;
    for (const name of parsed.fileNames) {
      const file = toRepositoryPath(root, name);
      if (pending.delete(file)) projects.set(file, `yarn tsc -p ${argument} --noEmit`);
    }
  }
  return projects;
}

function formatTypecheckNotes({helperFiles, exclusions}) {
  const notes = [];
  if (helperFiles.length)
    notes.push(
      `typecheck: helper files checked only through importing specs: ${helperFiles.length}`
    );
  for (const {file, reason} of exclusions)
    notes.push(`typecheck: not typechecked by tiers: ${file} (${reason})`);
  return notes;
}

function planContributorContract(root, tier, changed, checks) {
  if (
    ['family', 'slow'].includes(tier) &&
    !changed.some(({path}) => /^modules\/[^/]+\/src\//.test(path))
  )
    return {scope: 'full', paths: [], skipReason: 'not applicable: no source files changed'};
  const checkerInputsChanged = changed.some(
    ({path, previousPath}) =>
      CONTRIBUTOR_CONTRACT_INPUTS.test(path) ||
      (previousPath && CONTRIBUTOR_CONTRACT_INPUTS.test(previousPath))
  );
  if (checkerInputsChanged || !['static', 'focused'].includes(tier))
    return {scope: 'full', paths: []};
  if (!checks.includes(CONTRIBUTOR_CONTRACT_CHECK)) return undefined;

  const paths = changed
    .filter(
      ({path, status, outsideRepository}) =>
        status !== 'D' &&
        !outsideRepository &&
        path.startsWith('modules/analysis/src/') &&
        !getOutsidePathReason(root, path) &&
        statSync(join(root, path), {throwIfNoEntry: false})?.isFile()
    )
    .map(({path}) => path);
  return paths.length
    ? {scope: 'paths', paths, note: SCOPED_CONTRACT_NOTE}
    : {scope: 'paths', paths, skipReason: 'not applicable: no source files changed'};
}

export async function buildPlan(options, environment = process.env) {
  const root = realpathSync(resolve(options.root));
  try {
    getChildNodeOptions(environment.NODE_OPTIONS ?? '');
  } catch (error) {
    throw new UsageError(error.message);
  }
  checkFreeDisk(root, options.minimumDisk);
  const selectionFiles = getSelectionFiles(root, environment);
  const testFiles = Object.fromEntries(
    PROJECTS.map(project => [project, listTestFiles(root, project, environment)])
  );
  const inventoryCount = testFiles.node.length + testFiles.headless.length;
  const discovery = discoverChanges(root, options);
  const {base, ignoredGitPaths = [], trackedPaths} = discovery;
  let {changed} = discovery;
  const {durations, reportCount, directories} = readHeadlessDurations(root, [
    ...options.timingDirectories,
    ...(environment.LUMA_CONTRIBUTORS_TIMING_REPORTS ?? '').split(':').filter(Boolean)
  ]);
  const requestedTier = options.slow ? 'slow' : options.family ? 'family' : options.tier;
  let selection;
  let selectionSource;
  if (options.slow) {
    const slowFiles = Object.fromEntries(
      PROJECTS.map(project => [project, [...getSlowFiles(root, project)]])
    );
    selection = selectDirectly(slowFiles, () => true, 'listed in test/test-tiers.json');
    selectionSource = 'slow manifest';
  } else if (options.family) {
    const family = resolveFamilyDirectory(root, options.family);
    selection = selectDirectly(testFiles, file => file.startsWith(`${family}/`), `in ${family}`);
    selectionSource = 'family inventory';
  } else {
    const {
      source,
      selectTests,
      graph,
      readExportSignature,
      rules = {}
    } = await loadSelector(root, selectionFiles, base, changed);
    changed = addExportChanges(
      root,
      base,
      changed,
      readExportSignature ?? (trackedPaths ? listExportSignature : undefined),
      trackedPaths
    );
    selectionSource = source;
    const slowFiles = new Set(PROJECTS.flatMap(project => [...getSlowFiles(root, project)]));
    selection = await selectTests({
      changed,
      tier: requestedTier,
      rules,
      graph,
      testFiles,
      slowFiles,
      budget: {
        maxNode: options.maximumNode,
        maxHeadless: options.maximumHeadless,
        headlessSeconds: options.headlessSeconds,
        durations
      }
    });
  }

  const node = [...selection.node].sort(comparePaths);
  const headless = [...selection.headless].sort(comparePaths);
  const typecheck = await selectTypecheckRoots(
    root,
    [...node, ...headless],
    selection.typecheckRoots,
    changed
  );
  const unknownHeadless = headless.filter(file => !durations.has(file)).length;
  const measuredHeadlessSeconds = headless.reduce(
    (total, file) => total + (durations.get(file) ?? 0),
    0
  );
  const tier = selection.tier ?? requestedTier;
  const contributorContract = planContributorContract(root, tier, changed, selection.checks);
  const checks =
    contributorContract && !selection.checks.includes(CONTRIBUTOR_CONTRACT_CHECK)
      ? [...selection.checks, CONTRIBUTOR_CONTRACT_CHECK]
      : selection.checks;
  return {
    ...selection,
    tier,
    requestedTier,
    root,
    options,
    base,
    changed,
    ignoredGitPaths,
    selectionSource,
    inventoryCount,
    node,
    headless,
    checks,
    steps: [...new Set([...selection.steps, ...typecheck.owedSteps])],
    contributorContract,
    deferredStructure: selection.deferredStructure ?? [],
    typecheck,
    typecheckRoots: [...typecheck.specs, ...typecheck.sources].sort(comparePaths),
    typecheckHelperFiles: typecheck.helperFiles,
    notTypechecked: typecheck.exclusions.map(({file}) => file),
    noBrowser: environment.LUMA_CONTRIBUTORS_NO_BROWSER === '1',
    lintFiles: selection.lintFiles.filter(file => !getOutsidePathReason(root, file)),
    estimates: {
      nodeSeconds: node.length ? 10 + 0.8 * node.length : 0,
      headlessSeconds:
        measuredHeadlessSeconds + 3 * Math.ceil(headless.length / HEADLESS_CHUNK_SIZE),
      unknownHeadless,
      reportCount,
      timingDirectories: directories,
      filesWithTimings: durations.size
    }
  };
}

function formatPartialLine(plan) {
  return `PARTIAL (tier ${plan.tier}): selected ${plan.node.length + plan.headless.length} of ${plan.inventoryCount} specs; not a merge gate`;
}

function hasSelectedTests(plan) {
  return plan.node.length > 0 || plan.headless.length > 0;
}

function getEmptyInventoryExitCode(plan) {
  return ['family', 'slow'].includes(plan.tier) && !hasSelectedTests(plan) ? 4 : 0;
}

function formatOwedSteps(steps) {
  return `owed (not run by tiers): ${steps.join(', ') || 'none'}`;
}

function formatEscalation(plan) {
  const escalation = plan.escalation;
  if (!escalation) return null;
  const reasons = (escalation.reasons ?? plan.reasons).join('; ');
  const detail = reasons ? ` (${reasons})` : '';
  if (escalation.tier === 'full') return `escalation: run yarn verify${detail}`;
  return `escalation: ${escalation.suggested ? 'suggested ' : ''}${escalation.tier}${detail}`;
}

export function formatPlan(plan) {
  const lines = [`changed files (${plan.changed.length}):`];
  for (const change of plan.changed)
    lines.push(
      `  ${change.status} ${change.previousPath ? `${change.previousPath} -> ` : ''}${change.path}`
    );
  for (const {path, reason} of plan.ignoredGitPaths)
    lines.push(`git path kept for selection only: ${path} (${reason})`);
  lines.push(
    `tier: ${plan.tier}${plan.requestedTier === plan.tier ? '' : ` (raised from ${plan.requestedTier})`}`
  );
  for (const reason of plan.reasons) lines.push(`  ${reason}`);
  const escalation = formatEscalation(plan);
  if (escalation) lines.push(escalation);
  lines.push(`selection: ${plan.selectionSource}`);
  function listFiles(label, files, {limit = files.length, describe = () => ''} = {}) {
    lines.push(`${label} (${files.length}):`);
    for (const file of files.slice(0, limit)) {
      const reason = describe(file);
      lines.push(`  ${file}${reason ? ` — ${reason}` : ''}`);
    }
    if (limit < files.length) lines.push(`  … ${files.length - limit} more`);
  }
  const previewLimit = plan.options.dryRun ? Infinity : 10;
  const typecheckLabel = plan.options.noTypecheck
    ? 'typecheck roots [disabled]'
    : 'typecheck roots';
  listFiles(typecheckLabel, plan.typecheckRoots, {limit: previewLimit});
  if (plan.options.dryRun && !plan.options.noTypecheck)
    lines.push(...formatTypecheckNotes(plan.typecheck));
  for (const [label, values, disabled] of [
    ['lint files', plan.lintFiles, plan.options.noLint],
    ['checks', plan.checks, false]
  ]) {
    listFiles(`${label}${disabled ? ' [disabled]' : ''}`, values);
  }
  const contract = plan.contributorContract;
  if (contract) {
    const estimate = contract.scope === 'paths' ? 'scoped (about 3 s)' : 'unscoped (about 6.5 min)';
    lines.push(
      `${CONTRIBUTOR_CONTRACT_CHECK}: ${contract.skipReason ? `SKIPPED (${contract.skipReason})` : estimate}`
    );
    if (plan.options.dryRun && contract.note) lines.push(`  ${contract.note}`);
  }
  for (const project of PROJECTS) {
    listFiles(`${project} specs`, plan[project], {
      limit: previewLimit,
      describe: file => (plan.options.dryRun ? plan.explanations[file]?.[0]?.split('\n')[0] : '')
    });
  }
  const {maximumNode, maximumHeadless, headlessSeconds} = plan.options;
  const limits = [
    maximumNode === undefined ? null : `Node count limit ${maximumNode}`,
    maximumHeadless === undefined ? null : `headless count limit ${maximumHeadless}`,
    headlessSeconds === undefined ? null : `headless time limit ${headlessSeconds} s`
  ].filter(Boolean);
  if (limits.length) {
    lines.push(`budget: ${limits.join(', ')}`);
    const liveChanges = new Set(
      plan.changed.filter(change => change.status !== 'D').map(change => change.path)
    );
    const kept = [...plan.node, ...plan.headless].filter(
      file => liveChanges.has(file) || plan.explanations[file]?.includes('changed spec')
    );
    listFiles('budget: changed specs kept', kept);
  }
  const estimates = plan.estimates;
  lines.push(`node ETA: ${estimates.nodeSeconds.toFixed(1)} s`);
  lines.push(
    `headless ETA: ${estimates.headlessSeconds.toFixed(1)} s${estimates.unknownHeadless ? ' (measured files and chunk startup only)' : ''}`
  );
  if (estimates.unknownHeadless) lines.push(`ETA unknown for ${estimates.unknownHeadless} files`);
  lines.push(
    `headless timings: ${estimates.filesWithTimings} files from ${estimates.reportCount} reports`
  );
  lines.push(`timing directories read: ${estimates.timingDirectories.join(', ') || 'none'}`);
  if (!estimates.reportCount) lines.push('No headless timing reports found');
  listFiles('deferred slow', plan.deferredSlow);
  listFiles('deferred structure', plan.deferredStructure, {
    describe: file => plan.explanations[file]?.join('; ')
  });
  listFiles('dropped', plan.dropped, {
    describe: file => plan.explanations[file]?.join('; ')
  });
  listFiles('uncovered', plan.uncovered);
  lines.push(formatOwedSteps(plan.steps));
  if (plan.options.dryRun && !hasSelectedTests(plan)) lines.push('no tests selected');
  lines.push(formatPartialLine(plan));
  return lines.join('\n');
}

function explainSpec(plan) {
  const path = normalizePath(plan.root, plan.options.explain);
  let disposition = 'not selected';
  if (plan.node.includes(path) || plan.headless.includes(path)) disposition = 'selected';
  else if (plan.deferredSlow.includes(path)) disposition = 'deferred slow';
  else if (plan.deferredStructure.includes(path)) disposition = 'deferred structure';
  else if (plan.dropped.includes(path)) disposition = 'dropped';
  return {path, disposition, reasons: plan.explanations[path] ?? []};
}

async function prepareFallbackTypecheck(root, configPath, files, write) {
  write('typecheck: FALLBACK scoped tsconfig (typecheck-tests --roots not available)');
  const {default: typescript} = await import('typescript');
  const configDirectory = dirname(configPath);
  const rootConfig = join(root, 'tsconfig.json');
  const parsed = typescript.getParsedCommandLineOfConfigFile(
    rootConfig,
    {},
    {
      ...typescript.sys,
      readDirectory: () => [],
      onUnRecoverableConfigFileDiagnostic: diagnostic => {
        throw new Error(typescript.flattenDiagnosticMessageText(diagnostic.messageText, '\n'));
      }
    }
  );
  const types = [...new Set([...(parsed.options.types ?? []), 'vite/client'])];
  writeFileSync(
    configPath,
    `${JSON.stringify(
      {
        extends: relative(configDirectory, rootConfig),
        include: [],
        files: files.map(file => relative(configDirectory, join(root, file))),
        compilerOptions: {noEmit: true, incremental: false, types}
      },
      null,
      2
    )}\n`
  );
  return {executable: 'yarn', arguments_: ['tsc', '-p', configPath]};
}

function getTypecheckCommands(plan, prefix, write) {
  const {root, typecheck} = plan;
  const {
    script,
    specs,
    sources,
    supportsRoots,
    supportsSourceRoots,
    supportsSummaryFile,
    supportsWait
  } = typecheck;
  const commands = [];
  const nativeSpecs = supportsRoots ? specs : [];
  const nativeSources = supportsSourceRoots ? sources : [];
  if (nativeSpecs.length || nativeSources.length) {
    const summaryFile = supportsSummaryFile ? `${prefix}-typecheck-summary.json` : undefined;
    commands.push({
      label: 'typecheck',
      files: [...nativeSpecs, ...nativeSources].sort(comparePaths),
      scoped: true,
      supportsWait,
      summaryFile,
      prepare() {
        const arguments_ = [script];
        for (const [option, files] of [
          ['roots', nativeSpecs],
          ['source-roots', nativeSources]
        ]) {
          if (!files.length) continue;
          const list = `${prefix}-${option}.txt`;
          writeFileSync(list, `${JSON.stringify(files)}\n`);
          arguments_.push(`--${option}`, list);
        }
        if (summaryFile) arguments_.push('--summary-file', summaryFile);
        if (supportsWait) arguments_.push('--wait');
        return {executable: process.execPath, arguments_};
      }
    });
  }
  if (!supportsRoots) {
    const files = [...specs, ...(supportsSourceRoots ? [] : sources)].sort(comparePaths);
    if (files.length) {
      commands.push({
        label: commands.length ? 'typecheck fallback' : 'typecheck',
        files,
        prepare: () => prepareFallbackTypecheck(root, `${prefix}-tsconfig.json`, files, write)
      });
    }
  }
  return commands;
}

function reconcileLint({stdout, stderr}) {
  const output = stripVTControlCharacters(`${stdout ?? ''}\n${stderr ?? ''}`);
  const checked = output.match(/^Checked (\d+) files?\b/m)?.[1];
  if (checked === undefined) throw new Error('Biome output has no Checked N files count');
  const checkedFiles = Number(checked);
  return checkedFiles === 0
    ? {checkedFiles, outcome: 'skipped', reason: 'no lintable files'}
    : {checkedFiles};
}

function getPrintedTypecheckDrops(root, stdout) {
  const drops = [...stdout.matchAll(/^typecheck-tests: excluded from typecheck: (.+)$/gm)];
  if (!drops.length) return [];
  const exclusionsFile = join(root, 'test/spec-exclusions.json');
  const exclusionReasons = existsSync(exclusionsFile)
    ? (JSON.parse(readFileSync(exclusionsFile, 'utf8')).excludedFromTypecheck ?? {})
    : {};
  return drops.map(([, printedPath]) => {
    const path = printedPath.trimEnd();
    return {
      path,
      reason: Object.hasOwn(exclusionReasons, path)
        ? exclusionReasons[path]
        : 'excluded from typecheck by W4'
    };
  });
}

function reconcileLegacyTypecheck(root, files, {exitCode, stdout = ''}) {
  const droppedRoots = getPrintedTypecheckDrops(root, stdout);
  const requested = new Set(files);
  if (exitCode !== 0) return {droppedRoots: droppedRoots.filter(({path}) => requested.has(path))};
  if (
    droppedRoots.some(({path}) => !requested.has(path)) ||
    new Set(droppedRoots.map(({path}) => path)).size !== droppedRoots.length
  )
    throw new Error('scoped typecheck root evidence does not match the requested roots');
  if (
    droppedRoots.length === files.length ||
    /\b(?:0 roots in 0 stages|no compiler launched)\b/.test(stdout)
  )
    return {outcome: 'skipped', reason: 'W4 accepted no roots', droppedRoots};
  if (
    /skipped ([1-9]\d*) of \1 (?:stages|families) \(unchanged\b/.test(stdout) ||
    !/^typecheck-tests: .+; .*\brunning \(/m.test(stdout)
  )
    return {outcome: 'skipped', reason: 'W4 reported no passing stages', droppedRoots};
  return {droppedRoots};
}

function reconcileTypecheckSummary(summaryFile, files, {exitCode}) {
  let summary;
  try {
    summary = JSON.parse(readFileSync(summaryFile, 'utf8'));
  } catch (error) {
    if (exitCode !== 0 && error.code === 'ENOENT') return {};
    throw new Error(`cannot read scoped typecheck summary: ${error.message}`);
  }
  const statuses = new Map([
    ['passed', 'passed'],
    ['skipped', 'skipped'],
    ['failed', 'failed'],
    ['not-run', 'notRun']
  ]);
  if (
    summary?.schemaVersion !== 1 ||
    summary.exitCode !== exitCode ||
    summary.mode !== 'scoped' ||
    !Array.isArray(summary.stages) ||
    summary.total !== summary.stages.length ||
    summary.stages.some(
      stage =>
        !statuses.has(stage?.status) ||
        (exitCode === 0 && !['passed', 'skipped'].includes(stage.status))
    )
  )
    throw new Error('invalid scoped typecheck summary');
  const counts = {};
  for (const [status, field] of statuses) {
    counts[field] = summary.stages.filter(stage => stage.status === status).length;
    if (summary[field] !== undefined && summary[field] !== counts[field])
      throw new Error(`scoped typecheck summary ${field} count does not match its stages`);
  }

  const {acceptedRoots, acceptedSourceRoots, droppedRoots} = summary;
  for (const field of ['acceptedRoots', 'acceptedSourceRoots', 'droppedRoots']) {
    if (!Object.hasOwn(summary, field))
      throw new Error(`scoped typecheck summary is missing ${field}`);
  }
  if (
    [acceptedRoots, acceptedSourceRoots].some(
      roots => !Array.isArray(roots) || roots.some(path => typeof path !== 'string')
    ) ||
    !Array.isArray(droppedRoots) ||
    droppedRoots.some(
      root =>
        typeof root?.path !== 'string' || typeof root.reason !== 'string' || !root.reason.trim()
    )
  )
    throw new Error('invalid scoped typecheck root evidence');
  const invalidSourceRoot = acceptedSourceRoots.find(
    path => !MODULE_SOURCE_PATTERN.test(path) || path.endsWith('.d.ts')
  );
  if (invalidSourceRoot !== undefined)
    throw new Error(
      `scoped typecheck summary accepted an invalid source root: ${invalidSourceRoot}`
    );
  const requested = new Set(files);
  const reported = [
    ...acceptedRoots,
    ...acceptedSourceRoots,
    ...droppedRoots.map(({path}) => path)
  ];
  if (
    new Set(reported).size !== reported.length ||
    reported.some(path => !requested.has(path)) ||
    reported.length !== requested.size
  )
    throw new Error('scoped typecheck root evidence does not match the requested roots');
  const {passed, skipped, failed} = counts;
  const evidence = {
    acceptedRoots,
    acceptedSourceRoots,
    droppedRoots,
    stages: {passed, skipped, failed}
  };
  if (exitCode !== 0) return evidence;
  if (summary.total === 0 || !(acceptedRoots.length || acceptedSourceRoots.length))
    return {...evidence, outcome: 'skipped', reason: 'W4 accepted no roots'};
  if (passed > 0) return evidence;
  // W4 records unchanged stages as skipped and does not certify them as passes.
  return {
    ...evidence,
    outcome: 'skipped',
    reason: 'W4 reported no passing stages'
  };
}

function isScopedTypecheckBusy({exitCode, stdout = '', stderr = ''}) {
  return exitCode === 2 && /scoped typecheck busy/i.test(`${stdout}\n${stderr}`);
}

async function retryScopedTypecheck(attempt, wait, write) {
  let result = await attempt();
  const deadline = performance.now() + TYPECHECK_RETRY_LIMIT_MILLISECONDS;
  for (
    let retries = 0;
    isScopedTypecheckBusy(result) &&
    retries < TYPECHECK_RETRY_LIMIT_MILLISECONDS / TYPECHECK_RETRY_MILLISECONDS;
    retries++
  ) {
    if (performance.now() + TYPECHECK_RETRY_MILLISECONDS > deadline) break;
    write('typecheck: scoped typecheck busy; retrying in 10 s');
    await wait(TYPECHECK_RETRY_MILLISECONDS);
    if (performance.now() > deadline) break;
    result = await attempt();
  }
  return isScopedTypecheckBusy(result)
    ? {...result, reason: 'scoped typecheck busy after waiting up to 10 minutes'}
    : result;
}

function checkFreeDisk(root, minimumDisk) {
  const {bavail, bsize} = statfsSync(root);
  const available = (bavail * bsize) / GIBIBYTE;
  if (available < minimumDisk)
    throw new Error(`Free disk ${available.toFixed(2)} GiB is below the ${minimumDisk} GiB floor`);
}

function signalProcess(processId, signal) {
  try {
    return process.kill(processId, signal);
  } catch {
    // The process may exit between the table read and the signal.
    return false;
  }
}

function trackCommandProcesses(child) {
  const observed = new Map();
  let leader;
  let exitedAt;
  function remember(records) {
    let rss = 0;
    if (child.pid && exitedAt === undefined) {
      leader ??= records.find(
        ({pid, ppid, pgid, startTime}) =>
          pid === child.pid && ppid === process.pid && pgid === pid && startTime
      );
      const descendants = new Set();
      rss = readTreeRSS(child.pid, descendants, records);
      if (leader && matchProcessIdentities([leader], records).length) {
        for (const {pid, startTime} of records) {
          if (startTime && descendants.has(pid))
            observed.set(`${pid}:${startTime}`, {pid, startTime});
        }
      }
    }
    return rss;
  }
  return {
    remember,
    markExited() {
      exitedAt = Date.now();
    },
    targets(records) {
      const targets = new Map(observed);
      for (const {pid, startTime} of listCommandGroupProcesses(records, leader, exitedAt)) {
        if (startTime && (exitedAt === undefined || pid !== child.pid))
          targets.set(`${pid}:${startTime}`, {pid, startTime});
      }
      return matchProcessIdentities([...targets.values()], records);
    }
  };
}

async function cleanUpProcesses(targets) {
  if (!targets.length) return;
  signalMatchingProcesses(targets, readProcessTable, signalProcess);
  const deadline = performance.now() + 5000;
  let living = matchProcessIdentities(targets, readProcessTable());
  while (living.length && performance.now() < deadline) {
    await delay(50);
    living = matchProcessIdentities(living, readProcessTable());
  }
  if (living.length)
    throw new Error(
      `descendants outlived the command (still alive: ${living.map(({pid}) => pid).join(', ')})`
    );
}

async function drainStreams(child, closed) {
  const timer = new AbortController();
  try {
    const ended = await Promise.race([
      closed.then(() => true),
      delay(1000, false, {signal: timer.signal, ref: false})
    ]);
    if (!ended) {
      child.stdout.destroy();
      child.stderr.destroy();
      throw new Error('command output streams did not close');
    }
  } finally {
    timer.abort();
  }
}

/**
 * @typedef {object} Command
 * @property {string} executable
 * @property {string[]} arguments_
 * @property {string} cwd
 * @property {NodeJS.ProcessEnv} env
 * @property {string} logFile
 * @property {number} maximumRSS
 * @property {AbortSignal} signal
 * @property {boolean} captureOutput
 * @property {(child?: import('node:child_process').ChildProcess) => void} setChild
 * @property {string[]} [files]
 * @property {string} [reportFile]
 */
/** @typedef {{exitCode: number, peakRSSBytes?: number, reason?: string, stdout?: string, stderr?: string, cleanupFailure?: string}} CommandResult */
/** @param {Command} options @returns {Promise<CommandResult>} */
async function spawnCommand({
  executable,
  arguments_,
  cwd,
  env,
  logFile,
  maximumRSS,
  setChild,
  signal,
  captureOutput
}) {
  // Verify process-table access before spawning any work that could need cancellation.
  readProcessTable();
  writeFileSync(logFile, '');
  const child = spawn(executable, arguments_, {
    cwd,
    env,
    detached: true,
    stdio: ['inherit', 'pipe', 'pipe']
  });
  setChild(child);
  let peakRSSBytes = 0;
  let reason;
  let stdout = '';
  let stderr = '';
  const processes = trackCommandProcesses(child);
  const fail = message => {
    reason ??= message;
    try {
      const records = readProcessTable();
      processes.remember(records);
      signalMatchingProcesses(processes.targets(records), readProcessTable, signalProcess);
    } catch {
      // Without a fresh table, no process identity can be signalled. Retry on the next sample.
    }
  };
  for (const [stream, output] of [
    [child.stdout, process.stdout],
    [child.stderr, process.stderr]
  ]) {
    if (captureOutput) stream.setEncoding('utf8');
    stream.on('data', chunk => {
      output.write(chunk);
      if (captureOutput) {
        if (stream === child.stdout) stdout += chunk;
        else stderr += chunk;
      }
      try {
        appendFileSync(logFile, chunk);
      } catch (error) {
        fail(error.message);
      }
    });
  }
  const sample = () => {
    if (!child.pid) return;
    if (reason) {
      fail(reason);
      return;
    }
    try {
      const rss = process.memoryUsage.rss() + processes.remember(readProcessTable());
      peakRSSBytes = Math.max(peakRSSBytes, rss);
      if (peakRSSBytes > maximumRSS * GIBIBYTE) fail(`process-tree RSS exceeded ${maximumRSS} GiB`);
    } catch (error) {
      fail(`cannot monitor process-tree RSS: ${error.message}`);
    }
  };
  const abort = () => fail('interrupted');
  signal.addEventListener('abort', abort, {once: true});
  const closed = new Promise(resolveClose => child.once('close', resolveClose));
  const monitor = setInterval(sample, 1000);
  try {
    const exitCode = await new Promise(resolveExit => {
      child.once('error', error => {
        reason ??= error.message;
        processes.markExited();
        resolveExit(1);
      });
      child.once('exit', code => {
        processes.markExited();
        resolveExit(code ?? 1);
      });
      if (signal.aborted) abort();
      else sample();
    });
    clearInterval(monitor);
    let cleanupFailure;
    try {
      // Sweep known identities and the original group once more after the child exits.
      // A worker that starts, changes group and is orphaned between samples can escape this sweep.
      const living = processes.targets(readProcessTable());
      if (living.length) {
        const message = 'descendants outlived the command';
        reason = reason ? `${reason}; ${message}` : message;
        await cleanUpProcesses(living);
      }
    } catch (error) {
      cleanupFailure = error.message;
      reason = reason ? `${reason}; ${cleanupFailure}` : cleanupFailure;
      child.stdout.destroy();
      child.stderr.destroy();
    }
    try {
      await drainStreams(child, closed);
    } catch (error) {
      cleanupFailure = cleanupFailure ? `${cleanupFailure}; ${error.message}` : error.message;
      reason = reason ? `${reason}; ${error.message}` : error.message;
    }
    return {exitCode: reason ? 1 : exitCode, peakRSSBytes, reason, stdout, stderr, cleanupFailure};
  } finally {
    clearInterval(monitor);
    signal.removeEventListener('abort', abort);
    setChild(undefined);
  }
}

function resolveReceiptDirectory(root) {
  const target = join(root, REPORT_DIRECTORY);
  if (lstatSync(target, {throwIfNoEntry: false})?.isSymbolicLink())
    throw new Error('tier receipt directory must not be a symlink');
  mkdirSync(target, {recursive: true});
  const directory = realpathSync(target);
  if (lstatSync(target).isSymbolicLink())
    throw new Error('tier receipt directory must not be a symlink');
  const verify = join(root, '.typecheck/verify');
  if (existsSync(verify) && !isOutsideRepository(relative(realpathSync(verify), directory)))
    throw new Error('tier receipt directory resolves inside .typecheck/verify');
  return directory;
}

class ReceiptPublicationError extends Error {}

function publishReceipt(directory, receipt) {
  const contents = `${JSON.stringify(receipt, null, 2)}\n`;
  try {
    for (const name of [`run-${receipt.id}.json`, 'latest.json']) {
      const file = join(directory, name);
      const temporary = `${file}.${randomUUID()}.tmp`;
      try {
        writeFileSync(temporary, contents, {flag: 'wx'});
        renameSync(temporary, file);
      } finally {
        rmSync(temporary, {force: true});
      }
    }
  } catch (error) {
    throw new ReceiptPublicationError(`cannot publish tier receipt: ${error.message}`, {
      cause: error
    });
  }
}

export function summarizeResults(plan, receipt) {
  const lines = receipt.results.map(result => {
    const {
      label,
      outcome,
      files,
      reason,
      zeroPassFiles = [],
      stages,
      requestedFiles,
      checkedFiles
    } = result;
    const stageCounts = stages
      ? ` (stages: ${stages.passed} passed, ${stages.skipped} skipped, ${stages.failed} failed)`
      : '';
    if (outcome === 'passed') {
      if (result.step === 'lint' && checkedFiles < requestedFiles)
        return `${label}: PASS (checked ${checkedFiles} of ${requestedFiles} files; ${requestedFiles - checkedFiles} not handled by biome)`;
      const detail = zeroPassFiles.length
        ? ` (${zeroPassFiles.length} files ran no passing test)`
        : '';
      return `${label}: PASS${detail}${stageCounts}`;
    }
    if (outcome === 'skipped') return `${label}: SKIPPED (${reason})${stageCounts}`;
    if (outcome === 'not-run')
      return `${label}: NOT RUN (${files ? `${files.length} files` : reason})`;
    if (outcome === 'interrupted') return `${label}: INTERRUPTED (${reason})`;
    return `${label}: FAIL${reason ? ` (${reason})` : ''}${stageCounts}`;
  });
  if (!hasSelectedTests(plan)) lines.push('no tests selected');
  if (receipt.outcome === 'nothing-ran') lines.push('NOTHING RAN');
  if (receipt.outcome === 'passed') {
    const passedTestOrCheck = receipt.results.some(
      result => result.outcome === 'passed' && [...PROJECTS, 'check'].includes(result.step)
    );
    const omissions = PROJECTS.flatMap(project => {
      const count = receipt.results
        .filter(result => result.step === project)
        .reduce(
          (total, result) =>
            total +
            (result.zeroPassFiles?.length ?? 0) +
            (result.outcome === 'not-run' ? result.files.length : 0),
          0
        );
      return count ? [`${count} ${project} files`] : [];
    });
    const suffix = omissions.length ? ` (with NOT RUN selections: ${omissions.join(', ')})` : '';
    lines.push(`${passedTestOrCheck ? 'PASS' : 'COMPLETED'}${suffix}`);
  }
  if (receipt.owedSteps.length) lines.push(formatOwedSteps(receipt.owedSteps));
  lines.push(
    formatPartialLine(plan),
    'qualification: partial (not a merge gate; run yarn verify before merging)'
  );
  return lines.join('\n');
}

/**
 * Run a built plan. The default command runner monitors the spawned child and streams its output.
 * @param {Awaited<ReturnType<typeof buildPlan>>} plan
 * @param {{
 *   runCommand?: (command: Command) => Promise<CommandResult>,
 *   write?: (line: string) => void,
 *   id?: string,
 *   waitForRetry?: (milliseconds: number, signal: AbortSignal) => Promise<void>
 * }} [execution]
 */
export async function runPlan(
  plan,
  {
    runCommand = spawnCommand,
    write = line => console.log(line),
    id = randomUUID(),
    waitForRetry = (milliseconds, signal) => delay(milliseconds, undefined, {signal})
  } = {}
) {
  const {root, options} = plan;
  const {PARTIAL_TIER_RECEIPT_KIND = 'partial-tier'} = await import('./verification-policy.mjs');
  if (!/^[a-zA-Z0-9-]+$/.test(id)) throw new Error('invalid tier receipt ID');
  const directory = resolveReceiptDirectory(root);
  const receipt = {
    schemaVersion: 1,
    kind: PARTIAL_TIER_RECEIPT_KIND,
    qualification: 'partial',
    id,
    tier: plan.tier,
    requestedTier: plan.requestedTier,
    base: plan.base,
    changed: plan.changed,
    ignoredGitPaths: plan.ignoredGitPaths,
    selected: {node: plan.node, headless: plan.headless},
    typecheckRoots: plan.typecheckRoots,
    typecheckHelperFiles: plan.typecheckHelperFiles,
    notTypechecked: [...plan.notTypechecked],
    notTypecheckedReasons: Object.fromEntries(
      plan.typecheck.exclusions.map(({file, reason}) => [file, reason])
    ),
    notRunCount: 0,
    deferredSlow: plan.deferredSlow,
    deferredStructure: plan.deferredStructure,
    dropped: plan.dropped,
    uncovered: plan.uncovered,
    escalation: plan.escalation,
    owedSteps: plan.steps,
    selectionSource: plan.selectionSource,
    results: [],
    startedAt: new Date().toISOString(),
    finishedAt: null,
    outcome: 'running',
    explanations: plan.explanations
  };
  let interruption;
  let terminalReceiptPublished = false;
  async function checkpoint() {
    await new Promise(setImmediate);
    if (interruption) await interruption;
  }
  const finalize = outcome => {
    receipt.outcome = outcome;
    receipt.finishedAt = new Date().toISOString();
    publishReceipt(directory, receipt);
    // Publication of the final receipt commits the outcome. Later signals are ignored.
    terminalReceiptPublished = true;
  };
  const summarize = exitCode => {
    const summary = summarizeResults(plan, receipt);
    write(summary);
    return {exitCode, receipt, summary};
  };
  const finish = async (outcome, exitCode) => {
    await checkpoint();
    finalize(outcome);
    const result = summarize(exitCode);
    await checkpoint();
    return result;
  };

  const controller = new AbortController();
  let attachedProcesses;
  let activeCommand;
  let activeResult;
  let releaseLock;
  let headlessCleanupFailure;
  let lockReleaseFailed = false;
  let commandNumber = 0;
  const lintFiles = options.noLint
    ? []
    : plan.lintFiles.filter(
        file =>
          !getOutsidePathReason(root, file) &&
          statSync(join(root, file), {throwIfNoEntry: false})?.isFile()
      );
  let pendingLint = lintFiles.length > 0;
  const pendingTypechecks = options.noTypecheck
    ? []
    : getTypecheckCommands(plan, join(directory, id), write);
  const pendingChecks = plan.checks.map(check => {
    const contract = check === CONTRIBUTOR_CONTRACT_CHECK ? plan.contributorContract : undefined;
    const metadata = {step: 'check', label: check};
    if (!contract) return {metadata, command: {executable: 'yarn', arguments_: [check]}};

    const {scope, paths, note, skipReason} = contract;
    const scoped = scope === 'paths' && !skipReason;
    return {
      metadata: {
        ...metadata,
        label: scoped ? `${check} (scoped: ${paths.length} files)` : check,
        scope,
        paths,
        note
      },
      skipReason,
      command: scoped
        ? {
            executable: process.execPath,
            arguments_: ['scripts/check-contributor-contract.mjs', '--paths', ...paths]
          }
        : {executable: 'yarn', arguments_: [check]}
    };
  });
  const attemptedSpecs = {node: new Set(), headless: new Set()};
  const appendResult = result => {
    receipt.results.push(result);
    receipt.notRunCount += result.zeroPassFiles?.length ?? 0;
    if (result.outcome === 'not-run' && PROJECTS.includes(result.step))
      receipt.notRunCount += result.files.length;
  };
  const record = result => {
    appendResult(result);
    publishReceipt(directory, receipt);
  };
  function finishHeadlessLock() {
    if (!releaseLock) return;
    const retentionReason = headlessCleanupFailure
      ? `headless GPU lock retained: process sweep failed (${headlessCleanupFailure}); clear it with ${CLEAR_STALE_LOCK_COMMAND} after checking that no test browser survives`
      : undefined;
    try {
      if (retentionReason) releaseLock.retain?.(retentionReason);
      else releaseLock();
      releaseLock = undefined;
    } catch (error) {
      lockReleaseFailed = true;
      appendResult({
        step: 'lock',
        label: retentionReason ? 'headless lock retention' : 'headless lock release',
        outcome: 'failed',
        reason: error.message
      });
    }
    if (retentionReason) write(retentionReason);
  }
  function recordUnattempted(reason) {
    const omission = {outcome: 'not-run', reason};
    if (pendingLint) appendResult({step: 'lint', label: 'lint', files: lintFiles, ...omission});
    for (const {label, files} of pendingTypechecks)
      appendResult({step: 'typecheck', label, files, ...omission});
    for (const {metadata, skipReason} of pendingChecks) {
      appendResult({
        ...metadata,
        ...(skipReason ? {outcome: 'skipped', reason: skipReason} : omission)
      });
    }
    for (const project of PROJECTS) {
      if (receipt.results.some(result => result.step === project && result.outcome === 'not-run'))
        continue;
      const files = plan[project].filter(file => !attemptedSpecs[project].has(file));
      if (files.length) appendResult({step: project, label: project, files, ...omission});
    }
  }
  async function finishInterrupt(signal, exitCode) {
    const interruptedStep = activeResult;
    receipt.interruptedBy = signal;
    let processCleanupFailed = false;
    try {
      controller.abort();
      if (activeCommand && runCommand === spawnCommand) {
        const result = await activeCommand.catch(() => undefined);
        if (result?.cleanupFailure) {
          if (interruptedStep?.step === 'headless') headlessCleanupFailure = result.cleanupFailure;
          // The direct child has already exited. Keep the signal exit and record the sweep failure.
          appendResult({
            step: 'cleanup',
            label: 'command cleanup',
            outcome: 'failed',
            reason: result.cleanupFailure
          });
        }
      } else if (attachedProcesses) {
        const records = readProcessTable();
        attachedProcesses.remember(records);
        await cleanUpProcesses(attachedProcesses.targets(records));
      }
    } catch (error) {
      processCleanupFailed = true;
      if (interruptedStep?.step === 'headless') headlessCleanupFailure = error.message;
      appendResult({
        step: 'process',
        label: 'command cleanup',
        outcome: 'failed',
        reason: error.message
      });
    } finally {
      if (interruptedStep)
        appendResult({...interruptedStep, outcome: 'interrupted', reason: signal, exitCode});
      finishHeadlessLock();
      recordUnattempted('interrupted');
      const cleanupFailed = !headlessCleanupFailure && (lockReleaseFailed || processCleanupFailed);
      try {
        finalize(cleanupFailed ? 'failed' : 'interrupted');
        summarize(cleanupFailed ? 1 : exitCode);
      } catch (error) {
        process.stderr.write(
          `test-changed: could not finish interrupted receipt: ${error.message}\n`
        );
      } finally {
        process.exit(cleanupFailed ? 1 : exitCode);
      }
    }
  }
  function interrupt(signal, exitCode) {
    if (!terminalReceiptPublished) interruption ??= finishInterrupt(signal, exitCode);
  }
  const onInterrupt = () => interrupt('SIGINT', 130);
  const onTerminate = () => interrupt('SIGTERM', 143);
  const onHangup = () => interrupt('SIGHUP', 129);
  process.on('SIGINT', onInterrupt);
  process.on('SIGTERM', onTerminate);
  process.on('SIGHUP', onHangup);

  async function execute(
    metadata,
    prepare,
    {
      heavy = false,
      reconcile,
      captureOutput = false,
      reconcileOnFailure = false,
      retryScopedBusy = false
    } = {}
  ) {
    activeResult = metadata;
    const started = performance.now();
    let peakRSSBytes;
    let failureCode = 1;
    let failure;
    let evidence;
    try {
      const env = {...process.env, NODE_OPTIONS: getChildNodeOptions()};
      delete env.LUMA_CONTRIBUTORS_BENCHMARKS;
      const command = await prepare();
      const attempt = async () => {
        if (interruption) await interruption;
        if (heavy) checkFreeDisk(root, options.minimumDisk);
        if (metadata.summaryFile) rmSync(metadata.summaryFile, {force: true});
        if (metadata.reportFile) {
          for (const file of metadata.files) attemptedSpecs[metadata.step].add(file);
        }
        activeCommand = runCommand({
          ...command,
          cwd: root,
          env,
          ...metadata,
          maximumRSS: options.maximumRSS,
          logFile: join(directory, `${receipt.id}-command-${++commandNumber}.log`),
          signal: controller.signal,
          captureOutput,
          setChild: child => {
            attachedProcesses =
              child && runCommand !== spawnCommand ? trackCommandProcesses(child) : undefined;
          }
        });
        const result = await activeCommand;
        if (metadata.step === 'headless' && result.cleanupFailure)
          headlessCleanupFailure = result.cleanupFailure;
        if (interruption) await interruption;
        if (result.peakRSSBytes !== undefined)
          peakRSSBytes = Math.max(peakRSSBytes ?? 0, result.peakRSSBytes);
        return result;
      };
      const result = retryScopedBusy
        ? await retryScopedTypecheck(
            attempt,
            milliseconds => waitForRetry(milliseconds, controller.signal),
            write
          )
        : await attempt();
      if (result.exitCode !== 0 || result.cleanupFailure) {
        failureCode = result.exitCode || 1;
        if (reconcileOnFailure) {
          try {
            evidence = reconcile(result);
          } catch (error) {
            write(`${metadata.label}: could not read failure evidence: ${error.message}`);
          }
        }
        throw new Error(result.reason ?? result.cleanupFailure ?? `exit ${failureCode}`);
      }
      evidence = reconcile?.(result);
    } catch (error) {
      if (interruption) await interruption;
      failure = error;
    } finally {
      attachedProcesses = undefined;
      activeCommand = undefined;
      activeResult = undefined;
    }
    // Keep persistence errors outside the command's terminal transition.
    record({
      ...metadata,
      outcome: failure ? 'failed' : 'passed',
      exitCode: failure ? failureCode : 0,
      durationSeconds: (performance.now() - started) / 1000,
      peakRSSBytes,
      ...evidence,
      ...(failure ? {reason: failure.message} : {})
    });
    if (failure) throw failure;
  }

  async function runProject(project, files) {
    if (!files.length) {
      record({step: project, label: project, outcome: 'skipped', reason: 'no files'});
      return;
    }
    const isHeadless = project === 'headless';
    const chunks = chunkFiles(
      files,
      isHeadless ? HEADLESS_CHUNK_SIZE : NODE_CHUNK_SIZE,
      isHeadless
    );
    for (const [index, chunk] of chunks.entries()) {
      const absoluteReport = join(directory, `${receipt.id}-${project}-${index + 1}.json`);
      const reportFile = relative(root, absoluteReport);
      const label =
        chunks.length === 1 ? project : `${project} chunk ${index + 1}/${chunks.length}`;
      await execute(
        {step: project, label, files: chunk, reportFile},
        () => {
          rmSync(absoluteReport, {force: true});
          return {
            executable: 'yarn',
            arguments_: [
              'vitest',
              'run',
              '--project',
              project,
              '--maxWorkers=1',
              '--reporter=default',
              '--reporter=json',
              `--outputFile.json=${absoluteReport}`,
              ...chunk
            ]
          };
        },
        {
          heavy: true,
          reconcile: () => {
            const {suites} = reconcileTestReport(
              root,
              chunk,
              JSON.parse(readFileSync(absoluteReport, 'utf8')),
              project
            );
            if (isHeadless) return {};
            const zeroPassFiles = suites
              .filter(suite => suite.passed === 0)
              .map(suite => suite.file);
            return {
              zeroPassFiles,
              ...(zeroPassFiles.length === chunk.length
                ? {outcome: 'skipped', reason: 'no passing tests'}
                : {})
            };
          }
        }
      );
    }
  }

  try {
    publishReceipt(directory, receipt);
    await checkpoint();
    if (plan.escalation?.tier === 'full') {
      if (!options.runFull) return await finish('escalated', 3);
      await execute({step: 'verify', label: 'verify'}, () => ({
        executable: 'yarn',
        arguments_: ['verify']
      }));
      return await finish('passed', 0);
    }

    if (!options.noTypecheck) {
      for (const note of formatTypecheckNotes(plan.typecheck)) write(note);
    }
    if (lintFiles.length) {
      pendingLint = false;
      await execute(
        {step: 'lint', label: 'lint', files: lintFiles, requestedFiles: lintFiles.length},
        () => ({
          executable: 'yarn',
          arguments_: [
            'biome',
            'check',
            '--no-errors-on-unmatched',
            '--files-ignore-unknown=true',
            ...lintFiles.map(file => (file.startsWith('-') ? `./${file}` : file))
          ]
        }),
        {captureOutput: true, reconcile: reconcileLint}
      );
    } else {
      record({
        step: 'lint',
        label: 'lint',
        outcome: 'skipped',
        reason: options.noLint ? 'disabled' : 'no files'
      });
    }

    if (!pendingTypechecks.length) {
      record({
        step: 'typecheck',
        label: 'typecheck',
        outcome: 'skipped',
        reason: options.noTypecheck ? 'disabled' : 'no roots'
      });
    }
    while (pendingTypechecks.length) {
      const {label, files, prepare, scoped, summaryFile, supportsWait} = pendingTypechecks.shift();
      await execute({step: 'typecheck', label, files, summaryFile}, prepare, {
        heavy: true,
        captureOutput: scoped,
        reconcileOnFailure: scoped,
        retryScopedBusy: scoped && !supportsWait,
        reconcile: scoped
          ? result => {
              const evidence = summaryFile
                ? reconcileTypecheckSummary(summaryFile, files, result)
                : reconcileLegacyTypecheck(root, files, result);
              for (const [kind, roots] of [
                ['test', evidence.acceptedRoots],
                ['source', evidence.acceptedSourceRoots]
              ]) {
                if (!roots) continue;
                write(`typecheck: W4 accepted ${kind} roots (${roots.length}):`);
                for (const path of roots) write(`  ${path}`);
              }
              for (const {path, reason} of evidence.droppedRoots ?? []) {
                if (!receipt.notTypechecked.includes(path)) receipt.notTypechecked.push(path);
                receipt.notTypecheckedReasons[path] = reason;
                receipt.typecheckRoots = receipt.typecheckRoots.filter(root => root !== path);
                write(`typecheck: not typechecked by tiers: ${path} (${reason})`);
              }
              return evidence;
            }
          : undefined
      });
    }
    while (pendingChecks.length) {
      const {metadata, command, skipReason} = pendingChecks.shift();
      if (skipReason) {
        record({...metadata, outcome: 'skipped', reason: skipReason});
        continue;
      }
      if (metadata.note) write(metadata.note);
      await execute(metadata, () => command);
    }
    if (plan.node.length && options.headlessOnly) {
      record({
        step: 'node',
        label: 'node',
        outcome: 'not-run',
        files: plan.node,
        reason: '--headless-only'
      });
    } else {
      await runProject('node', plan.node);
    }

    if (
      plan.headless.length &&
      (options.nodeOnly || plan.noBrowser || process.env.LUMA_CONTRIBUTORS_NO_BROWSER === '1')
    ) {
      record({
        step: 'headless',
        label: 'headless',
        outcome: 'not-run',
        files: plan.headless,
        reason: options.nodeOnly ? '--node-only' : 'LUMA_CONTRIBUTORS_NO_BROWSER=1'
      });
      if (options.requireHeadless) return await finish('headless-required', 2);
    } else {
      try {
        if (plan.headless.length) {
          activeResult = {step: 'headless', label: 'headless lock', files: plan.headless};
          releaseLock = await acquireHeadlessLock({
            lockPath: getHeadlessLockPath(),
            waitMilliseconds: options.lockWaitMilliseconds,
            onWait: ({lockPath, ownerDescription}) =>
              write(`headless lock: waiting for ${lockPath}; owner ${ownerDescription}`)
          });
          if (interruption) await interruption;
          activeResult = undefined;
        }
        await runProject('headless', plan.headless);
      } finally {
        finishHeadlessLock();
      }
    }
    if (lockReleaseFailed) return await finish('failed', 1);
    return await finish(
      receipt.results.some(result => result.outcome === 'passed') ? 'passed' : 'nothing-ran',
      getEmptyInventoryExitCode(plan)
    );
  } catch (error) {
    if (interruption) await interruption;
    if (error instanceof ReceiptPublicationError) {
      appendResult({
        step: 'receipt',
        label: 'receipt publication',
        outcome: 'failed',
        exitCode: 1,
        reason: error.message
      });
    } else if (
      activeResult ||
      receipt.results.findLast(result => result.step !== 'lock')?.outcome !== 'failed'
    ) {
      appendResult({
        ...(activeResult ?? {step: 'execution', label: 'execution'}),
        outcome: 'failed',
        exitCode: 1,
        reason: error.message
      });
    }
    const last = receipt.results.at(-1);
    if (plan.escalation?.tier !== 'full') recordUnattempted('a preceding step failed');
    try {
      return await finish('failed', last.step === 'verify' ? last.exitCode : 1);
    } catch (publicationError) {
      write(publicationError.message);
      return summarize(1);
    }
  } finally {
    process.off('SIGINT', onInterrupt);
    process.off('SIGTERM', onTerminate);
    process.off('SIGHUP', onHangup);
  }
}

const HELP = `Usage: yarn test-changed [options]
       ${CLEAR_STALE_LOCK_COMMAND} [--force]
  --tier static|focused|affected|broad   Selection tier (default: focused)
  --files <path...> [--base <ref>] | --base <ref> | --staged
  --slow | --family <dir>              Use an inventory instead of git changes
  --node-only | --headless-only        Limit test projects
  --no-lint --no-typecheck             Skip the scoped checks
  --dry-run | --plan                   Print the plan without running
  --explain <spec>                     Explain a spec selection without running
  --json                               Emit JSON with --dry-run or --explain
  --max-node <n> --max-headless <n> --budget <seconds|90s|10m>
  --timings <dir>                      Add a headless report directory (repeatable)
  --lock-wait <duration> | --no-lock-wait
  --require-headless --run-full
  --max-rss-gib <n> --minimum-free-disk-gib <n>
  --help

Exit codes:
  0  Success or nothing ran
  1  Failure
  2  Required headless tests did not run
  3  Full verification required
  4  No tests selected by --family or --slow
 64  Usage error
129  SIGHUP
130  SIGINT
143  SIGTERM
`;

async function main() {
  try {
    const options = parseArguments(process.argv.slice(2));
    if (options.help) {
      process.stdout.write(HELP);
      return 0;
    }
    if (options.clearStaleLock) {
      const lockPath = getHeadlessLockPath();
      const {removed, reason} = clearStaleHeadlessLock({lockPath, force: options.force});
      if (removed) {
        process.stdout.write(`headless lock: removed ${lockPath}\n`);
        return 0;
      }
      if (reason === 'no lock present') {
        process.stdout.write(`headless lock: no lock present at ${lockPath}\n`);
        return 0;
      }
      process.stderr.write(`headless lock: refused to clear ${lockPath} (${reason})\n`);
      return 1;
    }
    const plan = await buildPlan(options);
    if (options.explain) {
      const explanation = explainSpec(plan);
      const output = `${explanation.path}: ${explanation.disposition}\n${explanation.reasons.map(reason => `  ${reason}\n`).join('')}`;
      (options.json ? process.stderr : process.stdout).write(output);
      if (options.json) process.stdout.write(`${JSON.stringify(explanation)}\n`);
      return 0;
    }
    const jsonPlan = options.dryRun && options.json;
    (jsonPlan ? process.stderr : process.stdout).write(`${formatPlan(plan)}\n`);
    if (jsonPlan) {
      const {root, options, typecheck, ...selection} = plan;
      process.stdout.write(
        `${JSON.stringify({...selection, selected: {node: plan.node, headless: plan.headless}})}\n`
      );
    }
    if (options.dryRun)
      return plan.escalation?.tier === 'full' ? 3 : getEmptyInventoryExitCode(plan);
    return (await runPlan(plan)).exitCode;
  } catch (error) {
    process.stderr.write(`test-changed: ${error.message}\n`);
    return error.exitCode ?? 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href)
  process.exitCode = await main();
