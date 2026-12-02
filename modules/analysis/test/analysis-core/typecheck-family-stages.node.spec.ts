// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawn, spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {
  appendFileSync,
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {basename, dirname, join, resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import typeScript from 'typescript';
import {afterEach, expect, it} from 'vitest';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const directories: string[] = [];

function write(directory: string, file: string, source: string) {
  mkdirSync(dirname(join(directory, file)), {recursive: true});
  writeFileSync(join(directory, file), source);
}

function copyRunner(directory: string) {
  for (const script of [
    'typecheck-tests.mjs',
    'verification-policy.mjs',
    'test-selection/graph.mjs'
  ])
    write(directory, `scripts/${script}`, readFileSync(join(ROOT, 'scripts', script), 'utf8'));
}

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

it('typechecks every ordinary test root once in sequential package and family projects with independent caches', () => {
  const directory = mkdtempSync(join(tmpdir(), 'typecheck-families-'));
  directories.push(directory);
  mkdirSync(join(directory, 'scripts'));
  mkdirSync(join(directory, 'node_modules'));
  symlinkSync(
    join(ROOT, 'node_modules/typescript'),
    join(directory, 'node_modules/typescript'),
    'dir'
  );
  copyRunner(directory);
  copyFileSync(join(ROOT, 'tsconfig.json'), join(directory, 'tsconfig.json'));
  // Every stage config must parse: the runner refuses to report a stage it cannot inspect.
  write(
    directory,
    'examples/deck/kepler-compute/tsconfig.json',
    '{"extends": "../../../tsconfig.json"}'
  );
  write(directory, 'website/tsconfig.json', '{"compilerOptions": {"resolveJsonModule": true}}');
  const files = [
    'modules/analysis/test/analysis-core/core.node.spec.ts',
    'modules/analysis/test/gpu-network/network-analysis/routes.spec.ts',
    'modules/analysis/test/gpu-spatial-analysis/point-density/density.spec.ts',
    'modules/analysis/test/oracles/shared.ts',
    'modules/lenses/test/computation-lenses/lens.node.spec.ts',
    'modules/kepler/test/workflows/workflow.node.spec.ts',
    'test/shared.node.spec.ts',
    'modules/analysis/test/unrelated.spec.ts'
  ];
  for (const file of files) write(directory, file, 'export {};');
  write(
    directory,
    'modules/analysis/test/unrelated.spec.ts',
    "// Mentions website/src/helper without importing it.\nimport '../src/unrelated-cycle';"
  );
  write(directory, 'modules/analysis/src/unrelated-cycle.ts', "import '../test/unrelated.spec';");
  const runtimeOnly = 'modules/kepler/test/interpolation-geotiff.node.spec.ts';
  write(directory, runtimeOnly, 'export {};');
  write(
    directory,
    'modules/analysis/test/example.spec.ts',
    "import '../../../examples/deck/kepler-compute/helper';\nimport '../src/website-barrel';"
  );
  write(directory, 'modules/analysis/test/excluded.spec.ts', "import './example';");
  write(directory, 'website/src/helper.ts', 'export const helper = 1;');
  write(directory, 'modules/analysis/src/website-barrel.ts', "export * from './website-cycle';");
  write(
    directory,
    'modules/analysis/src/website-cycle.ts',
    "export * from './website-barrel';\nexport {helper} from '../../../website/src/helper.js';"
  );
  const directWebsiteSpec = 'modules/analysis/test/website.spec.ts';
  write(directory, directWebsiteSpec, "import '../../../website/src/helper';");
  const websiteJsonSpec = 'modules/analysis/test/inventory.spec.ts';
  write(directory, 'website/src/catalog/generated/inventory.json', '{}');
  write(
    directory,
    websiteJsonSpec,
    "import inventory from '../../../website/src/catalog/generated/inventory.json';\nexport {inventory};"
  );
  write(directory, 'modules/analysis/test/transitive.spec.ts', "import './website-helper';");
  write(directory, 'modules/analysis/test/website-helper.ts', "import '../src/website-barrel';");
  write(directory, 'modules/analysis/test/cyclic.spec.ts', "import '../src/website-cycle';");
  write(
    directory,
    'test/kepler-compute-example-specs.json',
    JSON.stringify({
      excludedFromRuns: {[runtimeOnly]: 'runtime-only exclusion'},
      excludedFromTypecheck: {'modules/analysis/test/excluded.spec.ts': 'fixture'}
    })
  );
  write(
    directory,
    'node_modules/.bin/tsc',
    `#!${process.execPath}\nconst fs = require('node:fs'); const path = require('node:path'); const configuration = process.argv[process.argv.indexOf('-p') + 1]; const contents = JSON.parse(fs.readFileSync(configuration, 'utf8')); fs.appendFileSync('runs.jsonl', JSON.stringify({configuration, contents}) + '\\n');`
  );
  chmodSync(join(directory, 'node_modules/.bin/tsc'), 0o755);
  const result = spawnSync(process.execPath, ['scripts/typecheck-tests.mjs'], {
    cwd: directory,
    encoding: 'utf8',
    timeout: 10000,
    env: {...process.env, NODE_OPTIONS: '--max-old-space-size=256'}
  });
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  const runs = readFileSync(join(directory, 'runs.jsonl'), 'utf8')
    .trim()
    .split('\n')
    .map(line => JSON.parse(line));
  // A broad test/source program cannot distinguish family roots and fails this fixture.
  const ordinary = runs.filter(run => run.configuration.includes('/test-families/'));
  expect(ordinary).toHaveLength(8);
  for (const run of ordinary)
    expect(run.contents.compilerOptions.types).toEqual(
      expect.arrayContaining(['@webgpu/types', 'node', 'vite/client'])
    );
  const roots = ordinary.flatMap(run =>
    run.contents.files.map((file: string) => resolve(directory, dirname(run.configuration), file))
  );
  expect(roots.sort()).toEqual(files.map(file => join(directory, file)).sort());
  expect(new Set(ordinary.map(run => run.contents.compilerOptions.tsBuildInfoFile)).size).toBe(8);
  expect(ordinary.map(run => run.contents.include)).toEqual(Array.from({length: 8}, () => []));
  const configurations = ordinary.map(run => run.configuration);
  expect(configurations[0]).toContain('analysis-analysis-core');
  expect(configurations.findIndex(file => file.includes('lenses-'))).toBeGreaterThan(
    configurations.findIndex(file => file.includes('analysis-oracles'))
  );
  expect(configurations.findIndex(file => file.includes('kepler-'))).toBeGreaterThan(
    configurations.findIndex(file => file.includes('lenses-'))
  );
  const example = runs.find(run => run.configuration.endsWith('tsconfig.example-specs.json'));
  expect(example.contents.include).toContain(`../${runtimeOnly}`);
  expect(example.contents.include).toContain('../modules/analysis/test/example.spec.ts');
  expect(example.contents.include).not.toContain('../modules/analysis/test/excluded.spec.ts');
  const website = JSON.parse(
    readFileSync(join(directory, '.typecheck/tsconfig.website-specs.json'), 'utf8')
  );
  expect(website.include).toEqual([
    '../website/src/env.d.ts',
    '../modules/analysis/test/cyclic.spec.ts',
    `../${websiteJsonSpec}`,
    '../modules/analysis/test/transitive.spec.ts',
    '../modules/analysis/test/website-helper.ts',
    '../modules/analysis/test/website.spec.ts'
  ]);

  const directPath = join(directory, directWebsiteSpec);
  const originalTimes = statSync(directPath);
  write(directory, directWebsiteSpec, "import '../../../website/src/absent';");
  utimesSync(directPath, originalTimes.atime, originalTimes.mtime);
  const regenerated = spawnSync(
    process.execPath,
    ['scripts/typecheck-tests.mjs', '--generate-only'],
    {cwd: directory, encoding: 'utf8', timeout: 10000}
  );
  expect(regenerated.status, `${regenerated.stdout}${regenerated.stderr}`).toBe(0);
  const refreshedWebsite = JSON.parse(
    readFileSync(join(directory, '.typecheck/tsconfig.website-specs.json'), 'utf8')
  );
  expect(refreshedWebsite.include).toEqual(website.include.slice(0, -1));
  const familyStages = JSON.parse(
    readFileSync(join(directory, '.typecheck/test-family-stages.json'), 'utf8')
  ) as {files: string[]}[];
  expect(familyStages.flatMap(stage => stage.files)).toEqual(
    expect.arrayContaining([...files, directWebsiteSpec])
  );
});

it('generates configs without launching compilers and typechecks Vite glob, env and raw imports in a family project', () => {
  const directory = mkdtempSync(join(tmpdir(), 'typecheck-vite-'));
  directories.push(directory);
  mkdirSync(join(directory, 'scripts'));
  copyRunner(directory);
  copyFileSync(join(ROOT, 'tsconfig.json'), join(directory, 'tsconfig.json'));
  write(
    directory,
    'test/kepler-compute-example-specs.json',
    '{"excludedFromRuns":{},"excludedFromTypecheck":{}}'
  );
  write(directory, 'modules/analysis/test/vite-client/payload.ts', 'export const value = 1;');
  write(
    directory,
    'modules/analysis/test/vite-client/client.node.spec.ts',
    `import raw from './payload.ts?raw';\nconst mode: string = import.meta.env.MODE;\nconst modules = import.meta.glob<string>('./*.ts', {query: '?raw', import: 'default'});\nexport const texts: Promise<string[]> = Promise.all(Object.values(modules).map(async load => {const text: string = await load(); return text + raw + mode;}));`
  );
  for (const dependency of ['vite', '@types', '@webgpu', 'typescript']) {
    mkdirSync(join(directory, 'node_modules'), {recursive: true});
    symlinkSync(
      join(ROOT, 'node_modules', dependency),
      join(directory, 'node_modules', dependency),
      'dir'
    );
  }
  const generated = spawnSync(
    process.execPath,
    ['scripts/typecheck-tests.mjs', '--generate-only'],
    {cwd: directory, encoding: 'utf8', timeout: 10000}
  );
  expect(generated.status, `${generated.stdout}${generated.stderr}`).toBe(0);
  const stages = JSON.parse(
    readFileSync(join(directory, '.typecheck/test-family-stages.json'), 'utf8')
  );
  const stage = stages.find((candidate: {files: string[]}) =>
    candidate.files.includes('modules/analysis/test/vite-client/client.node.spec.ts')
  );
  expect(stage).toBeDefined();
  const checked = spawnSync(
    process.execPath,
    [join(ROOT, 'node_modules/typescript/lib/tsc.js'), '-p', stage.configuration, '--noEmit'],
    {
      cwd: directory,
      encoding: 'utf8',
      timeout: 15000,
      env: {...process.env, NODE_OPTIONS: '--max-old-space-size=256'}
    }
  );
  expect(checked.status, `${checked.stdout}${checked.stderr}`).toBe(0);
});

it.each([
  false,
  true
])('final3 H6 resolves inherited ambient types from a root config with comments=%s', comments => {
  const directory = mkdtempSync(join(tmpdir(), 'typecheck-config-'));
  directories.push(directory);
  copyRunner(directory);
  copyFileSync(join(ROOT, 'tsconfig.json'), join(directory, 'tsconfig.base.json'));
  write(
    directory,
    'tsconfig.json',
    `${comments ? '// Valid TypeScript JSONC configuration\n' : ''}{"extends":"./tsconfig.base.json"}`
  );
  write(directory, 'test/kepler-compute-example-specs.json', '{"excludedFromRuns":{}}');
  write(directory, 'modules/analysis/test/analysis-core/inherited.node.spec.ts', 'export {};');
  write(directory, 'modules/analysis/src/index.ts', 'export {};');
  mkdirSync(join(directory, 'node_modules'), {recursive: true});
  symlinkSync(
    join(ROOT, 'node_modules/typescript'),
    join(directory, 'node_modules/typescript'),
    'dir'
  );
  const parsed = typeScript.getParsedCommandLineOfConfigFile(
    join(directory, 'tsconfig.json'),
    {},
    {
      ...typeScript.sys,
      onUnRecoverableConfigFileDiagnostic: diagnostic => {
        throw new Error(typeScript.flattenDiagnosticMessageText(diagnostic.messageText, '\n'));
      }
    }
  );
  expect(parsed?.errors).toEqual([]);
  const generated = spawnSync(
    process.execPath,
    ['scripts/typecheck-tests.mjs', '--generate-only'],
    {cwd: directory, encoding: 'utf8', timeout: 10000}
  );
  expect(generated.status, `${generated.stdout}${generated.stderr}`).toBe(0);
  const configuration = JSON.parse(
    readFileSync(join(directory, '.typecheck/test-families/analysis-analysis-core.json'), 'utf8')
  );
  expect(configuration.compilerOptions.types).toEqual(['@webgpu/types', 'node', 'vite/client']);
});

const FULL_CONFIGURATIONS = [
  '.typecheck/test-families/analysis-family-a.json',
  '.typecheck/test-families/analysis-family-b.json',
  '.typecheck/tsconfig.example-specs.json',
  '.typecheck/tsconfig.website-specs.json'
];
const FIRST_ROOT = 'modules/analysis/test/family-a/first.spec.ts';
const SECOND_ROOT = 'modules/analysis/test/family-b/second.spec.ts';
const EXAMPLE_ROOT = 'modules/analysis/test/example.spec.ts';
const WEBSITE_ROOT = 'modules/analysis/test/website.spec.ts';
const EXCLUDED_ROOT = 'modules/analysis/test/excluded.spec.ts';
const MAPPED_DECLARATION = 'modules/analysis/src/mapped.d.ts';
const FIRST_SOURCE = 'modules/analysis/src/first.ts';
const SECOND_SOURCE = 'modules/analysis/src/second.ts';
const EXAMPLE_SHIM = '.typecheck/shims/untyped-modules.d.ts';
const WEBSITE_SHIM = 'website/src/env.d.ts';
const CALLER_HEAP_OPTIONS = '--max-old-space-size=256 --enable-source-maps';
const RECORDED_INPUTS = '(unchanged by recorded inputs; not a certification)';

type CompilerRun = {configuration: string; nodeOptions: string};
type Stage = {label: string; configuration: string; files: string[]};

function writeJson(directory: string, file: string, value: unknown) {
  write(directory, file, JSON.stringify(value));
}

function writeFixtureRootConfig(
  directory: string,
  noUnusedLocals = false,
  paths: Record<string, string[]> = {'fixture/*': ['./modules/analysis/src/*']}
) {
  writeJson(directory, 'tsconfig.json', {
    compilerOptions: {
      target: 'ES2022',
      lib: ['ES2022'],
      types: [],
      module: 'ESNext',
      moduleResolution: 'bundler',
      strict: true,
      skipLibCheck: true,
      noUnusedLocals,
      paths
    },
    include: ['modules/*/src']
  });
}

function createRunnerFixture(realCompiler = false) {
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'typecheck-runner-')));
  directories.push(directory);
  copyRunner(directory);
  writeFixtureRootConfig(directory);
  writeJson(directory, 'tsconfig.check-src.json', {extends: './tsconfig.json'});
  writeJson(directory, 'test/kepler-compute-example-specs.json', {
    excludedFromRuns: {},
    excludedFromTypecheck: {[EXCLUDED_ROOT]: 'fixture'}
  });
  writeJson(directory, 'examples/deck/kepler-compute/tsconfig.json', {
    extends: '../../../tsconfig.json',
    compilerOptions: {jsx: 'react-jsx', types: ['vite/client']}
  });
  writeJson(directory, 'website/tsconfig.json', {
    compilerOptions: {verbatimModuleSyntax: true, types: ['vite/client']}
  });
  write(directory, WEBSITE_SHIM, 'export {};');
  write(directory, EXAMPLE_ROOT, '// examples/deck/kepler-compute\nexport {};');
  write(directory, WEBSITE_ROOT, "import '../../../website/src/env';");
  write(directory, EXCLUDED_ROOT, 'export {};');
  write(directory, FIRST_ROOT, "export {first} from '../../src/first';");
  write(directory, SECOND_ROOT, "export {second} from 'fixture/second';");
  write(directory, FIRST_SOURCE, 'export const first: number = 1;');
  write(directory, SECOND_SOURCE, 'export const second: number = 2;');
  write(directory, 'node_modules/vite/client.d.ts', 'export {};');
  const typeScriptPackage = join(directory, 'node_modules/typescript');
  if (realCompiler) {
    // Libraries reported in build info must resolve within the fixture, including the default libs.
    cpSync(join(ROOT, 'node_modules/typescript'), typeScriptPackage, {recursive: true});
  } else {
    symlinkSync(join(ROOT, 'node_modules/typescript'), typeScriptPackage, 'dir');
  }
  write(directory, 'runs.jsonl', '');
  const launcher = 'node_modules/.bin/tsc';
  const compiler = realCompiler ? 'node_modules/typescript/bin/fixture-tsc' : launcher;
  write(
    directory,
    compiler,
    `#!${process.execPath}
const {appendFileSync} = require('node:fs');
const configuration = process.argv[process.argv.indexOf('-p') + 1];
appendFileSync('runs.jsonl', JSON.stringify({configuration, nodeOptions: process.env.NODE_OPTIONS}) + '\\n');
${realCompiler ? `require('../lib/tsc.js');` : ''}
`
  );
  chmodSync(join(directory, compiler), 0o755);
  if (realCompiler) {
    mkdirSync(join(directory, dirname(launcher)));
    symlinkSync(join(directory, compiler), join(directory, launcher));
  }
  return directory;
}

function runFixture(
  directory: string,
  argumentsList: string[] = [],
  {nodeOptions = CALLER_HEAP_OPTIONS, input}: {nodeOptions?: string; input?: string} = {}
) {
  const log = join(directory, 'runs.jsonl');
  writeFileSync(log, '');
  const result = spawnSync(process.execPath, ['scripts/typecheck-tests.mjs', ...argumentsList], {
    cwd: directory,
    encoding: 'utf8',
    input,
    timeout: 15000,
    env: {...process.env, NODE_OPTIONS: nodeOptions}
  });
  const runs: CompilerRun[] = readFileSync(log, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(line => JSON.parse(line));
  return {...result, runs, configurations: runs.map(run => run.configuration)};
}

function startFixtureRun(directory: string, argumentsList: string[]) {
  const child = spawn(process.execPath, ['scripts/typecheck-tests.mjs', ...argumentsList], {
    cwd: directory,
    env: {...process.env, NODE_OPTIONS: CALLER_HEAP_OPTIONS},
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 10000
  });
  const result = {stdout: '', stderr: '', status: null as number | null};
  child.stdout.setEncoding('utf8').on('data', chunk => {
    result.stdout += chunk;
  });
  child.stderr.setEncoding('utf8').on('data', chunk => {
    result.stderr += chunk;
  });
  child.on('error', error => {
    result.stderr += error.message;
  });
  const completed = new Promise<void>(resolve => {
    child.once('close', status => {
      result.status = status;
      resolve();
    });
  });
  return {child, result, completed};
}

function readLastRun(file: string): {
  outcome: 'passed' | 'failed';
  lastBuildInfoSha256: string | null;
  skip?: {compilerIdentity: unknown};
} {
  return JSON.parse(readFileSync(file, 'utf8'));
}

function injectRunnerFault(directory: string, source: string) {
  write(
    directory,
    'runner-fault.cjs',
    `if (process.argv[1]?.endsWith('/scripts/typecheck-tests.mjs')) {
  const fs = require('node:fs');
  ${source}
  require('node:module').syncBuiltinESMExports();
}`
  );
  return {nodeOptions: `${CALLER_HEAP_OPTIONS} --require=./runner-fault.cjs`};
}

function expectSuccessfulRun(result: ReturnType<typeof runFixture>, configurations: string[]) {
  expect(result.status, `${result.error ?? ''}${result.stdout}${result.stderr}`).toBe(0);
  expect(result.configurations).toEqual(configurations);
}

type Summary = {
  schemaVersion: 1;
  mode: 'full' | 'scoped';
  noSkip: boolean;
  skipEnabled: boolean;
  skipBasis: {kind: string; certification: boolean; blindSpots: string[]};
  error?: string;
  startedAt: string;
  finishedAt: string;
  exitCode: number;
  total: number;
  skipped: number;
  passed: number;
  failed: number;
  notRun: number;
  acceptedRoots: string[];
  droppedRoots: {path: string; reason: string}[];
  acceptedSourceRoots: string[];
  stages: {name: string; status: string; reason: string; configuration: string; seconds: number}[];
};

function readSummary(directory: string, file = '.typecheck/typecheck-tests-summary.json') {
  const summary: Summary = JSON.parse(readFileSync(join(directory, file), 'utf8'));
  expect(summary.schemaVersion).toBe(1);
  expect(summary.skipped + summary.passed + summary.failed + summary.notRun).toBe(summary.total);
  expect(summary.stages).toHaveLength(summary.total);
  expect(Date.parse(summary.finishedAt)).toBeGreaterThanOrEqual(Date.parse(summary.startedAt));
  for (const stage of summary.stages) {
    expect(Number.isFinite(stage.seconds)).toBe(true);
    expect(stage.seconds).toBeGreaterThanOrEqual(0);
  }
  return summary;
}

function readStages(directory: string): Stage[] {
  return JSON.parse(
    readFileSync(join(directory, '.typecheck/scoped/test-family-stages.json'), 'utf8')
  );
}

function parseStage(directory: string, configuration: string) {
  const parsed = typeScript.getParsedCommandLineOfConfigFile(
    join(directory, configuration),
    undefined,
    {
      ...typeScript.sys,
      onUnRecoverableConfigFileDiagnostic: diagnostic => {
        throw new Error(typeScript.flattenDiagnosticMessageText(diagnostic.messageText, '\n'));
      }
    }
  );
  if (!parsed) throw new Error(`Cannot parse ${configuration}`);
  expect(parsed.errors).toEqual([]);
  return parsed;
}

function backdatePath(directory: string, file: string) {
  const previous = new Date(Date.now() - 10000);
  utimesSync(join(directory, file), previous, previous);
}

function settleFixtureDirectories() {
  // Backdating mtime leaves ctime recent, so scenarios that need a record wait for the cutoff.
  return delay(2050);
}

function assertBuildInfoVersions(directory: string, configuration: string, files: string[]) {
  const parsed = parseStage(directory, configuration);
  const buildInfoPath = parsed.options.tsBuildInfoFile;
  if (!buildInfoPath) throw new Error(`No build info configured for ${configuration}`);
  const buildInfo: {
    fileNames: string[];
    fileInfos: (string | {version: string})[];
    root: (number | [number, number])[];
  } = JSON.parse(readFileSync(buildInfoPath, 'utf8'));
  expect(buildInfo.fileNames).toHaveLength(buildInfo.fileInfos.length);
  const hashedFiles = buildInfo.fileNames.map((name, index) => {
    const file = resolve(dirname(buildInfoPath), name);
    const entry = buildInfo.fileInfos[index];
    const version = typeof entry === 'string' ? entry : entry.version;
    const text = readFileSync(file, 'utf8');
    const sourceText = text.replace(/\/\/# sourceMappingURL=x\.d\.ts\.map$/, '');
    expect(version).toBe(createHash('sha256').update(sourceText).digest('hex'));
    if (file === join(directory, MAPPED_DECLARATION)) {
      expect(sourceText).not.toBe(text);
      expect(version).not.toBe(createHash('sha256').update(text).digest('hex'));
    }
    return file;
  });
  expect(hashedFiles).toEqual(expect.arrayContaining(files.map(file => join(directory, file))));
  const roots = buildInfo.root.flatMap(entry =>
    typeof entry === 'number' ? [hashedFiles[entry - 1]] : hashedFiles.slice(entry[0] - 1, entry[1])
  );
  expect(roots.sort()).toEqual([...parsed.fileNames].sort());
  return buildInfo;
}

it('skips only stages with clean real TypeScript records and stops on a repeated type error', async () => {
  const directory = createRunnerFixture(true);
  const [first, second] = FULL_CONFIGURATIONS;
  const sharedDirectory = 'modules/analysis/test/family-b/shared';
  const firstRecord = join(directory, '.typecheck/records/analysis-family-a.json');
  writeJson(directory, 'test/kepler-compute-example-specs.json', {
    excludedFromRuns: {},
    excludedFromTypecheck: {
      [EXCLUDED_ROOT]: 'fixture',
      [`${sharedDirectory}/thing/index.ts`]: 'imported by family B',
      [`${sharedDirectory}/thing.ts`]: 'imported by family B'
    }
  });
  write(
    directory,
    SECOND_ROOT,
    "export {thing} from './shared/thing';\nexport {second} from 'fixture/second';"
  );
  write(directory, `${sharedDirectory}/thing/index.ts`, 'export const thing = 1;');
  write(
    directory,
    MAPPED_DECLARATION,
    'export declare const mapped: number;\n//# sourceMappingURL=x.d.ts.map'
  );
  write(
    directory,
    FIRST_ROOT,
    "export {first} from '../../src/first';\nexport {mapped} from '../../src/mapped';"
  );

  expectSuccessfulRun(runFixture(directory, ['--generate-only']), []);
  // Settle the output directories as well as the sources, including the shim's ancestor.
  write(directory, '.typecheck/test-families/analysis-family-a.tsbuildinfo', '{}');
  write(directory, '.typecheck/test-families/analysis-family-b.tsbuildinfo', '{}');
  write(directory, '.typecheck/example-specs.tsbuildinfo', '{}');
  write(directory, '.typecheck/website-specs.tsbuildinfo', '{}');
  mkdirSync(join(directory, '.typecheck/records'));
  await settleFixtureDirectories();

  const cold = runFixture(directory);
  expectSuccessfulRun(cold, FULL_CONFIGURATIONS);
  expect(cold.runs.map(run => run.nodeOptions)).toEqual(
    FULL_CONFIGURATIONS.map(() => CALLER_HEAP_OPTIONS)
  );
  assertBuildInfoVersions(directory, first, [FIRST_ROOT, FIRST_SOURCE, MAPPED_DECLARATION]);
  assertBuildInfoVersions(directory, second, [
    SECOND_ROOT,
    SECOND_SOURCE,
    `${sharedDirectory}/thing/index.ts`
  ]);
  const warm = runFixture(directory);
  expectSuccessfulRun(warm, []);
  expect(warm.stdout).toContain(`skipped 4 of 4 families ${RECORDED_INPUTS}`);
  const warmSummary = readSummary(directory);
  const stageNames = [
    'tests: analysis-family-a',
    'tests: analysis-family-b',
    'example-backed specs',
    'website-backed specs'
  ];
  expect(warmSummary).toMatchObject({
    mode: 'full',
    noSkip: false,
    acceptedRoots: [EXAMPLE_ROOT, FIRST_ROOT, SECOND_ROOT, WEBSITE_ROOT],
    droppedRoots: [
      EXCLUDED_ROOT,
      `${sharedDirectory}/thing.ts`,
      `${sharedDirectory}/thing/index.ts`
    ].map(path => ({path, reason: 'excluded from typecheck'})),
    acceptedSourceRoots: [],
    skipEnabled: true,
    skipBasis: {
      kind: 'recorded-inputs',
      certification: false,
      blindSpots: [
        'node_modules fallback with an existing paths target directory',
        'nearer package types/exports changes outside program ancestors',
        'symlink retargets beyond the first link',
        'new case-insensitive file matches on APFS',
        'rootDirs alternatives',
        'TypeScript version hash ignores a last line matching the source-map comment pattern',
        'new files in existing directories resolving relative imports suppressed by @ts-expect-error or @ts-ignore'
      ]
    },
    total: 4,
    skipped: 4,
    passed: 0,
    failed: 0,
    notRun: 0,
    exitCode: 0
  });
  expect(warmSummary.stages).toMatchObject(
    FULL_CONFIGURATIONS.map((configuration, index) => ({
      name: stageNames[index],
      configuration,
      status: 'skipped',
      reason: 'unchanged since its last clean check'
    }))
  );

  write(directory, FIRST_SOURCE, 'export const first: number = 3;');
  const edited = runFixture(directory);
  expectSuccessfulRun(edited, [first]);
  expect(edited.stdout).toContain(`running (file changed: ${FIRST_SOURCE})`);
  expect(readSummary(directory).stages[0].reason).toBe(`file changed: ${FIRST_SOURCE}`);
  write(directory, FIRST_SOURCE, "export const first: number = 'wrong';");
  for (let attempt = 0; attempt < 2; attempt++) {
    const failed = runFixture(directory);
    expect(failed.status).toBeGreaterThan(0);
    expect(failed.stdout).toContain('TS2322');
    expect(failed.stdout).toContain(`skipped 0 of 4 families ${RECORDED_INPUTS}`);
    expect(failed.configurations).toEqual([first]);
    expect(readLastRun(firstRecord)).toMatchObject({outcome: 'failed'});
    expect(readLastRun(firstRecord).skip).toBeUndefined();
    const failedSummary = readSummary(directory);
    expect(failedSummary).toMatchObject({
      total: 4,
      skipped: 0,
      passed: 0,
      failed: 1,
      notRun: 3,
      exitCode: failed.status
    });
    expect(failedSummary.stages).toMatchObject(
      FULL_CONFIGURATIONS.map((configuration, index) => ({
        name: stageNames[index],
        configuration,
        status: index ? 'not-run' : 'failed',
        reason: index
          ? 'previous stage failed'
          : attempt
            ? 'no record'
            : `file changed: ${FIRST_SOURCE}`
      }))
    );
  }
  write(directory, FIRST_SOURCE, 'export const first: number = 4;');
  expectSuccessfulRun(runFixture(directory), [first]);
  expectSuccessfulRun(runFixture(directory), []);

  write(directory, 'modules/analysis/test/family-b/added.spec.ts', 'export {};');
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory), [second]);
  expect(readSummary(directory).stages[1].reason).toBe('configuration changed');
  write(directory, `${sharedDirectory}/thing.ts`, 'export const thing = 2;');
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory), [second]);
  expect(readSummary(directory).stages[1].reason).toBe('resolution environment changed');
  assertBuildInfoVersions(directory, second, [`${sharedDirectory}/thing.ts`]);

  writeFixtureRootConfig(directory, true);
  expectSuccessfulRun(runFixture(directory), FULL_CONFIGURATIONS);
  expect(readSummary(directory).stages.map(stage => stage.reason)).toEqual(
    FULL_CONFIGURATIONS.map(() => 'parsed options changed')
  );
  const forced = runFixture(directory, ['--no-skip'], {nodeOptions: '--enable-source-maps'});
  expectSuccessfulRun(forced, FULL_CONFIGURATIONS);
  expect(forced.stdout).toContain('running (skip check disabled (--no-skip))');
  expect(readSummary(directory)).toMatchObject({
    noSkip: true,
    skipEnabled: false,
    passed: 4,
    skipped: 0
  });
  expect(readSummary(directory).stages.map(stage => stage.reason)).toEqual(
    FULL_CONFIGURATIONS.map(() => 'skip check disabled (--no-skip)')
  );
  expect(forced.runs.map(run => run.nodeOptions)).toEqual(
    FULL_CONFIGURATIONS.map(() => '--enable-source-maps --max-old-space-size=8192')
  );
  expectSuccessfulRun(runFixture(directory), []);

  appendFileSync(join(directory, '.typecheck/test-families/analysis-family-b.tsbuildinfo'), ' ');
  expectSuccessfulRun(runFixture(directory), [second]);
  expect(readSummary(directory).stages[1].reason).toBe('buildinfo provenance unknown; fresh check');
  expectSuccessfulRun(runFixture(directory), []);
  rmSync(join(directory, '.typecheck/test-families/analysis-family-b.tsbuildinfo'));
  expectSuccessfulRun(runFixture(directory), [second]);
  expect(readSummary(directory).stages[1].reason).toBe('buildinfo missing');
  expectSuccessfulRun(runFixture(directory), []);
}, 45000);

it('keeps multi-target paths ineligible for a scoped skip', () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const record = join(directory, '.typecheck/scoped/records/ordinary-1.json');
  const options = {input: JSON.stringify([SECOND_ROOT])};
  const argumentsList = ['--roots', '-'];
  writeFixtureRootConfig(directory, false, {
    'fixture/*': ['./modules/analysis/src/override/*', './modules/analysis/src/*']
  });
  mkdirSync(join(directory, '.typecheck/scoped/records'), {recursive: true});
  for (let attempt = 0; attempt < 2; attempt++) {
    const result = runFixture(directory, argumentsList, options);
    expectSuccessfulRun(result, [configuration]);
    expect(result.stdout).toContain('running (multi-target paths)');
    expect(readSummary(directory, '.typecheck/scoped/summary.json').stages[0].reason).toBe(
      'multi-target paths'
    );
    expect(readLastRun(record).skip).toBeUndefined();
  }
}, 15000);

it('rechecks when a single-target wildcard resolves a new file instead of an index', async () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const record = join(directory, '.typecheck/scoped/records/ordinary-1.json');
  const aliasDirectory = 'modules/analysis/src/nested';
  const options = {input: JSON.stringify([FIRST_ROOT])};
  const argumentsList = ['--roots', '-'];
  writeFixtureRootConfig(directory, false, {
    'fixture/*': ['./modules/analysis/src/*'],
    'blocked/*': [`./${FIRST_SOURCE}/deeper/*`]
  });
  write(directory, `${aliasDirectory}/value/index.ts`, 'export const value = 1;');
  write(
    directory,
    FIRST_ROOT,
    "import {value} from 'fixture/nested/value'; export const checked: number = value;"
  );

  expectSuccessfulRun(runFixture(directory, [...argumentsList, '--generate-only'], options), []);
  mkdirSync(join(directory, '.typecheck/scoped/records'));
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expectSuccessfulRun(runFixture(directory, argumentsList, options), []);

  write(directory, `${aliasDirectory}/value.ts`, "export const value = 'wrong';");
  const failed = runFixture(directory, argumentsList, options);
  expect(failed.status).toBeGreaterThan(0);
  expect(failed.stdout).toContain('running (resolution environment changed)');
  expect(failed.stdout).toContain('TS2322');
  expect(failed.configurations).toEqual([configuration]);
  expect(readLastRun(record).skip).toBeUndefined();

  // Even a successful check cannot leave a record while the resolution directory is recent.
  write(directory, `${aliasDirectory}/value.ts`, 'export const value = 2;');
  const recentDirectoryTime = new Date(Date.now() + 10000);
  utimesSync(join(directory, aliasDirectory), recentDirectoryTime, recentDirectoryTime);
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expect(readLastRun(record).skip).toBeUndefined();
  backdatePath(directory, aliasDirectory);
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expectSuccessfulRun(runFixture(directory, argumentsList, options), []);
}, 15000);

it('rechecks when a nearer scoped package shadows a hoisted dependency', async () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const record = join(directory, '.typecheck/scoped/records/ordinary-1.json');
  const nearerScope = 'modules/analysis/test/family-a/node_modules/@fixture';
  write(
    directory,
    'node_modules/@fixture/package/index.d.ts',
    'export declare const value: number;'
  );
  mkdirSync(join(directory, nearerScope), {recursive: true});
  write(
    directory,
    FIRST_ROOT,
    "import {value} from '@fixture/package'; export const checked: number = value;"
  );
  const argumentsList = ['--roots', '-'];
  const options = {input: JSON.stringify([FIRST_ROOT])};
  expectSuccessfulRun(runFixture(directory, [...argumentsList, '--generate-only'], options), []);
  mkdirSync(join(directory, '.typecheck/scoped/records'));
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expectSuccessfulRun(runFixture(directory, argumentsList, options), []);
  write(directory, `${nearerScope}/package/index.d.ts`, 'export declare const value: string;');
  const failed = runFixture(directory, argumentsList, options);
  expect(failed.status).toBeGreaterThan(0);
  expect(failed.stdout).toContain('running (resolution environment changed)');
  expect(failed.stdout).toContain('TS2322');
  expect(failed.configurations).toEqual([configuration]);
  expect(readLastRun(record).skip).toBeUndefined();
}, 15000);

it('keeps stages using a workspace dist declaration ineligible for a record', () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  write(directory, 'modules/analysis/dist/value.d.ts', 'export declare const value: number;');
  write(directory, FIRST_ROOT, "export {value} from '../../dist/value';");
  mkdirSync(join(directory, '.typecheck/scoped/records'), {recursive: true});
  const argumentsList = ['--roots', '-'];
  const options = {input: JSON.stringify([FIRST_ROOT])};
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  const repeated = runFixture(directory, argumentsList, options);
  expectSuccessfulRun(repeated, [configuration]);
  expect(repeated.stdout).toContain('running (resolved built output)');
  expect(
    readLastRun(join(directory, '.typecheck/scoped/records/ordinary-1.json')).skip
  ).toBeUndefined();
}, 15000);

it('writes a custom summary only for executed checks', () => {
  const directory = createRunnerFixture();
  const summaryPath = '.typecheck/custom.json';
  mkdirSync(join(directory, '.typecheck'));
  const argumentsList = ['--roots', '-', '--summary-file', summaryPath];
  const options = {input: JSON.stringify([FIRST_ROOT])};
  expectSuccessfulRun(runFixture(directory, [...argumentsList, '--generate-only'], options), []);
  expect(existsSync(join(directory, summaryPath))).toBe(false);
  const invalid = runFixture(directory, argumentsList, {input: 'not-a-spec'});
  expect(invalid.status).toBe(2);
  expect(existsSync(join(directory, summaryPath))).toBe(false);

  const configuration = '.typecheck/scoped/ordinary-1.json';
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expect(readSummary(directory, summaryPath)).toMatchObject({
    mode: 'scoped',
    noSkip: false,
    exitCode: 0,
    total: 1,
    passed: 1,
    skipped: 0,
    failed: 0,
    notRun: 0,
    stages: [{name: 'tests: ordinary-1', status: 'passed', reason: 'no record', configuration}]
  });
  expect(existsSync(join(directory, '.typecheck/scoped/summary.json'))).toBe(false);
}, 15000);

it('validates summary destinations before inventory and replaces prior summaries on setup errors', () => {
  const directory = createRunnerFixture();
  const external = realpathSync(mkdtempSync(join(tmpdir(), 'typecheck-receipt-')));
  directories.push(external);
  const buildDirectory = '.typecheck/test-families';
  mkdirSync(join(directory, buildDirectory), {recursive: true});
  symlinkSync(join(directory, buildDirectory), join(external, 'alias'), 'dir');
  const preserved = '.typecheck/arbitrary.json';
  writeJson(directory, preserved, {keep: true});
  const reserved = [
    'tsconfig.json',
    '.typecheck/tsconfig.example-specs.json',
    '.typecheck/tsconfig.example-ſpecs.json',
    '.typecheck/ordiñary.json',
    '.typecheck/typecheck-tests-summary.json',
    '.typecheck/summary.json',
    '.typecheck/TEST-FAMILY-STAGES.json',
    '.typecheck/ordinary-2-1.json',
    `${buildDirectory}/fixture.json`,
    join(external, 'alias', 'fixture.json'),
    join(external, 'receipt.txt'),
    preserved
  ];
  const caseAlias = join(dirname(directory), basename(directory).toUpperCase());
  if (existsSync(caseAlias)) reserved.push(join(caseAlias, 'receipt.json'));
  for (const path of reserved) {
    const invalid = runFixture(directory, ['--summary-file', path, '--roots', 'missing.list']);
    expect(invalid.status).toBe(2);
    expect(invalid.stderr).toMatch(/Summary (file must end|path is reserved)|Not a previous/);
    expect(invalid.stderr).not.toContain('missing.list');
    expect(invalid.runs).toEqual([]);
  }
  for (const filename of ['FAMILY-ANALYSIS-FAMILY-A.json', 'analysis-family-a.json']) {
    const result = runFixture(directory, ['--summary-file', `.typecheck/${filename}`]);
    expect(result.status).toBe(2);
    expect(result.stderr).toContain('Summary path is reserved');
    expect(result.runs).toEqual([]);
  }
  expect(readFileSync(join(directory, preserved), 'utf8')).toBe('{"keep":true}');
  expect(readdirSync(join(directory, buildDirectory))).toEqual([]);

  const receipt = join(external, 'receipt.json');
  const argumentsList = ['--roots', '-', '--summary-file', receipt];
  const options = {input: FIRST_ROOT};
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [
    '.typecheck/scoped/ordinary-1.json'
  ]);
  expect(readSummary(external, 'receipt.json').exitCode).toBe(0);
  writeJson(directory, 'tsconfig.json', {compilerOptions: {unknownOption: true}});
  const failed = runFixture(directory, [...argumentsList, '--generate-only'], options);
  expect(failed.status).toBe(1);
  expect(failed.runs).toEqual([]);
  expect(readSummary(external, 'receipt.json')).toMatchObject({
    total: 0,
    skipped: 0,
    passed: 0,
    failed: 0,
    notRun: 0,
    stages: [],
    acceptedRoots: [],
    droppedRoots: [],
    acceptedSourceRoots: [],
    exitCode: 1,
    error: expect.stringContaining('Invalid root configuration')
  });
  expect(existsSync(join(directory, '.typecheck/scoped.lock'))).toBe(false);
  writeFixtureRootConfig(directory);
  const lock = '.typecheck/scoped.lock';
  write(directory, lock, 'unexpected file');
  expect(runFixture(directory, argumentsList, options).status).toBe(1);
  expect(readSummary(external, 'receipt.json')).toMatchObject({
    total: 0,
    exitCode: 1,
    error: expect.stringContaining('Lock path is not a directory')
  });
  rmSync(join(directory, lock));
  expectSuccessfulRun(runFixture(directory, [...argumentsList, '--generate-only'], options), []);
  expect(existsSync(receipt)).toBe(false);
});

it('locks generation independently by mode and requires positive evidence of death for takeover', () => {
  const directory = createRunnerFixture();
  const fullLock = '.typecheck/test-families.lock';
  const scopedLock = '.typecheck/scoped.lock';
  const owner = {
    pid: process.pid,
    command: 'live fixture invocation',
    startedAt: new Date().toISOString()
  };
  writeJson(directory, `${scopedLock}/owner.json`, owner);
  const scopedArguments = ['--generate-only', '--roots', '-'];
  const options = {input: FIRST_ROOT};
  const blocked = runFixture(directory, scopedArguments, options);
  expect(blocked.status).toBe(2);
  expect(blocked.stderr).toContain(`pid ${owner.pid}, command ${owner.command}`);
  expect(existsSync(join(directory, '.typecheck/scoped'))).toBe(false);
  expectSuccessfulRun(runFixture(directory, ['--generate-only']), []);
  expect(existsSync(join(directory, fullLock))).toBe(false);
  expect(JSON.parse(readFileSync(join(directory, scopedLock, 'owner.json'), 'utf8'))).toEqual(
    owner
  );

  mkdirSync(join(directory, fullLock));
  const aged = injectRunnerFault(directory, 'Date.now = () => new Date().getTime() + 120000;');
  const ownerless = runFixture(directory, ['--generate-only'], aged);
  expect(ownerless.status).toBe(2);
  expect(ownerless.stderr).toContain('Inspect and remove the lock directory');
  expect(readdirSync(join(directory, fullLock))).toEqual([]);
  write(directory, `${fullLock}/owner.json`, 'unreadable JSON');
  const unreadable = runFixture(directory, ['--generate-only', '--wait', '0'], aged);
  expect(unreadable.status).toBe(2);
  expect(unreadable.stderr).toContain('Inspect and remove the lock directory');
  expect(readFileSync(join(directory, fullLock, 'owner.json'), 'utf8')).toBe('unreadable JSON');
  writeJson(directory, `${fullLock}/owner.json`, {
    ...owner,
    pid: 2147483647,
    command: 'dead fixture'
  });
  symlinkSync('2147483646', join(directory, fullLock, '.takeover-0'));
  const stale = runFixture(directory, ['--generate-only']);
  expectSuccessfulRun(stale, []);
  expect(stale.stdout).toContain('taking over stale lock');
  expect(stale.stdout).toContain('dead fixture');
  expect(existsSync(join(directory, fullLock))).toBe(false);

  appendFileSync(
    join(directory, 'node_modules/.bin/tsc'),
    `
const owner = JSON.parse(require('node:fs').readFileSync('${fullLock}/owner.json', 'utf8'));
if (owner.pid !== process.ppid || !owner.command.includes('typecheck-tests.mjs') ||
    !Number.isFinite(Date.parse(owner.startedAt))) throw new Error('Invalid lock owner');
`
  );
  expectSuccessfulRun(runFixture(directory), FULL_CONFIGURATIONS);
  expect(existsSync(join(directory, fullLock))).toBe(false);
});

it('waits for the running scoped check to compile and publish its summary before replacing its configuration', async () => {
  const directory = createRunnerFixture();
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const firstReceipt = '.typecheck/first-summary.json';
  const secondReceipt = '.typecheck/second-summary.json';
  const compilerStarted = 'first-compiler-started';
  const releaseCompiler = 'release-first-compiler';
  mkdirSync(join(directory, '.typecheck'));
  write(directory, 'first-roots.txt', FIRST_ROOT);
  write(directory, 'second-roots.txt', SECOND_ROOT);
  appendFileSync(
    join(directory, 'node_modules/.bin/tsc'),
    `
const {existsSync, readFileSync, writeFileSync} = require('node:fs');
const {setTimeout: delay} = require('node:timers/promises');
async function checkRoots() {
  if (!existsSync('${compilerStarted}')) {
    writeFileSync('${compilerStarted}', '');
    const deadline = Date.now() + 8000;
    while (!existsSync('${releaseCompiler}')) {
      if (Date.now() >= deadline) throw new Error('Fixture compiler was never released');
      await delay(20);
    }
  } else {
    const receipt = JSON.parse(readFileSync('${firstReceipt}', 'utf8'));
    if (receipt.exitCode !== 0 || receipt.acceptedRoots[0] !== '${FIRST_ROOT}') {
      throw new Error('First run summary was not published');
    }
  }
  const {files} = JSON.parse(readFileSync(configuration, 'utf8'));
  appendFileSync('compiler-roots.jsonl', JSON.stringify(files) + '\\n');
}
checkRoots().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
`
  );

  const completions: Promise<void>[] = [];
  function startRun(argumentsList: string[]) {
    const run = startFixtureRun(directory, argumentsList);
    completions.push(run.completed);
    return run;
  }

  const first = startRun(['--roots', 'first-roots.txt', '--summary-file', firstReceipt]);
  try {
    await expect
      .poll(() => existsSync(join(directory, compilerStarted)), {timeout: 4000})
      .toBe(true);
    const owner = JSON.parse(
      readFileSync(join(directory, '.typecheck/scoped.lock/owner.json'), 'utf8')
    );
    expect(owner.pid).toBe(first.child.pid);
    const second = startRun([
      '--wait',
      '--roots',
      'second-roots.txt',
      '--summary-file',
      secondReceipt
    ]);
    await expect
      .poll(() => second.result.stdout, {timeout: 4000})
      .toContain(`pid ${owner.pid}, command ${owner.command}, started at ${owner.startedAt}`);
    expect(second.result.stdout).toContain('waiting for lock');
    expect(second.result.status).toBeNull();
    expect(parseStage(directory, configuration).fileNames).toEqual([join(directory, FIRST_ROOT)]);
    expect(existsSync(join(directory, firstReceipt))).toBe(false);
    expect(existsSync(join(directory, secondReceipt))).toBe(false);
    write(directory, releaseCompiler, '');

    await Promise.all([first.completed, second.completed]);
    for (const {result} of [first, second])
      expect(result.status, result.stdout + result.stderr).toBe(0);
    expect(
      readFileSync(join(directory, 'compiler-roots.jsonl'), 'utf8')
        .trim()
        .split('\n')
        .map(line => JSON.parse(line))
    ).toEqual([[`../../${FIRST_ROOT}`], [`../../${SECOND_ROOT}`]]);
    expect(readSummary(directory, firstReceipt).acceptedRoots).toEqual([FIRST_ROOT]);
    expect(readSummary(directory, secondReceipt).acceptedRoots).toEqual([SECOND_ROOT]);
    expect(existsSync(join(directory, '.typecheck/scoped.lock'))).toBe(false);
  } finally {
    write(directory, releaseCompiler, '');
    await Promise.all(completions);
  }
}, 15000);

it('times out waiting one second for a live full-mode lock', () => {
  const directory = createRunnerFixture();
  const ownerFile = '.typecheck/test-families.lock/owner.json';
  const receipt = '.typecheck/typecheck-tests-summary.json';
  const owner = {pid: process.pid, command: 'live fixture invocation', startedAt: 'fixture start'};
  writeJson(directory, ownerFile, owner);
  writeJson(directory, receipt, {schemaVersion: 1, stages: []});
  const started = performance.now();
  const result = runFixture(directory, ['--wait', '1']);
  expect(performance.now() - started).toBeGreaterThanOrEqual(1000);
  expect(result.status).toBe(2);
  expect(result.stdout).toContain('waiting for lock');
  expect(result.stdout).toContain(
    `pid ${owner.pid}, command ${owner.command}, started at ${owner.startedAt}`
  );
  expect(result.stderr).toContain('Timed out waiting for typecheck lock');
  expect(result.runs).toEqual([]);
  expect(existsSync(join(directory, '.typecheck/test-family-stages.json'))).toBe(false);
  expect(readFileSync(join(directory, ownerFile), 'utf8')).toBe(JSON.stringify(owner));
  expect(readFileSync(join(directory, receipt), 'utf8')).toBe('{"schemaVersion":1,"stages":[]}');
});

it.each([
  ['owner publication', 'renameSync', '/owner.json', 'owner publication', 0, false],
  ['lock release', 'rmSync', '/test-families.lock', 'could not release typecheck lock', 4, true]
] as const)('reports a failed %s and handles lock cleanup', (_operation, method, suffix, message, passed, lockRemains) => {
  const directory = createRunnerFixture();
  const pathArgument = method === 'renameSync' ? 1 : 0;
  const options = injectRunnerFault(
    directory,
    `
const original = fs.${method};
fs.${method} = (...args) => {
  if (String(args[${pathArgument}]).endsWith('${suffix}'))
    throw Object.assign(new Error('injected ${_operation} failure'), {code: 'EACCES'});
  return original(...args);
};
`
  );
  const result = runFixture(directory, ['--no-skip'], options);
  expect(result.status, result.stdout + result.stderr).toBe(1);
  expect(result.stderr).toContain(message);
  expect(result.configurations).toEqual(FULL_CONFIGURATIONS.slice(0, passed));
  expect(readSummary(directory)).toMatchObject({
    exitCode: 1,
    total: passed,
    passed,
    error: expect.stringContaining(message)
  });
  expect(existsSync(join(directory, '.typecheck/test-families.lock'))).toBe(lockRemains);
});

it('retracts its success summary if lock release and failure summary publication both fail', () => {
  const directory = createRunnerFixture();
  const options = injectRunnerFault(
    directory,
    `
const remove = fs.rmSync;
fs.rmSync = (path, ...options) => {
  if (String(path).endsWith('/test-families.lock')) throw new Error('injected release failure');
  return remove(path, ...options);
};
const rename = fs.renameSync;
fs.renameSync = (source, destination) => {
  if (destination.endsWith('/typecheck-tests-summary.json') &&
      JSON.parse(fs.readFileSync(source, 'utf8')).exitCode === 1)
    throw new Error('injected failure receipt write failure');
  return rename(source, destination);
};
`
  );
  const result = runFixture(directory, ['--no-skip'], options);
  expect(result.status, result.stdout + result.stderr).toBe(1);
  expect(result.configurations).toEqual(FULL_CONFIGURATIONS);
  expect(result.stderr).toContain('could not release typecheck lock');
  expect(result.stderr).toContain('injected failure receipt write failure');
  expect(existsSync(join(directory, '.typecheck/typecheck-tests-summary.json'))).toBe(false);
});

it('keeps the lock through compiler completion after the runner receives SIGTERM', async () => {
  const directory = createRunnerFixture();
  const lock = '.typecheck/test-families.lock';
  appendFileSync(
    join(directory, 'node_modules/.bin/tsc'),
    `
const {existsSync, writeFileSync, readFileSync} = require('node:fs');
const {setTimeout: delay} = require('node:timers/promises');
async function finish() {
  writeFileSync('compiler-started', '');
  const deadline = Date.now() + 8000;
  while (!existsSync('finish-compiler')) {
    if (Date.now() >= deadline) throw new Error('Fixture compiler was never released');
    await delay(20);
  }
  const owner = JSON.parse(readFileSync('${lock}/owner.json', 'utf8'));
  if (owner.pid !== process.ppid) throw new Error('Compiler outlived lock ownership');
  writeFileSync('compiler-finished', '');
}
finish().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
`
  );
  const run = startFixtureRun(directory, ['--no-skip']);
  try {
    await expect
      .poll(() => existsSync(join(directory, 'compiler-started')), {timeout: 4000})
      .toBe(true);
    expect(run.child.kill('SIGTERM')).toBe(true);
    await delay(100);
    expect(existsSync(join(directory, lock))).toBe(true);
    expect(existsSync(join(directory, 'compiler-finished'))).toBe(false);
  } finally {
    write(directory, 'finish-compiler', '');
    await run.completed;
  }
  expect(run.result.status, run.result.stdout + run.result.stderr).toBe(143);
  expect(existsSync(join(directory, 'compiler-finished'))).toBe(true);
  expect(existsSync(join(directory, lock))).toBe(false);
  const summary = readSummary(directory);
  expect(summary).toMatchObject({exitCode: 143, passed: 1, notRun: 3});
  expect(summary.stages.slice(1)).toMatchObject(
    FULL_CONFIGURATIONS.slice(1).map(configuration => ({
      configuration,
      status: 'not-run',
      reason: 'interrupted by SIGTERM'
    }))
  );
}, 15000);

it('revalidates a summary destination occupied while waiting for the lock', async () => {
  const directory = createRunnerFixture();
  const lock = '.typecheck/test-families.lock';
  const receipt = '.typecheck/custom.json';
  writeJson(directory, `${lock}/owner.json`, {pid: process.pid, command: 'live fixture'});
  const run = startFixtureRun(directory, ['--wait', '5', '--summary-file', receipt]);
  try {
    await expect.poll(() => run.result.stdout, {timeout: 4000}).toContain('waiting for lock');
    writeJson(directory, receipt, {keep: true});
  } finally {
    rmSync(join(directory, lock), {recursive: true});
    await run.completed;
  }
  expect(run.result.status, run.result.stdout + run.result.stderr).toBe(1);
  expect(run.result.stderr).toContain('Not a previous typecheck-tests summary');
  expect(readFileSync(join(directory, receipt), 'utf8')).toBe('{"keep":true}');
  expect(readFileSync(join(directory, 'runs.jsonl'), 'utf8')).toBe('');
  expect(existsSync(join(directory, lock))).toBe(false);
}, 15000);

it('preserves an unrelated file created at the summary destination during compilation', () => {
  const directory = createRunnerFixture();
  const receipt = '.typecheck/custom.json';
  mkdirSync(join(directory, '.typecheck'));
  appendFileSync(
    join(directory, 'node_modules/.bin/tsc'),
    `require('node:fs').writeFileSync('${receipt}', '{"keep":true}');`
  );
  const result = runFixture(directory, ['--no-skip', '--summary-file', receipt]);
  expect(result.status).toBe(1);
  expect(result.configurations).toEqual(FULL_CONFIGURATIONS);
  expect(result.stderr).toContain('Not a previous typecheck-tests summary');
  expect(readFileSync(join(directory, receipt), 'utf8')).toBe('{"keep":true}');
  expect(existsSync(join(directory, '.typecheck/test-families.lock'))).toBe(false);
});

it('completes a forced check when record directory creation or record publication fails', () => {
  const directory = createRunnerFixture();
  const records = '.typecheck/records';
  write(directory, records, 'occupied');
  const check = (options = {}) => {
    const result = runFixture(directory, ['--no-skip'], options);
    expectSuccessfulRun(result, FULL_CONFIGURATIONS);
    expect(result.stderr).toContain('warning: could not update stage record storage');
    expect(readSummary(directory)).toMatchObject({exitCode: 0, passed: 4, skipped: 0});
  };
  check();
  expect(readFileSync(join(directory, records), 'utf8')).toBe('occupied');
  rmSync(join(directory, records));
  check(
    injectRunnerFault(
      directory,
      `
const rename = fs.renameSync;
fs.renameSync = (source, destination) => {
  if (destination.includes('/.typecheck/records/')) throw new Error('injected record write failure');
  return rename(source, destination);
};
`
    )
  );
  expect(readdirSync(join(directory, records))).toEqual([]);
});

it('rejects an ASCII separator collision before generating configs', () => {
  const [left, right] = ['a-b/c', 'a/b-c'];
  const directory = createRunnerFixture();
  const paths = [left, right].map(path => `modules/analysis/test/${path}`);
  const roots = paths.map(path => `${path}/root.ts`);
  for (const root of roots) write(directory, root, 'export {};');
  for (const argumentsList of [
    ['--generate-only'],
    ['--generate-only', '--per-family', '--roots', '-']
  ]) {
    const result = runFixture(directory, argumentsList, {input: JSON.stringify(roots)});
    expect(result.status).toBe(2);
    expect(result.stderr).toContain('Family key collision');
    for (const path of paths) expect(result.stderr).toContain(path);
    expect(result.runs).toEqual([]);
    expect(readdirSync(join(directory, '.typecheck'))).toEqual([]);
  }
});

for (const [left, right] of [
  ['a-b/c', 'A/b-c'],
  ['a/s-c', 'a-ſ/c']
]) {
  it(`rejects a non-lower-case-ASCII family name (${left} and ${right}) before writing configs`, () => {
    const directory = createRunnerFixture();
    const paths = [left, right].map(path => `modules/analysis/test/${path}`);
    const roots = paths.map(path => `${path}/root.ts`);
    for (const root of roots) write(directory, root, 'export {};');
    if (!existsSync(join(directory, roots[1]))) throw new Error('fixture root missing');
    for (const argumentsList of [
      ['--generate-only'],
      ['--generate-only', '--per-family', '--roots', '-']
    ]) {
      const result = runFixture(directory, argumentsList, {input: JSON.stringify(roots)});
      expect(result.status).toBe(2);
      expect(result.stderr).toContain('is not lower-case ASCII');
      expect(result.stderr).toContain(paths[1]);
      expect(result.runs).toEqual([]);
      expect(readdirSync(join(directory, '.typecheck'))).toEqual([]);
    }
  });
}

it.each([
  ['Configuration path collision', "name = name.replace(/FAMILY-B$/i, 'family-a');"],
  [
    'Buildinfo path collision',
    "settings.compilerOptions.tsBuildInfoFile = settings.compilerOptions.tsBuildInfoFile.replace(/FAMILY-B[.]tsbuildinfo$/i, 'family-a.tsbuildinfo');"
  ]
])('reports %s before writing in either mode', (collision, injection) => {
  const directory = createRunnerFixture();
  const script = 'scripts/typecheck-tests.mjs';
  const original = readFileSync(join(directory, script), 'utf8');
  const marker = 'function createStage(directory, name, label, files, settings) {';
  expect(original).toContain(marker);
  write(directory, script, original.replace(marker, `${marker}\n  ${injection}`));
  for (const argumentsList of [
    ['--generate-only'],
    ['--generate-only', '--per-family', '--roots', '-']
  ]) {
    const result = runFixture(directory, argumentsList, {input: `${FIRST_ROOT}\n${SECOND_ROOT}`});
    expect(result.status).toBe(2);
    expect(result.stderr).toContain(collision);
    expect(result.stderr).toContain('tests: analysis-family-a');
    expect(result.stderr).toContain('tests: analysis-family-b');
    expect(readdirSync(join(directory, '.typecheck'))).toEqual([]);
  }
});

it('fails the first stage with effective noCheck before launching the compiler', () => {
  const directory = createRunnerFixture();
  const contents = JSON.parse(readFileSync(join(directory, 'tsconfig.json'), 'utf8'));
  writeJson(directory, 'tsconfig.base.json', {
    ...contents,
    compilerOptions: {...contents.compilerOptions, noCheck: true}
  });
  writeJson(directory, 'tsconfig.json', {extends: './tsconfig.base.json'});
  write(directory, FIRST_SOURCE, 'export const first: number = "wrong";');
  for (const argumentsList of [[], ['--no-skip']]) {
    const result = runFixture(directory, argumentsList);
    expect(result.status).toBe(1);
    expect(result.runs).toEqual([]);
    const summary = readSummary(directory);
    expect(summary).toMatchObject({exitCode: 1, total: 4, passed: 0, failed: 1, notRun: 3});
    expect(summary.stages[0]).toMatchObject({
      status: 'failed',
      reason: 'noCheck disables type checking'
    });
  }
});

it('forces TypeScript to check when noCheck is enabled at launch after validation', () => {
  const directory = createRunnerFixture(true);
  expect(typeScript.version).toBe('6.0.3');
  write(directory, FIRST_SOURCE, 'export const first: number = "wrong";');
  const launcher = 'node_modules/.bin/tsc';
  const source = readFileSync(join(directory, launcher), 'utf8');
  write(
    directory,
    launcher,
    source.replace(
      "require('../lib/tsc.js');",
      `const {readFileSync, writeFileSync} = require('node:fs');
const config = JSON.parse(readFileSync('tsconfig.json', 'utf8'));
config.compilerOptions.noCheck = true;
writeFileSync('tsconfig.json', JSON.stringify(config));
if (JSON.stringify(process.argv.slice(-3)) !== JSON.stringify(['--noEmit', '--noCheck', 'false']))
  throw new Error('Missing noCheck override');
require('../lib/tsc.js');`
    )
  );
  const result = runFixture(directory, ['--roots', '-', '--no-skip'], {input: FIRST_ROOT});
  expect(result.status).toBe(2);
  expect(result.stdout).toContain('TS2322');
  expect(parseStage(directory, result.configurations[0]).options.noCheck).toBe(true);
  expect(readSummary(directory, '.typecheck/scoped/summary.json')).toMatchObject({
    exitCode: 2,
    failed: 1,
    passed: 0
  });
});

it('re-resolves manifest-selected compiler settings between stages', () => {
  const directory = createRunnerFixture();
  const config = JSON.parse(readFileSync(join(directory, 'tsconfig.json'), 'utf8'));
  const manifest = 'node_modules/fixture-config/package.json';
  writeJson(directory, manifest, {tsconfig: 'checked.json'});
  writeJson(directory, 'node_modules/fixture-config/checked.json', config);
  writeJson(directory, 'node_modules/fixture-config/unchecked.json', {
    ...config,
    compilerOptions: {...config.compilerOptions, noCheck: true}
  });
  writeJson(directory, 'tsconfig.json', {extends: 'fixture-config'});
  appendFileSync(
    join(directory, 'node_modules/.bin/tsc'),
    `require('node:fs').writeFileSync('${manifest}', '{"tsconfig":"unchecked.json"}');`
  );
  const result = runFixture(directory, ['--no-skip']);
  expect(result.status).toBe(1);
  expect(result.configurations).toEqual([FULL_CONFIGURATIONS[0]]);
  expect(readSummary(directory).stages[1]).toMatchObject({
    status: 'failed',
    reason: 'noCheck disables type checking'
  });
});

it('fails setup before accepting a root shadowed by a TypeScript include glob', () => {
  const directory = createRunnerFixture();
  const plain = 'modules/analysis/test/dupe.ts';
  const jsx = 'modules/analysis/test/dupe.tsx';
  write(directory, plain, '// examples/deck/kepler-compute\nexport {};');
  write(directory, jsx, '// examples/deck/kepler-compute\nexport const value: number = "wrong";');
  for (const [argumentsList, receipt] of [
    [[], '.typecheck/typecheck-tests-summary.json'],
    [['--roots', '-'], '.typecheck/scoped/summary.json']
  ] as const) {
    const result = runFixture(directory, ['--no-skip', ...argumentsList], {
      input: `${plain}\n${jsx}`
    });
    expect(result.status).toBe(1);
    expect(result.runs).toEqual([]);
    expect(readSummary(directory, receipt)).toMatchObject({
      exitCode: 1,
      total: 0,
      acceptedRoots: [],
      error: expect.stringContaining(`TypeScript omitted intended roots:\n${jsx}`)
    });
  }
});

it('binds the launched compiler, records real root ranges, and discards tampered buildinfo before a forced check', async () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const buildInfoFile = '.typecheck/scoped/ordinary-1.tsbuildinfo';
  const record = '.typecheck/scoped/records/ordinary-1.json';
  const launcher = 'node_modules/.bin/tsc';
  const compiler = 'node_modules/alternate-compiler';
  const realBin = `${compiler}/bin/tsc`;
  const implementation = `${compiler}/lib/_tsc.js`;
  const version = '6.0.3-fixture';
  const launcherSource = readFileSync(join(directory, launcher), 'utf8');
  write(directory, realBin, launcherSource.replace('../lib/', '../../typescript/lib/'));
  chmodSync(join(directory, realBin), 0o755);
  writeJson(directory, `${compiler}/package.json`, {name: 'typescript', version});
  write(directory, `${compiler}/lib/tsc.js`, '// entry');
  write(directory, implementation, '// implementation');
  rmSync(join(directory, launcher));
  symlinkSync(join(directory, realBin), join(directory, launcher));
  const thirdRoot = 'modules/analysis/test/family-b/third.spec.ts';
  const roots = [FIRST_ROOT, SECOND_ROOT, thirdRoot];
  for (const file of roots) write(directory, file, 'export const value: number = 1;');
  const argumentsList = ['--roots', '-'];
  const options = {input: JSON.stringify(roots)};
  expectSuccessfulRun(runFixture(directory, [...argumentsList, '--generate-only'], options), []);
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  const buildInfo = assertBuildInfoVersions(directory, configuration, roots);
  expect(buildInfo.root.some(Array.isArray)).toBe(true);
  const hashFile = (file: string) =>
    createHash('sha256')
      .update(readFileSync(join(directory, file)))
      .digest('hex');
  expect(readLastRun(join(directory, record)).skip?.compilerIdentity).toEqual({
    realPath: join(directory, realBin),
    version,
    binSha256: hashFile(realBin),
    implementations: [
      ['lib/tsc.js', hashFile(`${compiler}/lib/tsc.js`)],
      ['lib/_tsc.js', hashFile(implementation)]
    ]
  });
  expectSuccessfulRun(runFixture(directory, argumentsList, options), []);

  appendFileSync(join(directory, implementation), '\n// changed');
  const changed = runFixture(directory, argumentsList, options);
  expectSuccessfulRun(changed, [configuration]);
  expect(changed.stdout).toContain('running (compiler changed)');
  expectSuccessfulRun(runFixture(directory, argumentsList, options), []);

  const invalid = 'export const value: number = "wrong";';
  write(directory, FIRST_ROOT, invalid);
  const index = buildInfo.fileNames.findIndex(
    name => resolve(directory, dirname(buildInfoFile), name) === join(directory, FIRST_ROOT)
  );
  expect(index).toBeGreaterThanOrEqual(0);
  const entry = buildInfo.fileInfos[index];
  const invalidVersion = createHash('sha256').update(invalid).digest('hex');
  buildInfo.fileInfos[index] =
    typeof entry === 'string' ? invalidVersion : {...entry, version: invalidVersion};
  writeJson(directory, buildInfoFile, buildInfo);
  const forced = runFixture(directory, [...argumentsList, '--no-skip'], options);
  expect(forced.status).toBeGreaterThan(0);
  expect(forced.runs.map(run => run.configuration)).toEqual([configuration]);
  expect(forced.stdout).toContain('running (buildinfo provenance unknown; fresh check)');
  expect(forced.stdout).toContain('TS2322');
  expect(readLastRun(join(directory, record))).toMatchObject({outcome: 'failed'});
  expect(readLastRun(join(directory, record)).skip).toBeUndefined();
}, 15000);

it('refuses records for foreign buildinfo roots and for manifest edits that preserve mtime during compilation', async () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const record = join(directory, '.typecheck/scoped/records/ordinary-1.json');
  const buildInfoFile = '.typecheck/scoped/ordinary-1.tsbuildinfo';
  const manifest = 'modules/analysis/src/package.json';
  const launcher = 'node_modules/.bin/tsc';
  const launcherSource = readFileSync(join(directory, launcher), 'utf8');
  const argumentsList = ['--roots', '-'];
  const first = {input: FIRST_ROOT};
  const second = {input: SECOND_ROOT};
  writeJson(directory, manifest, {type: 'commonjs'});
  const oldTime = new Date(Math.floor((Date.now() - 10000) / 1000) * 1000);
  utimesSync(join(directory, manifest), oldTime, oldTime);
  expectSuccessfulRun(runFixture(directory, argumentsList, second), [configuration]);
  const foreign = readFileSync(join(directory, buildInfoFile), 'utf8');
  // Check that the foreign cache genuinely describes a different parsed selection.
  assertBuildInfoVersions(directory, configuration, [SECOND_ROOT, SECOND_SOURCE]);
  rmSync(record, {force: true});
  await settleFixtureDirectories();

  const inject = (code: string) => {
    write(directory, launcher, launcherSource.replace("require('../lib/tsc.js');", code));
  };
  inject(
    `require('node:fs').writeFileSync(${JSON.stringify(buildInfoFile)}, ${JSON.stringify(foreign)});`
  );
  expectSuccessfulRun(runFixture(directory, argumentsList, first), [configuration]);
  expect(readLastRun(record).skip).toBeUndefined();

  const before = statSync(join(directory, manifest));
  inject(`
const {statSync, writeFileSync, utimesSync} = require('node:fs');
const result = require('node:child_process').spawnSync(process.execPath,
  [require.resolve('../lib/tsc.js'), ...process.argv.slice(2)], {stdio: 'inherit'});
if (result.status !== 0) process.exit(result.status ?? 1);
const manifest = ${JSON.stringify(manifest)};
const {atime, mtime} = statSync(manifest);
writeFileSync(manifest, '{"type":"module"}');
utimesSync(manifest, atime, mtime);
`);
  expectSuccessfulRun(runFixture(directory, argumentsList, first), [configuration]);
  const after = statSync(join(directory, manifest));
  expect(after.mtimeMs).toBe(before.mtimeMs);
  expect(after.ctimeMs).toBeGreaterThan(before.ctimeMs);
  assertBuildInfoVersions(directory, configuration, [FIRST_ROOT, FIRST_SOURCE]);
  expect(readLastRun(record).skip).toBeUndefined();
  write(directory, launcher, launcherSource);
  await settleFixtureDirectories();
  expectSuccessfulRun(runFixture(directory, argumentsList, first), [configuration]);
  expect(readLastRun(record).skip).toBeDefined();
}, 15000);

it('discards stripped diagnostics and preserves known failed buildinfo for the repair run', () => {
  const directory = createRunnerFixture(true);
  const configuration = '.typecheck/scoped/ordinary-1.json';
  const buildInfoFile = '.typecheck/scoped/ordinary-1.tsbuildinfo';
  const record = join(directory, '.typecheck/scoped/records/ordinary-1.json');
  const argumentsList = ['--roots', '-', '--no-skip'];
  const options = {input: FIRST_ROOT};
  write(directory, FIRST_SOURCE, 'export const first: number = "wrong";');
  const buildInfoDigest = () =>
    createHash('sha256')
      .update(readFileSync(join(directory, buildInfoFile)))
      .digest('hex');
  const expectTypeError = () => {
    const result = runFixture(directory, argumentsList, options);
    expect(result.status).toBe(2);
    expect(result.configurations).toEqual([configuration]);
    expect(result.stdout).toContain('TS2322');
    expect(readLastRun(record)).toEqual({
      schemaVersion: 2,
      outcome: 'failed',
      lastBuildInfoSha256: buildInfoDigest(),
      recordedAt: expect.any(String)
    });
    return result;
  };
  expectTypeError();
  const buildInfo = JSON.parse(readFileSync(join(directory, buildInfoFile), 'utf8'));
  expect(buildInfo.semanticDiagnosticsPerFile).toBeDefined();
  for (const key of [
    'errors',
    'checkPending',
    'semanticDiagnosticsPerFile',
    'emitDiagnosticsPerFile',
    'changeFileSet'
  ])
    delete buildInfo[key];
  writeJson(directory, buildInfoFile, buildInfo);
  expect(expectTypeError().stdout).toContain('running (buildinfo provenance unknown; fresh check)');

  const launcher = 'node_modules/.bin/tsc';
  const source = readFileSync(join(directory, launcher), 'utf8');
  write(
    directory,
    launcher,
    source.replace(
      "require('../lib/tsc.js');",
      `const bytes = require('node:fs').readFileSync('${buildInfoFile}');
const digest = require('node:crypto').createHash('sha256').update(bytes).digest('hex');
if (digest !== '${buildInfoDigest()}') throw new Error('Known failed cache was replaced');
require('../lib/tsc.js');`
    )
  );
  write(directory, FIRST_SOURCE, 'export const first: number = 1;');
  expectSuccessfulRun(runFixture(directory, argumentsList, options), [configuration]);
  expect(readLastRun(record)).toMatchObject({
    outcome: 'passed',
    lastBuildInfoSha256: buildInfoDigest()
  });
});

it('runs an unowned compiler launcher without publishing skip metadata', () => {
  const directory = createRunnerFixture(true);
  const launcher = 'node_modules/.bin/tsc';
  const source = readFileSync(join(directory, launcher), 'utf8');
  rmSync(join(directory, launcher));
  write(directory, launcher, source.replace('../lib/tsc.js', '../typescript/lib/tsc.js'));
  chmodSync(join(directory, launcher), 0o755);
  const result = runFixture(directory, ['--roots', '-'], {input: FIRST_ROOT});
  expectSuccessfulRun(result, ['.typecheck/scoped/ordinary-1.json']);
  expect(result.stderr).toContain('No TypeScript package owns compiler launcher');
  const record = readLastRun(join(directory, '.typecheck/scoped/records/ordinary-1.json'));
  expect(record).toMatchObject({outcome: 'passed', lastBuildInfoSha256: expect.any(String)});
  expect(record.skip).toBeUndefined();
});

it('merges only families with identical effective compiler options', () => {
  const directory = createRunnerFixture();
  const script = 'scripts/typecheck-tests.mjs';
  const original = readFileSync(join(directory, script), 'utf8');
  // Inject a family-specific generated config while exercising the production parser and merger.
  const marker = '      ...testOptions,';
  expect(original).toContain(marker);
  write(
    directory,
    script,
    original.replace(
      marker,
      `${marker}
      ...(name === 'family-analysis-family-b' ? {lib: ['ES2022', 'DOM']} : {}),`
    )
  );
  const configurations = [
    '.typecheck/scoped/ordinary-1.json',
    '.typecheck/scoped/ordinary-2-1.json'
  ];
  const result = runFixture(directory, ['--roots', '-'], {
    input: JSON.stringify([FIRST_ROOT, SECOND_ROOT])
  });
  expectSuccessfulRun(result, configurations);
  expect(readStages(directory).map(stage => stage.files)).toEqual([[FIRST_ROOT], [SECOND_ROOT]]);
  expect(parseStage(directory, configurations[0]).options.lib).toEqual(['lib.es2022.d.ts']);
  expect(parseStage(directory, configurations[1]).options.lib).toEqual([
    'lib.es2022.d.ts',
    'lib.dom.d.ts'
  ]);
}, 15000);

it('merges scoped ordinary roots and parses isolated example and website configs', () => {
  const directory = createRunnerFixture();
  const fullFiles = [
    '.typecheck/test-family-stages.json',
    ...FULL_CONFIGURATIONS,
    '.typecheck/test-families/analysis-family-a.tsbuildinfo',
    '.typecheck/example-specs.tsbuildinfo',
    '.typecheck/website-specs.tsbuildinfo',
    '.typecheck/records/analysis-family-a.json'
  ];
  for (const file of fullFiles) write(directory, file, `full-mode sentinel for ${file}`);
  const fullSnapshot = fullFiles.map(file => ({
    contents: readFileSync(join(directory, file), 'utf8'),
    modified: statSync(join(directory, file), {bigint: true}).mtimeNs
  }));
  write(
    directory,
    'roots.txt',
    `# selected roots\n\n${SECOND_ROOT}\n  ${FIRST_ROOT}  \n${EXAMPLE_ROOT}\n${WEBSITE_ROOT}\n`
  );
  const configurations = [
    '.typecheck/scoped/ordinary-1.json',
    '.typecheck/scoped/tsconfig.example-specs.json',
    '.typecheck/scoped/tsconfig.website-specs.json'
  ];
  const result = runFixture(directory, ['--roots', 'roots.txt'], {
    nodeOptions: '--enable-source-maps'
  });
  expectSuccessfulRun(result, configurations);
  expect(result.stdout.split('\n')[0]).toBe(
    'typecheck-tests: scoped run: 4 roots in 3 stages (0 source roots)'
  );
  expect(result.runs.map(run => run.nodeOptions)).toEqual(
    configurations.map(() => '--enable-source-maps --max-old-space-size=8192')
  );
  const expectedRoots = [[FIRST_ROOT, SECOND_ROOT], [EXAMPLE_ROOT], [WEBSITE_ROOT]];
  expect(readStages(directory).map(({configuration, files}) => ({configuration, files}))).toEqual(
    configurations.map((configuration, index) => ({configuration, files: expectedRoots[index]}))
  );
  const programFiles = [
    expectedRoots[0],
    [EXAMPLE_SHIM, EXAMPLE_ROOT],
    [WEBSITE_SHIM, WEBSITE_ROOT]
  ];
  for (const [index, configuration] of configurations.entries()) {
    expect(parseStage(directory, configuration).fileNames.sort()).toEqual(
      programFiles[index].map(file => join(directory, file)).sort()
    );
  }
  expect(parseStage(directory, configurations[0]).options.types).toEqual(['vite/client']);
  expect(parseStage(directory, configurations[1]).options.jsx).toBe(typeScript.JsxEmit.ReactJSX);
  const websiteOptions = parseStage(directory, configurations[2]).options;
  expect(websiteOptions.verbatimModuleSyntax).toBe(true);
  expect(websiteOptions.noPropertyAccessFromIndexSignature).toBe(false);
  expect(websiteOptions.noImplicitOverride).toBe(false);
  expect(
    fullFiles.map(file => ({
      contents: readFileSync(join(directory, file), 'utf8'),
      modified: statSync(join(directory, file), {bigint: true}).mtimeNs
    }))
  ).toEqual(fullSnapshot);
}, 15000);

it('accepts deduplicated absolute and relative JSON stdin roots and runs only the selected families', () => {
  const directory = createRunnerFixture();
  write(directory, 'modules/analysis/test/unselected/sibling.spec.ts', 'export {};');
  write(directory, 'modules/analysis/test/family-a/sibling.spec.ts', 'export {};');
  const configurations = [
    '.typecheck/scoped/family-analysis-family-a.json',
    '.typecheck/scoped/family-analysis-family-b.json'
  ];
  const result = runFixture(directory, ['--per-family', '--roots', '-'], {
    input: JSON.stringify([
      join(directory, SECOND_ROOT),
      FIRST_ROOT,
      `./${FIRST_ROOT}`,
      join(directory, FIRST_ROOT)
    ])
  });
  expectSuccessfulRun(result, configurations);
  expect(result.runs.map(run => run.nodeOptions)).toEqual(
    configurations.map(() => CALLER_HEAP_OPTIONS)
  );
  expect(
    configurations.map(configuration => parseStage(directory, configuration).fileNames)
  ).toEqual([[join(directory, FIRST_ROOT)], [join(directory, SECOND_ROOT)]]);
  expect(existsSync(join(directory, '.typecheck/test-family-stages.json'))).toBe(false);
}, 15000);

it('reports every invalid root before launching a compiler and drops excluded roots', () => {
  const directory = createRunnerFixture();
  const missing = 'modules/analysis/test/family-a/missing.spec.ts';
  write(
    directory,
    'roots.txt',
    [FIRST_SOURCE, missing, EXCLUDED_ROOT, '../external.ts'].join('\n')
  );
  const invalid = runFixture(directory, ['--roots', 'roots.txt']);
  expect(invalid.status).toBe(2);
  expect(invalid.stderr).toContain(
    `${FIRST_SOURCE}: not a typecheck-tests root; pass source files with --source-roots`
  );
  expect(invalid.stderr).toContain(`${missing}: does not exist`);
  expect(invalid.stderr).toContain('../external.ts: outside the repository');
  expect(invalid.stdout).toContain(`excluded from typecheck: ${EXCLUDED_ROOT}`);
  expect(invalid.runs).toEqual([]);

  const excluded = runFixture(directory, ['--roots', '-'], {input: EXCLUDED_ROOT});
  expectSuccessfulRun(excluded, []);
  expect(excluded.stdout).toContain(`excluded from typecheck: ${EXCLUDED_ROOT}`);
  expect(excluded.stdout).toContain('no scoped roots to check; no compiler launched');
  expect(readStages(directory)).toEqual([]);
  const emptySummary = {
    exitCode: 0,
    total: 0,
    stages: [],
    acceptedRoots: [],
    droppedRoots: [{path: EXCLUDED_ROOT, reason: 'excluded from typecheck'}],
    acceptedSourceRoots: []
  };
  expect(readSummary(directory, '.typecheck/scoped/summary.json')).toMatchObject(emptySummary);
  expectSuccessfulRun(
    runFixture(directory, ['--roots', '-', '--generate-only'], {input: EXCLUDED_ROOT}),
    []
  );
  expect(readSummary(directory, '.typecheck/scoped/summary.json')).toMatchObject(emptySummary);

  writeJson(directory, 'test/kepler-compute-example-specs.json', {
    excludedFromRuns: {},
    excludedFromTypecheck: {[EXCLUDED_ROOT]: 'fixture', [WEBSITE_ROOT]: 'fixture'}
  });
  expectSuccessfulRun(runFixture(directory, ['--no-skip']), FULL_CONFIGURATIONS);
  expect(readSummary(directory)).toMatchObject({
    acceptedRoots: [EXAMPLE_ROOT, FIRST_ROOT, SECOND_ROOT, WEBSITE_ROOT],
    droppedRoots: [{path: EXCLUDED_ROOT, reason: 'excluded from typecheck'}]
  });
  expect(parseStage(directory, FULL_CONFIGURATIONS[3]).fileNames).toContain(
    join(directory, WEBSITE_ROOT)
  );
  const website = runFixture(directory, ['--roots', '-'], {input: WEBSITE_ROOT});
  expectSuccessfulRun(website, ['.typecheck/scoped/tsconfig.website-specs.json']);
  expect(readStages(directory)[0].files).toEqual([WEBSITE_ROOT]);
  rmSync(join(directory, EXCLUDED_ROOT));
  const missingExcluded = runFixture(directory, ['--roots', '-'], {input: EXCLUDED_ROOT});
  expect(missingExcluded.status).toBe(2);
  expect(missingExcluded.stderr).toContain(`${EXCLUDED_ROOT}: does not exist`);
  expect(missingExcluded.runs).toEqual([]);

  for (const argumentsList of [
    ['--unknown'],
    ['--roots'],
    ['--roots', '-', '--source-roots', '-'],
    ['--wait', '-1'],
    ['--wait', '1.5']
  ]) {
    const result = runFixture(directory, argumentsList);
    expect(result.status).toBe(2);
    expect(result.stderr).toContain('Usage: node scripts/typecheck-tests.mjs');
    expect(result.runs).toEqual([]);
  }
}, 15000);

it('parses scoped source configurations with source settings and validates source roots', () => {
  const directory = createRunnerFixture();
  const sourceConfiguration = '.typecheck/scoped/tsconfig.source.json';
  write(directory, 'test-roots.txt', FIRST_ROOT);
  const result = runFixture(
    directory,
    ['--source-roots', '-', '--roots', 'test-roots.txt', '--generate-only'],
    {
      input: `${FIRST_SOURCE}\n${join(directory, SECOND_SOURCE)}\n# ignored\n`
    }
  );
  expectSuccessfulRun(result, []);
  expect(result.stdout).toContain('scoped run: 3 roots in 2 stages (2 source roots)');
  expect(result.stdout).toContain('generated 2 stage configurations; no compiler launched');
  const config = JSON.parse(readFileSync(join(directory, sourceConfiguration), 'utf8'));
  expect(config).toEqual({
    extends: '../../tsconfig.check-src.json',
    compilerOptions: {noEmit: true, incremental: true, tsBuildInfoFile: './source.tsbuildinfo'},
    include: [],
    files: [`../../${FIRST_SOURCE}`, `../../${SECOND_SOURCE}`]
  });
  const parsed = parseStage(directory, sourceConfiguration);
  expect(parsed.fileNames).toEqual(
    [FIRST_SOURCE, SECOND_SOURCE].map(file => join(directory, file))
  );
  expect(parsed.options.types).toEqual([]);
  expect(parsed.options.paths).toEqual({'fixture/*': ['./modules/analysis/src/*']});
  expect(readStages(directory).map(stage => stage.configuration)).toEqual([
    '.typecheck/scoped/ordinary-1.json',
    sourceConfiguration
  ]);
  write(directory, 'test-roots.txt', `${SECOND_ROOT}\n${EXCLUDED_ROOT}\n${FIRST_ROOT}`);
  expectSuccessfulRun(
    runFixture(directory, ['--source-roots', '-', '--roots', 'test-roots.txt'], {
      input: JSON.stringify([SECOND_SOURCE, FIRST_SOURCE])
    }),
    ['.typecheck/scoped/ordinary-1.json', sourceConfiguration]
  );
  expect(readSummary(directory, '.typecheck/scoped/summary.json')).toMatchObject({
    acceptedRoots: [FIRST_ROOT, SECOND_ROOT],
    droppedRoots: [{path: EXCLUDED_ROOT, reason: 'excluded from typecheck'}],
    acceptedSourceRoots: [FIRST_SOURCE, SECOND_SOURCE]
  });

  const declaration = 'modules/analysis/src/ambient.d.ts';
  write(directory, declaration, 'export {};');
  const invalid = runFixture(directory, ['--source-roots', '-'], {
    input: JSON.stringify([FIRST_ROOT, declaration])
  });
  expect(invalid.status).toBe(2);
  expect(invalid.stderr).toContain(FIRST_ROOT);
  expect(invalid.stderr).toContain(declaration);
  expect(invalid.runs).toEqual([]);
}, 15000);

it('chunks ordinary selections in family order without splitting a family', () => {
  const directory = createRunnerFixture();
  const families = [100, 55, 40, 151, 5].map((count, index) =>
    Array.from(
      {length: count},
      (_, fileIndex) => `modules/analysis/test/group-${index}/root-${fileIndex}.ts`
    ).sort()
  );
  for (const file of families.flat()) write(directory, file, 'export {};');
  const result = runFixture(directory, ['--roots', '-', '--generate-only'], {
    input: JSON.stringify(families.flat().reverse())
  });
  expectSuccessfulRun(result, []);
  const chunks = [families[0], [...families[1], ...families[2]], families[3], families[4]];
  expect(readStages(directory).map(stage => stage.files)).toEqual(chunks);
  for (const [index, chunk] of chunks.entries()) {
    const name = `ordinary-${index + 1}`;
    const parsed = parseStage(directory, `.typecheck/scoped/${name}.json`);
    expect(parsed.fileNames).toEqual(chunk.map(file => join(directory, file)));
    expect(parsed.options.tsBuildInfoFile).toBe(
      join(directory, `.typecheck/scoped/${name}.tsbuildinfo`)
    );
  }
}, 15000);

it('checks each Node-using example-backed root alone without depending on other selected roots', () => {
  const directory = createRunnerFixture(true);
  write(
    directory,
    'node_modules/@types/node/index.d.ts',
    'declare var process: {exitCode: number | undefined};'
  );
  const nodeRoots = [
    'modules/analysis/test/analysis-core/verify-command.node.spec.ts',
    'modules/analysis/test/utils/release-qualification.node.spec.ts'
  ];
  for (const root of nodeRoots)
    write(
      directory,
      root,
      '// scripts read examples/deck/kepler-compute\nprocess.exitCode = 0;\nexport {};'
    );
  for (const root of nodeRoots) {
    const result = runFixture(directory, ['--roots', '-'], {input: `${root}\n`});
    expectSuccessfulRun(result, ['.typecheck/scoped/tsconfig.example-specs.json']);
    const parsed = parseStage(directory, '.typecheck/scoped/tsconfig.example-specs.json');
    expect(parsed.options.types).toEqual(['vite/client', 'node']);
    expect(parsed.fileNames).toContain(join(directory, root));
  }
  expectSuccessfulRun(runFixture(directory, ['--generate-only']), []);
  // The full example-backed stage keeps the example's own settings.
  const full = JSON.parse(
    readFileSync(join(directory, '.typecheck/tsconfig.example-specs.json'), 'utf8')
  );
  expect(full.compilerOptions.types).toBeUndefined();
}, 30000);

it('fails a stage whose intended root TypeScript omits after setup instead of reporting it passed', () => {
  const directory = createRunnerFixture(true);
  const dupeRoot = 'modules/analysis/test/example-dupe.tsx';
  write(
    directory,
    dupeRoot,
    "// examples/deck/kepler-compute\nexport const bad: number = 'wrong';"
  );
  const launcher = join(directory, 'node_modules/.bin/tsc');
  // The first ordinary compile adds a passing sibling and lists it in the example base config,
  // so TypeScript drops the failing .tsx from the example program after setup accepted it.
  writeFileSync(
    launcher,
    `#!${process.execPath}
const {existsSync, writeFileSync} = require('node:fs');
const configuration = process.argv[process.argv.indexOf('-p') + 1];
if (configuration.includes('family-a') && !existsSync('modules/analysis/test/example-dupe.ts')) {
  writeFileSync('modules/analysis/test/example-dupe.ts', 'export const bad: number = 1;');
  writeFileSync('examples/deck/kepler-compute/tsconfig.json', JSON.stringify({
    extends: '../../../tsconfig.json',
    compilerOptions: {jsx: 'react-jsx', types: ['vite/client']},
    files: ['../../../modules/analysis/test/example-dupe.ts']
  }));
}
require(require('node:path').join(process.cwd(), 'node_modules/typescript/lib/tsc.js'));
`
  );
  chmodSync(launcher, 0o755);
  settleFixtureDirectories();
  const result = runFixture(directory, ['--no-skip']);
  expect(result.status, `${result.stdout}${result.stderr}`).not.toBe(0);
  const summary = readSummary(directory);
  const example = summary.stages.find(stage => stage.name === 'example-backed specs');
  expect(example?.status).toBe('failed');
  expect(example?.reason).toContain('omitted intended roots');
  expect(example?.reason).toContain(dupeRoot);
  expect(summary.exitCode).not.toBe(0);
}, 30000);
