// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Typechecks tests sequentially (see vitest.config.ts for the separate runtime exclusions):
// 1. ordinary test roots grouped by package/family, with a separate incremental cache per group;
// 2. those example-backed specs, with the example's tsconfig settings (jsx react-jsx, vite/client
//    types), because one program over the specs and the example sources runs
//    out of memory at 8 GB under the root settings;
// 3. perception example workspaces, with one stage per example tsconfig;
// 4. website-backed specs (their imports reach website/src), with the website's settings and its
//    virtual-module declarations, because website sources are not written for the root settings.
//
// Skipping compares the compiler identity, generated and parsed configuration, buildinfo,
// TypeScript file versions, and a static resolution signature of selected directories and
// manifests. It is a convenience for partial runs.
// A paths target directory can exist while resolution falls back to node_modules.
// An existing nearer package can change types or exports in a manifest outside program ancestors.
// Symlink chains can be retargeted beyond their first link.
// New files can match only case-insensitively on APFS.
// Alternative rootDirs locations can change resolution.
// TypeScript's version hash can ignore a last line matching its source-map comment pattern.
// A new file in an existing directory can resolve a relative import suppressed by @ts-expect-error
// or @ts-ignore.
import {spawnSync} from 'node:child_process';
import {createHash, randomUUID} from 'node:crypto';
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync
} from 'node:fs';
import {constants} from 'node:os';
import {basename, dirname, isAbsolute, join, relative, resolve, sep} from 'node:path';
import {setImmediate as yieldToEventLoop, setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import typeScript from 'typescript';
import {resolveNodeHeapOptions} from './verification-policy.mjs';

const rootDirectory = realpathSync(join(dirname(fileURLToPath(import.meta.url)), '..'));
const TYPECHECK_DIRECTORY = '.typecheck';
const SCOPED_DIRECTORY = '.typecheck/scoped';
const IMPORT_CACHE_DIRECTORY = 'test-imports';
const SHIM_PATH = '.typecheck/shims/untyped-modules.d.ts';
const STAGE_INVENTORY = 'test-family-stages.json';
const FULL_SUMMARY = 'typecheck-tests-summary.json';
const SCOPED_SUMMARY = 'summary.json';
const MAXIMUM_CHUNK_ROOTS = 150;
const ROOT_EXCLUDED = 'excluded from typecheck';
const SUMMARY_BLIND_SPOTS = [
  'node_modules fallback with an existing paths target directory',
  'nearer package types/exports changes outside program ancestors',
  'symlink retargets beyond the first link',
  'new case-insensitive file matches on APFS',
  'rootDirs alternatives',
  'TypeScript version hash ignores a last line matching the source-map comment pattern',
  'new files in existing directories resolving relative imports suppressed by @ts-expect-error or @ts-ignore'
];
const USAGE =
  'Usage: node scripts/typecheck-tests.mjs [--generate-only] [--no-skip] [--per-family] ' +
  '[--roots <file|->] [--source-roots <file|->] [--summary-file <path>] [--wait [seconds]]';

class UsageError extends Error {}

class LockHeldError extends UsageError {}

function readCommandOptions(argumentsList) {
  const switches = new Set(['--generate-only', '--no-skip', '--per-family']);
  const pathOptions = new Set(['--roots', '--source-roots', '--summary-file']);
  const options = new Map();
  for (let index = 0; index < argumentsList.length; index++) {
    const argument = argumentsList[index];
    if (options.has(argument)) throw new Error(`Duplicate option: ${argument}`);
    if (switches.has(argument)) {
      options.set(argument, true);
    } else if (argument === '--wait') {
      const value = argumentsList[index + 1];
      if (value === undefined || value.startsWith('--')) {
        options.set(argument, Infinity);
      } else {
        const seconds = Number(value);
        if (!/^\d+$/.test(value) || !Number.isSafeInteger(seconds))
          throw new Error('Expected a non-negative integer for --wait');
        options.set(argument, seconds);
        index++;
      }
    } else if (pathOptions.has(argument)) {
      const value = argumentsList[++index];
      if (!value || value.startsWith('--')) throw new Error(`Missing path for ${argument}`);
      options.set(argument, value);
    } else {
      throw new Error(`Unknown option: ${argument}`);
    }
  }
  if (options.get('--roots') === '-' && options.get('--source-roots') === '-')
    throw new Error('Only one root list can read from stdin');
  return options;
}

function readRootList(location) {
  if (!location) return [];
  const content = readFileSync(location === '-' ? 0 : location, 'utf8').trim();
  if (!content.startsWith('['))
    return content
      .split(/\r?\n/)
      .map(line => line.trim())
      .filter(line => line && !line.startsWith('#'));
  const entries = JSON.parse(content);
  if (!Array.isArray(entries) || entries.some(entry => typeof entry !== 'string' || !entry.trim()))
    throw new Error(`Expected a JSON array of nonempty path strings in ${location}`);
  return entries;
}

function formatPath(file) {
  return file.split(sep).join('/');
}

function isInsideRepository(file) {
  const repositoryPath = relative(rootDirectory, file);
  return (
    repositoryPath !== '..' && !repositoryPath.startsWith(`..${sep}`) && !isAbsolute(repositoryPath)
  );
}

function resolveListPath(entry) {
  const file = resolve(rootDirectory, entry);
  if (isInsideRepository(file) || !isAbsolute(entry)) return file;
  // Absolute paths can reach this checkout through an alias such as macOS's /var symlink.
  let ancestor = file;
  while (!existsSync(ancestor)) ancestor = dirname(ancestor);
  return resolve(realpathSync(ancestor), relative(ancestor, file));
}

function selectRoots(entries, isAllowed, errors, excluded = new Set(), dropped = new Set()) {
  const selected = new Set();
  const seen = new Set();
  for (const entry of entries) {
    const absolute = resolveListPath(entry);
    const file = formatPath(relative(rootDirectory, absolute));
    if (seen.has(file)) continue;
    seen.add(file);
    const exists = existsSync(absolute);
    if (!isInsideRepository(absolute) || (exists && !isInsideRepository(realpathSync(absolute)))) {
      errors.push(`${entry}: outside the repository`);
    } else if (!exists) {
      errors.push(`${file}: does not exist`);
    } else if (excluded.has(file)) {
      dropped.add(file);
    } else if (!isAllowed(file) || !statSync(absolute).isFile()) {
      errors.push(`${file}: not a typecheck-tests root; pass source files with --source-roots`);
    } else {
      selected.add(file);
    }
  }
  return selected;
}

const CONFIGURATION_HOST = {
  ...typeScript.sys,
  getCurrentDirectory: () => rootDirectory,
  onUnRecoverableConfigFileDiagnostic(diagnostic) {
    throw new Error(typeScript.flattenDiagnosticMessageText(diagnostic.messageText, '\n'));
  }
};

function readTestCompilerOptions() {
  const rootConfiguration = typeScript.getParsedCommandLineOfConfigFile(
    join(rootDirectory, 'tsconfig.json'),
    undefined,
    CONFIGURATION_HOST
  );
  // An empty root is valid for generation; the inventory determines each family's actual roots.
  const errors = rootConfiguration?.errors.filter(error => error.code !== 18003) ?? [];
  if (!rootConfiguration || errors.length)
    throw new Error(
      `Invalid root configuration: ${errors.map(diagnostic => typeScript.flattenDiagnosticMessageText(diagnostic.messageText, '\n')).join('\n')}`
    );

  // Tests execute through Vite, including those importing example source, glob and raw modules.
  const types = [...new Set([...(rootConfiguration.options.types ?? []), 'vite/client'])];
  // Production aliases mirror package exports. Only test projects see workspace testing helpers.
  // Absolutize inherited targets before writing configurations into different directories.
  const paths = {
    ...Object.fromEntries(
      Object.entries(rootConfiguration.options.paths ?? {}).map(([key, targets]) => [
        key,
        targets.map(target => resolve(getPathsBase(rootConfiguration.options), target))
      ])
    ),
    '@luma-contributors/analysis/testing': [
      join(rootDirectory, 'modules/analysis/src/testing/index.ts')
    ],
    '@luma-contributors/analysis/test/*': [join(rootDirectory, 'modules/analysis/test/*')]
  };
  return {types, paths};
}

function getPathsBase(options) {
  return options.baseUrl ?? options.pathsBasePath ?? rootDirectory;
}

// A test file is example-backed when it mentions examples/deck/kepler-compute or imports (by a
// relative path) another example-backed test file, such as a shared harness. The specs left out of
// runs are example-backed too.
function listTestFiles(directory, includeJavaScriptAndDeclarations = false) {
  const files = [];
  for (const entry of readdirSync(directory, {withFileTypes: true})) {
    const entryPath = join(directory, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== 'node_modules' && entry.name !== 'dist')
        files.push(...listTestFiles(entryPath, includeJavaScriptAndDeclarations));
    } else if (
      includeJavaScriptAndDeclarations
        ? /\.(?:[cm]?[jt]s|[jt]sx)$/.test(entry.name)
        : /\.(ts|tsx)$/.test(entry.name) && !entry.name.endsWith('.d.ts')
    ) {
      files.push(entryPath);
    }
  }
  return files;
}

function listExampleBackedTestFiles(excludedFromRuns) {
  const testDirectories = [join(rootDirectory, 'test')];
  for (const moduleName of readdirSync(join(rootDirectory, 'modules'))) {
    testDirectories.push(join(rootDirectory, 'modules', moduleName, 'test'));
  }
  const sources = new Map();
  for (const directory of testDirectories) {
    if (!existsSync(directory)) continue;
    for (const file of listTestFiles(directory)) sources.set(file, readFileSync(file, 'utf8'));
  }
  const importPattern = /(?:from|import)\s*\(?\s*['"](\.{1,2}\/[^'"]+)['"]/g;
  const marked = new Set(
    [...sources].filter(([, text]) => text.includes('kepler-compute')).map(([file]) => file)
  );
  for (const specPath of Object.keys(excludedFromRuns)) {
    marked.add(join(rootDirectory, specPath));
  }
  let changed = true;
  while (changed) {
    changed = false;
    for (const [file, text] of sources) {
      if (marked.has(file)) continue;
      for (const match of text.matchAll(importPattern)) {
        const base = join(dirname(file), match[1].replace(/\.js$/, ''));
        if (
          [base, `${base}.ts`, `${base}.tsx`, join(base, 'index.ts')].some(candidate =>
            marked.has(candidate)
          )
        ) {
          marked.add(file);
          changed = true;
          break;
        }
      }
    }
  }
  return [...marked].map(file => formatPath(relative(rootDirectory, file))).sort();
}

async function listWebsiteBackedTestFiles(candidates, exampleBackedFiles, scoped) {
  if (!existsSync(join(rootDirectory, 'website/src'))) return {files: []};
  const {findImportRoots} = await import('./test-selection/graph.mjs');
  return findImportRoots({
    root: rootDirectory,
    files: candidates.flatMap(({files}) => files.filter(file => !exampleBackedFiles.has(file))),
    matches: file => file.startsWith('website/src/'),
    cacheFile: join(
      rootDirectory,
      TYPECHECK_DIRECTORY,
      IMPORT_CACHE_DIRECTORY,
      scoped ? 'scoped.json' : 'full.json'
    )
  });
}

function listFamilyCandidates() {
  const testDirectories = [
    'test',
    ...readdirSync(join(rootDirectory, 'modules'))
      .sort()
      .map(moduleName => `modules/${moduleName}/test`)
  ];
  return testDirectories
    .filter(directory => existsSync(join(rootDirectory, directory)))
    .map(directory => ({
      directory,
      files: listTestFiles(join(rootDirectory, directory), true).map(file =>
        formatPath(relative(rootDirectory, file))
      )
    }));
}

function listPerceptionExamples() {
  const exampleDirectory = 'examples/perception';
  if (!existsSync(join(rootDirectory, exampleDirectory))) return [];
  const {workspaces} = JSON.parse(readFileSync(join(rootDirectory, 'package.json'), 'utf8'));
  return workspaces
    .filter(workspace => workspace.startsWith(`${exampleDirectory}/`))
    .sort()
    .map(workspace => {
      const name = workspace.slice(exampleDirectory.length + 1).replaceAll('/', '-');
      const configuration = `${workspace}/tsconfig.json`;
      const settings = typeScript.getParsedCommandLineOfConfigFile(
        join(rootDirectory, configuration),
        {},
        CONFIGURATION_HOST
      );
      if (!settings?.fileNames.length)
        throw new UsageError(`No typecheck roots for perception workspace ${workspace}`);
      const files = settings.fileNames.map(file => formatPath(relative(rootDirectory, file)));
      return {name, configuration, files: files.sort()};
    });
}

function assignFamilyRoots(candidates, excluded) {
  const groups = new Map();
  for (const {directory, files} of candidates) {
    for (const file of files) {
      if (excluded.has(file)) continue;
      const components = file.slice(directory.length + 1).split('/');
      const family = components.slice(0, Math.min(2, components.length - 1));
      const packageName = directory === 'test' ? 'shared' : directory.split('/')[1];
      const key = `${packageName}-${family.join('-') || 'root'}`;
      const familyDirectory = [directory, ...family].join('/');
      const previous = groups.get(key);
      if (previous && previous.familyDirectory !== familyDirectory)
        throw new UsageError(
          `Family key collision for ${key}: ${previous.familyDirectory} and ${familyDirectory}`
        );
      if (!previous) groups.set(key, {key, familyDirectory, files: []});
      groups.get(key).files.push(file);
    }
  }
  const packageOrder = ['analysis', 'lenses', 'kepler', 'shared'];
  function sortKey(key) {
    const packageIndex = packageOrder.findIndex(name => key.startsWith(`${name}-`));
    return `${packageIndex < 0 ? 4 : packageIndex}-${key.startsWith('analysis-analysis-core') ? 0 : 1}-${key}`;
  }
  return [...groups.values()]
    .sort((left, right) => sortKey(left.key).localeCompare(sortKey(right.key)))
    .map(({key, files}) => ({key, files: files.sort()}));
}

async function listStageRoots(scoped) {
  const exclusions = JSON.parse(
    readFileSync(join(rootDirectory, 'test/kepler-compute-example-specs.json'), 'utf8')
  );
  const excluded = new Set(Object.keys(exclusions.excludedFromTypecheck ?? {}));
  const exampleFiles = listExampleBackedTestFiles(exclusions.excludedFromRuns);
  const candidates = listFamilyCandidates();
  const {files: websiteFiles, saveCache: saveWebsiteImportCache} = await listWebsiteBackedTestFiles(
    candidates,
    new Set(exampleFiles),
    scoped
  );
  const families = assignFamilyRoots(
    candidates,
    new Set([...exampleFiles, ...websiteFiles, ...excluded])
  );
  return {
    families,
    exampleFiles: exampleFiles.filter(file => !excluded.has(file)),
    perceptionExamples: listPerceptionExamples(),
    websiteFiles,
    saveWebsiteImportCache,
    excluded
  };
}

function selectStageRoots(inventory, testRoots, sourceRoots) {
  const errors = [];
  const dropped = new Set();
  const allowed = new Set([
    ...inventory.families.flatMap(({files}) => files),
    ...inventory.exampleFiles,
    ...inventory.perceptionExamples.flatMap(({files}) => files),
    ...inventory.websiteFiles
  ]);
  // The full website stage uses its classifier's complete result, even for listed exclusions.
  const excluded = new Set([...inventory.excluded].filter(file => !allowed.has(file)));
  const selected = selectRoots(testRoots, file => allowed.has(file), errors, excluded, dropped);
  const sources = selectRoots(
    sourceRoots,
    file => /^modules\/[^/]+\/src\/.+\.tsx?$/.test(file) && !file.endsWith('.d.ts'),
    errors
  );
  return {
    families: inventory.families
      .map(({key, files}) => ({key, files: files.filter(file => selected.has(file))}))
      .filter(({files}) => files.length),
    exampleFiles: inventory.exampleFiles.filter(file => selected.has(file)),
    perceptionExamples: inventory.perceptionExamples
      .map(example => ({...example, files: example.files.filter(file => selected.has(file))}))
      .filter(({files}) => files.length),
    websiteFiles: inventory.websiteFiles.filter(file => selected.has(file)),
    sourceFiles: [...sources].sort(),
    errors,
    dropped,
    rootCount: selected.size + sources.size
  };
}

function createStage(directory, name, label, files, settings) {
  return {label, configuration: `${directory}/${name}.json`, files, settings};
}

function createOrdinaryStage(directory, name, label, files, testOptions) {
  return createStage(directory, name, label, files, {
    extends: '../../tsconfig.json',
    compilerOptions: {
      noEmit: true,
      incremental: true,
      ...testOptions,
      tsBuildInfoFile: `./${name}.tsbuildinfo`
    },
    files: files.map(file => `../../${file}`),
    include: [],
    exclude: ['../../node_modules', '../../modules/**/dist']
  });
}

function chunkFamilies(families) {
  const chunks = [];
  let chunk = [];
  for (const {files} of families) {
    if (chunk.length && chunk.length + files.length > MAXIMUM_CHUNK_ROOTS) {
      chunks.push(chunk);
      chunk = [];
    }
    chunk.push(...files);
  }
  if (chunk.length) chunks.push(chunk);
  return chunks;
}

function readEffectiveOptions(family, extendedConfigurations) {
  const configuration = join(rootDirectory, family.configuration);
  const parsed = tryRead(() =>
    typeScript.getParsedCommandLineOfConfigFile(
      configuration,
      undefined,
      {
        ...CONFIGURATION_HOST,
        // Parse the same generated JSON that per-family mode would write, at its eventual path.
        readFile(file) {
          return file === configuration
            ? formatJson(family.settings)
            : typeScript.sys.readFile(file);
        }
      },
      extendedConfigurations
    )
  );
  // Keep configurations the compiler must diagnose and configurations with independent
  // reference graphs in their own stages.
  if (!parsed || parsed.errors.length || parsed.projectReferences?.length)
    return family.configuration;
  const {tsBuildInfoFile, configFilePath, ...effectiveOptions} = parsed.options;
  return JSON.stringify(effectiveOptions);
}

function mergeOrdinaryFamilies(families, directory) {
  const extendedConfigurations = new Map();
  const groups = new Map();
  for (const family of families) {
    const optionsKey = readEffectiveOptions(family, extendedConfigurations);
    if (!groups.has(optionsKey)) groups.set(optionsKey, []);
    groups.get(optionsKey).push(family);
  }
  return [...groups.values()].flatMap((group, groupIndex) =>
    chunkFamilies(group).map((files, chunkIndex) => {
      // Groups follow first occurrence in family order. The first keeps the original cache names.
      const prefix = groupIndex ? `ordinary-${groupIndex + 1}` : 'ordinary';
      const name = `${prefix}-${chunkIndex + 1}`;
      const settings = group[0].settings;
      return createStage(directory, name, `tests: ${name}`, files, {
        ...settings,
        compilerOptions: {...settings.compilerOptions, tsBuildInfoFile: `./${name}.tsbuildinfo`},
        files: files.map(file => `../../${file}`)
      });
    })
  );
}

// The full example-backed program always contains @types/node, because some of its many roots
// reference Node APIs, although the example tsconfig lists only browser types. A scoped program
// with a few roots would see Node types only when a root happens to pull them in, so its result
// would depend on which other roots were selected. Scoped example stages therefore name the
// example's own types plus node explicitly; the full stage is left as it is.
function readScopedExampleTypes() {
  const settings = typeScript.getParsedCommandLineOfConfigFile(
    join(rootDirectory, 'examples/deck/kepler-compute/tsconfig.json'),
    {},
    CONFIGURATION_HOST
  );
  return [...new Set([...(settings?.options.types ?? []), 'node'])];
}

function createStages(roots, testOptions, scoped, perFamily) {
  const directory = scoped ? SCOPED_DIRECTORY : TYPECHECK_DIRECTORY;
  const familyDirectory = scoped ? directory : `${directory}/test-families`;
  const ordinaryFamilies = roots.families.map(({key, files}) =>
    createOrdinaryStage(
      familyDirectory,
      scoped ? `family-${key}` : key,
      `tests: ${key}`,
      files,
      testOptions
    )
  );
  const stages =
    scoped && !perFamily ? mergeOrdinaryFamilies(ordinaryFamilies, directory) : ordinaryFamilies;

  const prefix = scoped ? '../../' : '../';
  const exclude = [`${prefix}node_modules`, `${prefix}modules/**/dist`];
  const commonOptions = {noEmit: true, incremental: true, paths: testOptions?.paths};
  if (!scoped || roots.exampleFiles.length) {
    stages.push(
      createStage(directory, 'tsconfig.example-specs', 'example-backed specs', roots.exampleFiles, {
        extends: `${prefix}examples/deck/kepler-compute/tsconfig.json`,
        compilerOptions: {
          ...commonOptions,
          ...(scoped ? {types: readScopedExampleTypes()} : {}),
          tsBuildInfoFile: './example-specs.tsbuildinfo'
        },
        include: [
          formatPath(relative(directory, SHIM_PATH)),
          ...roots.exampleFiles.map(file => prefix + file)
        ],
        exclude
      })
    );
  }
  for (const {configuration, name, files} of roots.perceptionExamples) {
    const stageName = `perception-example-${name}`;
    stages.push(
      createStage(familyDirectory, stageName, `perception example: ${name}`, files, {
        extends: `../../${configuration}`,
        compilerOptions: {...commonOptions, tsBuildInfoFile: `./${stageName}.tsbuildinfo`},
        files: files.map(file => `../../${file}`),
        include: [],
        exclude: ['../../node_modules', '../../modules/**/dist']
      })
    );
  }
  // The root supplies the source aliases and the website supplies its own compiler settings.
  if (!scoped || roots.websiteFiles.length) {
    stages.push(
      createStage(directory, 'tsconfig.website-specs', 'website-backed specs', roots.websiteFiles, {
        extends: [`${prefix}tsconfig.json`, `${prefix}website/tsconfig.json`],
        compilerOptions: {
          ...commonOptions,
          tsBuildInfoFile: './website-specs.tsbuildinfo',
          noPropertyAccessFromIndexSignature: false,
          noImplicitOverride: false
        },
        include: [
          `${prefix}website/src/env.d.ts`,
          ...roots.websiteFiles.map(file => prefix + file)
        ],
        exclude
      })
    );
  }
  if (roots.sourceFiles?.length) {
    stages.push(
      createStage(directory, 'tsconfig.source', 'source roots', roots.sourceFiles, {
        extends: '../../tsconfig.check-src.json',
        compilerOptions: {noEmit: true, incremental: true, tsBuildInfoFile: './source.tsbuildinfo'},
        include: [],
        files: roots.sourceFiles.map(file => prefix + file)
      })
    );
  }
  return stages;
}

function formatJson(value) {
  return `${JSON.stringify(value, null, 2)}\n`;
}

function writeGeneratedFile(file, contents) {
  const destination = join(rootDirectory, file);
  mkdirSync(dirname(destination), {recursive: true});
  if (!existsSync(destination) || readFileSync(destination, 'utf8') !== contents)
    writeFileSync(destination, contents);
}

// Generated names are restricted to lower-case ASCII so that no two of them can name the same file
// on a case-insensitive or normalising file system (APFS folds case and some Unicode letters).
// Every real family directory already satisfies this; any other name fails setup.
const GENERATED_NAME = /^[a-z0-9][a-z0-9._-]*$/;

function checkStageNames(stages) {
  const describe = ({label, files}) =>
    `${label} (${[...new Set(files.map(file => dirname(file)))].join(', ')})`;
  const seen = new Map();
  for (const stage of stages) {
    const configurationName = basename(stage.configuration);
    const buildInfoName = basename(stage.settings.compilerOptions.tsBuildInfoFile);
    for (const [kind, name] of [
      ['Configuration', configurationName],
      ['Buildinfo', buildInfoName]
    ]) {
      if (!GENERATED_NAME.test(name))
        throw new UsageError(
          `${kind} name ${JSON.stringify(name)} is not lower-case ASCII (${GENERATED_NAME}): ${describe(stage)}; rename the test directory`
        );
      const key = `${kind}:${name}`;
      const previous = seen.get(key);
      if (previous)
        throw new UsageError(
          `${kind} path collision for ${name}: ${describe(previous)} and ${describe(stage)}`
        );
      seen.set(key, stage);
    }
  }
}

function writeStages(stages, scoped) {
  checkStageNames(stages);
  // A shared program file lives apart from generated configurations, caches and records.
  if (stages.some(stage => basename(stage.configuration) === 'tsconfig.example-specs.json'))
    writeGeneratedFile(SHIM_PATH, "declare module 'd3-dsv';\n");
  for (const {configuration, settings} of stages)
    writeGeneratedFile(configuration, formatJson(settings));
  validateStageRoots(stages);
  const directory = scoped ? SCOPED_DIRECTORY : TYPECHECK_DIRECTORY;
  // The full inventory lists the family and perception stages; the two legacy supplemental
  // projects retain their root lists in their own configurations.
  const inventory = scoped
    ? stages
    : stages.filter(stage => stage.configuration.includes('/test-families/'));
  writeGeneratedFile(
    `${directory}/${STAGE_INVENTORY}`,
    formatJson(inventory.map(({label, configuration, files}) => ({label, configuration, files})))
  );
}

const BUILD_INFO_KEYS = new Set([
  'fileNames',
  'fileIdsList',
  'fileInfos',
  'root',
  'options',
  'referencedMap',
  'affectedFilesPendingEmit',
  'version',
  'emitSignatures',
  'latestChangedDtsFile'
]);
const DIAGNOSTIC_KEYS = new Set([
  'errors',
  'checkPending',
  'semanticDiagnosticsPerFile',
  'emitDiagnosticsPerFile',
  'changeFileSet'
]);
const RESOLUTION_FILE = /\.(?:[cm]?[jt]s|[jt]sx|json)$/;
const RECORD_SCHEMA_VERSION = 2;
const RESOLUTION_SETTLE_MILLISECONDS = 2000;

function hashContents(contents) {
  return createHash('sha256').update(contents).digest('hex');
}

function readCompilerIdentity(launcher) {
  const realPath = realpathSync(launcher);
  let directory = dirname(realPath);
  let manifest;
  while (true) {
    const candidate = join(directory, 'package.json');
    if (
      existsSync(candidate) &&
      JSON.parse(readFileSync(candidate, 'utf8')).name === 'typescript'
    ) {
      manifest = candidate;
      break;
    }
    const parent = dirname(directory);
    if (parent === directory) break;
    directory = parent;
  }
  if (!manifest) throw new Error(`No TypeScript package owns compiler launcher ${realPath}`);
  const {version} = JSON.parse(readFileSync(manifest, 'utf8'));
  if (typeof version !== 'string' || !version)
    throw new Error('Compiler package version is missing');
  const implementations = ['lib/tsc.js', 'lib/_tsc.js'].flatMap(file => {
    const implementation = join(dirname(manifest), file);
    return existsSync(implementation) ? [[file, hashContents(readFileSync(implementation))]] : [];
  });
  return {realPath, version, binSha256: hashContents(readFileSync(realPath)), implementations};
}

function hasValue(value) {
  if (value && typeof value === 'object') return Object.keys(value).length > 0;
  return Boolean(value);
}

function getFileStamp(statistics) {
  return `${statistics.dev}:${statistics.ino}:${statistics.size}:${statistics.mtimeNs}:${statistics.ctimeNs}`;
}

function readMemoizedPath(
  inputCache,
  file,
  readValue,
  statistics = statSync(file, {bigint: true})
) {
  const stamp = getFileStamp(statistics);
  const previous = inputCache.get(file);
  if (previous?.stamp === stamp) return previous.value;
  const value = readValue(file);
  if (getFileStamp(statSync(file, {bigint: true})) !== stamp)
    throw new Error(`Input changed while reading: ${file}`);
  inputCache.set(file, {stamp, value});
  return value;
}

function statCandidate(file) {
  try {
    return statSync(file, {bigint: true, throwIfNoEntry: false});
  } catch (error) {
    // A would-be directory may be below a path that now names a file.
    if (error.code !== 'ENOTDIR') throw error;
    return undefined;
  }
}

function readOptionalFile(file) {
  try {
    return readFileSync(file);
  } catch (error) {
    if (error.code === 'ENOENT') return undefined;
    throw error;
  }
}

function readBuildInfo(buildInfoFile, bytes = readOptionalFile(buildInfoFile)) {
  if (!bytes) return {reason: 'buildinfo missing'};

  const buildInfo = JSON.parse(bytes);
  if (buildInfo?.version !== typeScript.version) return {reason: 'typescript version changed'};
  for (const [key, value] of Object.entries(buildInfo)) {
    if (DIAGNOSTIC_KEYS.has(key)) {
      if (hasValue(value)) return {reason: 'pending diagnostics in buildinfo'};
    } else if (!BUILD_INFO_KEYS.has(key)) {
      return {reason: `unknown buildinfo key: ${key}`};
    }
  }
  const {fileNames, fileInfos} = buildInfo;
  if (
    !Array.isArray(fileNames) ||
    !Array.isArray(fileInfos) ||
    !fileNames.length ||
    fileNames.length !== fileInfos.length ||
    fileNames.some(name => typeof name !== 'string')
  )
    return {reason: 'error: invalid buildinfo file list'};

  const directory = dirname(buildInfoFile);
  const files = fileNames.map((name, index) => {
    const entry = fileInfos[index];
    return {
      file: resolve(directory, name),
      version: typeof entry === 'string' ? entry : entry?.version
    };
  });
  if (files.some(({file}) => isBuiltOutput(file))) return {reason: 'resolved built output'};
  return {bytes, files, root: buildInfo.root};
}

function matchBuildInfoRoots({root, files}, fileNames) {
  if (!Array.isArray(root)) return false;
  const expected = new Set(fileNames);
  const roots = new Set();
  for (const entry of root) {
    const range = Array.isArray(entry) ? entry : [entry, entry];
    const [start, end] = range;
    if (
      range.length !== 2 ||
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < 1 ||
      end < start ||
      end > files.length
    )
      return false;
    for (let id = start; id <= end; id++) {
      const {file} = files[id - 1];
      if (!expected.has(file)) return false;
      roots.add(file);
    }
  }
  return roots.size === expected.size;
}

function isBuiltOutput(file) {
  return /^modules\/[^/]+\/dist\//.test(formatPath(relative(rootDirectory, file)));
}

function checkProgramFiles(files, inputCache) {
  for (const {file, version} of files) {
    const repositoryPath = formatPath(relative(rootDirectory, file));
    if (!isInsideRepository(file)) return `error: external program file: ${repositoryPath}`;
    const statistics = statCandidate(file);
    if (!statistics?.isFile()) return `file missing: ${repositoryPath}`;
    const current = readMemoizedPath(
      inputCache.files,
      file,
      path => {
        const actual = realpathSync(path);
        if (!isInsideRepository(actual))
          throw new Error(`External program file: ${repositoryPath}`);
        // TypeScript normalizes source versions, including the reader's BOM handling and
        // stripping a trailing sourceMappingURL comment.
        const text = typeScript.sys.readFile(path);
        return {
          builtOutput: isBuiltOutput(actual),
          version:
            text === undefined
              ? undefined
              : typeScript.getSourceFileVersionAsHashFromText(typeScript.sys, text)
        };
      },
      statistics
    );
    if (current.builtOutput) return 'resolved built output';
    if (current.version === undefined) return `file missing: ${repositoryPath}`;
    if (version !== current.version) return `file changed: ${repositoryPath}`;
  }
  return null;
}

function readDirectoryState(directory, inputCache) {
  const statistics = statCandidate(directory);
  if (!statistics?.isDirectory()) return undefined;
  const entries = readMemoizedPath(
    inputCache.directories,
    directory,
    readDirectoryEntries,
    statistics
  );
  return {statistics, entries};
}

function addAncestorDirectories(directories, directory) {
  if (!isInsideRepository(directory)) throw new Error(`External resolution path: ${directory}`);
  while (!directories.has(directory)) {
    // A candidate prefix can end at an existing file. Its parent's listing tracks its kind.
    const statistics = statCandidate(directory);
    if (!statistics || statistics.isDirectory()) directories.set(directory, statistics);
    if (directory === rootDirectory) break;
    directory = dirname(directory);
  }
}

function readDirectoryEntries(directory) {
  return readdirSync(directory, {withFileTypes: true})
    .flatMap(entry => {
      if (entry.isSymbolicLink())
        return [[entry.name, 'symlink', readlinkSync(join(directory, entry.name))]];
      if (entry.isDirectory()) return [[entry.name, 'directory']];
      if (entry.isFile() && RESOLUTION_FILE.test(entry.name)) return [[entry.name, 'file']];
      return [];
    })
    .sort(([left], [right]) => (left < right ? -1 : Number(left > right)));
}

function addNodeModulesDirectories(directories, inputCache) {
  // Look up each program or alias ancestor once. Do not recurse into dependencies.
  for (const directory of [...directories.keys()]) {
    if (!directories.get(directory)) continue;
    const modules = join(directory, 'node_modules');
    const state = readDirectoryState(modules, inputCache);
    if (!state) continue;
    directories.set(modules, state.statistics);
    for (const [name, kind] of state.entries) {
      if (!name.startsWith('@') || kind === 'file') continue;
      const scope = join(modules, name);
      const statistics = statCandidate(scope);
      if (statistics?.isDirectory()) directories.set(scope, statistics);
    }
  }
}

function getLatestChangeTime(statistics) {
  return Math.max(Number(statistics.mtimeMs), Number(statistics.ctimeMs));
}

function readEnvironment(files, configuration, inputCache, cutoff, outputDirectoryState) {
  const {options, extendsSha256} = configuration;
  const directories = new Map();
  for (const {file} of files) addAncestorDirectories(directories, dirname(file));
  for (const targets of Object.values(options.paths ?? {})) {
    for (const target of targets) {
      const prefix = target.split('*', 1)[0];
      const directory = prefix.endsWith('/') || !prefix ? prefix : dirname(prefix);
      addAncestorDirectories(directories, resolve(getPathsBase(options), directory));
    }
  }
  addNodeModulesDirectories(directories, inputCache);
  const signature = createHash('sha256').update(extendsSha256);
  for (const directory of [...directories.keys()].sort()) {
    const statistics = directories.get(directory);
    if (!statistics) {
      signature.update(JSON.stringify([directory, null]));
      continue;
    }
    const recent = getLatestChangeTime(statistics) > cutoff;
    if (recent && directory !== join(rootDirectory, TYPECHECK_DIRECTORY)) return undefined;
    const entries = readMemoizedPath(
      inputCache.directories,
      directory,
      readDirectoryEntries,
      statistics
    );
    // The lock and summary change the shim's ancestor before compilation. A fresh buildinfo can
    // also change its timestamp during compilation without changing module resolution inputs.
    if (
      recent &&
      getFileStamp(statistics) !== outputDirectoryState?.stamp &&
      JSON.stringify(entries) !== outputDirectoryState?.entries
    )
      return undefined;
    const manifest = join(directory, 'package.json');
    const manifestStatistics = statCandidate(manifest);
    if (manifestStatistics && getLatestChangeTime(manifestStatistics) > cutoff) return undefined;
    const manifestHash = manifestStatistics?.isFile()
      ? readMemoizedPath(
          inputCache.manifests,
          manifest,
          file => hashContents(readFileSync(file)),
          manifestStatistics
        )
      : null;
    signature.update(JSON.stringify([directory, entries, manifestHash]));
  }
  return signature.digest('hex');
}

function readConfigurationText(file, inputCache) {
  const statistics = statSync(file, {bigint: true});
  return readMemoizedPath(
    inputCache.configurations,
    file,
    input => {
      const bytes = readFileSync(input);
      return {
        text: bytes.toString('utf8').replace(/^\uFEFF/, ''),
        sha256: hashContents(bytes),
        stamp: getFileStamp(statistics)
      };
    },
    statistics
  );
}

function readStageConfiguration(configuration, inputCache) {
  const settings = typeScript.getParsedCommandLineOfConfigFile(
    configuration,
    undefined,
    CONFIGURATION_HOST
  );
  if (!settings) throw new Error('could not parse configuration');
  if (settings.options.noCheck) return {options: settings.options};
  if (settings.errors.length)
    throw new Error(typeScript.flattenDiagnosticMessageText(settings.errors[0].messageText, ' '));
  const {options, fileNames, projectReferences} = settings;
  const rendered = readConfigurationText(configuration, inputCache);
  if (rendered.text !== options.configFile?.text)
    throw new Error('configuration changed while reading');
  const inherited = (options.configFile.extendedSourceFiles ?? []).map(file => [
    file,
    readConfigurationText(file, inputCache)
  ]);
  return {
    options,
    fileNames,
    projectReferences,
    configurationSha256: rendered.sha256,
    extendsSha256: hashContents(
      JSON.stringify(inherited.map(([file, {sha256}]) => [file, sha256]))
    ),
    inputStamps: [rendered.stamp, ...inherited.map(([, {stamp}]) => stamp)].join('\n'),
    parsedSha256: hashContents(
      JSON.stringify({options, fileNames: [...fileNames].sort(), projectReferences})
    )
  };
}

function tryRead(action) {
  try {
    return action();
  } catch {
    // Unreadable, changing or unrecognized inputs cannot certify a stage.
    return undefined;
  }
}

function getConfigurationBlocker({options, projectReferences}) {
  if (options.noCheck) return 'noCheck disables type checking';
  if (Object.values(options.paths ?? {}).some(targets => targets.length > 1))
    return 'multi-target paths';
  if (projectReferences?.length) return 'error: project references are not covered by buildinfo';
  if (typeof typeScript.getSourceFileVersionAsHashFromText !== 'function')
    return 'error: TypeScript source version helper is unavailable';
  return null;
}

function readRecord(recordFile) {
  try {
    const bytes = readOptionalFile(recordFile);
    if (!bytes) return undefined;
    return JSON.parse(bytes) || {};
  } catch {
    // A present but unreadable record cannot vouch for the cache's digest.
    return {};
  }
}

function checkRecord(record, buildInfoBytes, configuration, compilerIdentity, inputCache) {
  const blocker = getConfigurationBlocker(configuration);
  if (blocker) return blocker;

  if (record?.outcome !== 'passed' || !record.skip) {
    // An existing cache can explain why no clean record is eligible on repeat runs.
    const previous = tryRead(() => readBuildInfo(configuration.options.tsBuildInfoFile));
    return previous?.reason === 'resolved built output' ? previous.reason : 'no record';
  }
  const {skip} = record;
  if (
    !compilerIdentity ||
    JSON.stringify(skip.compilerIdentity) !== JSON.stringify(compilerIdentity)
  )
    return 'compiler changed';
  if (skip.configurationSha256 !== configuration.configurationSha256)
    return 'configuration changed';
  if (skip.parsedSha256 !== configuration.parsedSha256) return 'parsed options changed';

  const buildInfo = readBuildInfo(configuration.options.tsBuildInfoFile, buildInfoBytes);
  if (buildInfo.reason) return buildInfo.reason;
  if (buildInfo.files.length !== skip.fileCount) return 'buildinfo changed';
  const fileReason = checkProgramFiles(buildInfo.files, inputCache);
  if (fileReason) return fileReason;

  const environment = readEnvironment(buildInfo.files, configuration, inputCache, Infinity);
  return environment && environment === skip.environmentSha256
    ? null
    : 'resolution environment changed';
}

function writeAtomicFile(file, value, beforePublish) {
  const temporaryFile = `${file}.${randomUUID()}.tmp`;
  try {
    writeFileSync(temporaryFile, formatJson(value));
    beforePublish?.();
    renameSync(temporaryFile, file);
  } finally {
    rmSync(temporaryFile, {force: true});
  }
}

function getSkipRecord(
  configuration,
  before,
  context,
  buildInfoBytes,
  startTime,
  outputDirectoryState
) {
  const {compilerIdentity, inputCache} = context;
  if (!before || !compilerIdentity || !buildInfoBytes) return undefined;
  return tryRead(() => {
    const after = readStageConfiguration(configuration, inputCache);
    if (
      before.configurationSha256 !== after.configurationSha256 ||
      before.parsedSha256 !== after.parsedSha256 ||
      before.extendsSha256 !== after.extendsSha256 ||
      before.inputStamps !== after.inputStamps
    )
      return;
    if (getConfigurationBlocker(after)) return;
    const buildInfo = readBuildInfo(after.options.tsBuildInfoFile, buildInfoBytes);
    if (
      buildInfo.reason ||
      !matchBuildInfoRoots(buildInfo, after.fileNames) ||
      checkProgramFiles(buildInfo.files, inputCache)
    )
      return;
    const cutoff = startTime - RESOLUTION_SETTLE_MILLISECONDS;
    const environmentSha256 = readEnvironment(
      buildInfo.files,
      after,
      inputCache,
      cutoff,
      outputDirectoryState
    );
    if (!environmentSha256) return;
    return {
      compilerIdentity,
      configurationSha256: after.configurationSha256,
      parsedSha256: after.parsedSha256,
      environmentSha256,
      fileCount: buildInfo.files.length
    };
  });
}

function updateRecordStorage(action) {
  try {
    action();
    return true;
  } catch (error) {
    console.warn(
      `typecheck-tests: warning: could not update stage record storage: ${error.message}`
    );
    return false;
  }
}

const SKIP_DISABLED = 'skip check disabled (--no-skip)';
const UNCHANGED = 'unchanged since its last clean check';

function getSummaryRepositoryPath(file, realParent) {
  if (isInsideRepository(file)) return formatPath(relative(rootDirectory, file));
  // APFS realpath can retain the requested spelling of a case-insensitive directory.
  const root = statSync(rootDirectory, {bigint: true});
  let directory = realParent;
  while (true) {
    const candidate = statSync(directory, {bigint: true});
    if (candidate.dev === root.dev && candidate.ino === root.ino)
      return formatPath(relative(directory, file));
    const parent = dirname(directory);
    if (parent === directory) return undefined;
    directory = parent;
  }
}

function resolveSummaryFile(scoped, override, generatedNames = new Set()) {
  const defaultFile = scoped
    ? `${SCOPED_DIRECTORY}/${SCOPED_SUMMARY}`
    : `${TYPECHECK_DIRECTORY}/${FULL_SUMMARY}`;
  const requested = override ? resolve(override) : join(rootDirectory, defaultFile);
  if (!requested.endsWith('.json')) throw new Error('Summary file must end in .json');
  let parent = dirname(requested);
  // The default output directory may not have been generated yet.
  while (!override && !existsSync(parent)) parent = dirname(parent);
  const realParent = realpathSync(parent);
  const file = resolve(realParent, relative(parent, requested));
  const repositoryPath = getSummaryRepositoryPath(file, realParent);
  if (repositoryPath !== undefined) {
    const foldedPath = repositoryPath.toLowerCase();
    const name = basename(foldedPath);
    const reservedDirectories = [
      'test-families',
      IMPORT_CACHE_DIRECTORY,
      'records',
      'shims',
      'scoped',
      'test-families.lock',
      'scoped.lock'
    ];
    const requestedPath = isInsideRepository(requested)
      ? formatPath(relative(rootDirectory, requested))
      : repositoryPath;
    if (
      ![repositoryPath, requestedPath].every(path =>
        path.split('/').every(component => /^[A-Za-z0-9._-]+$/.test(component))
      ) ||
      !repositoryPath.startsWith(`${TYPECHECK_DIRECTORY}/`) ||
      ((repositoryPath !== defaultFile || requestedPath !== defaultFile) &&
        (name.startsWith('tsconfig.') ||
          [STAGE_INVENTORY, FULL_SUMMARY, SCOPED_SUMMARY].includes(name) ||
          /^ordinary-(?:[1-9]\d*-)?[1-9]\d*\.json$/.test(name) ||
          generatedNames.has(name) ||
          reservedDirectories.some(directory =>
            foldedPath.startsWith(`${TYPECHECK_DIRECTORY}/${directory}/`)
          )))
    )
      throw new UsageError(`Summary path is reserved: ${file}`);
  }
  const entry = lstatSync(file, {throwIfNoEntry: false});
  if (entry) {
    const contents = entry.isFile() && readOptionalFile(file);
    // Another holder may have removed its prior summary while this run was validating the path.
    if (contents !== undefined) {
      const previous = contents && tryRead(() => JSON.parse(contents.toString('utf8')));
      if (!previous || !Object.hasOwn(previous, 'schemaVersion') || !Array.isArray(previous.stages))
        throw new Error(`Not a previous typecheck-tests summary: ${file}`);
    }
  }
  return file;
}

function readLockOwner(ownerFile) {
  return tryRead(() => JSON.parse(readFileSync(ownerFile, 'utf8')));
}

function isValidPid(pid) {
  return Number.isInteger(pid) && pid > 0 && pid <= 2147483647;
}

function isDeadProcess(pid) {
  try {
    process.kill(pid, 0);
    return false;
  } catch (error) {
    if (error.code === 'ESRCH') return true;
    if (error.code === 'EPERM') return false;
    throw error;
  }
}

function claimStaleLock(lock, locked) {
  // Each claim identifies its process atomically. If a claimant dies, leave its claim
  // in place and contend for the next one to avoid removing another process's claim.
  for (let index = 0; ; index++) {
    const claim = join(lock, `.takeover-${index}`);
    try {
      symlinkSync(String(process.pid), claim);
      return claim;
    } catch (error) {
      if (error.code === 'ENOENT') return undefined;
      if (error.code !== 'EEXIST') throw error;
    }
    const claimant = Number(tryRead(() => readlinkSync(claim)));
    if (!isValidPid(claimant) || !isDeadProcess(claimant)) throw locked;
  }
}

function claimLock(scoped, startedAt) {
  const directory = join(rootDirectory, TYPECHECK_DIRECTORY);
  const lock = join(directory, scoped ? 'scoped.lock' : 'test-families.lock');
  const ownerFile = join(lock, 'owner.json');
  mkdirSync(directory, {recursive: true});
  while (true) {
    try {
      mkdirSync(lock);
      break;
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
    const statistics = lstatSync(lock, {bigint: true, throwIfNoEntry: false});
    if (!statistics) continue;
    if (!statistics.isDirectory()) throw new Error(`Lock path is not a directory: ${lock}`);
    const owner = readLockOwner(ownerFile);
    const description = `pid ${owner?.pid ?? 'unknown'}, command ${owner?.command ?? 'unknown'}, started at ${owner?.startedAt ?? 'unknown'}`;
    const locked = new LockHeldError(`Typecheck lock is held at ${lock} (${description})`);
    if (!isValidPid(owner?.pid))
      throw new LockHeldError(
        `${locked.message}. owner.json is missing or unreadable. Inspect and remove the lock directory if no run owns it.`
      );
    if (!isDeadProcess(owner.pid)) throw locked;
    // Claim the stale directory before renaming it so two contenders cannot both remove it.
    const claim = claimStaleLock(lock, locked);
    if (!claim) continue;
    const current = lstatSync(lock, {bigint: true, throwIfNoEntry: false});
    if (!current) continue;
    if (current.dev !== statistics.dev || current.ino !== statistics.ino) {
      rmSync(claim, {recursive: true, force: true});
      continue;
    }
    const retired = `${lock}.${randomUUID()}.stale`;
    try {
      renameSync(lock, retired);
    } catch (error) {
      rmSync(claim, {recursive: true, force: true});
      throw error;
    }
    console.log(`typecheck-tests: taking over stale lock ${lock} (${description})`);
    rmSync(retired, {recursive: true});
  }
  try {
    writeAtomicFile(ownerFile, {pid: process.pid, command: process.argv.join(' '), startedAt});
  } catch (error) {
    rmSync(lock, {recursive: true, force: true});
    throw error;
  }
  return () => {
    if (readLockOwner(ownerFile)?.pid === process.pid) rmSync(lock, {recursive: true, force: true});
  };
}

async function acquireLock(scoped, startedAt, waitSeconds, interruption) {
  const deadline = performance.now() + (waitSeconds ?? 0) * 1000;
  let nextReport = 0;
  while (!interruption.signal) {
    try {
      return claimLock(scoped, startedAt);
    } catch (error) {
      if (!(error instanceof LockHeldError) || waitSeconds === undefined) throw error;
      const now = performance.now();
      const remaining = deadline - now;
      if (remaining <= 0)
        throw new UsageError(`Timed out waiting for typecheck lock: ${error.message}`);
      if (now >= nextReport) {
        console.log(`typecheck-tests: waiting for lock; ${error.message}`);
        nextReport = now + 30000;
      }
      await delay(Math.min(1000, remaining));
    }
  }
}

function writeSummary(
  summaryFile,
  scoped,
  noSkip,
  startedAt,
  exitCode,
  stages,
  {acceptedRoots = [], droppedRoots = [], acceptedSourceRoots = [], error},
  validateDestination
) {
  mkdirSync(dirname(summaryFile), {recursive: true});
  writeAtomicFile(
    summaryFile,
    {
      schemaVersion: 1,
      mode: scoped ? 'scoped' : 'full',
      noSkip,
      skipEnabled: !noSkip,
      skipBasis: {kind: 'recorded-inputs', certification: false, blindSpots: SUMMARY_BLIND_SPOTS},
      startedAt,
      finishedAt: new Date().toISOString(),
      exitCode,
      total: stages.length,
      skipped: stages.filter(stage => stage.status === 'skipped').length,
      passed: stages.filter(stage => stage.status === 'passed').length,
      failed: stages.filter(stage => stage.status === 'failed').length,
      notRun: stages.filter(stage => stage.status === 'not-run').length,
      acceptedRoots,
      droppedRoots,
      acceptedSourceRoots,
      stages,
      error
    },
    validateDestination
  );
}

async function runStage(stage, intendedRoots, buildInfoFile, nodeOptions, noSkip, context) {
  const {name, configuration} = stage;
  const {compiler, compilerIdentity, inputCache, recordDirectory} = context;
  const absoluteConfiguration = join(rootDirectory, configuration);
  const recordFile = recordDirectory && join(recordDirectory, basename(configuration));
  const stageStartedAt = performance.now();
  try {
    let parsed;
    let parseError;
    try {
      // Resolve package-based extends afresh. A manifest can redirect an unchanged config.
      parsed = readStageConfiguration(absoluteConfiguration, inputCache);
    } catch (error) {
      parseError = error;
    }
    if (parsed?.options.noCheck) {
      stage.status = 'failed';
      stage.reason = getConfigurationBlocker(parsed);
      console.error(`typecheck-tests: ${name}: ${stage.reason}`);
      return 1;
    }
    // Setup validated the roots, but an inherited config can change between stages. A pass is
    // reported only for a program that still contains every intended root.
    const omittedRoots = parsed ? findOmittedRoots(parsed.fileNames, intendedRoots) : [];
    if (!parsed || omittedRoots.length) {
      stage.status = 'failed';
      stage.reason = parsed
        ? `TypeScript omitted intended roots: ${omittedRoots.join(', ')}`
        : `error: could not parse configuration: ${parseError?.message ?? 'unknown error'}`;
      console.error(`typecheck-tests: ${name}: ${stage.reason}`);
      return 1;
    }
    const savedRecord = recordFile && readRecord(recordFile);
    const record = savedRecord?.schemaVersion === RECORD_SCHEMA_VERSION ? savedRecord : undefined;
    buildInfoFile = parsed?.options.tsBuildInfoFile ?? buildInfoFile;
    const buildInfoBytes = readOptionalFile(buildInfoFile);
    const unknownBuildInfo =
      buildInfoBytes && hashContents(buildInfoBytes) !== record?.lastBuildInfoSha256;
    let reason = noSkip ? SKIP_DISABLED : null;
    if (unknownBuildInfo) {
      reason = 'buildinfo provenance unknown; fresh check';
      rmSync(buildInfoFile, {force: true});
    } else if (!buildInfoBytes && record?.lastBuildInfoSha256) {
      reason = 'buildinfo missing';
    } else if (!noSkip) {
      try {
        if (parseError) throw parseError;
        reason = checkRecord(record, buildInfoBytes, parsed, compilerIdentity, inputCache);
      } catch (error) {
        reason = `error: ${error.message}`;
      }
    }
    if (reason === null) {
      stage.status = 'skipped';
      stage.reason = UNCHANGED;
      console.log(`typecheck-tests: ${name}; ${UNCHANGED}, skipped`);
      return 0;
    }

    stage.reason = reason;
    if (recordFile) updateRecordStorage(() => rmSync(recordFile, {force: true}));
    console.log(
      `typecheck-tests: ${name}; NODE_OPTIONS=${nodeOptions}; running (${reason.replaceAll(/\r?\n/g, ' ')})`
    );
    const startTime = Date.now();
    const outputDirectory = join(rootDirectory, TYPECHECK_DIRECTORY);
    const outputDirectoryState =
      recordFile &&
      compilerIdentity &&
      tryRead(() => ({
        stamp: getFileStamp(statSync(outputDirectory, {bigint: true})),
        entries:
          dirname(buildInfoFile) === outputDirectory && (!buildInfoBytes || unknownBuildInfo)
            ? JSON.stringify(readDirectoryEntries(outputDirectory))
            : undefined
      }));
    // The child shares the process group and receives terminal signals directly.
    const result = spawnSync(compiler, ['-p', configuration, '--noEmit', '--noCheck', 'false'], {
      cwd: rootDirectory,
      stdio: 'inherit',
      env: {...process.env, NODE_OPTIONS: nodeOptions}
    });
    // Node dispatches the runner's signal handlers once the synchronous child has exited.
    await yieldToEventLoop();
    if (result.error) throw result.error;
    const exitCode = result.signal ? 1 : (result.status ?? 1);
    stage.status = exitCode ? 'failed' : 'passed';
    if (recordFile && result.status !== null)
      updateRecordStorage(() => {
        const bytes = readOptionalFile(buildInfoFile);
        const skip = exitCode
          ? undefined
          : getSkipRecord(
              absoluteConfiguration,
              parsed,
              context,
              bytes,
              startTime,
              outputDirectoryState
            );
        writeAtomicFile(recordFile, {
          schemaVersion: RECORD_SCHEMA_VERSION,
          outcome: stage.status,
          lastBuildInfoSha256: bytes ? hashContents(bytes) : null,
          recordedAt: new Date().toISOString(),
          skip
        });
      });
    return exitCode;
  } catch (error) {
    stage.status = 'failed';
    if (!stage.reason || stage.reason === 'previous stage failed')
      stage.reason = `error: ${error.message}`;
    console.error(`typecheck-tests: ${name}: ${error.message}`);
    return 1;
  } finally {
    stage.seconds = (performance.now() - stageStartedAt) / 1000;
  }
}

function interruptedExitCode(signal) {
  return 128 + constants.signals[signal];
}

async function runStages(stages, scoped, noSkip, interruption) {
  const directory = scoped ? SCOPED_DIRECTORY : TYPECHECK_DIRECTORY;
  const recordDirectory = join(rootDirectory, directory, 'records');
  const results = stages.map(({label, configuration}) => ({
    name: label,
    status: 'not-run',
    reason: 'previous stage failed',
    configuration,
    seconds: 0
  }));
  const inputCache = {
    files: new Map(),
    directories: new Map(),
    manifests: new Map(),
    configurations: new Map()
  };
  const compiler = join(rootDirectory, 'node_modules/.bin/tsc');
  let compilerIdentity;
  try {
    compilerIdentity = readCompilerIdentity(compiler);
  } catch (error) {
    console.warn(`typecheck-tests: warning: skips unavailable: ${error.message}`);
  }
  const recordsAvailable = updateRecordStorage(() => mkdirSync(recordDirectory, {recursive: true}));
  const context = {
    compiler,
    compilerIdentity,
    inputCache,
    recordDirectory: recordsAvailable ? recordDirectory : undefined
  };
  // Preserve every caller option. Add one shared default only if no heap limit was supplied.
  const nodeOptions = resolveNodeHeapOptions(process.env.NODE_OPTIONS ?? '');
  let exitCode = 0;
  for (const [index, stage] of results.entries()) {
    if (exitCode || interruption.signal) break;
    const buildInfoFile = resolve(
      rootDirectory,
      dirname(stage.configuration),
      stages[index].settings.compilerOptions.tsBuildInfoFile
    );
    exitCode = await runStage(
      stage,
      stages[index].files,
      buildInfoFile,
      nodeOptions,
      noSkip,
      context
    );
  }
  if (interruption.signal) {
    exitCode = interruptedExitCode(interruption.signal);
    for (const stage of results) {
      if (stage.status === 'not-run') stage.reason = `interrupted by ${interruption.signal}`;
    }
  }
  const skipped = results.filter(stage => stage.status === 'skipped').length;
  console.log(
    `typecheck-tests: skipped ${skipped} of ${results.length} families (unchanged by recorded inputs; not a certification)`
  );
  return {exitCode, results};
}

function findOmittedRoots(fileNames, files) {
  const parsedRoots = new Set(fileNames.map(file => tryRead(() => realpathSync(file))));
  return files.filter(file => {
    const actual = tryRead(() => realpathSync(join(rootDirectory, file)));
    return !actual || !parsedRoots.has(actual);
  });
}

function validateStageRoots(stages) {
  const extendedConfigurations = new Map();
  for (const {configuration, files} of stages) {
    const parsed = typeScript.getParsedCommandLineOfConfigFile(
      join(rootDirectory, configuration),
      undefined,
      CONFIGURATION_HOST,
      extendedConfigurations
    );
    if (!parsed) throw new Error(`Could not parse ${configuration}`);
    const omitted = findOmittedRoots(parsed.fileNames, files);
    if (omitted.length)
      throw new Error(
        `${configuration}: TypeScript omitted intended roots:\n${omitted.join('\n')}`
      );
  }
}

function generateStages(inventory, scoped, options, testRoots, sourceRoots) {
  const roots = scoped ? selectStageRoots(inventory, testRoots, sourceRoots) : inventory;
  if (roots.errors?.length) {
    for (const file of roots.dropped) console.log(`typecheck-tests: ${ROOT_EXCLUDED}: ${file}`);
    throw new UsageError(roots.errors.join('\n'));
  }
  const testOptions = !scoped || roots.rootCount ? readTestCompilerOptions() : undefined;
  const stages = createStages(roots, testOptions, scoped, options.has('--per-family'));
  if (scoped) {
    console.log(
      `typecheck-tests: scoped run: ${roots.rootCount} roots in ${stages.length} stages (${roots.sourceFiles.length} source roots)`
    );
    for (const file of roots.dropped) console.log(`typecheck-tests: ${ROOT_EXCLUDED}: ${file}`);
  }
  if (options.has('--no-skip')) console.log(`typecheck-tests: ${SKIP_DISABLED}`);
  writeStages(stages, scoped);
  if (inventory.saveWebsiteImportCache) tryRead(inventory.saveWebsiteImportCache);
  if (!stages.length)
    console.log('typecheck-tests: no scoped roots to check; no compiler launched');
  const sourceRootsSet = new Set(roots.sourceFiles);
  const acceptedRoots = new Set(
    stages.flatMap(({files}) => files.filter(file => !sourceRootsSet.has(file)))
  );
  return {
    stages,
    rootAccounting: {
      acceptedRoots: [...acceptedRoots].sort(),
      droppedRoots: [...(scoped ? roots.dropped : inventory.excluded)]
        .filter(file => !acceptedRoots.has(file))
        .sort()
        .map(path => ({path, reason: ROOT_EXCLUDED})),
      acceptedSourceRoots: roots.sourceFiles ?? []
    }
  };
}

async function runInvocation(interruption) {
  const startedAt = new Date().toISOString();
  let options;
  let scoped;
  let summaryOverride;
  let summaryFile;
  let testRoots;
  let sourceRoots;
  try {
    options = readCommandOptions(process.argv.slice(2));
    scoped = options.has('--roots') || options.has('--source-roots');
    summaryOverride = options.get('--summary-file');
    summaryFile = resolveSummaryFile(scoped, summaryOverride);
    testRoots = readRootList(options.get('--roots'));
    sourceRoots = readRootList(options.get('--source-roots'));
  } catch (error) {
    console.error(`typecheck-tests: ${error.message}\n${USAGE}`);
    return 2;
  }

  const noSkip = options.has('--no-skip');
  const generatedNames = new Set();
  let releaseLock;
  let exitCode = 0;
  let summary;
  function validateDestination() {
    if (resolveSummaryFile(scoped, summaryOverride, generatedNames) !== summaryFile)
      throw new Error(`Summary destination changed: ${summaryFile}`);
  }
  function publishSummary() {
    try {
      validateDestination();
      writeSummary(
        summaryFile,
        scoped,
        noSkip,
        startedAt,
        exitCode,
        summary.results,
        summary.rootAccounting,
        validateDestination
      );
      return true;
    } catch (error) {
      exitCode = 1;
      console.error(`typecheck-tests: could not write summary ${summaryFile}: ${error.message}`);
      return false;
    }
  }

  try {
    // Shared configurations and caches stay locked through publication of this run's summary.
    releaseLock = await acquireLock(scoped, startedAt, options.get('--wait'), interruption);
    if (interruption.signal) {
      exitCode = interruptedExitCode(interruption.signal);
      if (releaseLock)
        summary = {results: [], rootAccounting: {error: `interrupted by ${interruption.signal}`}};
    } else {
      // A custom repository destination also reserves family basenames from both modes.
      let inventory;
      if (
        summaryOverride &&
        getSummaryRepositoryPath(summaryFile, dirname(summaryFile)) !== undefined
      ) {
        inventory = await listStageRoots(scoped);
        for (const {key} of inventory.families) {
          generatedNames.add(`${key.toLowerCase()}.json`);
          generatedNames.add(`family-${key.toLowerCase()}.json`);
        }
        if (generatedNames.has(basename(summaryFile).toLowerCase()))
          throw new UsageError(`Summary path is reserved: ${summaryFile}`);
      }
      try {
        validateDestination();
      } catch (error) {
        throw new Error(error.message);
      }
      rmSync(summaryFile, {force: true});
      const {stages, rootAccounting} = generateStages(
        inventory ?? (await listStageRoots(scoped)),
        scoped,
        options,
        testRoots,
        sourceRoots
      );
      const generateOnly = options.has('--generate-only');
      if (generateOnly)
        console.log(
          `typecheck-tests: generated ${stages.length} stage configurations; no compiler launched`
        );
      if (!generateOnly || !stages.length) {
        const outcome = stages.length
          ? await runStages(stages, scoped, noSkip, interruption)
          : {exitCode: 0, results: []};
        exitCode = outcome.exitCode;
        summary = {results: outcome.results, rootAccounting};
      }
    }
  } catch (error) {
    console.error(`typecheck-tests: ${error.message}`);
    exitCode = error instanceof UsageError ? 2 : 1;
    if (exitCode === 1) summary = {results: [], rootAccounting: {error: error.message}};
  } finally {
    const publishedSuccess = summary && publishSummary() && exitCode === 0;
    try {
      releaseLock?.();
    } catch (error) {
      exitCode = 1;
      const message = `could not release typecheck lock: ${error.message}`;
      console.error(`typecheck-tests: ${message}`);
      summary ??= {results: [], rootAccounting: {}};
      summary.rootAccounting.error = message;
      if (!publishSummary() && publishedSuccess) {
        // If the failure receipt cannot be written, retract this invocation's success receipt.
        try {
          validateDestination();
          const previous = JSON.parse(readFileSync(summaryFile, 'utf8'));
          if (previous.startedAt === startedAt && previous.exitCode === 0) rmSync(summaryFile);
        } catch (summaryError) {
          console.error(
            `typecheck-tests: could not retract success summary ${summaryFile}: ${summaryError.message}`
          );
        }
      }
    }
  }
  return exitCode;
}

async function main() {
  const interruption = {};
  const handlers = ['SIGINT', 'SIGTERM', 'SIGHUP'].map(signal => {
    const handler = () => {
      interruption.signal ??= signal;
    };
    process.on(signal, handler);
    return [signal, handler];
  });
  try {
    return await runInvocation(interruption);
  } finally {
    for (const [signal, handler] of handlers) process.off(signal, handler);
  }
}

process.exitCode = await main();
