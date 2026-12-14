// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Build every package: ESM + declarations with tspc, then a CommonJS copy of each ESM file.
// CommonJS files are transformed one-to-one (not bundled) so every entry point shares one
// module graph and class identity, matching the luma.gl packaging convention.

import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, realpathSync} from 'node:fs';
import {readdir, readFile, rm, stat} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {transformCommonJSModule} from './build-commonjs.mjs';
import {
  DECLARATION_FILE,
  getTypeScriptProjectInputs,
  getTypeScriptOutputPlan,
  rewriteDeclarationImportTypes
} from './typescript-project-inputs.mjs';
import {mapWithConcurrency} from './verification-policy.mjs';
import {
  BUILD_TOOL_PREFIX,
  DEPENDENCY_INPUT_PREFIX,
  captureBuildInputs,
  checkBuildRecord,
  validateBuildInputs,
  writeBuildRecord,
  writeFileAtomicAsync
} from './build-record.mjs';

const MODULES = ['analysis', 'acoustics', 'lenses'];
const defaultRoot = fileURLToPath(new URL('../', import.meta.url));

/** Build one workspace; clean release snapshots supply their own root and the installed compiler. */
export async function buildPackages(
  repositoryDirectory = defaultRoot,
  compilerBinary = resolve(defaultRoot, 'node_modules/.bin/tspc'),
  environment = {...process.env}
) {
  const repositoryRoot = pathToFileURL(`${resolve(repositoryDirectory)}/`);
  const projects = MODULES.map(moduleName => {
    const moduleDirectory = fileURLToPath(new URL(`modules/${moduleName}/`, repositoryRoot));
    const project = getTypeScriptProjectInputs(resolve(moduleDirectory, 'tsconfig.json'));
    const outputPlan = getTypeScriptOutputPlan(project, moduleDirectory);
    const compiledInputs = captureBuildInputs(moduleDirectory, project, compilerBinary);
    const distributionDirectory = new URL(`modules/${moduleName}/dist/`, repositoryRoot);
    return {
      moduleName,
      moduleDirectory,
      project,
      distributionDirectory,
      previousRecord: checkBuildRecord(moduleDirectory, project, compiledInputs),
      compiledInputs,
      expected: new Set(
        outputPlan.flatMap(entry => [...entry.compilerOutputs, ...entry.transformedOutputs])
      ),
      compilerOutputs: outputPlan.flatMap(entry => entry.compilerOutputs)
    };
  });
  // tsc's incremental cache may say "up to date" after somebody removed dist. Repair missing
  // emitted files without throwing away caches on the normal warm path. CJS is repaired below.
  const missingOutput = projects.some(({distributionDirectory, compilerOutputs}) =>
    compilerOutputs.some(file => !existsSync(new URL(file, distributionDirectory)))
  );
  const corruptOutput = projects.some(
    ({previousRecord}) => previousRecord.present && !previousRecord.outputsValid
  );

  // Restored/backdated files can change content without making tsc's timestamp planner dirty.
  // Invalidate only affected caches; ordinary edits retain the compiler's incremental path.
  for (const {moduleDirectory, project, previousRecord, expected} of projects) {
    const cache =
      project.options.tsBuildInfoFile ?? resolve(moduleDirectory, 'tsconfig.tsbuildinfo');
    const cacheTime = await stat(cache).then(
      information => information.mtime.getTime(),
      () => undefined
    );
    if (cacheTime === undefined) continue;
    // An unrecorded legacy cache has no trustworthy content baseline. A removed declaration
    // can also change the resolution of an unchanged import type (for example, file to index).
    const removedDeclaration = previousRecord.outputFiles.some(
      file => DECLARATION_FILE.test(file) && !expected.has(file.slice('dist/'.length))
    );
    if (!previousRecord.present || removedDeclaration) {
      await rm(cache, {force: true});
      continue;
    }
    for (const file of previousRecord.changedInputs ?? []) {
      // The solution planner need not inspect external inputs at all, even when newer.
      if (file.startsWith(DEPENDENCY_INPUT_PREFIX) || file.startsWith(BUILD_TOOL_PREFIX)) {
        await rm(cache, {force: true});
        break;
      }
      const inputTime = await stat(resolve(moduleDirectory, file)).then(
        information => information.mtime.getTime(),
        () => undefined
      );
      if (inputTime === undefined || inputTime <= cacheTime) {
        await rm(cache, {force: true});
        break;
      }
    }
  }

  // Keep composite caches and outputs on warm builds. No package runner/network lookup is needed.
  execFileSync(
    compilerBinary,
    ['-b', 'tsconfig.build.json', ...(missingOutput || corruptOutput ? ['--force'] : [])],
    {
      cwd: fileURLToPath(repositoryRoot),
      env: environment,
      stdio: 'inherit'
    }
  );

  for (const {distributionDirectory, expected} of projects)
    await pruneRemovedOutputs(expected, distributionDirectory);

  for (const {
    moduleName,
    project,
    distributionDirectory,
    expected,
    compilerOutputs,
    previousRecord
  } of projects) {
    const declarationPlugin = project.options.plugins?.find(
      plugin =>
        plugin.afterDeclarations &&
        plugin.transform === '@vis.gl/ts-plugins/ts-transform-append-extension'
    );
    await mapWithConcurrency(
      compilerOutputs.filter(file => DECLARATION_FILE.test(file)),
      2,
      async file => {
        const declaration = fileURLToPath(new URL(file, distributionDirectory));
        const source = await readFile(declaration, 'utf8');
        if (
          previousRecord.valid &&
          previousRecord.outputHashes[`dist/${file}`] ===
            createHash('sha256').update(source).digest('hex')
        ) {
          return;
        }
        const rewritten = rewriteDeclarationImportTypes(
          source,
          declaration,
          declarationPlugin?.extensions
        );
        if (rewritten !== source) await writeFileAtomicAsync(declaration, rewritten);
      }
    );
    const count = await writeCommonJSModules(
      distributionDirectory,
      expected,
      !previousRecord.present ||
        !previousRecord.outputsValid ||
        (previousRecord.changedInputs ?? []).some(file => file.startsWith(BUILD_TOOL_PREFIX)),
      previousRecord.outputHashes
    );
    process.stdout.write(`${moduleName}: wrote ${count} CommonJS modules\n`);
  }
  // A later package's processing can overlap edits to an earlier package. Check the whole
  // workspace after every asynchronous transform, before replacing any successful-build record.
  const completedProjects = projects.map(project => ({
    ...project,
    currentProject: getTypeScriptProjectInputs(resolve(project.moduleDirectory, 'tsconfig.json'))
  }));
  for (const {moduleDirectory, currentProject, compiledInputs} of completedProjects)
    validateBuildInputs(moduleDirectory, currentProject, compiledInputs);
  for (const {moduleDirectory, currentProject, expected, compiledInputs} of completedProjects)
    writeBuildRecord(moduleDirectory, currentProject, expected, compiledInputs);
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await buildPackages();
}

async function writeCommonJSModules(directory, expected, force = false, outputHashes = {}) {
  const files = (await readdir(directory, {recursive: true})).filter(file => file.endsWith('.js'));
  const transformTime = (await stat(new URL('./build-commonjs.mjs', import.meta.url))).mtimeMs;
  let writtenCount = 0;
  // Two transforms keep esbuild input/output buffers bounded independently of package size.
  await mapWithConcurrency(files, 2, async file => {
    const targetFile = file.replace(/\.js$/, '.cjs');
    const target = new URL(targetFile, directory);
    const targetMap = expected.has(`${targetFile}.map`)
      ? new URL(`${targetFile}.map`, directory)
      : undefined;
    const sourceTime = (await stat(new URL(file, directory))).mtimeMs;
    const targetTime = await stat(target).then(
      information => information.mtimeMs,
      () => 0
    );
    const source = await readFile(new URL(file, directory), 'utf8');
    const previousSourceHash = outputHashes[`dist/${file}`];
    const sourceUnchanged = previousSourceHash
      ? previousSourceHash === createHash('sha256').update(source).digest('hex')
      : targetTime >= sourceTime;
    const sourceMap = targetMap
      ? await readFile(new URL(`${file}.map`, directory), 'utf8')
      : undefined;
    const mapUnchanged =
      sourceMap === undefined ||
      (existsSync(targetMap) &&
        outputHashes[`dist/${file}.map`] === createHash('sha256').update(sourceMap).digest('hex'));
    if (!force && sourceUnchanged && mapUnchanged && targetTime >= transformTime) return;
    const {code, map} = await transformCommonJSModule(
      source,
      fileURLToPath(new URL(file, directory)),
      sourceMap
    );
    if (targetMap) await writeFileAtomicAsync(fileURLToPath(targetMap), map);
    await writeFileAtomicAsync(fileURLToPath(target), code);
    writtenCount++;
  });
  return writtenCount;
}

async function pruneRemovedOutputs(expected, directory) {
  for (const file of await readdir(directory, {recursive: true})) {
    if (
      file !== '.build-record.json' &&
      /\.(?:[cm]?jsx?|json|d\.[cm]?ts)(?:\.map)?$/.test(file) &&
      !expected.has(file)
    ) {
      await rm(new URL(file, directory));
    }
  }
}
