// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readdir, readFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import ts from 'typescript';
import {getRunRegistrations} from './run-registrations.ts';

const ENTRIES_DIRECTORY = fileURLToPath(new URL('../src/gpu/runs/entries/', import.meta.url));

// These factories return RunScene. Match both the imported binding and its source so an
// unrelated local function or import with the same name cannot register a scene.
const SCENE_FACTORIES = new Map([
  ['../define-run', new Set(['defineOperationRun'])],
  ['regression-weights/shared/panel', new Set(['definePanelRun'])],
  ['regression-weights/shared/table-model', new Set(['defineTableModelRun'])],
  ['geometry-construction-overlay/shared/triangulation', new Set(['createTriangulationRun'])]
]);

// The direct scene implements RunSceneContext -> Promise<GpuSceneInstance> and adds its
// parameters with Object.assign. Keep direct registrations explicit as they have no factory.
const DIRECT_SCENES = new Map([['raster-bands-indices/view-factor-radiosity.ts', 'runRadiosity']]);

function hasDefaultSceneExport(relativeFile, source) {
  const module = ts.createSourceFile(relativeFile, source, ts.ScriptTarget.Latest);
  const factories = new Set();
  const initializers = new Map();
  for (const statement of module.statements) {
    if (ts.isImportDeclaration(statement) && ts.isStringLiteral(statement.moduleSpecifier)) {
      const clause = statement.importClause;
      const names = clause?.namedBindings;
      const specifier = statement.moduleSpecifier.text;
      const expected = specifier.startsWith('.') && SCENE_FACTORIES.get(
        path.posix.join(path.posix.dirname(relativeFile), specifier)
      );
      if (expected && clause && !clause.isTypeOnly && names && ts.isNamedImports(names)) {
        for (const binding of names.elements) {
          if (!binding.isTypeOnly && expected.has((binding.propertyName ?? binding.name).text)) {
            factories.add(binding.name.text);
          }
        }
      }
    } else if (ts.isVariableStatement(statement) && (statement.declarationList.flags & ts.NodeFlags.Const)) {
      for (const declaration of statement.declarationList.declarations) {
        if (ts.isIdentifier(declaration.name)) initializers.set(declaration.name.text, declaration.initializer);
      }
    }
  }

  function isScene(expression) {
    if (expression && ts.isIdentifier(expression)) expression = initializers.get(expression.text);
    if (!expression || !ts.isCallExpression(expression)) return false;
    const callee = expression.expression;
    if (ts.isIdentifier(callee)) return factories.has(callee.text);
    const directScene = DIRECT_SCENES.get(relativeFile);
    const [assigned] = expression.arguments;
    return Boolean(
      directScene && assigned && ts.isIdentifier(assigned) && assigned.text === directScene &&
      ts.isPropertyAccessExpression(callee) && ts.isIdentifier(callee.expression) &&
      callee.expression.text === 'Object' && callee.name.text === 'assign'
    );
  }

  return module.statements.some(statement => {
    if (ts.isExportAssignment(statement)) return !statement.isExportEquals && isScene(statement.expression);
    // `const scene = defineOperationRun(...); export {scene as default}`.
    return ts.isExportDeclaration(statement) && !statement.moduleSpecifier && !statement.isTypeOnly &&
      statement.exportClause && ts.isNamedExports(statement.exportClause) &&
      statement.exportClause.elements.some(element =>
        !element.isTypeOnly && element.name.text === 'default' && isScene(element.propertyName)
      );
  });
}

/** Use the browser's registration rule, and verify each registration against its source export. */
export async function listRuns(entriesDirectory = ENTRIES_DIRECTORY) {
  const scenePaths = [];
  const parameterPaths = [];
  const groups = await readdir(entriesDirectory, {withFileTypes: true});
  for (const group of groups.filter(entry => entry.isDirectory()).map(entry => entry.name).sort()) {
    const groupDirectory = path.join(entriesDirectory, group);
    const files = await readdir(groupDirectory, {withFileTypes: true});
    for (const file of files.filter(entry => entry.isFile()).map(entry => entry.name).sort()) {
      if (file.endsWith('.parameters.ts')) parameterPaths.push(`${group}/${file}`);
      else if (file.endsWith('.ts') && !file.endsWith('.d.ts')) scenePaths.push(`${group}/${file}`);
    }
  }
  const registrations = getRunRegistrations(scenePaths, parameterPaths);
  const registeredPaths = new Set([...registrations.values()].map(run => run.scenePath));
  for (const scenePath of scenePaths) {
    const isScene = hasDefaultSceneExport(scenePath, await readFile(path.join(entriesDirectory, scenePath), 'utf8'));
    const isRegistered = registeredPaths.has(scenePath);
    if (isScene && !isRegistered) throw new Error(`Website run ${scenePath} needs a sibling .parameters.ts registration`);
    if (isRegistered && !isScene) throw new Error(`Registered website run ${scenePath} must default-export a scene`);
  }
  return [...registrations].map(([id, {scenePath}]) => ({group: scenePath.split('/')[0], id}));
}
