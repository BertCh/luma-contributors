// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {dirname, extname, resolve} from 'node:path';
import ts from 'typescript';
import {expect, test} from 'vitest';

const PACKAGE_ENTRY = '@luma-contributors/analysis/computation-record';
const PACKAGE_ROOT = resolve(import.meta.dirname, '../..');

function getVirtualRecordDeclarations(): Map<string, string> {
  const manifest = JSON.parse(readFileSync(resolve(PACKAGE_ROOT, 'package.json'), 'utf8')) as {
    exports: Record<string, {types: string}>;
  };
  const entry = resolve(PACKAGE_ROOT, manifest.exports['./computation-record'].types);
  // Refresh these two declarations in memory so an existing dist cannot hide a source change.
  return new Map(
    [
      ['index.ts', entry],
      ['computation-record-types.ts', resolve(dirname(entry), 'computation-record-types.d.ts')]
    ].map(([source, declaration]) => {
      const fileName = resolve(PACKAGE_ROOT, 'src/computation-record', source);
      const {outputText} = ts.transpileDeclaration(readFileSync(fileName, 'utf8'), {
        fileName,
        compilerOptions: {removeComments: true}
      });
      // Match the published declarations, whose relative specifiers include the JS extension.
      return [
        declaration,
        outputText.replace(
          /(from ['"])(\.\.?\/[^'"]+)(['"])/g,
          (match, prefix: string, specifier: string, quote: string) =>
            extname(specifier) ? match : `${prefix}${specifier}.js${quote}`
        )
      ];
    })
  );
}

test.each([
  'mts',
  'cts'
])('record workload and publication match the public types in a .%s consumer', extension => {
  const path = resolve(import.meta.dirname, `record-type-consumer.${extension}`);
  const options: ts.CompilerOptions = {
    strict: true,
    noEmit: true,
    skipLibCheck: true,
    types: [],
    module: ts.ModuleKind.NodeNext
  };
  const declarations = getVirtualRecordDeclarations();
  const declarationDirectories = new Set(
    [...declarations.keys()].flatMap(fileName => [dirname(fileName), dirname(dirname(fileName))])
  );
  const host = ts.createCompilerHost(options);
  declarations.set(
    path,
    `import type {GPUComputationNode, GPUComputationWorkload} from '${PACKAGE_ENTRY}';
          import type {GPUCommandGraphNodePublication, GPUCommandGraphNodeWorkloadEstimate}
            from '@luma.gl/graph/gpu-graph';
          type Equal<Left, Right> =
            (<Value>() => Value extends Left ? 1 : 2) extends
            (<Value>() => Value extends Right ? 1 : 2) ? true : false;
          type Check<Value extends true> = Value;
          export type Workload = Check<Equal<GPUComputationWorkload, GPUCommandGraphNodeWorkloadEstimate>>;
          export type Publication = Check<Equal<
            NonNullable<GPUComputationNode['publication']>, GPUCommandGraphNodePublication
          >>;`
  );
  const {directoryExists, fileExists, readFile, getSourceFile} = host;
  host.directoryExists = path => declarationDirectories.has(path) || !!directoryExists?.(path);
  host.fileExists = fileName => declarations.has(fileName) || fileExists(fileName);
  host.readFile = fileName => declarations.get(fileName) ?? readFile(fileName);
  host.getSourceFile = (fileName, ...options) => {
    const declaration = declarations.get(fileName);
    return declaration === undefined
      ? getSourceFile(fileName, ...options)
      : ts.createSourceFile(fileName, declaration, options[0]);
  };
  const program = ts.createProgram([path], options, host);
  expect(
    ts
      .getPreEmitDiagnostics(program)
      .map(diagnostic => ts.flattenDiagnosticMessageText(diagnostic.messageText, '\n'))
  ).toEqual([]);
});
