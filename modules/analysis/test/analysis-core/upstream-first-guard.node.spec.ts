// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterAll, beforeAll, describe, expect, it} from 'vitest';
import {
  findLumaReExports,
  findNonPublicLumaImports
} from '../../../../scripts/check-upstream-first.mjs';

// Exercise CLI scans as child processes; importing the origin checks does not run the CLI. `UPSTREAM_FIRST_SCRATCH_FILE` makes it also check one file outside the repository tree.
const REPOSITORY_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const GUARD_SCRIPT = 'scripts/check-upstream-first.mjs';
const GUARD_TIMEOUT_MILLISECONDS = 120_000;
const INTERNAL_BASELINE = 'scripts/upstream-first-internal-baseline.json';
const GPU_CORE_ENTRY = '@luma.gl/graph/gpu-core';
const IMPORT_FIXTURE = 'modules/analysis/test/tagged-import.ts';
const TAGGED_IMPORT_TOTALS =
  /^luma\.gl @internal imports by name:\n(?: {2}\d+ \w+ <- @luma\.gl\/\S+\n)+/;

const PUBLIC_FIXTURE = [
  "import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
  "import type {Device} from '@luma.gl/core';",
  "import {dggs} from '@luma.gl/shaders';",
  "// A comment that names '@luma.gl/graph/_internal/arrow' is not an import.",
  "export const DOCUMENTED_INTERNAL_ENTRY = '@luma.gl/graph/_internal/arrow';",
  'export type FixtureDevice = Device;',
  'export const fixtureValues = [GPUCommandGraph, dggs];',
  ''
].join('\n');

const VIOLATING_SPECIFIERS = {
  explicitInternalExportsKey: '@luma.gl/graph/_internal/arrow',
  wildcardInternalExportsKey: '@luma.gl/graph/_internal/gpu-command-graph',
  typeOnlyInternal: '@luma.gl/core/_internal/device',
  dynamicInternal: '@luma.gl/shaders/_internal',
  internalOfUncheckedPackage: '@luma.gl/webgpu/_internal/webgpu-device',
  deepDistributionPath: '@luma.gl/graph/dist/gpu-core/index.js'
} as const;

const VIOLATING_FIXTURE = [
  `import {first} from '${VIOLATING_SPECIFIERS.explicitInternalExportsKey}';`,
  `import {second} from '${VIOLATING_SPECIFIERS.wildcardInternalExportsKey}';`,
  `import type {Third} from '${VIOLATING_SPECIFIERS.typeOnlyInternal}';`,
  `export const fourth = import('${VIOLATING_SPECIFIERS.dynamicInternal}');`,
  `import {fifth} from '${VIOLATING_SPECIFIERS.internalOfUncheckedPackage}';`,
  `import {sixth} from '${VIOLATING_SPECIFIERS.deepDistributionPath}';`,
  "export {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
  'export type FixtureThird = Third;',
  'export const fixtureValues = [first, second, fifth, sixth];',
  ''
].join('\n');

type GuardRun = {exitCode: number | null; output: string};

let fixtureDirectory = '';

function runGuard(fixtureName: string, fixtureText: string, directory = REPOSITORY_ROOT): GuardRun {
  const fixturePath = join(fixtureDirectory, fixtureName);
  writeFileSync(fixturePath, fixtureText);
  const result = spawnSync(process.execPath, [join(REPOSITORY_ROOT, GUARD_SCRIPT)], {
    cwd: directory,
    encoding: 'utf8',
    env: {...process.env, UPSTREAM_FIRST_SCRATCH_FILE: fixturePath},
    timeout: GUARD_TIMEOUT_MILLISECONDS
  });
  return {exitCode: result.status, output: `${result.stdout}${result.stderr}`};
}

function withImportWorkspace<Result>(check: (directory: string) => Result): Result {
  const directory = mkdtempSync(join(tmpdir(), 'upstream-first-tags-'));
  try {
    mkdirSync(join(directory, 'modules/analysis/src'), {recursive: true});
    mkdirSync(join(directory, dirname(IMPORT_FIXTURE)), {recursive: true});
    mkdirSync(join(directory, 'scripts'));
    symlinkSync(join(REPOSITORY_ROOT, 'node_modules'), join(directory, 'node_modules'), 'dir');
    writeFileSync(join(directory, 'modules/analysis/src/index.ts'), 'export {};');
    writeFileSync(join(directory, INTERNAL_BASELINE), '{}');
    return check(directory);
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

function runImportWorkspace(
  directory: string,
  source: string,
  {file = IMPORT_FIXTURE, arguments_ = []}: {file?: string; arguments_?: string[]} = {}
) {
  writeFileSync(join(directory, file), source);
  const result = spawnSync(process.execPath, [join(REPOSITORY_ROOT, GUARD_SCRIPT), ...arguments_], {
    cwd: directory,
    encoding: 'utf8',
    timeout: GUARD_TIMEOUT_MILLISECONDS
  });
  return {
    exitCode: result.status,
    output: `${result.stdout}${result.stderr}`
  };
}

function writeInternalAllowance(directory: string, name: string) {
  writeFileSync(
    join(directory, INTERNAL_BASELINE),
    JSON.stringify({[GPU_CORE_ENTRY]: {[name]: [IMPORT_FIXTURE]}})
  );
}

const GUARD_INVENTORIES = [
  ['repository inventory', runGuard],
  [
    'empty inventory',
    (fixtureName: string, fixtureText: string) =>
      withImportWorkspace(directory => runGuard(fixtureName, fixtureText, directory))
  ]
] as const;

describe('scripts/check-upstream-first.mjs', () => {
  it.each([
    [
      're-exported value',
      "import {validatePackedView} from '@luma.gl/graph/gpu-core';",
      'validatePackedView'
    ],
    [
      'renamed type',
      "import {type GPUBoundedDispatchLayout as DispatchLayout} from '@luma.gl/graph/gpu-core';",
      'GPUBoundedDispatchLayout'
    ],
    [
      'type-only declaration',
      "import type {GPUBoundedDispatchLayout} from '@luma.gl/graph/gpu-core';",
      'GPUBoundedDispatchLayout'
    ],
    [
      'value from an escaped entry after a regex literal',
      String.raw`const quote = /'/; import {validatePackedView} from '\u0040luma.gl/graph/gpu-core';`,
      'validatePackedView'
    ]
  ])('rejects a new @internal import of a %s', (_, source, name) => {
    withImportWorkspace(directory => {
      const run = runImportWorkspace(directory, source);
      expect(run.exitCode, run.output).toBe(1);
      expect(run.output).toContain(
        `NEW ${IMPORT_FIXTURE}: luma.gl @internal import '${name}' from '${GPU_CORE_ENTRY}'`
      );
    });
  });

  it.each([
    [
      'ambient module',
      IMPORT_FIXTURE,
      `declare module 'my-kernels' {
        import type {GPUBoundedDispatchLayout as DispatchLayout} from '${GPU_CORE_ENTRY}';
        export function plan(): DispatchLayout;
      }`
    ],
    [
      'JavaScript JSDoc',
      'modules/analysis/test/tagged-import.js',
      `/** @import {GPUBoundedDispatchLayout as DispatchLayout} from '${GPU_CORE_ENTRY}' */
      /** @type {DispatchLayout | undefined} */
      let layout;`
    ]
  ])('rejects a new @internal type import in %s', (_, file, source) => {
    withImportWorkspace(directory => {
      const run = runImportWorkspace(directory, source, {file});
      expect(run.exitCode, run.output).toBe(1);
      expect(run.output).toContain(
        `NEW ${file}: luma.gl @internal import 'GPUBoundedDispatchLayout' from '${GPU_CORE_ENTRY}'`
      );
    });
  });

  it('rejects non-public specifiers in JavaScript JSDoc imports', () => {
    withImportWorkspace(directory => {
      const file = 'modules/analysis/test/jsdoc-import.js';
      const missingEntry = '@luma.gl/graph/unpublished';
      const {explicitInternalExportsKey, deepDistributionPath} = VIOLATING_SPECIFIERS;
      const source = [
        `/** @import {ArrowPolygonType} from '${explicitInternalExportsKey}' */`,
        `/** @import * as Deep from '${deepDistributionPath}' */`,
        `/** @import Unpublished from '${missingEntry}' */`,
        `/** @import {GPUCommandGraph} from '${GPU_CORE_ENTRY}' */`,
        'export {};'
      ].join('\n');
      const violations = [
        `${file}: luma.gl internal import '${explicitInternalExportsKey}'`,
        `${file}: non-public luma.gl import '${deepDistributionPath}'`,
        `${file}: non-public luma.gl import '${missingEntry}'`
      ];
      const run = runImportWorkspace(directory, source, {file});
      expect(run.exitCode, run.output).toBe(1);
      expect(run.output.trim().split('\n')).toEqual([...violations, '3 upstream-first violations']);
      expect(findNonPublicLumaImports(source, file)).toEqual(violations);
    });
  });

  describe.each(['js', 'mjs', 'cjs'])('JSDoc import types in .%s', extension => {
    const file = `modules/analysis/test/jsdoc-import-type.${extension}`;

    it.each([
      ['@type', '/** @type {TYPE} */\nlet value;'],
      ['@param', '/** @param {TYPE} value */\nfunction accept(value) {}'],
      ['@returns', '/** @returns {TYPE} */\nfunction read() {}'],
      ['@typedef', '/** @typedef {TYPE} FixtureType */']
    ])('checks the module specifier in %s', (_, source) => {
      const internalEntry = VIOLATING_SPECIFIERS.explicitInternalExportsKey;
      expect(
        findNonPublicLumaImports(
          source.replace('TYPE', `import('${GPU_CORE_ENTRY}').GPUCommandGraph`),
          file
        )
      ).toEqual([]);
      expect(
        findNonPublicLumaImports(
          source.replace('TYPE', `import('${internalEntry}').ArrowPolygonType`),
          file
        )
      ).toEqual([`${file}: luma.gl internal import '${internalEntry}'`]);
    });
  });

  it('rejects named @internal exports referenced by JSDoc import types', () => {
    withImportWorkspace(directory => {
      const file = 'modules/analysis/test/jsdoc-tagged-import-type.js';
      const source = [
        `/** @typedef {import('${GPU_CORE_ENTRY}').GPUBoundedDispatchLayout} DispatchLayout */`,
        `/** @type {typeof import('${GPU_CORE_ENTRY}').validatePackedView} */`,
        'let validate;'
      ].join('\n');
      const run = runImportWorkspace(directory, source, {file});
      expect(run.exitCode, run.output).toBe(1);
      for (const name of ['GPUBoundedDispatchLayout', 'validatePackedView']) {
        expect(run.output).toContain(
          `NEW ${file}: luma.gl @internal import '${name}' from '${GPU_CORE_ENTRY}'`
        );
      }
    });
  });

  it('checks the first qualifier in a nested JSDoc import type', () => {
    withImportWorkspace(directory => {
      const file = 'modules/analysis/test/jsdoc-nested-import-type.js';
      const source = [
        `/** @type {typeof import('${GPU_CORE_ENTRY}').validatePackedView.length} */`,
        'let length;'
      ].join('\n');
      const run = runImportWorkspace(directory, source, {file});
      expect(run.exitCode, run.output).toBe(1);
      expect(run.output).toContain(
        `NEW ${file}: luma.gl @internal import 'validatePackedView' from '${GPU_CORE_ENTRY}'`
      );
    });
  });

  it('checks the specifier in a JSDoc typeof import without a qualifier', () => {
    withImportWorkspace(directory => {
      const file = 'modules/analysis/test/jsdoc-unqualified-import-type.js';
      const internalEntry = VIOLATING_SPECIFIERS.explicitInternalExportsKey;
      const source = `/** @type {typeof import('${internalEntry}')} */\nlet entry;`;
      const run = runImportWorkspace(directory, source, {file});
      expect(run.exitCode, run.output).toBe(1);
      expect(run.output.trim().split('\n')).toEqual([
        `${file}: luma.gl internal import '${internalEntry}'`,
        '1 upstream-first violations'
      ]);
    });
  });

  it('ignores import-type text in ordinary comments and JSDoc examples', () => {
    const importType = `import('${VIOLATING_SPECIFIERS.explicitInternalExportsKey}').ArrowPolygonType`;
    const source = [
      `/* @type {${importType}} */`,
      '/** @example',
      ` * const code = "${importType}";`,
      ' */',
      'export const value = null;'
    ].join('\n');
    expect(findNonPublicLumaImports(source, 'fixture.js')).toEqual([]);
  });

  it('accepts a baselined import and shows it with --all', () => {
    withImportWorkspace(directory => {
      writeInternalAllowance(directory, 'getBoundedDispatchLayout');
      const source = [
        "import {getBoundedDispatchLayout} from '@luma.gl/graph/gpu-core';",
        "import {getBoundedDispatchLayout as planLayout} from '@luma.gl/graph/gpu-core';"
      ].join('\n');
      const ordinary = runImportWorkspace(directory, source);
      expect(ordinary.exitCode, ordinary.output).toBe(0);
      expect(ordinary.output).toContain(`  1 getBoundedDispatchLayout <- ${GPU_CORE_ENTRY}\n`);
      expect(ordinary.output).not.toContain(IMPORT_FIXTURE);
      const all = runImportWorkspace(directory, source, {arguments_: ['--all']});
      expect(all.exitCode, all.output).toBe(0);
      expect(all.output).toContain(
        `\n${IMPORT_FIXTURE}: luma.gl @internal import 'getBoundedDispatchLayout' from '${GPU_CORE_ENTRY}'\n`
      );
    });
  });

  it('rejects a stale allowance and accepts the adjacent untagged declaration', () => {
    withImportWorkspace(directory => {
      writeInternalAllowance(directory, 'getViewBindingRange');
      const source = "import {getViewElementOffset} from '@luma.gl/graph/gpu-core';";
      const stale = runImportWorkspace(directory, source);
      expect(stale.exitCode, stale.output).toBe(1);
      expect(stale.output).toContain(
        `STALE ${IMPORT_FIXTURE}: luma.gl @internal import 'getViewBindingRange' from '${GPU_CORE_ENTRY}'`
      );
      expect(stale.output).not.toContain('getViewElementOffset');
      const update = runImportWorkspace(directory, source, {
        arguments_: ['--update-internal-baseline']
      });
      expect(update.exitCode, update.output).toBe(0);
      expect(update.output).toContain(`Wrote ${INTERNAL_BASELINE} with 0 findings.`);
      const clean = runImportWorkspace(directory, source);
      expect(clean.exitCode, clean.output).toBe(0);
      expect(clean.output).toBe('upstream-first: no violations\n');
    });
  });

  it('refuses to refresh a stale allowance when a new tagged import exists', () => {
    withImportWorkspace(directory => {
      writeInternalAllowance(directory, 'getViewBindingRange');
      const baselinePath = join(directory, INTERNAL_BASELINE);
      const original = readFileSync(baselinePath, 'utf8');
      const file = 'modules/analysis/test/replacement-import.ts';
      const source = `import {getBoundedDispatchLayout} from '${GPU_CORE_ENTRY}';`;
      const update = runImportWorkspace(directory, source, {
        file,
        arguments_: ['--update-internal-baseline']
      });
      expect(update.exitCode, update.output).toBe(1);
      expect(update.output).toContain(
        `NEW ${file}: luma.gl @internal import 'getBoundedDispatchLayout' from '${GPU_CORE_ENTRY}'`
      );
      expect(readFileSync(baselinePath, 'utf8')).toBe(original);
    });
  });

  it('accepts an untagged export whose name matches a different tagged declaration', () => {
    withImportWorkspace(directory => {
      const source = "import type {GPUExpression} from '@luma.gl/graph/gpu-dataframe';";
      const run = runImportWorkspace(directory, source);
      expect(run.exitCode, run.output).toBe(0);
      expect(run.output).toBe('upstream-first: no violations\n');
    });
  });

  it.each([
    [
      "import * as luma from '@luma.gl/core'; const graphics = luma; export default graphics.Device;",
      1
    ],
    ["import {Device as DEVICE} from '@luma.gl/core'; export const ANALYSIS_DEVICE = DEVICE;", 1],
    [
      "import {GPU_FFT2D_MAX_DIMENSION as limit} from '@luma.gl/graph/gpu-core'; export const ANALYSIS_LIMIT = (limit);",
      0
    ]
  ] as const)('round 1 [B10] shares originating member and namespace semantics: %s', (text, count) => {
    expect(findLumaReExports(text, 'fixture.ts')).toHaveLength(count);
  });
  it.each([
    'scripts/check-upstream-first.mjs',
    'scripts/luma-binding-origins.mjs',
    'scripts/contributor-contract-catalog.mjs',
    'scripts/check-contributor-contract.mjs'
  ])('imports %s without scanning or running its CLI', script => {
    const directory = mkdtempSync(join(tmpdir(), 'checker-import-'));
    try {
      const result = spawnSync(
        process.execPath,
        [
          '--input-type=module',
          '-e',
          `await import(${JSON.stringify(new URL(script, new URL('../../../../', import.meta.url)).href)});`
        ],
        {cwd: directory, encoding: 'utf8'}
      );
      expect(result.status, result.stdout + result.stderr).toBe(0);
      expect(result.stdout).toBe('');
      expect(result.stderr).toBe('');
    } finally {
      rmSync(directory, {recursive: true, force: true});
    }
  });
  it('discovers a production JavaScript engine import in ordinary package traversal', () => {
    const directory = mkdtempSync(join(tmpdir(), 'upstream-first-javascript-'));
    try {
      mkdirSync(join(directory, 'modules/analysis/src'), {recursive: true});
      mkdirSync(join(directory, 'modules/lenses/src'), {recursive: true});
      symlinkSync(join(REPOSITORY_ROOT, 'node_modules'), join(directory, 'node_modules'), 'dir');
      mkdirSync(join(directory, 'scripts'));
      writeFileSync(join(directory, INTERNAL_BASELINE), '{}');
      writeFileSync(join(directory, 'modules/analysis/src/index.ts'), 'export {};');
      writeFileSync(
        join(directory, 'modules/lenses/src/embedded-dataset-loaders.js'),
        "import {Model} from '@luma.gl/engine';"
      );
      const result = spawnSync(process.execPath, [join(REPOSITORY_ROOT, GUARD_SCRIPT)], {
        cwd: directory,
        encoding: 'utf8'
      });
      expect(result.status, result.stdout + result.stderr).toBe(1);
      expect(result.stdout).toContain('embedded-dataset-loaders.js: engine is restricted');
    } finally {
      rmSync(directory, {recursive: true, force: true});
    }
  });
  it('rejects installed but disallowed luma.gl packages and production engine imports', () => {
    expect(
      findNonPublicLumaImports(
        "import {WebGPUDevice} from '@luma.gl/webgpu';",
        'modules/analysis/src/analysis-core/fixture.ts'
      )
    ).toHaveLength(1);
    expect(
      findNonPublicLumaImports(
        "import {Model} from '@luma.gl/engine';",
        'modules/analysis/src/analysis-core/fixture.ts'
      )
    ).toHaveLength(1);
    expect(
      findNonPublicLumaImports(
        "import {Model} from '@luma.gl/engine';",
        'modules/analysis/test/fixture.node.spec.ts'
      )
    ).toEqual([]);
    expect(
      findNonPublicLumaImports(
        "import {Model} from '@luma.gl/engine';",
        'examples/deck/fixture/src/scene.ts'
      )
    ).toEqual([]);
  });
  it('rejects a luma.gl binding exported by name, as the default or through a value alias', () => {
    // TOOL-116: only `export ... from '@luma.gl/...'` used to be rejected.
    const file = 'modules/analysis/src/analysis-core/fixture.ts';
    const violations: Record<string, string> = {
      named: "import {Device} from '@luma.gl/core';\nexport {Device};",
      renamed: "import {Device} from '@luma.gl/core';\nexport {Device as AnalysisDevice};",
      typeOnly: "import type {Device} from '@luma.gl/core';\nexport type {Device};",
      defaultExport:
        "import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';\nexport default GPUCommandGraph;",
      localAlias:
        "import {Device} from '@luma.gl/core';\nconst LocalDevice = Device;\nexport {LocalDevice};",
      exportedAlias: "import {Device} from '@luma.gl/core';\nexport const LocalDevice = Device;",
      aliasOfAlias:
        "import {Device} from '@luma.gl/core';\nconst First = Device;\nconst Second = First;\nexport default Second;",
      namespaceMember:
        "import * as core from '@luma.gl/core';\nexport const LocalDevice = core.Device;",
      namespace: "import * as core from '@luma.gl/core';\nexport {core};",
      direct: "export {Device} from '@luma.gl/core';"
    };
    for (const [name, source] of Object.entries(violations)) {
      expect(findLumaReExports(source, file), name).toHaveLength(1);
    }
    const permitted: Record<string, string> = {
      typeAlias: "import type {Device} from '@luma.gl/core';\nexport type FixtureDevice = Device;",
      use: "import {Device} from '@luma.gl/core';\nexport function getDevice(device: Device) { return device; }",
      domainConstant:
        "import {GPU_FFT2D_MAX_DIMENSION} from '@luma.gl/graph/gpu-core';\nexport const MAXIMUM_SPECTRAL_DIMENSION = GPU_FFT2D_MAX_DIMENSION;",
      localExport: 'const value = 1;\nexport {value};\nexport default value;',
      otherPackage: "import {Table} from 'apache-arrow';\nexport {Table};"
    };
    for (const [name, source] of Object.entries(permitted)) {
      expect(findLumaReExports(source, file), name).toEqual([]);
    }
  });
  it('rejects a loose source file while permitting only the root index barrel', () => {
    const directory = mkdtempSync(join(tmpdir(), 'upstream-first-layout-'));
    try {
      mkdirSync(join(directory, 'modules/analysis/src'), {recursive: true});
      symlinkSync(join(REPOSITORY_ROOT, 'node_modules'), join(directory, 'node_modules'), 'dir');
      mkdirSync(join(directory, 'scripts'));
      writeFileSync(join(directory, INTERNAL_BASELINE), '{}');
      writeFileSync(join(directory, 'modules/analysis/src/index.ts'), 'export {};');
      writeFileSync(join(directory, 'modules/analysis/src/loose.ts'), 'export const value = 1;');
      const result = spawnSync(process.execPath, [join(REPOSITORY_ROOT, GUARD_SCRIPT)], {
        cwd: directory,
        encoding: 'utf8'
      });
      expect(result.status, result.stdout + result.stderr).toBe(1);
      expect(result.stdout).toContain('modules/analysis/src/loose.ts');
    } finally {
      rmSync(directory, {recursive: true, force: true});
    }
  });
  beforeAll(() => {
    fixtureDirectory = mkdtempSync(join(tmpdir(), 'upstream-first-guard-'));
  });

  afterAll(() => {
    rmSync(fixtureDirectory, {recursive: true, force: true});
  });

  it.each(GUARD_INVENTORIES)(
    'reports no violations for public entry points with %s',
    (_, runFixture) => {
      const run = runFixture('public-imports.ts', PUBLIC_FIXTURE);
      expect(run.output.replace(TAGGED_IMPORT_TOTALS, '')).toBe('upstream-first: no violations\n');
      expect(run.exitCode).toBe(0);
    },
    GUARD_TIMEOUT_MILLISECONDS
  );

  it.each(GUARD_INVENTORIES)(
    'rejects every _internal specifier, including the explicit exports key, with %s',
    (_, runFixture) => {
      const run = runFixture('internal-imports.ts', VIOLATING_FIXTURE);
      const fixturePath = join(fixtureDirectory, 'internal-imports.ts');
      const lines = run.output.replace(TAGGED_IMPORT_TOTALS, '').trimEnd().split('\n');
      expect(run.exitCode).toBe(1);
      for (const specifier of [
        VIOLATING_SPECIFIERS.explicitInternalExportsKey,
        VIOLATING_SPECIFIERS.wildcardInternalExportsKey,
        VIOLATING_SPECIFIERS.typeOnlyInternal,
        VIOLATING_SPECIFIERS.dynamicInternal,
        VIOLATING_SPECIFIERS.internalOfUncheckedPackage
      ]) {
        expect(lines).toContain(`${fixturePath}: luma.gl internal import '${specifier}'`);
      }
      expect(lines).toContain(
        `${fixturePath}: non-public luma.gl import '${VIOLATING_SPECIFIERS.deepDistributionPath}'`
      );
      expect(lines).toContain(`${fixturePath}: re-export from luma.gl '@luma.gl/graph/gpu-core'`);
      // Six imports and one re-export, and nothing from the repository tree itself.
      expect(lines.at(-1)).toBe('7 upstream-first violations');
      expect(lines).toHaveLength(8);
    },
    GUARD_TIMEOUT_MILLISECONDS
  );
});
