// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Verifies src/catalog/entries/*.ts against the generated inventory and the catalog contract.
//
// Usage (from the website directory, Node 22.6+):
//   node --experimental-strip-types scripts/extract-inventory.ts   # refresh the inventory first
//   node --experimental-strip-types scripts/check-catalog.ts       # check every entry file
//   node --experimental-strip-types scripts/check-catalog.ts local-moran.ts   # only matching files
//
// Errors (exit code 1): duplicate id, a `moreRequired` name that is not a required prop, unknown symbol, wrong importPath or kind, a param name that
// is not a prop of the symbol, unknown facet ids, summary over 120 characters, explanation over
// three sentences, more than eight params, example over 25 lines, unknown related ids, missing
// lens scenario, unknown reference slug, param or output descriptions over 80 characters, and
// preview captions over 80 characters.
// The site inventory also checks scene exports and their sibling parameter registrations.
// Also errors: types containing an ellipsis, types that are just `object` or `unknown`, and more than
// eight outputs. Warnings: omitted required props (`output` is exempt: the Returns section covers it) and documented
// defaults that are not listed.
// Warnings: params that are not in the props but only because the symbol has no resolved props,
// and the coverage report (inventory symbols without an entry, grouped by directory).
// Output checks (when the inventory lists output fields): ERROR for an output that is not a field,
// or a required field that is omitted; WARNING for omitted optional fields when fewer than three
// outputs are listed. Errors are also written to the machine-readable report (REPORT_FILE) grouped
// by entry file.
// Pass --quiet to hide the per-directory coverage listing.

import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import type {CatalogAnalysisMetadata} from '../src/catalog/analysis-metadata';
import type {CatalogEntry} from '../src/catalog/schema';
import type {InventoryContract} from './extract-inventory';
import {listRuns} from './run-verification-inventory.mjs';

const {selectInventoryContract, getInventoryOutputIssues} = (await import(
  new URL('./inventory-contracts.ts', import.meta.url).href
)) as typeof import('./inventory-contracts');

const websiteDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..');
// CATALOG_ENTRIES_DIRECTORY checks entry files that are not part of the site yet (a staging folder).
const entriesDirectory = process.env.CATALOG_ENTRIES_DIRECTORY
  ? resolve(process.env.CATALOG_ENTRIES_DIRECTORY)
  : join(websiteDirectory, 'src/catalog/entries');
const REPORT_FILE = process.env.CATALOG_ENTRIES_DIRECTORY
  ? join(entriesDirectory, 'catalog-report.json')
  : join(websiteDirectory, '.reports/catalog-report.json');
const MINIMUM_OUTPUTS_FOR_QUIET_OPTIONAL = 3;

type InventoryFile = {
  entryPoints: string[];
  docSlugs: string[];
  lensScenarioIds: string[];
  symbols: (CatalogAnalysisMetadata & {
    symbol: string;
    kind: string;
    importPath: string;
    directory: string;
    props: {name: string; optional?: boolean; jsdoc?: string}[];
    outputs?: {name: string; optional: boolean}[];
    overloads?: InventoryContract[];
  })[];
};

type LooseEntry = {[Key in keyof CatalogEntry]?: any};
type Facet = {id: string};
type Taxonomy = {DATA_TYPES: Facet[]; USE_CASES: Facet[]; DOMAINS: Facet[]; QUESTIONS: Facet[]};

async function importTypeScriptFile<T>(file: string): Promise<T> {
  const output = await build({
    entryPoints: [file],
    bundle: true,
    platform: 'node',
    format: 'esm',
    write: false
  });
  return import(
    `data:text/javascript;base64,${Buffer.from(output.outputFiles[0].text).toString('base64')}`
  );
}

function countSentences(text: string): number {
  // Ignore periods inside inline code, numbers and abbreviations such as "e.g.".
  const stripped = text
    .replace(/`[^`]*`/g, 'code')
    .replace(/\b(e\.g|i\.e|vs|etc)\./gi, '$1')
    .replace(/\d\.\d/g, '0');
  return (stripped.match(/[.!?](\s|$)/g) ?? []).length || 1;
}

async function main(): Promise<void> {
  const quiet = process.argv.includes('--quiet');
  const filters = process.argv.slice(2).filter(argument => !argument.startsWith('--'));
  const inventory: InventoryFile = JSON.parse(
    readFileSync(join(websiteDirectory, 'src/catalog/generated/inventory.json'), 'utf8')
  );
  const taxonomy = await importTypeScriptFile<Taxonomy>(
    join(websiteDirectory, 'src/catalog/taxonomy.ts')
  );
  const metadata = await importTypeScriptFile<typeof import('../src/catalog/analysis-metadata')>(
    join(websiteDirectory, 'src/catalog/analysis-metadata.ts')
  );
  const inventoryBySymbol = new Map(
    inventory.symbols.map(symbol => [`${symbol.importPath}:${symbol.symbol}`, symbol])
  );
  const dataTypeIds = new Set(taxonomy.DATA_TYPES.map(facet => facet.id));
  const useCaseIds = new Set(taxonomy.USE_CASES.map(facet => facet.id));
  const domainIds = new Set(taxonomy.DOMAINS.map(facet => facet.id));
  const lensScenarioIds = new Set(inventory.lensScenarioIds);
  const docSlugs = new Set(inventory.docSlugs);

  const files = existsSync(entriesDirectory)
    ? readdirSync(entriesDirectory).filter(
        name =>
          name.endsWith('.ts') &&
          (filters.length === 0 || filters.some(filter => name.includes(filter)))
      )
    : [];

  const errors: string[] = [];
  const errorsByFile: Record<string, string[]> = {};
  const warnings: string[] = [];
  if (!process.env.CATALOG_ENTRIES_DIRECTORY) {
    try {
      await listRuns();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      errors.push(message);
      errorsByFile['src/gpu/runs/entries'] = [message];
    }
  }
  const entries: {file: string; entry: LooseEntry}[] = [];
  for (const file of files) {
    try {
      const loaded = await importTypeScriptFile<{entries?: LooseEntry[]}>(
        join(entriesDirectory, file)
      );
      if (!Array.isArray(loaded.entries))
        errors.push(`${file}: does not export \`entries\` as an array`);
      else for (const entry of loaded.entries) entries.push({file, entry});
    } catch (error) {
      errors.push(
        `${file}: failed to load (${error instanceof Error ? error.message : String(error)})`
      );
    }
  }

  const allIds = new Set<string>();
  const seenIds = new Map<string, string>();
  for (const {file, entry} of entries) {
    if (typeof entry.id === 'string') {
      if (seenIds.has(entry.id))
        errors.push(`${file}: duplicate id "${entry.id}" (also in ${seenIds.get(entry.id)})`);
      seenIds.set(entry.id, file);
      allIds.add(entry.id);
    }
  }
  const coveredSymbols = new Set<string>();

  for (const {file, entry} of entries) {
    const label = `${file}: ${entry.id ?? '(no id)'}`;
    const fail = (message: string) => {
      errors.push(`${label}: ${message}`);
      (errorsByFile[file] ??= []).push(`${entry.id ?? '(no id)'}: ${message}`);
    };
    try {
      Object.assign(
        entry,
        metadata.attachCatalogAnalysisMetadata(
          entry as {symbol: string; importPath?: string; explanation?: string}
        )
      );
    } catch (error) {
      fail(error instanceof Error ? error.message : String(error));
      continue;
    }
    if (typeof entry.id !== 'string' || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(entry.id))
      fail('id must be kebab-case');

    const identity = `${entry.importPath}:${entry.symbol}`;
    let inventorySymbol = inventoryBySymbol.get(identity);
    if (inventorySymbol) {
      try {
        inventorySymbol = selectInventoryContract(
          inventorySymbol,
          entry.symbol,
          entry.example ?? ''
        );
      } catch (error) {
        fail(error instanceof Error ? error.message : String(error));
        continue;
      }
    }
    if (!inventorySymbol) {
      fail(`symbol "${entry.symbol}" is not in the inventory`);
    } else {
      coveredSymbols.add(identity);
      if (entry.importPath !== inventorySymbol.importPath)
        fail(`importPath "${entry.importPath}" should be "${inventorySymbol.importPath}"`);
      if (entry.kind !== inventorySymbol.kind)
        fail(`kind "${entry.kind}" should be "${inventorySymbol.kind}"`);
      const propNames = new Set(inventorySymbol.props.map(prop => prop.name));
      const outputFields = inventorySymbol.outputs ?? [];
      if (outputFields.length > 0 && Array.isArray(entry.outputs)) {
        const issues = getInventoryOutputIssues(
          inventorySymbol,
          entry.outputs.map((output: {name: string}) => output.name)
        );
        for (const name of issues.unknown)
          fail(
            `output "${name}" is not a field of ${entry.symbol} outputs (fields: ${outputFields.map(field => field.name).join(', ')})`
          );
        for (const name of issues.missing) fail(`required output "${name}" is not listed`);
        if (issues.listedCount < MINIMUM_OUTPUTS_FOR_QUIET_OPTIONAL)
          for (const name of issues.optional)
            warnings.push(`${label}: optional output "${name}" is not listed`);
      }
      const listedParams = new Set((entry.params ?? []).map((param: {name: string}) => param.name));
      // `moreRequired` names required props that the eight-row cap left out of `params`.
      for (const name of (entry.moreRequired ?? []) as string[]) {
        const prop = inventorySymbol.props.find(candidate => candidate.name === name);
        if (!prop) fail(`moreRequired "${name}" is not a prop of ${entry.symbol}`);
        else if (prop.optional !== false) fail(`moreRequired "${name}" is not a required prop`);
        listedParams.add(name);
      }
      if (entry.id === 'reaction-diffusion' && !listedParams.has('output'))
        fail('required prop "output" is not listed');
      const omittedRequired = inventorySymbol.props
        .filter(
          prop => prop.optional === false && prop.name !== 'output' && !listedParams.has(prop.name)
        )
        .map(prop => prop.name);
      if (omittedRequired.length > 0)
        warnings.push(`${label}: required props not listed: ${omittedRequired.join(', ')}`);
      for (const param of entry.params ?? []) {
        const documented = inventorySymbol.props.find(prop => prop.name === param.name);
        if (
          documented?.jsdoc &&
          /\bdefaults? (to|is)\b/i.test(documented.jsdoc) &&
          !param.default &&
          !param.required
        ) {
          warnings.push(`${label}: param "${param.name}" has a documented default but lists none`);
        }
        if (propNames.size === 0)
          warnings.push(
            `${label}: param "${param.name}" cannot be checked (symbol has no resolved props)`
          );
        else if (!propNames.has(param.name))
          fail(
            `param "${param.name}" is not a prop of ${entry.symbol} (props: ${[...propNames].join(', ')})`
          );
      }
    }

    const expectedMetadata = metadata.getCatalogAnalysisMetadata(entry.symbol, entry.importPath);
    const inventoryMetadata = inventoryBySymbol.get(identity);
    for (const field of ['questions', 'dataKinds'] as const) {
      if (JSON.stringify(inventoryMetadata?.[field]) !== JSON.stringify(expectedMetadata[field])) {
        fail(`inventory ${field} differs from shared metadata; regenerate inventory`);
      }
    }
    if (!entry.interpretation?.summary || !Array.isArray(entry.interpretation.cautions)) {
      fail('interpretation needs a summary and cautions');
    }
    if (
      !entry.questions?.length ||
      entry.questions.some(
        (question: string) => !taxonomy.QUESTIONS.some(facet => facet.id === question)
      )
    ) {
      fail('questions must come from the shared question taxonomy');
    }
    if (!entry.title) fail('missing title');
    if (typeof entry.summary !== 'string' || entry.summary.length === 0) fail('missing summary');
    else if (entry.summary.length > 120)
      fail(`summary is ${entry.summary.length} characters (max 120)`);
    if (typeof entry.explanation !== 'string' || entry.explanation.length === 0)
      fail('missing explanation');
    else if (countSentences(entry.explanation) > 3)
      fail(`explanation has ${countSentences(entry.explanation)} sentences (max 3)`);

    for (const [key, ids, valid] of [
      ['dataTypes.input', entry.dataTypes?.input, dataTypeIds],
      ['dataTypes.output', entry.dataTypes?.output, dataTypeIds],
      ['useCases', entry.useCases, useCaseIds],
      ['domains', entry.domains, domainIds]
    ] as const) {
      if (!Array.isArray(ids)) fail(`${key} must be an array`);
      else for (const id of ids) if (!valid.has(id)) fail(`${key} has unknown id "${id}"`);
    }
    if (!(entry.useCases?.length >= 1 && entry.useCases.length <= 3))
      fail('useCases must have one to three ids');
    if (!(entry.domains?.length >= 1 && entry.domains.length <= 3))
      fail('domains must have one to three ids');
    // Settings-only helpers and handles can legitimately have no visible website ports.
    const expectedPorts = metadata.getCatalogDataTypes(
      entry as {symbol: string; importPath?: string}
    );
    if (JSON.stringify(entry.dataTypes) !== JSON.stringify(expectedPorts)) {
      fail('dataTypes must be the shared kind projection');
    }

    if ((entry.params?.length ?? 0) > 8) fail(`${entry.params.length} params (max 8)`);
    for (const param of entry.params ?? []) {
      if ((param.description?.length ?? 0) > 80)
        fail(`param "${param.name}" description is over 80 characters`);
      if (!param.description) fail(`param "${param.name}" has no description`);
    }
    if (!Array.isArray(entry.outputs) || entry.outputs.length === 0)
      fail('outputs must list at least one output');
    else if (entry.outputs.length > 8) fail(`${entry.outputs.length} outputs (max 8)`);
    for (const item of [...(entry.params ?? []), ...(entry.outputs ?? [])] as {
      name: string;
      type: string;
    }[]) {
      if (/…|\.\.\./.test(item.type)) fail(`"${item.name}" has a truncated type: ${item.type}`);
      if (/^(object|unknown)$/.test(item.type))
        fail(`"${item.name}" has a vague type "${item.type}"; name the real type or shape`);
    }
    for (const output of entry.outputs ?? []) {
      if ((output.description?.length ?? 0) > 80)
        fail(`output "${output.name}" description is over 80 characters`);
    }
    if (typeof entry.example !== 'string' || entry.example.trim().length === 0)
      fail('missing example');
    else {
      const lineCount = entry.example.replace(/\n+$/, '').split('\n').length;
      if (lineCount > 25) fail(`example is ${lineCount} lines (max 25)`);
      if (!entry.example.includes(entry.symbol)) fail(`example does not use ${entry.symbol}`);
      if (
        entry.id === 'winding-number' &&
        !/compiled\.encode\(\s*encoder\s*,\s*\{parameters:\s*undefined\}\s*\);/.test(entry.example)
      )
        fail('winding-number example must pass replay parameters to encode');
      if (
        entry.id === 'monocular-depth' &&
        (!['GPUCommandGraph', 'GPURasterMonocularDepthImage', 'GPURasterMonocularDepthWeights', 'return {depth, complete};'].every(
          token => entry.example.includes(token)
        ) || /\b(createBuffer|importBuffer)\s*\(/.test(entry.example))
      )
        fail('monocular-depth example must use the caller graph and views and return depth and complete');
      if (
        entry.id === 'point-label-placement' &&
        !/\bparameters\s*:\s*parameterBuffer\.importToGraph\(\s*graph\s*\)/.test(entry.example)
      ) {
        fail('point-label-placement example must import its GPUParameterBuffer into the graph');
      }
    }
    if (!entry.preview?.kind) fail('missing preview.kind');
    if ((entry.preview?.caption?.length ?? 0) > 80) fail('preview caption is over 80 characters');
    for (const relatedId of entry.related ?? []) {
      if (!allIds.has(relatedId) && filters.length === 0)
        fail(`related id "${relatedId}" does not exist`);
      else if (!allIds.has(relatedId))
        warnings.push(`${label}: related id "${relatedId}" not in the filtered files`);
    }
    if (entry.lensScenario) {
      if (
        !lensScenarioIds.has(entry.lensScenario) ||
        !existsSync(join(websiteDirectory, '..', 'docs/lens-records', `${entry.lensScenario}.json`))
      ) {
        fail(`lensScenario "${entry.lensScenario}" does not exist in docs/lens-records`);
      }
    }
    if (entry.reference && !docSlugs.has(entry.reference))
      fail(`reference "${entry.reference}" is not a docs page (see docSlugs in inventory.json)`);
    if (!['stable', 'partial', 'experimental'].includes(entry.maturity))
      fail('maturity must be stable, partial or experimental');
    if (entry.id === 'feature-displacement') {
      const stability = metadata.getCatalogOperatorStability({symbol: entry.symbol, importPath: entry.importPath});
      if (!stability || entry.maturity !== stability) fail('feature-displacement maturity differs from the operator stability');
    }
    if (
      entry.id === 'image-segment-anything' &&
      entry.params.find((parameter: {name: string}) => parameter.name === 'stage')?.type !== "'encode' | 'decode'"
    )
      fail("image-segment-anything stage must have type 'encode' | 'decode'");
  }

  const uncovered = inventory.symbols.filter(
    symbol => !coveredSymbols.has(`${symbol.importPath}:${symbol.symbol}`)
  );
  console.log(
    `entries: ${entries.length} in ${files.length} files; inventory: ${inventory.symbols.length} symbols`
  );
  console.log(
    `coverage: ${inventory.symbols.length - uncovered.length}/${inventory.symbols.length} (${uncovered.length} uncovered)`
  );
  if (!quiet && uncovered.length > 0 && filters.length === 0) {
    const byDirectory = new Map<string, string[]>();
    for (const symbol of uncovered)
      byDirectory.set(symbol.directory, [
        ...(byDirectory.get(symbol.directory) ?? []),
        symbol.symbol
      ]);
    for (const [directory, names] of [...byDirectory].sort(([left], [right]) =>
      left.localeCompare(right)
    )) {
      console.log(`  uncovered ${directory}: ${names.join(', ')}`);
    }
  }
  for (const warning of warnings) console.log(`warning: ${warning}`);
  for (const error of errors) console.log(`error: ${error}`);
  console.log(`${errors.length} errors, ${warnings.length} warnings`);
  mkdirSync(dirname(REPORT_FILE), {recursive: true});
  const counts = Object.fromEntries(
    Object.entries(errorsByFile).map(([file, list]) => [file, list.length])
  );
  writeFileSync(
    REPORT_FILE,
    JSON.stringify(
      {totalErrors: errors.length, totalWarnings: warnings.length, counts, errorsByFile, warnings},
      null,
      2
    )
  );
  process.exitCode = errors.length > 0 ? 1 : 0;
}

await main();
