// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Run from the repository root with Node 22. Resolve types at their source because the
// inventory's display strings can be truncated or refer to aliases. Use --check to verify
// both generated artifacts without writing either of them.
import {readFileSync, writeFileSync} from 'node:fs';
import ts from 'typescript';

const inventoryPath = 'website/src/catalog/generated/inventory.json';
const inventoryText = readFileSync(inventoryPath, 'utf8');
const inventory = JSON.parse(inventoryText);
const check = process.argv.includes('--check');
if (check) {
  const {extractInventory} = await import('../website/scripts/extract-inventory.ts');
  const currentInventory = await extractInventory();
  if (inventoryText !== JSON.stringify(currentInventory, null, 2) + '\n') {
    throw new Error('Refresh the website inventory before checking contributor chart fields');
  }
}
const config = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
const {options} = ts.parseJsonConfigFileContent(config.config, ts.sys, process.cwd());
const contributors = inventory.symbols.filter(symbol => symbol.ontology);
const packages = new Map(
  contributors.map(({importPath}) => [importPath, options.paths[importPath][0]])
);
const program = ts.createProgram([...packages.values()], options);
const checker = program.getTypeChecker();
const exportsByPackage = new Map();
for (const [name, path] of packages) {
  const source = program.getSourceFile(path);
  const exports = checker.getExportsOfModule(checker.getSymbolAtLocation(source));
  exportsByPackage.set(name, new Map(exports.map(symbol => [symbol.name, symbol])));
}

// Results bound directly on props, including one output set per scenario or frame.
const additionalPorts = {
  GPUTransferMask: ['target'],
  GPUPointBuffer: ['offsets'],
  GPUEnsembleCMAESBatch: ['scores'],
  GPULinkClosureCriticality: ['candidates.output', 'summary'],
  GPUNetworkAccessibility: [
    'cumulative',
    'gravity',
    'catchment.output',
    'catchment.ratios',
    'status'
  ],
  GPUNetworkAnalyticsColumns: ['degree', 'inDegree', 'components.output', 'components.status'],
  GPURasterTexture: ['features', 'pairCount'],
  GPURasterFireSpreadEnsemble: ['worlds.output', 'summary'],
  GPURasterStreamingAccumulator: ['state'],
  GPURasterStandardizedIndexCalibration: ['state', 'fit'],
  GPURasterClimateRunAccumulator: ['state'],
  GPUSpatialInterferenceSensitivity: ['configurations.output'],
  GPUVolumeSplatFitSequence: ['frames.output']
};

function members(type) {
  const resolved = checker.getNonNullableType(checker.getBaseConstraintOfType(type) ?? type);
  return resolved.isUnion() ? resolved.types : [resolved];
}

function collectFields(contributor) {
  const symbol = exportsByPackage.get(contributor.importPath).get(contributor.symbol);
  const target = symbol.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol;
  const location = target.valueDeclaration;
  const readType = property => checker.getTypeOfSymbolAtLocation(property, location);
  const fields = new Set();
  function visit(type, path, ancestors = new Set(), fallback = '') {
    for (const member of members(type)) {
      if (ancestors.has(member)) continue;
      if (member.getCallSignatures().length) {
        if (path === 'writeTile') {
          for (const signature of member.getCallSignatures()) {
            for (const parameter of signature.getParameters())
              visit(
                readType(parameter),
                path + '.' + parameter.name,
                new Set(ancestors).add(member)
              );
          }
        }
        continue;
      }
      const name = member.symbol?.name ?? '';
      if (
        member.flags & (ts.TypeFlags.NumberLike | ts.TypeFlags.BigIntLike) ||
        /^(?:GPU)?(?:GraphDataView|GraphTextureView|Buffer|StatusScalar)$/.test(name) ||
        /^(?:Float|Int|Uint)\d+Array$/.test(name) ||
        (member.getProperty('format') && member.getProperty('buffer'))
      ) {
        if (path || fallback) fields.add(path || fallback);
        continue;
      }
      if (checker.isArrayLikeType(member)) {
        const element = member.getNumberIndexType();
        if (element) visit(element, path, new Set(ancestors).add(member), fallback);
        continue;
      }
      if (member.isClass() || !(member.flags & ts.TypeFlags.Object || member.isIntersection()))
        continue;
      const parents = new Set(ancestors).add(member);
      for (const property of member.getProperties()) {
        if (
          property.declarations?.every(declaration =>
            declaration.getSourceFile().fileName.includes('node_modules')
          )
        )
          continue;
        if (property.name === 'provenance' && !readType(property).getProperty('buffer')) continue;
        if (
          ['contributors', 'spatialContext', 'context', 'device', 'graph'].includes(property.name)
        )
          continue;
        visit(readType(property), path ? path + '.' + property.name : property.name, parents);
      }
    }
  }
  function visitPort(type, parts, path) {
    if (!parts.length) {
      visit(type, path);
      return;
    }
    for (const member of members(type)) {
      const row = checker.isArrayLikeType(member) ? member.getNumberIndexType() : member;
      const property = row?.getProperty(parts[0]);
      if (property) visitPort(readType(property), parts.slice(1), path);
    }
  }
  const type = readType(target);
  for (const signature of [
    ...type.getConstructSignatures(),
    ...type.getCallSignatures(),
    ...(type.getProperty('create') ? readType(type.getProperty('create')).getCallSignatures() : [])
  ]) {
    if (contributor.kind !== 'class') {
      visit(checker.getAwaitedType(signature.getReturnType()), '', new Set(), 'result');
      if (fields.size) continue;
    }
    for (const parameter of signature.getParameters()) {
      for (const props of members(readType(parameter))) {
        for (const port of additionalPorts[contributor.symbol] ?? [])
          visitPort(props, port.split('.'), port);
        for (const property of props.getProperties()) {
          if (!/^outputs?(?:$|[A-Z])/.test(property.name)) continue;
          const output = readType(property);
          visit(
            output,
            /^outputs?$/.test(property.name) ? '' : property.name,
            new Set(),
            property.name
          );
        }
      }
    }
  }
  // Some helpers expose decoded results through instance methods instead of output ports.
  const method = {
    TwinExperiment: 'run',
    FiniteDifferenceGradientCheck: 'run',
    AdjointDotProductCheck: 'run',
    GPURegionStatisticsReadback: 'read'
  }[contributor.symbol];
  if (method) {
    const instance = type.getConstructSignatures()[0].getReturnType();
    for (const signature of readType(instance.getProperty(method)).getCallSignatures())
      visit(checker.getAwaitedType(signature.getReturnType()), '');
  }
  if (contributor.symbol === 'GPURasterExportTiles') {
    const tile = exportsByPackage.get(contributor.importPath).get('GPURasterExportTile');
    visit(checker.getDeclaredTypeOfSymbol(tile), '');
  }
  // CPU operations can name result columns with string keys instead of graph views.
  if (contributor.symbol.startsWith('CPU')) {
    for (const field of contributor.outputs) fields.add(field.name);
  }
  return [...fields].sort();
}

const result = {};
for (const contributor of contributors) {
  result[contributor.importPath] ??= {};
  const group = result[contributor.importPath];
  group[contributor.symbol] = collectFields(contributor);
}
const path = 'modules/react/src/charts/contributor-fields.json';
// Keep each contributor on its own line so changes stay local.
const groups = Object.entries(result).map(([name, entries]) => {
  const rows = Object.entries(entries).map(
    ([key, fields]) => '    ' + JSON.stringify(key) + ': ' + JSON.stringify(fields)
  );
  return '  ' + JSON.stringify(name) + ': {\n' + rows.join(',\n') + '\n  }';
});
const json = '{\n' + groups.join(',\n') + '\n}\n';
if (check) {
  if (readFileSync(path, 'utf8') !== json) throw new Error('Refresh contributor chart fields');
} else writeFileSync(path, json);
