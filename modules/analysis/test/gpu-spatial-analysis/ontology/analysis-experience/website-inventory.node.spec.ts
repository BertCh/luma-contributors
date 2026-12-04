// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readFileSync} from 'node:fs';
import {dirname, relative, resolve, sep} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import ts from 'typescript';
import {expect, expectTypeOf, it} from 'vitest';
import {
  selectInventoryContract,
  getInventoryOutputIssues
} from '../../../../../../website/scripts/inventory-contracts';
import {
  extractInventory,
  getOperationFormKind,
  resolveOutputs,
  type InventoryContract
} from '../../../../../../website/scripts/extract-inventory';
import {getGPUAnalysisOperatorCatalog} from '../../../../src/gpu-spatial-analysis/ontology/index';
import {
  getCatalogDataTypes,
  getCatalogOperationFormRows,
  getCatalogOperationForms,
  type CatalogOperationForms
} from '../../../../../../website/src/catalog/analysis-metadata';
import {entries} from '../../../../../../website/src/catalog/entries/geometry-construction-overlay';
import inventory from '../../../../../../website/src/catalog/generated/inventory.json';
import {entries as joinEntries} from '../../../../../../website/src/catalog/entries/cells-index-join';
import {entries as networkEntries} from '../../../../../../website/src/catalog/entries/network-routing-access';
import {entries as pointCloudEntries} from '../../../../../../website/src/catalog/entries/dataframe-pointcloud-records';
import {entries as spectralEntries} from '../../../../../../website/src/catalog/entries/raster-bands-indices';
import {entries as rasterEntries} from '../../../../../../website/src/catalog/entries/raster-embeddings-flow';
import {entries as splatEntries} from '../../../../../../website/src/catalog/entries/splat-analysis';
import {entries as statisticsEntries} from '../../../../../../website/src/catalog/entries/spatial-statistics';
import {createVirtualProgram, REPOSITORY_ROOT} from '../../../analysis-core/doc-program';

it('validates the committed mode-omitted visibility example against the reference overload', () => {
  const entry = entries.find(entry => entry.id === 'visibility-graph-recipe')!;
  const symbol = inventory.symbols.find(
    symbol => symbol.symbol === entry.symbol && symbol.importPath === entry.importPath
  )!;
  const contract = selectInventoryContract(symbol, entry.symbol, entry.example);
  expect(contract.props.find(prop => prop.name === 'mode')?.optional).toBe(true);
  expect(contract.propsType).toBe('GPUVisibilityGraphProps');
  expect(
    getInventoryOutputIssues(
      contract,
      entry.outputs.map(output => output.name)
    )
  ).toMatchObject({unknown: [], missing: []});
});

it('checks explicit CSR calls against CSR-only required return fields', () => {
  const symbol = inventory.symbols.find(
    symbol =>
      symbol.symbol === 'addVisibilityGraphRecipe' &&
      symbol.importPath.endsWith('/gpu-spatial-analysis')
  )!;
  const contract = selectInventoryContract(
    symbol,
    symbol.symbol,
    "addVisibilityGraphRecipe(graph, {mode: 'csr', positions, segments, maximumDistance: 1, edgeCapacity: 8})"
  );
  expect(contract.props.find(prop => prop.name === 'mode')?.optional).toBe(false);
  expect(getInventoryOutputIssues(contract, ['outputs', 'status', 'provenance']).missing).toEqual([
    'topology',
    'estimatedCommandNodeCount'
  ]);
  expect(
    getInventoryOutputIssues(contract, [
      'outputs',
      'status',
      'provenance',
      'topology',
      'estimatedCommandNodeCount'
    ]).missing
  ).toEqual([]);
  expect(() =>
    selectInventoryContract(
      symbol,
      symbol.symbol,
      "addVisibilityGraphRecipe(graph, {mode: 'csr', positions, segments, edgeCapacity: 8})"
    )
  ).toThrow(/no unique overload/);
  expect(() =>
    selectInventoryContract(
      symbol,
      symbol.symbol,
      "addVisibilityGraphRecipe(graph, {mode: 'unknown'})"
    )
  ).toThrow(/no unique overload/);
  expect(() =>
    selectInventoryContract(
      symbol,
      symbol.symbol,
      'addVisibilityGraphRecipe(graph, {mode: selectedMode})'
    )
  ).toThrow(/string literal/);
  expect(() =>
    selectInventoryContract(symbol, symbol.symbol, 'addVisibilityGraphRecipe(graph, {...options})')
  ).toThrow(/without spreads/);
});

it('reports a missing qualified visibility descriptor while both declarations remain public', async () => {
  const operators = getGPUAnalysisOperatorCatalog().filter(
    operator =>
      !(
        operator.exportName === 'addVisibilityGraphRecipe' &&
        operator.package.endsWith('/gpu-network')
      )
  );
  await expect(extractInventory(operators)).rejects.toThrow(
    '@luma-contributors/analysis/gpu-network:addVisibilityGraphRecipe'
  );
}, 60000);

it('selects overloaded defaults by their required options when mode alone is ambiguous', () => {
  const entry = entries.find(entry => entry.id === 'building-tessellation-recipe')!;
  const symbol = inventory.symbols.find(
    symbol => symbol.symbol === entry.symbol && symbol.importPath === entry.importPath
  )!;
  expect(symbol.overloads).toHaveLength(4);
  const contract = selectInventoryContract(symbol, entry.symbol, entry.example);
  expect(contract.props.some(prop => prop.name === 'capacity')).toBe(true);
  expect(contract.props.some(prop => prop.name === 'candidateRadius')).toBe(false);
  expect(
    getInventoryOutputIssues(
      contract,
      entry.outputs.map(output => output.name)
    )
  ).toMatchObject({unknown: [], missing: []});

  const sharedOptions =
    'segments, segmentBuildingIds, buildingCount, enclosure, sampleSpacing, sampleCapacity, vertexTolerance';
  const local = selectInventoryContract(
    symbol,
    entry.symbol,
    `addBuildingTessellationRecipe(graph, {${sharedOptions}, candidateRadius: 10})`
  );
  expect(local.propsType).toBe('GPUBuildingTessellationLocalProps');
  expect(local.outputs.map(output => output.name)).toContain('estimatedCommandNodeCount');

  // The explicit reference signature admits candidateRadius and still uses the overlay route.
  const reference = selectInventoryContract(
    symbol,
    entry.symbol,
    `addBuildingTessellationRecipe(graph, {${sharedOptions}, mode: 'reference', capacity, candidateRadius: 10})`
  );
  expect(reference.props.find(prop => prop.name === 'mode')?.optional).toBe(false);
  expect(reference.outputs.map(output => output.name)).not.toContain('estimatedCommandNodeCount');

  expect(() =>
    selectInventoryContract(
      symbol,
      entry.symbol,
      `addBuildingTessellationRecipe(graph, {${sharedOptions}})`
    )
  ).toThrow(/no unique overload/);
});

it('keeps neighborStatus visible within the nearest-weights short-card limits', () => {
  const entry = joinEntries.find(entry => entry.id === 'nearest-feature-weights')!;
  expect(entry.params.length).toBeLessThanOrEqual(8);
  const status = entry.params.find(parameter => parameter.name === 'neighborStatus');
  expect(status).toBeDefined();
  expect(status!.description.length).toBeLessThanOrEqual(80);
  expect(status!.description).toContain('output.status.candidateOverflow');
});

it.each([
  'GPUDatumGridTransform',
  'GPUPointBuffer',
  'makePointCloudLocalPositions'
])('keeps %s inventory directory aligned with its relocated source', name => {
  const record = inventory.symbols.find(symbol => symbol.symbol === name)!;
  expect(record).toBeDefined();
  expect(existsSync(resolve(record.sourceFile)), record.sourceFile).toBe(true);
  const directory = relative('modules/analysis/src', dirname(record.sourceFile))
    .split(sep)
    .slice(0, 2)
    .join('/');
  expect(record.directory).toBe(directory);
});

it('documents the vertex count and dedicated reference for alternative routes', () => {
  const entry = networkEntries.find(entry => entry.id === 'alternative-routes')!;
  expect(entry.outputs.find(output => output.name === 'lengths')?.description).toMatch(
    /vertex count.*zero for missing routes/i
  );
  expect(entry.reference).toBe('api/gpu-network/alternative-routes');
});

it.each([
  entries.find(entry => entry.id === 'line-split')!,
  networkEntries.find(entry => entry.id === 'network-cost-matrix')!,
  spectralEntries.find(entry => entry.id === 'make-raster-band')!,
  ...['splat-clustering', 'splat-depth', 'splat-density', 'splat-to-mesh', 'splat-tsdf-fusion'].map(
    id => splatEntries.find(entry => entry.id === id)!
  )
])('keeps the $id card within the catalog copy limits', entry => {
  for (const item of [...entry.params, ...entry.outputs])
    expect(item.description.length, item.name).toBeLessThanOrEqual(80);
  const explanation = entry.explanation
    .replace(/`[^`]*`/g, 'code')
    .replace(/\b(e\.g|i\.e|vs|etc)\./gi, '$1')
    .replace(/\d\.\d/g, '0');
  expect(explanation.match(/[.!?](\s|$)/g)?.length ?? 1).toBeLessThanOrEqual(3);
});

it('pairs the noded cost matrix example with its separate source build certificate', () => {
  const entry = networkEntries.find(entry => entry.id === 'network-cost-matrix')!;
  expect(entry.outputs).toEqual(
    expect.arrayContaining([
      expect.objectContaining({
        name: 'status.converged',
        description: expect.stringContaining('routing search converged')
      }),
      expect.objectContaining({
        name: 'status.sourceComplete',
        description: expect.stringContaining('source network build')
      })
    ])
  );
  expect(entry.example).toContain('nodedTopology: noding.outputTopology');
  expect(entry.example).toContain('output: {costs, status: {converged, sourceComplete}}');
});

it('passes through the producer-owned radius in the splat density example', () => {
  const entry = splatEntries.find(entry => entry.id === 'splat-density')!;
  expect(entry.example).toContain(
    'new GPUSplatDensity({scene, neighbors: neighborhood.outputNeighbors, output})'
  );
  expect(entry.params.find(parameter => parameter.name === 'radius')?.description).toContain(
    'external lists without parameters'
  );
  expect(entry.explanation).toContain('takes precedence over density settings on replay');
});

it('names the public status field type on the splat depth card', () => {
  const entry = splatEntries.find(entry => entry.id === 'splat-depth')!;
  expect(entry.outputs.find(output => output.name === 'status')?.type).toBe(
    "GPUSplatDepthOutput['status']"
  );
});

it.each([
  'normalized-difference-water-index',
  'normalized-burn-ratio'
])('documents the unclamped default for %s', id => {
  const entry = spectralEntries.find(entry => entry.id === id)!;
  expect(entry.outputs.find(output => output.name === 'output')?.description).toContain(
    'unclamped by default'
  );
});

it('includes the interpolation modes in the point-cloud height summary', () => {
  const entry = pointCloudEntries.find(entry => entry.id === 'pointcloud-height')!;
  expect(entry.summary).toMatch(/signed height.*cell, bilinear or inverse-distance/i);
});

it('describes the optional resident thresholds on the point-cloud ground card', () => {
  const entry = pointCloudEntries.find(entry => entry.id === 'pointcloud-ground')!;
  expect(entry.explanation).toContain(
    'A resident parameters view supplies one threshold per radius.'
  );
  for (const name of ['initialThreshold', 'slope', 'maximumThreshold']) {
    expect(entry.params.find(parameter => parameter.name === name)).toMatchObject({
      required: false,
      description: expect.stringContaining('required without parameters')
    });
  }
});

it('describes voxel and triangle mesh ports without assigning website data types', () => {
  const entry = splatEntries.find(entry => entry.id === 'splat-to-mesh')!;
  const dataTypes = {input: [], output: []};
  expect(entry.dataTypes).toEqual(dataTypes);
  expect(getCatalogDataTypes(entry)).toEqual(dataTypes);
  expect(entry.explanation).toContain('no data-type filters for voxel grids or triangle meshes');
});

it('makes the function page data breadcrumb and its separator conditional', () => {
  const path = 'website/src/components/catalog/function-page.tsx';
  const source = ts.createSourceFile(
    path,
    readFileSync(path, 'utf8'),
    ts.ScriptTarget.Latest,
    true
  );
  const page = source.statements
    .filter(ts.isFunctionDeclaration)
    .find(statement => statement.name?.text === 'FunctionPage')!;
  const primaryDataType = page
    .body!.statements.filter(ts.isVariableStatement)
    .flatMap(statement => [...statement.declarationList.declarations])
    .find(declaration => declaration.name.getText() === 'primaryDataType')!;
  expect(primaryDataType.initializer?.getText()).not.toMatch(/\?\?\s*['"]table['"]$/);

  const breadcrumbGuards: ts.ConditionalExpression[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isConditionalExpression(node) && node.condition.getText() === 'primaryDataType') {
      breadcrumbGuards.push(node);
    }
    ts.forEachChild(node, visit);
  };
  visit(page);
  expect(breadcrumbGuards).toHaveLength(1);
  const [guard] = breadcrumbGuards;
  expect(guard.whenTrue.getText()).toContain('to="/explore/data/$id"');
  expect(guard.whenTrue.getText()).toContain('className="crumb-separator"');
  expect(guard.whenFalse.kind).toBe(ts.SyntaxKind.NullKeyword);
});

it('certifies an empty result only when a void signature has no output destinations', () => {
  const fixtureName = 'inventory-output-fixtures.ts';
  const source = ts.createSourceFile(
    fixtureName,
    `
      declare function noOutputs(options: {name: string}): void;
      declare function opaqueOutputProp(options: {output: number}): undefined;
      declare function directOutputParameter(output: {status: number}): void;
      declare function outputInLaterProps(input: number, options: {outputs: {status: number}}): void;
    `,
    ts.ScriptTarget.Latest,
    true
  );
  const options = {noLib: true, strict: true, types: []};
  const host = ts.createCompilerHost(options);
  host.getSourceFile = fileName => (fileName === fixtureName ? source : undefined);
  const checker = ts.createProgram([fixtureName], options, host).getTypeChecker();
  const contracts = new Map(
    source.statements.filter(ts.isFunctionDeclaration).map(declaration => {
      const signature = checker.getSignatureFromDeclaration(declaration)!;
      return [
        declaration.name!.text,
        resolveOutputs(checker, false, undefined, signature, declaration)
      ];
    })
  );
  expect(contracts.get('noOutputs')).toEqual({outputs: [], outputsExtracted: true});
  expect(contracts.get('opaqueOutputProp')).toEqual({outputs: [], outputsExtracted: false});
  expect(contracts.get('directOutputParameter')).toEqual({outputs: [], outputsExtracted: false});
  expect(contracts.get('outputInLaterProps')).toMatchObject({
    outputs: [{name: 'status', optional: false}],
    outputsExtracted: true
  });
});

it('classifies graph classes and factory return types through aliased and indirect bases', () => {
  const fixtureName = 'renamed-form.ts';
  const source = ts.createSourceFile(
    fixtureName,
    `
      namespace PublicGraph {
        export class GPUCPUOperation {}
      }
      class GPUContributorOperation {}
      const CoreOperation = GPUContributorOperation;
      abstract class Intermediate extends CoreOperation {}
      export class RenamedGraphForm extends Intermediate {}
      export class RenamedTwin extends PublicGraph.GPUCPUOperation {}
      namespace Other {
        export class GPUContributorOperation {}
      }
      export class GPUUnrelatedOperation extends Other.GPUContributorOperation {}
      type GraphForm = RenamedGraphForm;
      export function makeGraphForm(): GraphForm { return new RenamedGraphForm(); }
      export function makeCpuForm() { return new RenamedTwin(); }
      export function createGPUUnrelatedOperation() { return new GPUUnrelatedOperation(); }
    `,
    ts.ScriptTarget.Latest,
    true
  );
  const options = {noLib: true, types: []};
  const host = ts.createCompilerHost(options);
  host.getSourceFile = fileName => (fileName === fixtureName ? source : undefined);
  const checker = ts.createProgram([fixtureName], options, host).getTypeChecker();
  const declarations = source.statements.filter(ts.isClassDeclaration);
  const gpuBase = declarations.find(
    declaration => declaration.name?.text === 'GPUContributorOperation'
  )!;
  const cpuNamespace = source.statements.find(ts.isModuleDeclaration)!;
  const cpuBase = (cpuNamespace.body as ts.ModuleBlock).statements.find(ts.isClassDeclaration)!;
  const bases = new Map([
    [checker.getSymbolAtLocation(gpuBase.name!)!, 'gpu'],
    [checker.getSymbolAtLocation(cpuBase.name!)!, 'cpu']
  ] as const);
  const classify = (name: string) =>
    getOperationFormKind(
      checker,
      source.statements
        .filter(
          declaration => ts.isClassDeclaration(declaration) || ts.isFunctionDeclaration(declaration)
        )
        .find(declaration => declaration.name?.text === name)!,
      bases
    );
  expect(classify('RenamedGraphForm')).toBe('gpu');
  expect(classify('RenamedTwin')).toBe('cpu');
  expect(classify('GPUUnrelatedOperation')).toBeUndefined();
  expect(classify('makeGraphForm')).toBe('gpu');
  expect(classify('makeCpuForm')).toBe('cpu');
  expect(classify('createGPUUnrelatedOperation')).toBeUndefined();
});

it('includes the inventory extractor in the website TypeScript project', () => {
  const configuration = resolve('website/tsconfig.json');
  const {config} = ts.readConfigFile(configuration, ts.sys.readFile);
  const project = ts.parseJsonConfigFileContent(config, ts.sys, dirname(configuration));
  expect(project.fileNames).toContain(resolve('website/scripts/extract-inventory.ts'));
});

it('describes qualified inventory graph forms in website maintenance', () => {
  const readme = readFileSync('website/README.md', 'utf8');
  const maintenance = readme.split('## Maintenance\n')[1]?.replace(/\s+/g, ' ');
  expect(maintenance).toContain('graph classes to their operator by qualified export identity');
  expect(maintenance).toContain(
    'follows class inheritance through the public GPU and CPU operation bases'
  );
  expect(maintenance).toContain('has `cpuTwin` and includes `graphOperation`');
  expect(maintenance).toContain('The website TypeScript project includes the extractor.');
});

it('returns no catalog operation forms for the computation record factory', () => {
  const entry = pointCloudEntries.find(entry => entry.symbol === 'createGPUComputationRecord')!;
  const forms = getCatalogOperationForms(entry);
  expect(forms).toBeUndefined();
  expectTypeOf(forms).toEqualTypeOf<CatalogOperationForms | undefined>();
});

it('provides the function page with the OPTICS imports and no rows for nearest-feature join', () => {
  const optics = statisticsEntries.find(entry => entry.id === 'optics-clustering')!;
  const nearestFeatureJoin = joinEntries.find(entry => entry.id === 'nearest-feature-join')!;
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis';
  expect(getCatalogOperationFormRows(optics)).toEqual([
    {
      description: 'Also available as a graph operation.',
      code: `import {GPUOPTICSOperation} from '${packageName}';`
    },
    {
      description: 'CPU twin and standalone computation.',
      code: [
        `import {CPUOPTICSOperation} from '${packageName}';`,
        `import {computeOPTICSOnCPU} from '${packageName}';`
      ].join('\n')
    }
  ]);
  expect(getCatalogOperationFormRows(nearestFeatureJoin)).toEqual([]);
});

it('keeps committed inventory paths, ports, kinds and references equal to current extraction', async () => {
  const operators = getGPUAnalysisOperatorCatalog().map(operator =>
    operator.package === '@luma-contributors/analysis/gpu-network' &&
    operator.exportName === 'GPUAlternativeRoutes'
      ? {
          ...operator,
          evidence: {...operator.evidence, documentation: 'docs/api/gpu-network/expansion.md'}
        }
      : operator
  );
  const extracted = await extractInventory(operators);
  expect(inventory.entryPoints).toEqual(extracted.entryPoints);
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis';
  const optics = {symbol: 'GPUOPTICS', importPath: packageName};
  const opticsForms = {
    graphOperation: {package: packageName, exportName: 'GPUOPTICSOperation'},
    cpuTwin: {
      operation: {package: packageName, exportName: 'CPUOPTICSOperation'},
      compute: {package: packageName, exportName: 'computeOPTICSOnCPU'}
    }
  };
  expect(extracted.symbols.find(record => record.symbol === optics.symbol)).toMatchObject(
    opticsForms
  );
  expect(getCatalogOperationForms(optics)).toEqual(opticsForms);
  expect(
    extracted.symbols.filter(record =>
      ['GPUOPTICSOperation', 'CPUOPTICSOperation', 'computeOPTICSOnCPU'].includes(record.symbol)
    )
  ).toEqual([]);
  const choropleth = {symbol: 'addPointsInPolygonsChoroplethRecipe', importPath: packageName};
  const choroplethForms = {
    graphOperation: {package: packageName, exportName: 'createPointsInPolygonsChoroplethOperation'},
    cpuTwin: {
      operation: {
        package: packageName,
        exportName: 'createCPUPointsInPolygonsChoroplethOperation'
      },
      compute: {package: packageName, exportName: 'computePointsInPolygonsChoroplethOnCPU'}
    }
  };
  expect(
    extracted.symbols.find(
      record => record.symbol === choropleth.symbol && record.importPath === choropleth.importPath
    )
  ).toMatchObject(choroplethForms);
  expect(getCatalogOperationForms(choropleth)).toEqual(choroplethForms);
  expect(
    extracted.symbols.filter(record =>
      [
        choroplethForms.graphOperation.exportName,
        choroplethForms.cpuTwin.operation.exportName
      ].includes(record.symbol)
    )
  ).toEqual([]);
  expect(extracted.symbols.find(record => record.symbol === 'GPUNearestFeatureJoin')?.cpuTwin).toBe(
    'none'
  );
  const alternativeRoutes = extracted.symbols.find(
    symbol =>
      symbol.importPath === '@luma-contributors/analysis/gpu-network' &&
      symbol.symbol === 'GPUAlternativeRoutes'
  )!;
  expect(alternativeRoutes.docsSlug).toBe('api/gpu-network/alternative-routes');
  expect(alternativeRoutes.outputsExtracted).toBe(true);
  const bandEntry = spectralEntries.find(entry => entry.id === 'make-raster-band')!;
  const band = extracted.symbols.find(
    record => record.symbol === bandEntry.symbol && record.importPath === bandEntry.importPath
  )!;
  expect(band).toBeDefined();
  expect(band.outputsExtracted).toBe(true);
  expect(band.outputs).toMatchObject([
    {name: 'band', type: 'GPURasterBufferBandWithDatum<Format>', optional: false}
  ]);
  expect(bandEntry.outputs.map(output => output.type)).toEqual(
    band.outputs.map(output => output.type)
  );
  expect(
    getInventoryOutputIssues(
      band,
      bandEntry.outputs.map(output => output.name)
    )
  ).toMatchObject({unknown: [], missing: []});
  expect(
    extracted.symbols.find(record => record.symbol === 'addTrajectorySortCheck')
  ).toMatchObject({
    outputs: [{name: 'status', optional: false}],
    outputsExtracted: true
  });
  const depth = extracted.symbols.find(record => record.symbol === 'GPUSplatDepth')!;
  expect(depth.outputsExtracted).toBe(true);
  expect(depth.outputs.map(output => output.name).sort()).toEqual([
    'expected',
    'firstSurface',
    'maximumWeight',
    'median',
    'status'
  ]);
  expect(depth.outputs.filter(output => !output.optional).map(output => output.name)).toEqual([
    'status'
  ]);
  const normals = splatEntries.find(entry => entry.symbol === 'GPUSplatNormals')!;
  expect(normals.example).toContain('depthRaster: depth.port.expected,');
  for (const symbol of ['GPUPointBuffer', 'GPURasterNBR', 'GPURasterNDWI']) {
    expect(
      extracted.symbols.find(record => record.symbol === symbol),
      symbol
    ).toMatchObject({
      outputs: [],
      outputsExtracted: false
    });
  }
  const project = (
    symbols: readonly {
      symbol: string;
      importPath: string;
      sourceFile: string;
      directory: string;
      props: readonly {name: string; optional: boolean}[];
      outputs: readonly {name: string; optional: boolean}[];
      outputsExtracted?: boolean;
      overloads?: readonly InventoryContract[];
      graphOperation?: unknown;
      cpuTwin?: unknown;
      docsSlug: string | null;
      dataKinds: {input: readonly string[]; output: readonly string[]};
    }[]
  ) =>
    symbols.map(symbol => ({
      identity: `${symbol.importPath}:${symbol.symbol}`,
      sourceFile: symbol.sourceFile,
      directory: symbol.directory,
      props: symbol.props.map(({name, optional}) => ({name, optional})),
      outputs: symbol.outputs.map(({name, optional}) => ({name, optional})),
      outputsExtracted: symbol.outputsExtracted,
      overloads: symbol.overloads,
      graphOperation: symbol.graphOperation,
      cpuTwin: symbol.cpuTwin,
      docsSlug: symbol.docsSlug,
      dataKinds: symbol.dataKinds
    }));
  const committedSymbols = project(inventory.symbols);
  const extractedSymbols = project(extracted.symbols);
  expect
    .soft(committedSymbols.map(({identity}) => identity))
    .toEqual(extractedSymbols.map(({identity}) => identity));
  const extractedByIdentity = new Map(extractedSymbols.map(record => [record.identity, record]));
  const changedSymbols = committedSymbols.flatMap(committed => {
    const current = extractedByIdentity.get(committed.identity);
    if (!current || isDeepStrictEqual(committed, current)) return [];
    const fields = Object.entries(committed)
      .filter(([field, value]) => !isDeepStrictEqual(value, current[field as keyof typeof current]))
      .map(([field]) => field);
    return [{identity: committed.identity, fields}];
  });
  expect.soft(changedSymbols).toEqual([]);
  for (const [symbol, fields, expected] of [
    ['GPURasterEmbeddingNearestPixels', 'outputs', ['pixelRows']],
    ['GPURasterZonalStatistics', 'outputs', ['denseZoneRows']],
    ['GPUNearestFeatureJoin', 'outputs', ['neighborRows']],
    ['GPUNearestFeatureWeights', 'props', ['neighborRows', 'neighborStatus']]
  ] as const) {
    const record = inventory.symbols.find(record => record.symbol === symbol)!;
    expect(
      record[fields].map(field => field.name),
      symbol
    ).toEqual(expect.arrayContaining([...expected]));
  }
  const entry = rasterEntries.find(entry => entry.id === 'raster-embedding-nearest-pixels')!;
  const record = inventory.symbols.find(record => record.symbol === entry.symbol)!;
  expect(
    getInventoryOutputIssues(
      record,
      entry.outputs.map(output => output.name)
    )
  ).toMatchObject({unknown: [], missing: []});
}, 60000);

it('imports lidar calibration to the graph in the catalog example', () => {
  const entry = pointCloudEntries.find(({id}) => id === 'lidar-noise')!;
  expect(entry.example).toContain('calibration.importToGraph(graph)');
  const fixtureName = resolve(REPOSITORY_ROOT, 'lidar-noise-catalog-example.ts');
  const program = createVirtualProgram(
    new Map([
      [
        fixtureName,
        `
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPULidarNoiseModelProps} from '@luma-contributors/analysis/pointcloud-analysis';
type Output = GPULidarNoiseModelProps['output'];
declare const graph: GPUCommandGraph, calibration: GPUParameterBuffer<'uint32'>;
declare const pulseIds: GPULidarNoiseModelProps['pulseIds'];
declare const directions: GPULidarNoiseModelProps['directions'];
declare const cleanRanges: GPULidarNoiseModelProps['ranges'];
declare const sampleAttributes: GPULidarNoiseModelProps['sampleAttributes'];
declare const ids: Output['ids'], positions: Output['positions'], ranges: Output['ranges'];
declare const intensities: Output['intensities'], sourcePulseRows: Output['sourcePulseRows'];
declare const returnNumbers: Output['returnNumbers'], status: Output['status'];
${entry.example}
`
      ]
    ])
  );
  const fixture = program.getSourceFile(fixtureName)!;
  const diagnostics = [
    ...program.getSyntacticDiagnostics(fixture),
    ...program.getSemanticDiagnostics(fixture)
  ];
  expect(
    diagnostics.map(({messageText}) => ts.flattenDiagnosticMessageText(messageText, '\n'))
  ).toEqual([]);
});
