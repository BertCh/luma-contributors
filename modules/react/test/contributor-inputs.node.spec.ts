// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {queryGPUAnalysisOperators} from '@luma-contributors/analysis';
import {readFileSync} from 'node:fs';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {
  type ContributorContract,
  ContributorInputs,
  ContributorInspector,
  makeContributorDraft
} from '../src/workbench';
import {expect, test} from 'vitest';
import inventory from '../../../website/src/catalog/generated/inventory.json?raw';
import {inspectPipelinePlan} from '../src/planner/plan';
import {
  checkContributorDraft,
  getContributorSignature,
  makeEditableContributorDraft
} from '../src/workbench/draft';

type Entry = ContributorContract & {
  symbol: string;
  importPath: string;
  overloads?: ContributorContract[];
};

const {symbols}: {symbols: Entry[]} = JSON.parse(inventory);
const contracts = new Map(symbols.map(entry => [entry.importPath + ':' + entry.symbol, entry]));

test('every analysis operator and helper renders an inspector and has input contracts', () => {
  const operators = queryGPUAnalysisOperators({includeHelpers: true});
  expect(operators.length).toBeGreaterThan(0);
  const missing = [];
  for (const operator of operators) {
    const identity = operator.package + ':' + operator.exportName;
    const entry = contracts.get(identity);
    if (!entry) {
      missing.push(identity);
      continue;
    }
    const signatures = entry.overloads?.length ? entry.overloads : [entry];
    const markup = renderToStaticMarkup(
      createElement(ContributorInspector, {
        operator,
        onNavigate: () => {},
        presentation: {
          title: operator.exportName,
          inputs: createElement(ContributorInputs, {operator, contracts: signatures})
        }
      })
    );
    expect(markup).toContain(operator.exportName);
    expect(markup).toContain('Download draft');
    expect(markup).toContain('Contributor data flow');
    signatures.forEach((signature, index) => {
      const draft = makeEditableContributorDraft(operator, signatures, index, {});
      const effective = getContributorSignature(operator, signatures, draft)?.contract ?? signature;
      expect(draft.missing).toEqual(
        effective.props.filter(field => !field.optional).map(field => field.name)
      );
      expect(signature.outputs).toBeInstanceOf(Array);
    });
  }
  expect(missing).toEqual([]);
});

test('network drafts separate topology bindings from scalar values and flag incomplete inputs', () => {
  const operator = {
    package: '@luma-contributors/analysis/gpu-network',
    exportName: 'GPUKShortestPaths'
  } as const;
  const contract = contracts.get(operator.package + ':' + operator.exportName)!;
  const draft = makeContributorDraft(operator, contract, 0, {topology: 'streets', routeCount: '4'});
  expect(draft.bindings).toEqual({topology: 'streets'});
  expect(draft.values).toEqual({routeCount: 4});
  expect(draft.missing).toEqual(['sources', 'targets', 'output']);
});

test('raster drafts preserve false, zero and direction choices', () => {
  const operator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUNearshoreWaves'
  } as const;
  const contract = contracts.get(operator.package + ':' + operator.exportName)!;
  const draft = makeContributorDraft(operator, contract, 0, {
    manningAtAllDepths: 'false',
    spongeWidth: '0',
    waveMakerSide: 'west',
    maximumDepth: 'NaN'
  });
  expect(draft.values).toEqual({manningAtAllDepths: false, spongeWidth: 0, waveMakerSide: 'west'});
  expect(draft.missing).toContain('maximumDepth');
});

test('saved scalar and binding edits populate the selected signature and reject invalid choices', () => {
  const operator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUNearshoreWaves'
  } as const;
  const signature = {
    props: [
      {name: 'enabled', type: 'boolean | undefined', optional: false},
      {name: 'amount', type: 'number', optional: false},
      {name: 'side', type: '"west" | "east"', optional: false},
      {name: 'surface', type: 'Raster', optional: false}
    ],
    outputs: []
  };
  const draft = makeContributorDraft(operator, signature, 1, {
    enabled: 'false',
    amount: '0',
    side: 'west',
    surface: 'bay'
  });
  const markup = renderToStaticMarkup(
    createElement(ContributorInputs, {
      operator,
      contracts: [{props: [], outputs: []}, signature],
      draft,
      bindingNames: ['bay', 'coast']
    })
  );
  expect(markup).toContain('4 of 4 required inputs set');
  expect(markup).toContain('value="0"');
  expect(markup).toContain('value="bay"');
  expect(markup).toContain('value="coast"');
  expect(markup).toMatch(/<option[^>]*selected="">false/);
  expect(markup).toMatch(/<option[^>]*selected="">west/);
  expect(markup).toMatch(/Signature<select disabled=""/);
  expect(markup).toMatch(/<select[^>]+disabled=""[^>]*>.*selected="">false/);
  expect(markup).toMatch(/<input[^>]+readonly=""[^>]+value="0"/i);
  expect(markup).toMatch(/<button type="button" disabled="">Reset draft/);
  const invalid = makeContributorDraft(operator, signature, 1, {enabled: 'no', side: 'north'});
  expect(invalid.values).toEqual({});
  expect(invalid.missing).toEqual(['enabled', 'amount', 'side', 'surface']);
});

test('generated literal unions construct exact primitive drafts and reject old literal bindings', () => {
  const operator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPURasterOccupancyFrontiers'
  } as const;
  const contract = contracts.get(operator.package + ':' + operator.exportName)!;
  const draft = makeContributorDraft(operator, contract, 0, {connectivity: '4'});
  expect(draft.values).toEqual({connectivity: 4});
  expect(draft.bindings).toEqual({});
  expect(makeContributorDraft(operator, contract, 0, {connectivity: '7'}).missing).toContain(
    'connectivity'
  );
  expect(
    checkContributorDraft({...draft, values: {}, bindings: {connectivity: '4'}}, [contract]).errors
  ).toContain('connectivity requires 4 | 8.');
});

test('scalar and resource alternatives preserve exact values and explicit bindings', () => {
  const operator = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'GPUKernelDensity'
  } as const;
  const signature = {
    props: [
      {name: 'compute', type: 'false | readonly [number, number]', optional: false},
      {name: 'power', type: '2 | GPUGraphDataView<"float32" | "uint32"> | 1', optional: false},
      {name: 'choice', type: '4 | "4" | "a|b"', optional: false}
    ],
    outputs: []
  };
  const draft = makeContributorDraft(operator, signature, 0, {
    compute: {value: false},
    power: {kind: 'binding', text: ' 2 '},
    choice: {value: 'a|b'}
  });
  expect(draft.values).toEqual({compute: false, choice: 'a|b'});
  expect(draft.bindings).toEqual({power: '2'});
  expect(checkContributorDraft(draft, [signature])).toEqual({errors: [], missing: []});
  const markup = renderToStaticMarkup(
    createElement(ContributorInputs, {operator, contracts: [signature], draft})
  );
  expect(markup).toContain('3 of 3 required inputs set');
  expect(markup).toContain('value="literal:4"');
  expect(markup).toContain('value="literal:&quot;4&quot;"');
  expect(markup).toMatch(/<option value="binding" selected="">Resource binding/);
  expect(markup).toContain('value="2"');
});

test('the merged tessellation draft uses local requirements while preserving its saved overload', () => {
  const operator = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'addBuildingTessellationRecipe'
  } as const;
  const signatures = contracts.get(`${operator.package}:${operator.exportName}`)?.overloads;
  if (!signatures?.[3]) throw new Error('Missing the generated merged tessellation signature.');
  const common = {
    mode: 'local',
    buildingCount: '2',
    sampleSpacing: '1',
    sampleCapacity: '10',
    vertexTolerance: '0.1',
    segments: 'segments',
    segmentBuildingIds: 'ids',
    enclosure: 'outline'
  };
  expect(() => makeContributorDraft(operator, signatures[3], 3, common)).toThrow(
    /Signature 4 is merged\. Pass the complete signature collection/
  );
  expect(() => makeContributorDraft(operator, [signatures[3]], 0, common)).toThrow(
    /Signature 1 is unresolved/
  );
  expect(() => makeContributorDraft(operator, signatures, 3, {...common, mode: ''})).toThrow(
    /Signature 4 is unresolved/
  );
  expect(() => makeContributorDraft(operator, signatures, signatures.length, common)).toThrow(
    /is unavailable/
  );
  const resolved = makeContributorDraft(operator, signatures, 3, {
    ...common,
    capacity: 'ref-capacity'
  });
  const legacy = {...resolved, missing: []};
  expect(checkContributorDraft(legacy, signatures)).toEqual({
    errors: [],
    missing: ['candidateRadius']
  });
  expect(resolved.missing).toEqual(['candidateRadius']);
  expect(resolved.bindings).not.toHaveProperty('capacity');
  expect(makeContributorDraft(operator, signatures[3], 3, common, signatures)).toEqual(resolved);
  const inspection = inspectPipelinePlan(
    {version: 1, stages: [{operator, draft: legacy}]},
    {getContracts: () => signatures}
  );
  expect(inspection.stages[0].missing).toEqual(resolved.missing);
  expect(inspection.stages[0].draft?.overload).toBe(resolved.overload);

  function renderDraft(draft: ReturnType<typeof makeContributorDraft>) {
    return renderToStaticMarkup(
      createElement(ContributorInputs, {operator, contracts: signatures!, draft})
    );
  }
  const markup = renderDraft(legacy);
  expect(markup).toMatch(/candidateRadius<span> \*<\/span><\/label>/);
  expect(markup).toContain('7 of 8 required inputs set');
  expect(markup).toMatch(/<option value="local" selected="">local/);
  expect(markup).toMatch(/<option value="reference">reference/);
  const payload = markup.match(/href="data:application\/json;charset=utf-8,([^"]+)"/)?.[1];
  if (!payload) throw new Error('Missing draft download.');
  expect(JSON.parse(decodeURIComponent(payload))).toEqual(resolved);

  const complete = makeContributorDraft(operator, signatures, 3, {...common, candidateRadius: '5'});
  expect(renderDraft(complete)).toContain('8 of 8 required inputs set');
  expect(getContributorSignature(operator, signatures, complete)?.unchecked).toEqual([]);
  const reference = makeContributorDraft(operator, signatures, 3, {...common, mode: 'reference'});
  expect(reference.missing).toContain('capacity');
  expect(renderDraft(reference)).toContain(
    'Input signature not checked. capacity has an incomplete input type.'
  );
  const ambiguous = makeEditableContributorDraft(operator, signatures, 3, {...common, mode: ''});
  const ambiguousMarkup = renderDraft(ambiguous);
  expect(ambiguousMarkup).toContain('Choose a concrete signature to check route-specific inputs.');
  expect(ambiguousMarkup).not.toMatch(/\d+ of \d+ required inputs set/);
  expect(ambiguousMarkup).toContain('Download draft');
});

test('unresolved signatures do not advertise their draft as complete', () => {
  const operator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUTensorFieldEigen'
  } as const;
  const contract = contracts.get(`${operator.package}:${operator.exportName}`);
  if (!contract) throw new Error('Missing the generated tensor signature.');
  const markup = renderToStaticMarkup(
    createElement(ContributorInputs, {operator, contracts: [contract]})
  );
  expect(markup).toContain('Check the packed-tensor or raster-gradient input requirements.');
  expect(markup).not.toMatch(/\d+ of \d+ required inputs set/);
  expect(markup).toContain('Download draft');
});

test('workbench draft entry points and specs declare their license and copyright', () => {
  const header =
    '// SPDX-License-Identifier: MIT\n// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors\n';
  for (const file of [
    '../src/workbench/draft.ts',
    '../src/workbench/index.ts',
    '../src/workbench/contributor-inputs.tsx',
    './contributor-inputs.node.spec.ts'
  ]) {
    expect(readFileSync(new URL(file, import.meta.url), 'utf8').startsWith(header), file).toBe(
      true
    );
  }
});
