// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {renderSourceMap} from '../../../../scripts/generate-source-map.mjs';

const SOURCE_ROOT = 'modules/analysis/src';
const TEST_ROOT = 'modules/analysis/test';
const REFERENCE_ROOT = 'docs/api';
const PACKAGE_NAME = '@luma-contributors/analysis';

const rowsFor = (map: string, name: string) =>
  map.split('\n').filter(line => line.startsWith(`| \`${name}\` |`));

describe('analysis source map', () => {
  it('resolves named and star barrels, groups spatial exports, and shows sorted, deduplicated evidence', () => {
    const definition = `${SOURCE_ROOT}/gpu-spatial-analysis/spatial-clustering/historical.ts`;
    const input = {
      analysisManifest: {
        name: PACKAGE_NAME,
        exports: {
          './gpu-spatial-analysis': {
            import: './dist/gpu-spatial-analysis/index.js',
            require: './dist/gpu-spatial-analysis/index.cjs'
          }
        }
      },
      sourceFiles: new Map([
        [
          `${SOURCE_ROOT}/gpu-spatial-analysis/index.ts`,
          "export * from './spatial-clustering/index';"
        ],
        [
          `${SOURCE_ROOT}/gpu-spatial-analysis/spatial-clustering/index.ts`,
          "export {GPUExample as GPUExampleAlias, GPUExampleOperation, computeExampleOnCPU, createExampleOperation, Unrelated} from './historical.js';"
        ],
        [
          definition,
          `export class GPUExample implements GPUCommandNodeProducer {}
           export class GPUExampleOperation extends GPUContributorOperation {}
           export const computeExampleOnCPU = () => 1;
           export function createExampleOperation() {}
           export class Unrelated {}`
        ]
      ]),
      specFiles: new Map([
        [`${TEST_ROOT}/d/unlisted.spec.ts`, 'GPUExample'],
        [`${TEST_ROOT}/c/probe.spec.ts`, "test('GPUExample', () => {});"],
        [`${TEST_ROOT}/b/probe.node.spec.ts`, 'GPUExampleAlias; GPUExample;'],
        [
          `${TEST_ROOT}/a/probe.spec.ts`,
          `import {GPUExampleAlias as LocalName} from '${PACKAGE_NAME}/gpu-spatial-analysis';`
        ],
        [`${TEST_ROOT}/a/similar.spec.ts`, 'GPUExampleAliasExtra; $GPUExample;'],
        [`${TEST_ROOT}/a/fixture.ts`, 'GPUExampleAlias']
      ]),
      referenceFiles: new Map([
        [
          `${REFERENCE_ROOT}/examples.md`,
          [
            '# GPUExampleAliasExtra',
            '```md',
            '# GPUExampleAlias',
            '```',
            '{/* parameters: GPUExampleAlias generated */}',
            '# GPUExampleAlias',
            '# GPUExampleOperation',
            '{/* /parameters */}',
            '## [GPUExampleAlias](./examples.md) example',
            '## GPUExampleAlias'
          ].join('\n')
        ]
      ])
    };

    const output = renderSourceMap(input);
    expect(output).toContain(`## \`${PACKAGE_NAME}/gpu-spatial-analysis\``);
    expect(output).toContain('### Points, density and regions');
    expect(output).toContain(`- \`GPUExample\` → [\`historical.ts\`](../${definition})`);
    expect(rowsFor(output, 'GPUExampleAlias')).toEqual([
      `| \`GPUExampleAlias\` | [\`${definition}\`](../${definition}) | 4 · ` +
        `[\`${TEST_ROOT}/a/probe.spec.ts\`](../${TEST_ROOT}/a/probe.spec.ts) (headless)<br>` +
        `[\`${TEST_ROOT}/b/probe.node.spec.ts\`](../${TEST_ROOT}/b/probe.node.spec.ts) (node)<br>` +
        `[\`${TEST_ROOT}/c/probe.spec.ts\`](../${TEST_ROOT}/c/probe.spec.ts) (headless) | ` +
        `[Reference](../${REFERENCE_ROOT}/examples.md#gpuexamplealias-1) |`
    ]);
    for (const name of ['GPUExampleOperation', 'computeExampleOnCPU', 'createExampleOperation'])
      expect(rowsFor(output, name)).toEqual([
        `| \`${name}\` | [\`${definition}\`](../${definition}) | **No spec** | **No reference** |`
      ]);
    expect(rowsFor(output, 'Unrelated')).toEqual([]);
    expect(renderSourceMap({...input, specFiles: new Map([...input.specFiles].reverse())})).toBe(
      output
    );
  });

  it('keeps same-name recipes qualified in catalog destinations and named spec imports', () => {
    const spatial = 'gpu-spatial-analysis';
    const network = 'gpu-network';
    const name = 'addVisibilityGraphRecipe';
    const input = {
      analysisManifest: {
        name: PACKAGE_NAME,
        exports: {
          [`./${spatial}`]: `./dist/${spatial}/index.js`,
          [`./${network}`]: `./dist/${network}/index.js`
        }
      },
      sourceFiles: new Map([
        [`${SOURCE_ROOT}/${spatial}/index.ts`, "export * from './urban-morphology/visibility';"],
        [`${SOURCE_ROOT}/${network}/index.ts`, "export * from './visibility';"],
        [
          `${SOURCE_ROOT}/${spatial}/urban-morphology/visibility.ts`,
          `export function ${name}() {}`
        ],
        [`${SOURCE_ROOT}/${network}/visibility.ts`, `export function ${name}() {}`]
      ]),
      specFiles: new Map([
        [`${TEST_ROOT}/network.spec.ts`, `import {${name}} from '${PACKAGE_NAME}/${network}';`],
        [
          `${TEST_ROOT}/spatial.node.spec.ts`,
          `import {${name}} from '../src/${spatial}/urban-morphology/visibility.js';`
        ]
      ]),
      referenceFiles: new Map([
        [`${REFERENCE_ROOT}/fallback.md`, `## \`${name}\``],
        [`${REFERENCE_ROOT}/network.md`, '# Network details'],
        [`${REFERENCE_ROOT}/spatial.md`, '# Spatial details'],
        [
          `${REFERENCE_ROOT}/analysis-catalog.md`,
          [
            '## Public class reference targets',
            '',
            '| Entry | Exports | Reference |',
            '| --- | --- | --- |',
            `| \`${spatial}\` | \`${name}\` | [Spatial](./spatial.md#spatial-details) |`,
            `| \`${network}\` | \`${name}\` | [Network](./network.md#network-details) |`
          ].join('\n')
        ]
      ])
    };

    const output = renderSourceMap(input);
    const [networkRow, spatialRow] = rowsFor(output, name);
    expect(networkRow).toContain(`${TEST_ROOT}/network.spec.ts`);
    expect(networkRow).toContain('[Reference](../docs/api/network.md#network-details)');
    expect(networkRow).not.toContain(`${TEST_ROOT}/spatial.node.spec.ts`);
    expect(spatialRow).toContain(`${TEST_ROOT}/spatial.node.spec.ts`);
    expect(spatialRow).toContain('[Reference](../docs/api/spatial.md#spatial-details)');
    expect(spatialRow).not.toContain(`${TEST_ROOT}/network.spec.ts`);

    const namespaceSpec = `${TEST_ROOT}/network/forwards-network.node.spec.ts`;
    const namespaceOutput = renderSourceMap({
      ...input,
      specFiles: new Map([
        [
          namespaceSpec,
          `import * as visibility from '../../src/${network}/visibility.js';
           visibility.${name}.executionPlanner;`
        ]
      ])
    });
    const [namespaceNetworkRow, namespaceSpatialRow] = rowsFor(namespaceOutput, name);
    expect(namespaceNetworkRow).toContain(`| 1 · [\`${namespaceSpec}\`]`);
    expect(namespaceSpatialRow).toContain('| **No spec** |');
  });

  it('uses both qualified catalog layouts across blank lines and ignores browse prose', () => {
    const entry = 'gpu-spatial-analysis';
    const output = renderSourceMap({
      analysisManifest: {
        name: PACKAGE_NAME,
        exports: {[`./${entry}`]: `./dist/${entry}/index.js`}
      },
      sourceFiles: new Map([
        [`${SOURCE_ROOT}/${entry}/index.ts`, "export * from './recipes/example';"],
        [
          `${SOURCE_ROOT}/${entry}/recipes/example.ts`,
          `export function addCanonicalRecipe() {}
           export function addBrowseRecipe() {}
           export function addMentionedRecipe() {}
           export function createExampleOperation() {}
           export function computeExampleOnCPU() {}`
        ]
      ]),
      specFiles: new Map(),
      referenceFiles: new Map([
        [
          `${REFERENCE_ROOT}/analysis-catalog.md`,
          [
            '## Public class reference targets',
            '',
            '| Entry | Exports | Reference |',
            '| --- | --- | --- |',
            '',
            `| \`${entry}\` | \`addCanonicalRecipe\` | [Canonical](./reference.md#canonical) |`,
            '',
            '### Operation forms reference',
            '',
            '| Entry | Exports | Reference | Pure CPU function |',
            '| --- | --- | --- | --- |',
            `| \`${entry}\` | \`createExampleOperation\` | [Forms](./reference.md#forms) | |`,
            '',
            `| \`${entry}\` | \`createExampleOperation\` | [CPU](./reference.md#cpu) | \`computeExampleOnCPU\` |`,
            '',
            '## Find an operation',
            '',
            '### Spatial export index',
            '',
            '| Entry | Exports | Reference | Input or calculation |',
            '| --- | --- | --- | --- |',
            `| \`${entry}\` | \`addCanonicalRecipe\` | [Browse](./reference.md#browse) | |`,
            '',
            `| \`${entry}\` | \`addBrowseRecipe\` | [Browse](./reference.md#browse) | Works with \`addMentionedRecipe\`. |`
          ].join('\n')
        ]
      ])
    });

    const reference = (name: string) => rowsFor(output, name)[0];
    expect(reference('addCanonicalRecipe')).toContain(
      '[Reference](../docs/api/reference.md#canonical)'
    );
    expect(reference('createExampleOperation')).toContain(
      '[Reference](../docs/api/reference.md#forms)'
    );
    expect(reference('computeExampleOnCPU')).toContain('[Reference](../docs/api/reference.md#cpu)');
    expect(reference('addBrowseRecipe')).toContain('[Reference](../docs/api/reference.md#browse)');
    expect(reference('addMentionedRecipe')).toContain('| **No reference** |');
  });

  it('maps public add builders explicitly qualified in recipe and tiled form records', () => {
    const entry = 'raster-analysis';
    const entryPoint = `${PACKAGE_NAME}/${entry}`;
    const definition = `${SOURCE_ROOT}/${entry}/remote-sensing/raster-region-tiles.ts`;
    const spec = `${TEST_ROOT}/gpu-raster/remote-sensing/region-graph.spec.ts`;
    const catalog = `${SOURCE_ROOT}/gpu-spatial-analysis/ontology/all-entry-points`;
    const output = renderSourceMap({
      analysisManifest: {
        name: PACKAGE_NAME,
        exports: {[`./${entry}`]: `./dist/${entry}/index.js`}
      },
      sourceFiles: new Map([
        [
          `${SOURCE_ROOT}/${entry}/index.ts`,
          "export * from './remote-sensing/raster-region-tiles';"
        ],
        [
          definition,
          `export function addRasterRegionGraphTiles() {}
           export function addRasterRegions() {}
           export function addUnregisteredBuilder() {}`
        ],
        [
          `${catalog}/operator-form-relationships.ts`,
          `export const PREPARED_TILED_FORM_RELATIONSHIPS = {
            '${entryPoint}:GPURasterRegionGraph': {
              variants: [{package: '${entryPoint}', exportName: 'addRasterRegionGraphTiles', relationship: 'tiled-builder'}]
            }
          };`
        ],
        [
          `${catalog}/recipe-operation-forms.ts`,
          `export const RECIPE_OPERATION_FORMS = {
            '${entryPoint}:addRasterRegions': {recipeStages: []},
            '${PACKAGE_NAME}/gpu-terrain:addUnregisteredBuilder': {recipeStages: []}
          };`
        ]
      ]),
      specFiles: new Map([[spec, `import {addRasterRegionGraphTiles} from '${entryPoint}';`]]),
      referenceFiles: new Map()
    });

    expect(rowsFor(output, 'addRasterRegionGraphTiles')).toEqual([
      `| \`addRasterRegionGraphTiles\` | [\`${definition}\`](../${definition}) | ` +
        `1 · [\`${spec}\`](../${spec}) (headless) | **No reference** |`
    ]);
    expect(rowsFor(output, 'addRasterRegions')).toHaveLength(1);
    expect(rowsFor(output, 'addUnregisteredBuilder')).toEqual([]);
  });
});
