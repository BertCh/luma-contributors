// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {
  addLensViewSnapshot,
  readLensViewSnapshot,
  submitLensGraph
} from '../../src/computation-lenses/lens-view-snapshot';
import {
  fromRecordedLensFile,
  getLensScenario
} from '../../src/computation-lenses/registry-implementation';
import {captureLensScenarioRecord} from '../../src/computation-lenses/run-lens-scenario';
import {viewNodeToDom} from '../../src/computation-views/view-node';
import {
  buildFormulaCardModel,
  renderFormulaCard
} from '../../src/computation-views/views/formula-card';
import {stripTexTerms} from '../../src/computation-views/views/formula-tex';
import {findNode} from '../../src/computation-views/views/record-queries';
import {describeSpatialScenario} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-scenario-utils';
import {CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/chunked-spatial-weights-algebra/chunked-spatial-weights-algebra.lens';
import {
  buildChunkedSpatialWeightsAlgebraLens,
  MASK,
  MATRIX,
  run
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/chunked-spatial-weights-algebra/chunked-spatial-weights-algebra.run';
import {referenceSubgraph} from './chunked-spatial-weights-algebra-oracle';
import {getStructureSignature} from './scenario-declaration.test-utils';

const recordFiles = import.meta.glob<string>(
  '../../../../docs/lens-records/gpu-spatial-analysis.chunked-spatial-weights-algebra*.json',
  {query: '?raw', import: 'default'}
);
const loadCommittedRecord =
  recordFiles[`../../../../docs/lens-records/${CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID}.json`];

test('the recorded GPU subgraph matches the dense reference in both CSR layouts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = getLensScenario(CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID)!;
  const encoded = await captureLensScenarioRecord(scenario, device);
  const {record, presentation} = fromRecordedLensFile(JSON.parse(JSON.stringify(encoded)));
  expect(record.captures?.runId).toBe(record.runId);
  const snapshots = record.captures?.snapshots ?? [];
  expect(
    snapshots.find(capture => capture.id === presentation?.primaryOutputCaptureId)
  ).toMatchObject({name: 'chunk1Weights', role: 'output'});
  const values = (name: string) => {
    const capture = snapshots.find(candidate => candidate.name === name);
    expect(capture?.provenance, name).toBe('gpu-readback');
    return Array.from(capture!.values);
  };
  const csr = (prefix: string) => ({
    offsets: values(`${prefix}Offsets`),
    neighbors: values(`${prefix}Neighbors`),
    weights: values(`${prefix}Weights`)
  });
  expect(values('mask')).toEqual([...MASK]);
  for (const {name, rowStart, rowCount} of [
    {name: 'chunk0', rowStart: 0, rowCount: 2},
    {name: 'chunk1', rowStart: 2, rowCount: 3},
    {name: 'whole', rowStart: 0, rowCount: 5}
  ]) {
    expect(csr(`${name}Source`)).toEqual(
      referenceSubgraph(MATRIX, [1, 1, 1, 1, 1], rowStart, rowCount)
    );
    const expected = referenceSubgraph(MATRIX, MASK, rowStart, rowCount);
    // Filtering copies f32 values without arithmetic, so exact equality also rejects NaN.
    expect(csr(name)).toEqual(expected);
    expect(values(`${name}RequiredCount`)).toEqual([expected.neighbors.length]);
    expect(values(`${name}Overflow`)).toEqual([0]);
  }
  expect(values('weightsOverflow')).toEqual([0]);
  expect(values('weightsCandidateOverflow')).toEqual([0]);

  // Rebase only the second chunk's offsets. Its neighbor IDs are already global.
  const first = csr('chunk0');
  const second = csr('chunk1');
  const secondOffsets = second.offsets.slice(1).map(offset => offset + first.neighbors.length);
  expect({
    offsets: [...first.offsets, ...secondOffsets],
    neighbors: [...first.neighbors, ...second.neighbors],
    weights: [...first.weights, ...second.weights]
  }).toEqual(csr('whole'));

  // Pin source row 0. Its edge to row 1 exists in the input but fails the neighbor mask.
  const firstSource = csr('chunk0Source');
  expect(firstSource.neighbors.slice(0, firstSource.offsets[1])).toContain(1);
  expect(values('mask')[1]).toBe(0);
  expect(first.neighbors.slice(0, first.offsets[1])).toEqual([3, 4]);
  expect(first.weights.slice(0, first.offsets[1])).toEqual([2.5, 0]);
  const context = {
    record,
    bindings: {entity: 0},
    ground: 'light',
    idPrefix: 'chunked-weights-formula',
    reducedMotion: true
  } as const;
  const formula = buildFormulaCardModel(context);
  expect(formula.symbols.find(symbol => symbol.id === 'mask')?.value).toBe(2);
  expect(stripTexTerms(formula.workedTex!)).toContain(String.raw`\left(2\right)\ne 0,\ m_j\ne 0`);
  expect(formula.symbols.find(symbol => symbol.id === 'output')?.value).toBeUndefined();
  const card = viewNodeToDom(renderFormulaCard(formula, context), document) as HTMLElement;
  const outputChip = card.querySelector('button[data-symbol-id="output"]');
  const writer = findNode(record, outputChip?.getAttribute('data-key') ?? '')?.node;
  expect(writer?.writes).toContain('chunk0Weights');

  const loaded = await scenario.load();
  const structure = await loaded.describeStructure!(device);
  expect(structure.choices).toEqual(record.choices);
  expect(getStructureSignature(structure, [])).toEqual(getStructureSignature(record, []));
});

test('structure records keep distinct choice values and presentation metadata', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {props, destroy} = await buildChunkedSpatialWeightsAlgebraLens(device);
  try {
    const structure = await describeSpatialScenario({
      ...props,
      entry: {
        ...props.entry,
        choices: [
          ...props.entry.choices,
          {name: 'chunkCount', stage: 'neighbourhood', sweepable: false}
        ]
      },
      choices: {...props.choices, chunkCount: 2},
      metadata: {rowIndexing: 'global'}
    });
    expect(structure.choices).toEqual([
      {name: 'operation', value: 'subgraph', stage: 'neighbourhood', sweepable: false},
      {name: 'chunkCount', value: 2, stage: 'neighbourhood', sweepable: false},
      {name: 'rowIndexing', value: 'global', stage: 'presentation', sweepable: false}
    ]);
    expect(Object.hasOwn(structure, 'captures')).toBe(false);
    expect(Object.hasOwn(structure, 'metrics')).toBe(false);
  } finally {
    destroy();
  }
});

test.skipIf(!loadCommittedRecord)(
  'the saved chunked weights record matches the binding layout',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const scenario = getLensScenario(CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID)!;
    const {describeStructure} = await scenario.load();
    const structure = await describeStructure!(device);
    const {record} = fromRecordedLensFile(JSON.parse(await loadCommittedRecord()));
    expect(getStructureSignature(structure, [])).toEqual(getStructureSignature(record, []));
  }
);

test('chunk 1 clamps its terminal offset and the lens refuses to record the capacity loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const secondChunkCapacity = 2;
  const {props, destroy} = await buildChunkedSpatialWeightsAlgebraLens(device, secondChunkCapacity);
  try {
    const {graph, id, views} = props;
    // Observe the producer's status before the normal recording guard rejects the result.
    const snapshot = addLensViewSnapshot(graph, device, {id, views});
    try {
      const compiled = await graph.compileAsync();
      try {
        submitLensGraph(device, compiled, props.encodeOptions);
        const readback = await readLensViewSnapshot(snapshot, {graphId: compiled.id});
        const values = (name: string) =>
          Array.from(readback.find(capture => capture.name === name)!.values);
        expect(values('chunk1Offsets')).toEqual([0, 0, 2, 2]);
        expect(values('chunk1Neighbors')).toEqual([0, 4]);
        expect(values('chunk1Weights')).toEqual([4.75, 6.5]);
        expect(values('chunk1RequiredCount')).toEqual([3]);
        expect(values('chunk1Overflow')).toEqual([1]);
        expect(values('weightsOverflow')).toEqual([1]);
        expect(values('weightsCandidateOverflow')).toEqual([0]);
        expect(values('chunk0Offsets')).toEqual([0, 2, 2]);
        expect(values('chunk0RequiredCount')).toEqual([2]);
        expect(values('chunk0Overflow')).toEqual([0]);
        expect(values('wholeOffsets')).toEqual([0, 2, 2, 2, 4, 5]);
        expect(values('wholeRequiredCount')).toEqual([5]);
        expect(values('wholeOverflow')).toEqual([0]);
      } finally {
        compiled.destroy();
      }
    } finally {
      snapshot.arena.destroy();
    }
  } finally {
    destroy();
  }
  await expect(run(device, secondChunkCapacity)).rejects.toThrow(
    'spatial-lens weightsOverflow must be zero; incomplete weights cannot be captured'
  );
});
