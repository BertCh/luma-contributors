// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUChunkedSpatialWeightsAlgebra,
  type GPUChunkedSpatialWeightsAlgebraProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {getLensScenario} from '../../src/computation-lenses/registry-implementation';
import {CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/chunked-spatial-weights-algebra/chunked-spatial-weights-algebra.lens';
import {
  buildChunkedSpatialWeightsAlgebraLens,
  MASK,
  MATRIX
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/chunked-spatial-weights-algebra/chunked-spatial-weights-algebra.run';
import {referenceSubgraph} from './chunked-spatial-weights-algebra-oracle';
import {declareLensScenario} from './scenario-declaration.test-utils';

test('the dense reference keeps a stored zero, cross-chunk links and both kinds of empty row', () => {
  expect(referenceSubgraph(MATRIX, MASK)).toEqual({
    offsets: [0, 2, 2, 2, 4, 5],
    neighbors: [3, 4, 0, 4, 3],
    weights: [2.5, 0, 4.75, 6.5, 8.25]
  });
  expect(referenceSubgraph(MATRIX, MASK, 0, 2)).toEqual({
    offsets: [0, 2, 2],
    neighbors: [3, 4],
    weights: [2.5, 0]
  });
  expect(referenceSubgraph(MATRIX, MASK, 2, 3)).toEqual({
    offsets: [0, 0, 2, 3],
    neighbors: [0, 4, 3],
    weights: [4.75, 6.5, 8.25]
  });
});

test('the chunked algebra constructor rejects incompatible ranges, offsets, masks and higher order', async () => {
  const device = createNullWebGPUDevice();
  try {
    const {contributors, destroy} = await buildChunkedSpatialWeightsAlgebraLens(device);
    try {
      const props = contributors.chunked.props;
      if (props.operation !== 'subgraph') throw new Error('Expected the subgraph fixture');
      const [first, second] = props.output.chunks;
      const [firstSource, secondSource] = props.weights.chunks;
      expect(contributors.chunked.outputWeights.chunks).toMatchObject([
        {rowStart: 0, rowCount: 2},
        {rowStart: 2, rowCount: 3}
      ]);
      expect(
        () =>
          new GPUChunkedSpatialWeightsAlgebra({
            ...props,
            weights: {...props.weights, chunks: [firstSource, {...secondSource, rowStart: 3}]}
          })
      ).toThrow('chunked weights chunk 1 must start at row 2');
      expect(
        () => new GPUChunkedSpatialWeightsAlgebra({...props, output: {chunks: [first]}})
      ).toThrow('chunked output must have one chunk per operand chunk');
      expect(
        () =>
          new GPUChunkedSpatialWeightsAlgebra({
            ...props,
            output: {chunks: [first, {...second, rowStart: 1}]}
          })
      ).toThrow('chunked output chunk 1 must match the operand chunk row range');
      expect(
        () =>
          new GPUChunkedSpatialWeightsAlgebra({
            ...props,
            output: {
              chunks: [
                first,
                {...second, weights: {...second.weights, offsets: firstSource.weights.offsets}}
              ]
            }
          })
      ).toThrow('chunked output chunk 1 offsets must hold rowCount + 1 entries');
      expect(
        () => new GPUChunkedSpatialWeightsAlgebra({...props, mask: secondSource.weights.offsets})
      ).toThrow('chunked mask length must equal the row count');
      expect(
        () =>
          new GPUChunkedSpatialWeightsAlgebra({
            ...props,
            mask: secondSource.weights.weights as unknown as GraphDataView<'uint32'>
          })
      ).toThrow('chunked mask must be packed, uint32-aligned uint32 GPU data');
      expect(
        () =>
          new GPUChunkedSpatialWeightsAlgebra({
            ...props,
            operation: 'higherOrder'
          } as unknown as GPUChunkedSpatialWeightsAlgebraProps)
      ).toThrow(
        'chunked operation must be one of union, intersection, difference, symmetric-difference, selfWeight, subgraph; received higherOrder'
      );
    } finally {
      destroy();
    }
  } finally {
    device.destroy();
  }
});

test('the recorded declaration keeps independent chunk pipelines and binds the same global mask', async () => {
  const scenario = getLensScenario(CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_SCENARIO_ID);
  expect(scenario?.element).toBe('GPUChunkedSpatialWeightsAlgebra');
  expect(scenario?.rungs).toEqual(['result', 'datum', 'formula', 'kernel', 'graph', 'table']);
  expect((await scenario!.load()).describeStructure).toBeTypeOf('function');
  const {record, captureNames} = await declareLensScenario(scenario!);
  expect(record.choices).toEqual([
    expect.objectContaining({name: 'operation', value: 'subgraph', sweepable: false})
  ]);
  const formula = record.refs.formulas.find(
    candidate => candidate.id === 'chunked-spatial-weights-algebra-subgraph'
  );
  expect(formula?.symbols).toEqual(
    expect.arrayContaining([
      expect.objectContaining({id: 'input', binding: 'wgsl:sourceWeights'}),
      expect.objectContaining({id: 'output', binding: 'wgsl:sourceWeights'}),
      expect.objectContaining({id: 'mask', binding: 'resource:mask'})
    ])
  );
  expect(record.graphs).toHaveLength(1);
  const {edges, nodes} = record.graphs[0];
  for (const {prefix, name, rowStart, rowCount, slots} of [
    {prefix: 'chunked-chunk0', name: 'chunk0', rowStart: 0, rowCount: 2, slots: 5},
    {prefix: 'chunked-chunk1', name: 'chunk1', rowStart: 2, rowCount: 3, slots: 5},
    {prefix: 'whole', name: 'whole', rowStart: 0, rowCount: 5, slots: 10}
  ]) {
    const count = nodes.find(node => node.id === `${prefix}-counts`);
    const scan = nodes.find(
      node =>
        node.id.startsWith(`${prefix}-scan-low`) &&
        node.reads.includes(`${prefix}-counts`) &&
        node.writes.includes(`${prefix}-scan-prefix-low`)
    );
    const saturate = nodes.find(node => node.id === `${prefix}-scan-saturate`);
    const offsets = nodes.find(node => node.id === `${prefix}-offsets`);
    const emitNeighbors = nodes.find(node => node.id === `${prefix}-emit-neighbors`);
    const emitWeights = nodes.find(node => node.id === `${prefix}-emit-weights`);
    expect(count?.dispatch?.invocationCount).toBe(rowCount);
    expect(scan?.kind).toBe('compute');
    expect(edges).toEqual(
      expect.arrayContaining([
        {from: count?.id, to: scan?.id, kind: 'raw', resource: `${prefix}-counts`},
        {from: scan?.id, to: saturate?.id, kind: 'raw', resource: `${prefix}-scan-prefix-low`},
        {from: saturate?.id, to: offsets?.id, kind: 'raw', resource: `${prefix}-starts`},
        {from: saturate?.id, to: offsets?.id, kind: 'raw', resource: `${prefix}-scan-total`}
      ])
    );
    expect(offsets?.dispatch?.invocationCount).toBe(rowCount + 1);
    expect(offsets?.writes).toContain(`${name}Offsets`);
    expect(emitNeighbors?.writes).toContain(`${name}Neighbors`);
    expect(emitWeights?.op).toBe(name === 'whole' ? 'GPUSpatialWeightsAlgebra' : scenario!.element);
    expect(emitWeights?.bindings).toEqual([
      expect.objectContaining({
        name: 'sourceOffsets',
        resource: `${name}SourceOffsets`,
        length: rowCount + 1
      }),
      expect.objectContaining({
        name: 'sourceNeighbors',
        resource: `${name}SourceNeighbors`,
        length: slots
      }),
      expect.objectContaining({name: 'mask', resource: 'mask', length: 5}),
      expect.objectContaining({
        name: 'sourceWeights',
        resource: `${name}SourceWeights`,
        length: slots
      }),
      expect.objectContaining({
        name: 'outOffsets',
        resource: `${name}Offsets`,
        length: rowCount + 1
      }),
      expect.objectContaining({name: 'outValues', resource: `${name}Weights`, length: slots})
    ]);
    const text = record.refs.sources.find(source => source.id === emitWeights?.source)?.text;
    expect(text).toContain('sourceWeights[sourceWeightsOffset + slot]');
    expect(text).toContain('mask[maskOffset + index] != 0u');
    expect(text).toContain('id < ROWS && mask[maskOffset + id] != 0u');
    if (name === 'whole') {
      expect(text).not.toContain('WEIGHTS_ROW_START');
    } else {
      expect(text).toContain(`const WEIGHTS_ROW_START: u32 = ${rowStart}u;`);
      expect(text).toContain('let index = index + WEIGHTS_ROW_START');
      expect(text).toContain('sourceOffsetsOffset + (index - WEIGHTS_ROW_START)');
    }
    expect(captureNames).toEqual(
      expect.arrayContaining([
        'mask',
        `${name}Offsets`,
        `${name}Neighbors`,
        `${name}Weights`,
        `${name}RequiredCount`
      ])
    );
  }
  const tap = nodes.find(node => node.id === `${scenario!.id}-snapshot-tap`);
  expect(tap?.reads).toEqual(
    expect.arrayContaining(['chunk0Weights', 'chunk1Weights', 'wholeWeights'])
  );
});
