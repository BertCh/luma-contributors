// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeSpatialCrossValidationOnCPU,
  CPUSpatialCrossValidationOperation
} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import type {GPUSpatialValidationBalancedBlocksDesign} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BALANCED_FIXTURES,
  getExpectedFoldOutputs,
  getResponseFixture,
  HIERARCHICAL_FIXTURES,
  MISSING_FOLD,
  SEEDED_BALANCE_FIXTURES
} from './spatial-block-design-oracle';

function makeViews(graph: GPUCommandGraph, rowCount: number, foldCount: number) {
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `block-design-${serial++}`, format, length);
  const props = {
    id: 'block-design',
    positions: view('float32x2', rowCount),
    blocks: view('uint32', rowCount),
    foldCount,
    output: {
      folds: view('uint32', rowCount),
      training: view('uint32', rowCount * foldCount),
      testing: view('uint32', rowCount * foldCount),
      counts: view('uint32', foldCount * 3),
      status: view('uint32', foldCount)
    }
  };
  return {view, props};
}

it('validates response ports and balanced-block shape before declaring GPU work', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {view, props} = makeViews(graph, 4, 2);
    const design = {
      mode: 'balanced-blocks',
      responseKind: 'classes',
      response: view('uint32', 4),
      classCount: 2
    } as const;
    expect(
      () => new GPUSpatialCrossValidation({...props, design: {...design, classCount: 0}})
    ).toThrow(/block-design design\.classCount must be an integer in \[1, 16\]/);
    expect(
      () =>
        new GPUSpatialCrossValidation({...props, design: {...design, response: view('uint32', 3)}})
    ).toThrow(/block-design design\.response must have 4 rows/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {
            ...design,
            response: view('float32', 4)
          } as unknown as GPUSpatialValidationBalancedBlocksDesign
        })
    ).toThrow(/block-design design\.response must be packed, uint32-aligned uint32 GPU data/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {
            ...design,
            response: undefined
          } as unknown as GPUSpatialValidationBalancedBlocksDesign
        })
    ).toThrow(/block-design design\.response must be one packed view/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {
            ...design,
            responseKind: 'labels'
          } as unknown as GPUSpatialValidationBalancedBlocksDesign
        })
    ).toThrow(/block-design design\.responseKind must be classes or quantiles/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {
            mode: 'balanced-blocks',
            responseKind: 'quantiles',
            quantileCount: 1,
            response: view('float32', 4)
          }
        })
    ).toThrow(/block-design design\.quantileCount must be an integer in \[2, 16\]/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, diagnostics: view('float32', 3)}
        })
    ).toThrow(/block-design design\.diagnostics must have 4 rows/);
    expect(
      () =>
        new GPUSpatialCrossValidation({...props, design: {...design, response: props.output.folds}})
    ).toThrow(
      /block-design outputs must not share buffers with inputs: folds conflicts with design\.response/
    );
    expect(() => new GPUSpatialCrossValidation({...props, foldCount: 17, design})).toThrow(
      /block-design foldCount must be an integer in \[2, 16\]/
    );
    expect(
      () => new GPUSpatialCrossValidation({...props, positions: view('float32x2', 257), design})
    ).toThrow(/block-design design rows must be an integer in \[2, 256\]/);
  } finally {
    device.destroy();
  }
});

it('refuses an out-of-bounds or contradictory hierarchical candidate request', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {view, props} = makeViews(graph, 4, 2);
    const design = {
      mode: 'knndm',
      candidateMethod: 'hierarchical',
      predictionPositions: view('float32x2', 1)
    } as const;
    expect(
      () => new GPUSpatialCrossValidation({...props, design: {...design, candidateCount: 2}})
    ).toThrow(/block-design design\.candidateCount must be an integer in \[1, 1\]/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, candidates: view('uint32', 4)}
        })
    ).toThrow(
      /block-design design\.candidates must be omitted with design\.candidateMethod hierarchical/
    );
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, candidateMethod: 'nearest' as 'hierarchical'}
        })
    ).toThrow(/block-design design\.candidateMethod must be lloyd or hierarchical/);
    expect(
      () => new GPUSpatialCrossValidation({...props, positions: view('float32x2', 65), design})
    ).toThrow(/block-design design rows must be an integer in \[2, 64\]/);
    expect(() => new GPUSpatialCrossValidation({...props, foldCount: 5, design})).toThrow(
      /block-design foldCount must be an integer in \[2, 4\]/
    );
    expect(
      () => new GPUSpatialCrossValidation({...props, design: {...design, maximumFoldFraction: 0.5}})
    ).toThrow(/block-design design\.maximumFoldFraction must be in \(1 \/ foldCount, 1\)/);
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, predictionPositions: view('float32x2', 257)}
        })
    ).toThrow(/block-design design\.predictionPositions rows must be an integer in \[1, 256\]/);
  } finally {
    device.destroy();
  }
});

it('captures the balance configuration and schedules one Ward ladder before the existing scorer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {view, props} = makeViews(graph, 4, 2);
    const design = {
      mode: 'balanced-blocks' as const,
      responseKind: 'quantiles' as const,
      quantileCount: 2,
      response: view('float32', 4)
    };
    const balanced = new GPUSpatialCrossValidation({...props, design});
    design.quantileCount = 17;
    design.response = view('float32', 1);
    const balanceNodes = balanced.getCommandNodes(graph);
    const balanceKernels = getGPUCommandNodeKernelSources(balanceNodes);
    expect(balanceNodes.map(node => node.id)).toEqual([
      'block-design-balanced-blocks',
      'block-design-masks',
      'block-design-counts'
    ]);
    expect(balanceKernels[0].source).toContain('const STRATUM_COUNT = 2u');
    expect(balanceKernels[0].source).toContain('responseKey');
    expect(balanceKernels[0].source).toContain('@workgroup_size(2)');

    const hierarchy = new GPUSpatialCrossValidation({
      ...props,
      id: 'ordered-ward',
      design: {
        mode: 'knndm',
        candidateMethod: 'hierarchical',
        predictionPositions: view('float32x2', 1)
      }
    });
    const hierarchyNodes = hierarchy.getCommandNodes(graph);
    const hierarchyKernels = getGPUCommandNodeKernelSources(hierarchyNodes);
    expect(hierarchyNodes.map(node => node.id)).toEqual([
      'ordered-ward-hierarchical-blocks',
      'ordered-ward-match-design',
      'ordered-ward-masks',
      'ordered-ward-counts'
    ]);
    expect(hierarchyKernels[0].source).toContain('const CANDIDATE_COUNT = 1u');
    expect(hierarchyKernels[0].source).toContain('array<u32, CANDIDATE_COUNT>(2u)');
    expect(hierarchyKernels[0].source).toContain('candidate * ROW_COUNT + row');
  } finally {
    device.destroy();
  }
});

it.each(BALANCED_FIXTURES)('$name', fixture => {
  const result = computeSpatialCrossValidationOnCPU(fixture.input, {
    foldCount: fixture.foldCount,
    design: fixture.design,
    seed: fixture.seed
  });
  const expected = getExpectedFoldOutputs(
    fixture.input.positions,
    fixture.folds,
    0,
    fixture.foldCount
  );
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(result[port])).toEqual(expected[port]);
  }
  expect(Array.from(result.diagnostics!)).toEqual(fixture.diagnostics);
});

it('uses two seeds with distinct independently derived fold IDs', () => {
  expect(SEEDED_BALANCE_FIXTURES[0].folds).not.toEqual(SEEDED_BALANCE_FIXTURES[1].folds);
});

it.each(HIERARCHICAL_FIXTURES)('$name', fixture => {
  const foldCount = fixture.foldCount ?? 2;
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions: fixture.positions,
      blocks: new Uint32Array(fixture.folds.length),
      predictionPositions: fixture.predictionPositions
    },
    {
      foldCount,
      bufferDistance: fixture.bufferDistance,
      design: {
        mode: 'knndm',
        candidateMethod: 'hierarchical',
        candidateCount: fixture.candidateCount,
        maximumFoldFraction: fixture.maximumFoldFraction
      }
    }
  );
  const expected = getExpectedFoldOutputs(
    fixture.positions,
    fixture.folds,
    fixture.bufferDistance,
    foldCount
  );
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(result[port])).toEqual(expected[port]);
  }
  expect(result.diagnostics![0]).toBe(fixture.diagnostics[0]);
  expect(result.diagnostics![1]).toBe(fixture.diagnostics[1]);
  if (Number.isNaN(fixture.diagnostics[2])) {
    expect(result.diagnostics![2]).toBeNaN();
  } else {
    expect(Number.isFinite(result.diagnostics![2])).toBe(true);
    expect(Math.abs(result.diagnostics![2] - fixture.diagnostics[2])).toBeLessThanOrEqual(
      fixture.objectiveTolerance ?? 2e-5
    );
  }
  expect(result.diagnostics![3]).toBe(fixture.diagnostics[3]);
});

it('reports infeasibility when fewer usable blocks remain than folds', () => {
  const fixture = getResponseFixture('classes');
  fixture.input.mask.fill(0, 5);
  const result = computeSpatialCrossValidationOnCPU(fixture.input, {
    foldCount: 2,
    design: fixture.design
  });
  expect(Array.from(result.folds)).toEqual(fixture.folds.map(() => MISSING_FOLD));
  expect(Array.from(result.counts)).toEqual([0, 0, 0, 0, 0, 0]);
  expect(Array.from(result.status)).toEqual([3, 3]);
  expect(Array.from(result.diagnostics!)).toEqual([2, 1, NaN, NaN]);
});

it('continues treating the missing-key word as an ordinary label in the seeded design', () => {
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions: Float32Array.of(0, 0, 5, 0),
      blocks: Uint32Array.of(7, MISSING_FOLD)
    },
    {foldCount: 2}
  );
  expect(Array.from(result.folds).sort()).toEqual([0, 1]);
  expect(Array.from(result.status)).toEqual([0, 0]);
});

const OPERATION_OUTPUT = {
  folds: 'folds',
  training: 'training',
  testing: 'testing',
  counts: 'counts',
  status: 'status'
};

it('validates the named hierarchy options and its declared prediction row count', () => {
  const design = {
    mode: 'knndm',
    candidateMethod: 'hierarchical',
    predictionPositions: 'predictionPositions',
    predictionRowCount: 1
  } as const;
  const props: SpatialCrossValidationOperationProps = {
    id: 'block-design',
    rowCount: 4,
    foldCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    design,
    output: OPERATION_OUTPUT
  };
  for (const Operation of [
    GPUSpatialCrossValidationOperation,
    CPUSpatialCrossValidationOperation
  ]) {
    expect(() => new Operation({...props, design: {...design, candidates: 'candidates'}})).toThrow(
      /block-design design\.candidates must be omitted with design\.candidateMethod hierarchical/
    );
    expect(() => new Operation({...props, design: {...design, predictionRowCount: 0}})).toThrow(
      /block-design design\.predictionRowCount must be an integer in \[1,/
    );
    expect(() => new Operation({...props, design: {...design, candidateCount: 2}})).toThrow(
      /block-design design\.candidateCount must be an integer in \[1, 1\]/
    );
    expect(() => new Operation({...props, design: {...design, maximumFoldFraction: 0.5}})).toThrow(
      /block-design design\.maximumFoldFraction must be in \(1 \/ foldCount, 1\)/
    );
  }
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const prediction = createTransientView(graph, 'prediction', 'float32x2', 2);
    const operation = new GPUSpatialCrossValidationOperation(props);
    expect(() => operation.createContributor(() => prediction as never)).toThrow(
      /block-design design\.predictionPositions must have 1 rows/
    );
  } finally {
    device.destroy();
  }
});

it('allows seventeen occupied classes in the pure and named CPU forms', () => {
  const rowCount = 17;
  const design = {mode: 'balanced-blocks', responseKind: 'classes', classCount: 17} as const;
  const props: SpatialCrossValidationOperationProps = {
    rowCount,
    foldCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    design: {...design, response: 'response'},
    output: OPERATION_OUTPUT
  };
  expect(() => new CPUSpatialCrossValidationOperation(props)).not.toThrow();
  expect(() => new GPUSpatialCrossValidationOperation(props)).toThrow(
    /spatial-cross-validation design\.classCount must be an integer in \[1, 16\]/
  );
  // Every class appears exactly once, so each contributes one squared deviation per fold.
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions: Float32Array.from({length: rowCount * 2}, (_, element) => element),
      blocks: Uint32Array.from({length: rowCount}, (_, row) => row),
      response: Uint32Array.from({length: rowCount}, (_, row) => row)
    },
    {foldCount: 2, design}
  );
  expect(Array.from(result.diagnostics!)).toEqual([0, 17, 34, NaN]);
  expect(Array.from(result.counts)).toEqual([8, 9, 0, 9, 8, 0]);
});
