// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getSpatialBlockRangeParameterValues,
  getSpatialBlockRangeSearchParameters,
  RANGE_SEARCH_STATUS_FIELDS
} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-range-parameters';
import {
  computeSpatialCrossValidationOnCPU,
  CPUSpatialCrossValidationOperation
} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {
  GPUSpatialCrossValidation,
  type GPUSpatialCrossValidationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  KS_BOUNDARY_POSITIONS,
  KS_BOUNDARY_PREDICTIONS,
  KS_BOUNDARY_SEARCH,
  getReferenceRangeKS,
  getReferenceRangeMasks,
  getReferenceRangeObjective,
  MISSING_RANGE_FOLD,
  RANGE_BLOCKS,
  RANGE_FIXTURES,
  RANGE_POSITIONS,
  RANGE_PREDICTIONS,
  RANGE_SEARCH,
  TIED_PREDICTIONS
} from './spatial-block-range-oracle';

type RangeDesign = Extract<NonNullable<GPUSpatialCrossValidationProps['design']>, {mode: 'knndm'}>;

function makeViews(graph: GPUCommandGraph) {
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `range-test-${serial++}`, format, length);
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    predictionPositions: view('float32x2', 4),
    rangeSearch: {...RANGE_SEARCH, maximumIterations: 5},
    diagnostics: view('float32', 6),
    status: {converged: view('uint32', 1)}
  } satisfies RangeDesign;
  const props = {
    id: 'range-test',
    positions: view('float32x2', 4),
    blocks: view('uint32', 4),
    foldCount: 2,
    design,
    output: {
      folds: view('uint32', 4),
      training: view('uint32', 8),
      testing: view('uint32', 8),
      counts: view('uint32', 6),
      status: view('uint32', 2)
    }
  } satisfies GPUSpatialCrossValidationProps;
  return {view, props, design};
}

it('validates range options, packed ports, aliases and status writers during construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const {view, props, design} = makeViews(new GPUCommandGraph(device));
    const {rangeSearch} = design;
    const invalid: {design: Partial<RangeDesign>; message: string}[] = [
      {
        design: {rangeSearch: undefined},
        message: 'design.rangeSearch must supply minimumRange and maximumRange'
      },
      {
        design: {rangeSearch: {...rangeSearch, minimumRange: 0}},
        message: 'design.rangeSearch.minimumRange must be a finite number in ['
      },
      {
        design: {rangeSearch: {...rangeSearch, maximumRange: Infinity}},
        message: 'design.rangeSearch.maximumRange must be a finite number in ['
      },
      {
        design: {rangeSearch: {...rangeSearch, maximumRange: 0.5}},
        message:
          'design.rangeSearch.maximumRange must be greater than or equal to design.rangeSearch.minimumRange'
      },
      {
        design: {rangeSearch: {...rangeSearch, rangeTolerance: -1}},
        message: 'design.rangeSearch.rangeTolerance must be a finite number in ['
      },
      {
        design: {rangeSearch: {...rangeSearch, maximumIterations: 130}},
        message: 'design.rangeSearch.maximumIterations must be an integer in [2, 129]'
      },
      {
        design: {rangeSearch: {...rangeSearch, maximumIterations: 1}},
        message: 'design.rangeSearch.maximumIterations must be an integer in [2, 129]'
      },
      {
        design: {maximumFoldFraction: 0.5},
        message: 'design.maximumFoldFraction must be in (1 / foldCount, 1)'
      },
      {
        design: {candidates: view('uint32', 4)},
        message: 'design.candidates and design.candidateCount must be omitted'
      },
      {
        design: {candidateCount: 1},
        message: 'design.candidates and design.candidateCount must be omitted'
      },
      {
        design: {candidateMethod: 'lloyd'},
        message:
          'design.rangeSearch, design.parameters and design.status require design.candidateMethod continuous-range'
      },
      {
        design: {predictionPositions: view('float32x2', 257)},
        message: 'design.predictionPositions rows must be an integer in [1, 256]'
      },
      {
        design: {predictionPositions: view('float32', 4) as unknown as GraphDataView<'float32x2'>},
        message: 'design.predictionPositions must be packed, uint32-aligned float32x2 GPU data'
      },
      {
        design: {parameters: view('uint32', 4)},
        message: 'design.parameters must have 5 rows'
      },
      {
        design: {parameters: view('float32', 5) as unknown as GraphDataView<'uint32'>},
        message: 'design.parameters must be packed, uint32-aligned uint32 GPU data'
      },
      {design: {diagnostics: view('float32', 5)}, message: 'design.diagnostics must have 6 rows'},
      {
        design: {status: {converged: view('uint32', 2)}},
        message: 'design.status.converged must have 1 rows'
      },
      {
        design: {status: {converged: view('float32', 1) as unknown as GraphDataView<'uint32'>}},
        message: 'design.status.converged must be packed, uint32-aligned uint32 GPU data'
      },
      {
        design: {status: {complete: view('uint32', 1)} as RangeDesign['status']},
        message: 'design.status.complete has no writer'
      },
      {
        design: {
          status: {converged: design.status.converged, approximation: design.status.converged}
        },
        message:
          'design.status.converged and design.status.approximation logical writable byte ranges must not overlap'
      }
    ];
    for (const refusal of invalid) {
      expect(
        () => new GPUSpatialCrossValidation({...props, design: {...design, ...refusal.design}})
      ).toThrow(`range-test ${refusal.message}`);
    }
    expect(
      () => new GPUSpatialCrossValidation({...props, positions: view('float32x2', 65)})
    ).toThrow('range-test design rows must be an integer in [2, 64]');
    expect(() => new GPUSpatialCrossValidation({...props, foldCount: 5})).toThrow(
      'range-test foldCount must be an integer in [2, 4]'
    );
    expect(() => new GPUSpatialCrossValidation({...props, blocks: props.output.folds})).toThrow(
      'range-test outputs must not share buffers with inputs: folds conflicts with blocks'
    );
  } finally {
    device.destroy();
  }
});

it('rejects unowned range status outputs on a groups design', () => {
  const device = createNullWebGPUDevice();
  try {
    const {props, view} = makeViews(new GPUCommandGraph(device));
    const groups = {mode: 'groups' as const};
    expect(() => new GPUSpatialCrossValidation({...props, design: groups})).not.toThrow();
    for (const unexpected of [
      {status: {converged: view('uint32', 1)}},
      {rangeSearch: RANGE_SEARCH},
      {parameters: view('uint32', 5)}
    ]) {
      const design = {...groups, ...unexpected};
      expect(() => new GPUSpatialCrossValidation({...props, design})).toThrow(
        'range-test design.rangeSearch, design.parameters and design.status require design.candidateMethod continuous-range with design.mode knndm'
      );
    }
  } finally {
    device.destroy();
  }
});

it('permits disjoint diagnostics and training slices of one buffer and rejects overlap', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, design, view} = makeViews(graph);
    const shared = view('uint32', 72);
    const diagnostics = graph.createDataView(shared.buffer, {format: 'float32', length: 6});
    const training = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 8,
      byteOffset: 256
    });
    const producer = new GPUSpatialCrossValidation({
      ...props,
      design: {...design, diagnostics},
      output: {...props.output, training}
    });
    expect(() => producer.getCommandNodes(graph)).not.toThrow();
    const overlappingTraining = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 8,
      byteOffset: 16
    });
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, diagnostics},
          output: {...props.output, training: overlappingTraining}
        })
    ).toThrow(
      'range-test training and design.diagnostics logical writable byte ranges must not overlap'
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the range budget and status views and stages packed parameters before search', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, design, view} = makeViews(graph);
    const producer = new GPUSpatialCrossValidation(props);
    design.rangeSearch.maximumIterations = 130;
    design.rangeSearch.minimumRange = 99;
    design.status.converged = view('uint32', 2);
    const captured = producer.props.design as RangeDesign;
    expect(captured.rangeSearch).toEqual({...RANGE_SEARCH, maximumIterations: 5});
    expect(captured.status?.converged?.length).toBe(1);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'range-test-range-parameters-upload',
      'range-test-range-distances',
      'range-test-range-search',
      'range-test-range-publish',
      'range-test-masks',
      'range-test-counts'
    ]);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const search = kernels.find(kernel => kernel.source.includes('fn getKSTail'))?.source;
    expect(search).toContain('const MAXIMUM_ITERATIONS = 5u;');
    expect(search).toContain('if (rank == pooledEnd && cdfNumerator');
    expect(search).toContain('bitcast<f32>(parameters[parametersOffset + 2u])');
    expect(search).toContain('if (span / f32(intervalCount) <= rangeTolerance) { break; }');

    const parameters = getSpatialBlockRangeParameterValues(
      getSpatialBlockRangeSearchParameters(RANGE_SEARCH, 4, 0xffffffff, 0.74)
    );
    expect(Array.from(new Float32Array(parameters.buffer, 0, 3))).toEqual([1, 16, 4]);
    expect(Array.from(parameters.slice(3))).toEqual([0xffffffff, 2]);
  } finally {
    device.destroy();
  }
});

it('shares range validation while applying reference-tier shape limits only to the GPU operation', () => {
  const props: SpatialCrossValidationOperationProps = {
    id: 'range-operation',
    rowCount: 4,
    foldCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    output: {
      folds: 'folds',
      training: 'training',
      testing: 'testing',
      counts: 'counts',
      status: 'status'
    },
    design: {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: 'predictions',
      predictionRowCount: 4,
      rangeSearch: RANGE_SEARCH
    }
  };
  const design = props.design!;
  if (design.mode !== 'knndm') throw new Error('expected kNNDM fixture');
  const manyPredictions = {...props, design: {...design, predictionRowCount: 257}};
  expect(() => new GPUSpatialCrossValidationOperation(manyPredictions)).toThrow(
    'range-operation design.predictionRowCount must be an integer in [1, 256]'
  );
  expect(() => new CPUSpatialCrossValidationOperation(manyPredictions)).not.toThrow();
  expect(() => new GPUSpatialCrossValidationOperation({...props, rowCount: 65})).toThrow(
    'range-operation design rows must be an integer in [2, 64]'
  );
  expect(() => new CPUSpatialCrossValidationOperation({...props, rowCount: 65})).not.toThrow();
  for (const Operation of [
    CPUSpatialCrossValidationOperation,
    GPUSpatialCrossValidationOperation
  ]) {
    expect(() => new Operation({...props, design: {...design, candidates: 'candidates'}})).toThrow(
      'range-operation design.candidates and design.candidateCount must be omitted'
    );
    expect(() => new Operation({...props, design: {...design, rangeSearch: undefined}})).toThrow(
      'range-operation design.rangeSearch must supply minimumRange and maximumRange'
    );
  }
});

it.each([
  {rowCount: 65, predictionCount: 1, expectedCounts: [32, 33, 0, 33, 32, 0]},
  {rowCount: 4, predictionCount: 257, expectedCounts: [2, 2, 0, 2, 2, 0]}
])('computes a CPU design with $rowCount sample rows and $predictionCount predictions', fixture => {
  const {rowCount, predictionCount, expectedCounts} = fixture;
  const positions = Float32Array.from({length: 2 * rowCount}, (_, index) =>
    index % 2 === 0 ? index / 2 : 0
  );
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions,
      blocks: new Uint32Array(rowCount),
      predictionPositions: new Float32Array(predictionCount * 2)
    },
    {
      foldCount: 2,
      design: {mode: 'knndm', candidateMethod: 'continuous-range', rangeSearch: RANGE_SEARCH}
    }
  );
  // Every prediction coincides with the first sample and has distance zero, so D+ = 0.
  expect(Array.from(result.diagnostics!.slice(3))).toEqual([NaN, 0, 1]);
  expect(Array.from(result.counts)).toEqual(expectedCounts);
});

it.each(RANGE_FIXTURES)('$name', fixture => {
  const result = computeSpatialCrossValidationOnCPU(
    {positions: fixture.positions, blocks: RANGE_BLOCKS, predictionPositions: fixture.predictions},
    {
      foldCount: 2,
      bufferDistance: fixture.bufferDistance,
      design: {
        mode: 'knndm',
        candidateMethod: 'continuous-range',
        rangeSearch: fixture.rangeSearch,
        maximumFoldFraction: fixture.maximumFoldFraction
      }
    }
  );
  expect(Array.from(result.folds)).toEqual(fixture.folds);
  const masks = getReferenceRangeMasks(fixture.positions, fixture.folds, fixture.bufferDistance);
  for (const field of ['training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(result[field])).toEqual(masks[field]);
  }
  const diagnostics = result.diagnostics!;
  expect(Array.from(diagnostics)).toEqual(fixture.diagnostics.map(Math.fround));
  expect(RANGE_SEARCH_STATUS_FIELDS.map(field => result.searchStatus![field][0])).toEqual(
    fixture.searchStatus
  );
  const [statistic, pValue] = getReferenceRangeKS(fixture.positions, fixture.predictions);
  expect(diagnostics[4]).toBe(Math.fround(statistic));
  expect(diagnostics[5]).toBe(Math.fround(pValue));
  if (diagnostics[0] === 0) {
    expect(diagnostics[2]).toBe(
      Math.fround(getReferenceRangeObjective(fixture.positions, fixture.predictions, fixture.folds))
    );
  }
});

it('uses the tied one-sided permutation tail to gate deterministic balanced random folds', () => {
  const input = {
    positions: RANGE_POSITIONS,
    blocks: RANGE_BLOCKS,
    predictionPositions: TIED_PREDICTIONS
  };
  const seed = 0xffffffff;
  const options = {
    foldCount: 2,
    seed,
    design: {mode: 'knndm', candidateMethod: 'continuous-range', rangeSearch: RANGE_SEARCH}
  } as const;
  const result = computeSpatialCrossValidationOnCPU(input, options);
  const legacySeededRows = computeSpatialCrossValidationOnCPU(
    {...input, blocks: Uint32Array.of(0, 1, 2, 3)},
    {foldCount: 2, seed}
  );
  expect(result.folds).toEqual(legacySeededRows.folds);
  expect(result.counts).toEqual(Uint32Array.of(2, 2, 0, 2, 2, 0));
  const [statistic, pValue] = getReferenceRangeKS(RANGE_POSITIONS, TIED_PREDICTIONS);
  expect([statistic, pValue]).toEqual([0.25, 0.5]);
  const objective = getReferenceRangeObjective(RANGE_POSITIONS, TIED_PREDICTIONS, result.folds);
  expect(Array.from(result.diagnostics!)).toEqual([0, 0, objective, NaN, statistic, pValue]);
  expect(RANGE_SEARCH_STATUS_FIELDS.map(field => result.searchStatus![field][0])).toEqual([
    0, 1, 0, 0
  ]);
  expect(Array.from(input.blocks)).toEqual([99, 99, 7, MISSING_RANGE_FOLD]);
});

it('falls back when exactly one of twenty pooled labelings attains the observed KS statistic', () => {
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions: KS_BOUNDARY_POSITIONS,
      predictionPositions: KS_BOUNDARY_PREDICTIONS,
      blocks: new Uint32Array(19)
    },
    {
      foldCount: 2,
      design: {mode: 'knndm', candidateMethod: 'continuous-range', rangeSearch: KS_BOUNDARY_SEARCH}
    }
  );
  // The nineteen leave-one-out distances are 1 and the prediction distance is 2.
  // Only putting the sole prediction label at the final rank attains D+ = 1.
  expect(Array.from(result.counts)).toEqual([9, 10, 0, 10, 9, 0]);
  expect(Array.from(result.diagnostics!.slice(3))).toEqual([NaN, 1, Math.fround(0.05)]);
  expect(result.searchStatus?.iterationCount).toEqual(Uint32Array.of(0));
  expect(result.searchStatus?.converged).toEqual(Uint32Array.of(1));
});

it('leaves explicit kNNDM candidates on the discrete objective and lowest-index tie rule', () => {
  const result = computeSpatialCrossValidationOnCPU(
    {
      positions: RANGE_POSITIONS,
      blocks: RANGE_BLOCKS,
      predictionPositions: TIED_PREDICTIONS,
      candidates: Uint32Array.of(0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0)
    },
    {foldCount: 2, design: {mode: 'knndm', candidateMethod: 'lloyd', candidateCount: 3}}
  );
  expect(Array.from(result.folds)).toEqual([0, 1, 0, 1]);
  expect(Array.from(result.diagnostics!)).toEqual([0, 3, 0.25, 1]);
  expect(result.searchStatus).toBeUndefined();
});

it('refuses a per-frame cell ordinal above the CPU safe-integer grid bound with missing folds', () => {
  const result = computeSpatialCrossValidationOnCPU(
    {positions: RANGE_POSITIONS, blocks: RANGE_BLOCKS, predictionPositions: RANGE_PREDICTIONS},
    {
      foldCount: 2,
      design: {
        mode: 'knndm',
        candidateMethod: 'continuous-range',
        rangeSearch: {minimumRange: 2 ** -55, maximumRange: 16}
      }
    }
  );
  expect(Array.from(result.folds)).toEqual(Array(4).fill(MISSING_RANGE_FOLD));
  expect(Array.from(result.diagnostics!)).toEqual([1, 0, NaN, NaN, 1, Math.fround(1 / 70)]);
  expect(Array.from(result.status)).toEqual([3, 3]);
});
