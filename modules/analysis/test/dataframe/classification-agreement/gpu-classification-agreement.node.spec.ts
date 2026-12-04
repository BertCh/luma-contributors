// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUClassificationAgreement,
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT,
  type GPUClassificationAgreementOutput,
  type GPUClassificationAgreementProps
} from '../../../src/dataframe-analysis/classification-agreement/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ASYMMETRIC_AGREEMENT,
  computeAgreementOracle,
  WEIGHTED_AGREEMENT
} from './classification-agreement-oracle';

it.each([
  {
    fixture: ASYMMETRIC_AGREEMENT,
    // 7 pairs, diagonal 4, chance agreement 24 / 49.
    matrix: [2, 2, 0, 1, 2, 0, 0, 0, 0],
    support: [4, 3, 0],
    precision: [2 / 3, 1 / 2, 0],
    recall: [1 / 2, 2 / 3, 0],
    f1: [4 / 7, 4 / 7, 0],
    intersectionOverUnion: [2 / 5, 2 / 5, 0],
    accuracy: 4 / 7,
    kappa: 4 / 25
  },
  {
    fixture: WEIGHTED_AGREEMENT,
    // Mass 11, diagonal 8, chance agreement 62 / 121.
    matrix: [3, 2, 0, 1, 5, 0, 0, 0, 0],
    support: [5, 6, 0],
    precision: [3 / 4, 5 / 7, 0],
    recall: [3 / 5, 5 / 6, 0],
    f1: [6 / 9, 10 / 13, 0],
    intersectionOverUnion: [3 / 6, 5 / 8, 0],
    accuracy: 8 / 11,
    kappa: 26 / 59
  }
])('matches the hand-computed sklearn conventions for matrix $matrix', expected => {
  const actual = computeAgreementOracle(expected.fixture);
  expect(actual.confusionMatrix).toEqual(expected.matrix);
  expect(actual.support).toEqual(expected.support);
  expect(actual.precision).toEqual(expected.precision);
  expect(actual.recall).toEqual(expected.recall);
  expect(actual.f1).toEqual(expected.f1);
  expect(actual.intersectionOverUnion).toEqual(expected.intersectionOverUnion);
  expect(actual.validity).toEqual([15, 15, 0]);
  expect(actual.overallAccuracy).toEqual([expected.accuracy]);
  expect(actual.kappa[0]).toBeCloseTo(expected.kappa, 14);
  expect(actual.status).toEqual({validCount: 7, invalidCount: 0, complete: 1, code: 0});
});

it('distinguishes a label absent on just one axis from a label absent on both axes', () => {
  const actual = computeAgreementOracle({
    classOrder: [7, 1, 15],
    reference: Uint32Array.of(7),
    prediction: Uint32Array.of(1)
  });
  expect(actual.confusionMatrix).toEqual([0, 1, 0, 0, 0, 0, 0, 0, 0]);
  expect(actual.validity).toEqual([14, 13, 0]);
  expect(actual.kappa).toEqual([0]);
  expect(actual.status).toEqual({validCount: 1, invalidCount: 0, complete: 1, code: 0});
});

function createFixture(rowCount = 7) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let identifier = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'float32' | 'uint32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `test-view-${identifier++}`, format, length);
  const output: GPUClassificationAgreementOutput = {
    confusionMatrix: view('float32', 9),
    support: view('float32', 3),
    precision: view('float32', 3),
    recall: view('float32', 3),
    f1: view('float32', 3),
    intersectionOverUnion: view('float32', 3),
    validity: view('uint32', 3),
    overallAccuracy: view('float32', 1),
    kappa: view('float32', 1),
    status: {
      validCount: view('uint32', 1),
      invalidCount: view('uint32', 1),
      complete: view('uint32', 1),
      code: view('uint32', 1)
    }
  };
  const props = {
    id: 'agreement-test',
    classOrder: [17, 4, 92],
    columns: {
      referenceLabels: {values: view('uint32', rowCount)},
      predictedLabels: {values: view('float32', rowCount)}
    },
    mask: view('uint32', rowCount),
    weights: view('float32', rowCount),
    output
  };
  return {graph, props, view};
}

type Fixture = ReturnType<typeof createFixture>;

const refusals: readonly [string, (fixture: Fixture) => GPUClassificationAgreementProps, string][] =
  [
    [
      'no classes',
      ({props}) => ({...props, classOrder: []}),
      'classOrder.length must be an integer in [1, 64]'
    ],
    [
      'too many classes',
      ({props}) => ({...props, classOrder: Array(65).fill(0)}),
      'classOrder.length must be an integer in [1, 64]'
    ],
    [
      'duplicate class',
      ({props}) => ({...props, classOrder: [17, 4, 17]}),
      'classOrder[2] must be a unique class label'
    ],
    [
      'reserved class',
      ({props}) => ({...props, classOrder: [17, 4, 0xffffffff]}),
      'classOrder[2] must be an integer in [-2147483648, 4294967294]'
    ],
    [
      'fractional class',
      ({props}) => ({...props, classOrder: [17, 4, 1.5]}),
      'classOrder[2] must be an integer in [-2147483648, 4294967294]'
    ],
    [
      'invalid class order',
      ({props}) =>
        ({
          ...props,
          classOrder: undefined
        }) as unknown as GPUClassificationAgreementProps,
      'classOrder must be an array'
    ],
    [
      'no pair',
      ({props}) => ({...props, columns: undefined}) as unknown as GPUClassificationAgreementProps,
      'exactly one of columns and rasterPair is required'
    ],
    [
      'mismatched labels',
      ({props, view}) => ({
        ...props,
        columns: {...props.columns, predictedLabels: {values: view('uint32', 6)}}
      }),
      'columns.predictedLabels.values must have 7 rows'
    ],
    [
      'vector label format',
      ({props, view}) =>
        ({
          ...props,
          columns: {...props.columns, predictedLabels: {values: view('uint32x2', 7)}}
        }) as unknown as GPUClassificationAgreementProps,
      'columns.predictedLabels.values must be packed, uint32-aligned uint32 or sint32 or float32 GPU data'
    ],
    [
      'wrong mask format',
      ({props, view}) =>
        ({
          ...props,
          mask: view('float32', 7)
        }) as unknown as GPUClassificationAgreementProps,
      'mask must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      'short label mask',
      ({props, view}) => ({
        ...props,
        columns: {
          ...props.columns,
          predictedLabels: {...props.columns.predictedLabels, mask: view('uint32', 6)}
        }
      }),
      'columns.predictedLabels.mask must have 7 rows'
    ],
    [
      'short weights',
      ({props, view}) => ({...props, weights: view('float32', 6)}),
      'weights must have 7 rows'
    ],
    [
      'wrong weights format',
      ({props, view}) =>
        ({
          ...props,
          weights: view('uint32', 7)
        }) as unknown as GPUClassificationAgreementProps,
      'weights must be packed, uint32-aligned float32 GPU data'
    ],
    [
      'short matrix',
      ({props, view}) => ({
        ...props,
        output: {...props.output, confusionMatrix: view('float32', 8)}
      }),
      'output.confusionMatrix must have 9 rows'
    ],
    [
      'missing output',
      ({props}) =>
        ({
          ...props,
          output: undefined
        }) as unknown as GPUClassificationAgreementProps,
      'output must supply the caller-owned result views'
    ],
    [
      'missing status',
      ({props}) =>
        ({
          ...props,
          output: {...props.output, status: undefined}
        }) as unknown as GPUClassificationAgreementProps,
      'output.status must supply the caller-owned status views'
    ],
    [
      'wrong status shape',
      ({props, view}) => ({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}
      }),
      'output.status.complete must have 1 rows'
    ],
    [
      'unsupported status',
      ({props, view}) => ({
        ...props,
        output: {...props.output, status: {...props.output.status, overflow: view('uint32', 1)}}
      }),
      'output.status.overflow'
    ],
    [
      'output aliases output',
      ({props}) => ({
        ...props,
        output: {...props.output, recall: props.output.precision}
      }),
      'output.precision'
    ],
    [
      'output aliases input',
      ({props, view}) => ({
        ...props,
        output: {...props.output, support: view('float32', 3)},
        mask: props.output.validity,
        columns: {
          referenceLabels: {values: view('uint32', 3)},
          predictedLabels: {values: view('uint32', 3)}
        },
        weights: undefined
      }),
      'outputs must not share buffers with inputs: output.validity conflicts with mask'
    ]
  ];

it.each(refusals)('refuses %s at construction', (_name, change, message) => {
  expect(() => new GPUClassificationAgreement(change(createFixture()))).toThrow(
    `agreement-test ${message}`
  );
});

it('accepts logically disjoint packed outputs from different dispatches', () => {
  const {props, graph, view} = createFixture();
  const marginalBuffer = view('float32', 4).buffer;
  const matrixBuffer = view('float32', 65).buffer;
  props.output.support = graph.createDataView(marginalBuffer, {format: 'float32', length: 3});
  props.output.overallAccuracy = graph.createDataView(marginalBuffer, {
    format: 'float32',
    byteOffset: 12,
    length: 1
  });
  props.output.confusionMatrix = graph.createDataView(matrixBuffer, {format: 'float32', length: 9});
  props.output.kappa = graph.createDataView(matrixBuffer, {
    format: 'float32',
    byteOffset: 256,
    length: 1
  });
  const contributor = new GPUClassificationAgreement(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(() => graph.add(nodes)).not.toThrow();
});

it('refuses aligned overlap between two class outputs bound in the same dispatch', () => {
  const {props, graph, view} = createFixture();
  const buffer = view('float32', 6).buffer;
  props.output.support = graph.createDataView(buffer, {format: 'float32', length: 3});
  props.output.precision = graph.createDataView(buffer, {
    format: 'float32',
    byteOffset: 12,
    length: 3
  });
  expect(() => new GPUClassificationAgreement(props)).toThrow(
    'agreement-test output.support chunk 0 and output.precision chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('refuses a class output that shares a buffer with the simultaneously bound read-only matrix', () => {
  const {props, graph, view} = createFixture();
  const buffer = view('float32', 67).buffer;
  props.output.confusionMatrix = graph.createDataView(buffer, {format: 'float32', length: 9});
  props.output.support = graph.createDataView(buffer, {
    format: 'float32',
    byteOffset: 256,
    length: 3
  });
  expect(() => new GPUClassificationAgreement(props)).toThrow(
    'agreement-test output.support must not share a buffer with read-only output.confusionMatrix in one dispatch'
  );
});

it('refuses a writable status destination installed by a supported getter during capture', () => {
  const {props, view} = createFixture();
  const original = props.output.status;
  const status = {
    get validCount() {
      Object.defineProperty(this, 'overflow', {value: view('uint32', 1), enumerable: true});
      return original.validCount;
    },
    invalidCount: original.invalidCount,
    complete: original.complete,
    code: original.code
  };
  expect(
    () => new GPUClassificationAgreement({...props, output: {...props.output, status}})
  ).toThrow(
    'agreement-test output.status.overflow was added or removed while output.status was being read'
  );
});

it('caps row count before allocating contributor resources', () => {
  const {props} = createFixture(GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT + 1);
  expect(() => new GPUClassificationAgreement(props)).toThrow(
    'agreement-test rowCount must be an integer in [0, 16777216]'
  );
});

function makeRasterProps(fixture = createFixture(4)) {
  const {props, view} = fixture;
  const {columns: _columns, ...rest} = props;
  return {
    ...rest,
    rasterPair: {
      grid: {width: 2, height: 2, affine: [2, 0, 10, 0, -2, 20], pixelInterpretation: 'area'},
      referenceBand: {
        id: 'reference',
        format: 'uint32',
        storage: {kind: 'buffer', values: view('uint32', 4)}
      },
      predictedBand: {
        id: 'prediction',
        format: 'sint32',
        storage: {kind: 'buffer', values: view('sint32', 4)}
      }
    }
  } satisfies GPUClassificationAgreementProps;
}

it('refuses incompatible raster shape, label calibration and raw nodata', () => {
  const fixture = createFixture(4);
  const props = makeRasterProps(fixture);
  const {rasterPair} = props;
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {...rasterPair, grid: {...rasterPair.grid, height: 3}}
      })
  ).toThrow('agreement-test rasterPair.referenceBand.values must have 6 rows');
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {...rasterPair, predictedBand: {...rasterPair.predictedBand, scale: 2}}
      })
  ).toThrow('agreement-test rasterPair.predictedBand scale and offset must be identity (1 and 0)');
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {...rasterPair, referenceBand: {...rasterPair.referenceBand, noDataValue: -1}}
      })
  ).toThrow(
    'agreement-test rasterPair.referenceBand.noDataValue must be an integer in [0, 4294967295]'
  );
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {...rasterPair, referenceBand: {...rasterPair.referenceBand, id: ''}}
      })
  ).toThrow('agreement-test rasterPair.referenceBand.id must be a nonempty band identifier');
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {
          ...rasterPair,
          predictedBand: {
            id: 'prediction',
            format: 'float32',
            noDataValue: Infinity,
            storage: {kind: 'buffer', values: fixture.view('float32', 4)}
          }
        }
      })
  ).toThrow(
    'agreement-test rasterPair.predictedBand.noDataValue must round to finite float32 or be NaN'
  );
});

it('requires exactly one source pair and honors the packed raster band boundary', () => {
  const fixture = createFixture(4);
  const props = makeRasterProps(fixture);
  const {rasterPair} = props;
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        columns: fixture.props.columns
      } as unknown as GPUClassificationAgreementProps)
  ).toThrow('agreement-test exactly one of columns and rasterPair is required');
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {
          ...rasterPair,
          referenceBand: {...rasterPair.referenceBand, storage: {kind: 'texture'}}
        }
      } as unknown as GPUClassificationAgreementProps)
  ).toThrow('agreement-test rasterPair.referenceBand.storage must be a packed buffer');
  expect(
    () =>
      new GPUClassificationAgreement({
        ...props,
        rasterPair: {...rasterPair, grid: {...rasterPair.grid, width: 0}}
      })
  ).toThrow('agreement-test grid dimensions must be positive integers');
});

it.each([
  0, 7, 519
])('captures class order and bindings and stays within the node budget for %i rows', rowCount => {
  const {props, graph, view} = createFixture(rowCount);
  const originalReference = props.columns.referenceLabels.values;
  const originalStatus = props.output.status.complete;
  const contributor = new GPUClassificationAgreement(props);
  props.classOrder.reverse();
  props.columns.referenceLabels.values = view('uint32', rowCount);
  props.output.status.complete = view('uint32', 1);
  expect(contributor.classOrder).toEqual([17, 4, 92]);
  expect(contributor.output.status.complete).toBe(originalStatus);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const pairKeys = sources.get('agreement-test-pair-keys');
  if (rowCount === 0) {
    expect(pairKeys).toBeUndefined();
  } else {
    const pairNode = nodes.find(node => node.id === 'agreement-test-pair-keys');
    const referenceUse = pairNode?.resources?.[0];
    expect(referenceUse?.usage).toBe('storage-read');
    expect(referenceUse && 'buffer' in referenceUse && referenceUse.buffer).toBe(originalReference);
    expect(pairKeys).toContain('case 17u: { return 0u; }');
    expect(pairKeys).toContain('referenceClass * CLASS_COUNT + predictionClass');
    // Three classes occupy keys 0 through 8, followed by exclusions and malformed pairs.
    expect(pairKeys).toContain('const EXCLUDED_KEY: u32 = 9u;');
    expect(pairKeys).toContain('const INVALID_KEY: u32 = 10u;');
  }
});

it('bounds the declared unweighted histogram path without compiling a GPU program', () => {
  const {props, graph} = createFixture();
  const contributor = new GPUClassificationAgreement({...props, weights: undefined});
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  expect(getParsedKernelSources(nodes).get('agreement-test-publish-matrix')).toContain(
    'f32(counts[countsOffset + index])'
  );
});
