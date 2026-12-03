// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUMGWRBandwidthConfidenceIntervalParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-confidence-intervals/index';
import {createMGWRBandwidthConfidenceIntervalNode} from '../../../src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-nodes';
import {CPUMultiscaleGeographicallyWeightedRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {
  GPUMultiscaleGeographicallyWeightedRegressionOperation,
  type MultiscaleGeographicallyWeightedRegressionOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression-operation';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getReferenceBandwidthBounds,
  makeTwoClusterInput,
  makeWeightedBandwidthEvaluations,
  ROW_COUNT
} from './mgwr-bandwidth-confidence-interval-oracle';

const OPERATION_PROPS: MultiscaleGeographicallyWeightedRegressionOperationProps = {
  rowCount: ROW_COUNT,
  predictorCount: 1,
  kernel: 'bisquare',
  positions: 'positions',
  predictors: 'predictors',
  response: 'response',
  parameters: 'parameters',
  bandwidthCandidates: 'candidates',
  bandwidthCandidateCount: 2,
  bandwidthSelection: {criterion: 'AICc'},
  output: {
    coefficients: 'coefficients',
    fitted: 'fitted',
    selectedBandwidths: 'selected',
    status: {
      codes: 'codes',
      iterationCount: 'iterationCount',
      componentSearchIterationLimitReached: 'componentSearchIterationLimitReached'
    }
  }
};
const FIT_OUTPUTS = [
  'coefficients',
  'fitted',
  'selected',
  'codes',
  'iterationCount',
  'componentSearchIterationLimitReached'
];
const ALL_OUTPUTS = [...FIT_OUTPUTS, 'intervalBounds', 'intervalValidity'];
const INTERVAL_OUTPUT = {bounds: 'intervalBounds', validity: 'intervalValidity'};

function makeOperationInputs(input = makeTwoClusterInput()): Record<string, OperationGraphInput> {
  return {
    positions: {format: 'float32x2', values: input.positions},
    predictors: {format: 'float32', values: input.predictors},
    response: {format: 'float32', values: input.response},
    parameters: {format: 'float32', values: input.parameters},
    candidates: {format: 'float32', values: input.bandwidthCandidates}
  };
}

it('publishes intervals and partial responses from the same sweep with bit-identical fit outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    ...makeOperationInputs(),
    confidenceLevel: {
      format: 'float32' as const,
      values: getGPUMGWRBandwidthConfidenceIntervalParameterValues(0.8)
    }
  };
  for (const maximumIterations of [1, 2] as const) {
    const props = {...OPERATION_PROPS, maximumIterations};
    const enabled = {
      ...props,
      output: {...props.output, partialResponses: 'partialResponses'},
      bandwidthConfidenceInterval: {parameters: 'confidenceLevel', output: INTERVAL_OUTPUT}
    };
    const expected = maximumIterations === 1 ? [65536, 65536, 1, 1] : [1, 1, 1, 1];
    const gpu = await runOperationGraph(device, {
      inputs,
      operations: [new GPUMultiscaleGeographicallyWeightedRegressionOperation(enabled)],
      outputs: [...ALL_OUTPUTS, 'partialResponses']
    });
    const cpu = await runOperationGraph(device, {
      inputs,
      operations: [new CPUMultiscaleGeographicallyWeightedRegressionOperation(enabled)],
      outputs: [...ALL_OUTPUTS, 'partialResponses']
    });
    for (const result of [gpu, cpu]) {
      expect(Array.from(result['intervalBounds'])).toEqual(expected);
      expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
      expect(Array.from(result['iterationCount'])).toEqual([maximumIterations]);
      expect(Array.from(result['codes'])).toEqual(new Array(ROW_COUNT).fill(3));
      // The intercept's first update uses the original responses. Its second update
      // subtracts the preceding sweep's slopes, +1.5 in group A and -1.5 in group B.
      const expectedInterceptPartials =
        maximumIterations === 1
          ? [1, 1, 1, -3, -1, -1, -1, 3]
          : [-0.5, -0.5, -0.5, -1.5, 0.5, 0.5, 0.5, 1.5];
      expect(result['partialResponses']).toHaveLength(ROW_COUNT * 2);
      expectedInterceptPartials.forEach((partial, row) =>
        expect(result['partialResponses'][row * 2]).toBeCloseTo(partial, 6)
      );
    }
    const baseline = await runOperationGraph(device, {
      inputs: makeOperationInputs(),
      operations: [new GPUMultiscaleGeographicallyWeightedRegressionOperation(props)],
      outputs: FIT_OUTPUTS
    });
    const words = ({buffer, byteOffset, length}: Float32Array | Uint32Array | Int32Array) =>
      new Uint32Array(buffer, byteOffset, length);
    for (const port of FIT_OUTPUTS) expect(words(gpu[port]), port).toEqual(words(baseline[port]));
  }
});

it.each([
  {
    name: 'uses half the score difference in the exponent',
    evaluations: makeWeightedBandwidthEvaluations(),
    confidenceLevel: 0.9,
    selectedBandwidth: 40,
    expected: [20, 60]
  },
  {
    name: 'preserves a tail of individually small float32 weights',
    evaluations: Array.from(
      {length: 32},
      (_, index) => [index + 1, index === 0 ? 100 : 134] as const
    ),
    confidenceLevel: 0.999999,
    selectedBandwidth: 1,
    expected: [1, 8]
  }
])('GPU interval publication $name', async ({
  evaluations,
  confidenceLevel,
  selectedBandwidth,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const tableRows = Float32Array.from(evaluations.flat());
  const level = Float32Array.of(confidenceLevel);
  const encodedEvaluations = evaluations.map(
    (_, index) => [tableRows[2 * index], tableRows[2 * index + 1]] as const
  );
  expect(getReferenceBandwidthBounds(encodedEvaluations, level[0], selectedBandwidth)).toEqual(
    expected
  );
  const state = createInputBuffer(device, Uint32Array.of(0, 1));
  const table = createInputBuffer(device, tableRows);
  const workingParameters = createInputBuffer(device, Float32Array.of(1e-6, selectedBandwidth));
  const parameters = createInputBuffer(device, level);
  const bounds = createOutputBuffer(device, 2);
  const validity = createOutputBuffer(device, 1);
  try {
    graph.add(
      createMGWRBandwidthConfidenceIntervalNode(graph, {
        id: 'publication',
        columnCount: 1,
        tableRowCount: evaluations.length,
        state: importGraphBuffer(graph, 'state', state, 'uint32'),
        workingParameters: importGraphBuffer(
          graph,
          'working-parameters',
          workingParameters,
          'float32'
        ),
        evaluations: importGraphBuffer(graph, 'evaluation-table', table, 'float32'),
        interval: {
          parameters: importGraphBuffer(graph, 'level', parameters, 'float32'),
          output: {
            bounds: importGraphBuffer(graph, 'bounds', bounds, 'float32x2'),
            validity: importGraphBuffer(graph, 'validity', validity, 'uint32')
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(bounds)).toEqual(expected);
      expect(await readUint32(validity)).toEqual([1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [state, table, workingParameters, parameters, bounds, validity])
      buffer.destroy();
  }
});

it('both operations capture inherited confidence and output getters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  class IntervalOutput {
    get bounds() {
      return 'intervalBounds';
    }
    get validity() {
      return 'intervalValidity';
    }
  }
  class Interval {
    output = new IntervalOutput();
    get parameters() {
      return 'confidenceLevel';
    }
  }
  const inputs = {
    ...makeOperationInputs({
      ...makeTwoClusterInput(),
      positions: new Float32Array(ROW_COUNT * 2),
      bandwidthCandidates: Float32Array.of(9, 2, 20, 5)
    }),
    confidenceLevel: {format: 'float32' as const, values: Float32Array.of(0.4)}
  };
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [
        new Operation({
          ...OPERATION_PROPS,
          maximumIterations: 1,
          bandwidthConfidenceInterval: new Interval()
        })
      ],
      outputs: ALL_OUTPUTS
    });
    expect(Array.from(result['intervalBounds'])).toEqual([9, 9, 20, 20]);
    expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
  }
});

it('keeps a fitted bandwidth tied with 31 other grid candidates inside the 95% interval', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = makeOperationInputs({
    ...makeTwoClusterInput(),
    positions: new Float32Array(ROW_COUNT * 2),
    bandwidthCandidates: Float32Array.from({length: 64}, (_, index) => 32 - (index % 32))
  });
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [
        new Operation({
          ...OPERATION_PROPS,
          maximumIterations: 1,
          bandwidthCandidateCount: 32,
          bandwidthConfidenceInterval: {output: INTERVAL_OUTPUT}
        })
      ],
      outputs: ALL_OUTPUTS
    });
    expect(Array.from(result['selected'])).toEqual([32, 32]);
    expect(Array.from(result['intervalBounds'])).toEqual([1, 32, 1, 32]);
    expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
  }
});

it('uses all actual golden-section evaluations, including the upper probe and equal bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const goldenDelta = 0.38197;
  const lower = 2;
  const upper = 10;
  // Co-located data make every positive bandwidth's smoother and AICc identical.
  // The search finishes on its first pass, leaving three spare table rows at this budget.
  const expected = [
    ...getReferenceBandwidthBounds([
      [lower + goldenDelta * (upper - lower), 0],
      [upper - goldenDelta * (upper - lower), 0],
      [upper, 0]
    ]),
    ...getReferenceBandwidthBounds([[5, 0]])
  ];
  const inputs = makeOperationInputs({
    ...makeTwoClusterInput(),
    positions: new Float32Array(ROW_COUNT * 2),
    bandwidthCandidates: Float32Array.of(lower, upper, 5, 5)
  });
  const props: MultiscaleGeographicallyWeightedRegressionOperationProps = {
    ...OPERATION_PROPS,
    maximumIterations: 3,
    bandwidthSelection: {
      criterion: 'AICc',
      searchMethod: 'golden-section',
      maximumSearchIterations: 4
    },
    bandwidthConfidenceInterval: {output: INTERVAL_OUTPUT}
  };
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: ALL_OUTPUTS
    });
    expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
    expect(Array.from(result['componentSearchIterationLimitReached'])).toEqual([0, 0]);
    expect(Array.from(result['codes'])).toEqual(new Array(ROW_COUNT).fill(0));
    expect(Array.from(result['iterationCount'])).toEqual([1]);
    expect(result['intervalBounds']).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      expect(Number.isFinite(result['intervalBounds'][index])).toBe(true);
      // Float32 golden interpolation can differ by a few ulps from the float64 formula.
      expect(Math.abs(result['intervalBounds'][index] - value)).toBeLessThan(1e-5);
    }
  }
});

it('publishes the evaluated golden range when a component exhausts its search budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    ...makeOperationInputs({
      ...makeTwoClusterInput(),
      bandwidthCandidates: Float32Array.of(1, 32, 1, 1)
    }),
    fullWeight: {format: 'float32' as const, values: Float32Array.of(1)}
  };
  // The first intercept partial response has zero mean in both groups. All probes have
  // variance 3, but the lower interior (< 16) has trace 2, versus lower trace at the
  // other two probes. The interiors differ in AICc, so one round exhausts the budget.
  const expectedLower = 1 + 0.38197 * 31;
  const props: MultiscaleGeographicallyWeightedRegressionOperationProps = {
    ...OPERATION_PROPS,
    maximumIterations: 1,
    bandwidthSelection: {
      criterion: 'AICc',
      searchMethod: 'golden-section',
      maximumSearchIterations: 1
    },
    bandwidthConfidenceInterval: {parameters: 'fullWeight', output: INTERVAL_OUTPUT}
  };
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: ALL_OUTPUTS
    });
    expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
    expect(Array.from(result['componentSearchIterationLimitReached'])).toEqual([1, 0]);
    expect(Array.from(result['codes'])).toEqual(new Array(ROW_COUNT).fill(3));
    expect(Math.abs(result['intervalBounds'][0] - expectedLower)).toBeLessThan(1e-5);
    expect(Array.from(result['intervalBounds'].slice(1))).toEqual([32, 1, 1]);
  }
});

it('includes a later golden-section probe when it extends the lower interval bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTwoClusterInput();
  const inputs = {
    ...makeOperationInputs({
      ...input,
      response: Float32Array.from(input.response, (value, row) => value + (row < 4 ? 8 : -8)),
      bandwidthCandidates: Float32Array.of(1, 32, 1, 1)
    }),
    fullWeight: {format: 'float32' as const, values: Float32Array.of(1)}
  };
  const goldenDelta = 0.38197;
  const initialUpperInterior = 32 - goldenDelta * 31;
  // The stronger contrast makes the first, local probe win. The next point lies below
  // both initial interiors, also fits each cluster separately, and ties the local probe.
  const laterLowerInterior = 1 + goldenDelta * (initialUpperInterior - 1);
  const props: MultiscaleGeographicallyWeightedRegressionOperationProps = {
    ...OPERATION_PROPS,
    maximumIterations: 1,
    bandwidthSelection: {
      criterion: 'AICc',
      searchMethod: 'golden-section',
      maximumSearchIterations: 2
    },
    bandwidthConfidenceInterval: {parameters: 'fullWeight', output: INTERVAL_OUTPUT}
  };
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: ALL_OUTPUTS
    });
    expect(Array.from(result['intervalValidity'])).toEqual([1, 1]);
    expect(Array.from(result['componentSearchIterationLimitReached'])).toEqual([0, 0]);
    expect(Math.abs(result['intervalBounds'][0] - laterLowerInterior)).toBeLessThan(1e-5);
    expect(Array.from(result['intervalBounds'].slice(1))).toEqual([32, 1, 1]);
  }
});

it.each([
  {indexGridSize: false},
  {indexGridSize: [2, 2]}
] as const)('replays both MGWR captures with index grid $indexGridSize', async ({
  indexGridSize
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const prefixWords = 66; // 256-byte binding prefix plus two words of in-binding offset.
  const sentinel = 123456;
  const port = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    padding = 0
  ) => {
    const packed =
      values instanceof Uint32Array
        ? new Uint32Array(padding + values.length + padding).fill(sentinel)
        : new Float32Array(padding + values.length + padding).fill(sentinel);
    packed.set(values, padding);
    const buffer = device.createBuffer({
      data: packed,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const whole = importGraphBuffer(graph, name, buffer, format);
    return {
      buffer,
      view: graph.createDataView(whole.buffer, {
        format,
        length: values.length / (format === 'float32x2' ? 2 : 1),
        byteOffset: padding * 4
      })
    };
  };
  const input = makeTwoClusterInput();
  const finiteCandidates = Float32Array.of(9, 9, 2, -1, 20, 20, 5, NaN);
  const candidates = port('candidates', 'float32', finiteCandidates);
  const level = port('level', 'float32', Float32Array.of(0.6));
  const bounds = port('bounds', 'float32x2', new Float32Array(4), prefixWords);
  const validity = port('validity', 'uint32', new Uint32Array(2), prefixWords);
  const partials = port('partials', 'float32', new Float32Array(ROW_COUNT * 2), prefixWords);
  const selected = port('selected', 'float32', new Float32Array(2));
  try {
    graph.add(
      new GPUMultiscaleGeographicallyWeightedRegression({
        positions: port('positions', 'float32x2', new Float32Array(ROW_COUNT * 2)).view,
        predictors: port('predictors', 'float32', input.predictors).view,
        response: port('response', 'float32', input.response).view,
        parameters: port('parameters', 'float32', input.parameters).view,
        bandwidthCandidates: candidates.view,
        bandwidthCandidateCount: 4,
        bandwidthSelection: {criterion: 'AICc'},
        bandwidthConfidenceInterval: {
          parameters: level.view,
          output: {bounds: bounds.view, validity: validity.view}
        },
        predictorCount: 1,
        kernel: 'bisquare',
        indexGridSize,
        maximumIterations: 3,
        output: {
          coefficients: port('coefficients', 'float32', new Float32Array(ROW_COUNT * 2)).view,
          fitted: port('fitted', 'float32', new Float32Array(ROW_COUNT)).view,
          selectedBandwidths: selected.view,
          partialResponses: partials.view,
          status: {
            codes: port('codes', 'uint32', new Uint32Array(ROW_COUNT)).view,
            iterationCount: port('iterations', 'uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      let validPartials: number[] | undefined;
      for (const frame of [
        {confidence: 0.6, usable: true},
        {confidence: 0.4, usable: true},
        {confidence: NaN, usable: true},
        {confidence: 0.6, usable: false},
        {confidence: 0.6, usable: true}
      ]) {
        level.buffer.write(Float32Array.of(frame.confidence));
        candidates.buffer.write(frame.usable ? finiteCandidates : new Float32Array(8));
        submitGraph(device, compiled, undefined);
        const actualBounds = await readFloat32(bounds.buffer);
        const actualValidity = await readUint32(validity.buffer);
        const actualPartials = await readFloat32(partials.buffer);
        for (const [array, length] of [
          [actualBounds, 4],
          [actualValidity, 2],
          [actualPartials, ROW_COUNT * 2]
        ] as const) {
          expect(array.slice(0, prefixWords)).toEqual(new Array(prefixWords).fill(sentinel));
          expect(array.slice(prefixWords + length)).toEqual(new Array(prefixWords).fill(sentinel));
        }
        const expected = [
          ...getReferenceBandwidthBounds(
            frame.usable
              ? [
                  [9, 0],
                  [9, 0],
                  [2, 0],
                  [-1, NaN]
                ]
              : [],
            frame.confidence,
            9
          ),
          ...getReferenceBandwidthBounds(
            frame.usable
              ? [
                  [20, 0],
                  [20, 0],
                  [5, 0],
                  [NaN, NaN]
                ]
              : [],
            frame.confidence,
            20
          )
        ];
        expect(actualBounds.slice(prefixWords, prefixWords + 4)).toEqual(expected);
        expect(actualValidity.slice(prefixWords, prefixWords + 2)).toEqual(
          Number.isNaN(expected[0]) ? [0, 0] : [1, 1]
        );
        const captured = actualPartials.slice(prefixWords, prefixWords + ROW_COUNT * 2);
        if (frame.usable) {
          expect(await readFloat32(selected.buffer)).toEqual([9, 20]);
          expect(captured.every(Number.isFinite)).toBe(true);
          validPartials ??= captured;
          expect(captured).toEqual(validPartials);
        } else {
          expect(captured).toEqual(new Array(ROW_COUNT * 2).fill(NaN));
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
