// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type ComputePipeline, Texture} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {
  GPURasterPredictionConfidence,
  type GPURasterPredictionConfidenceProps
} from '../../../src/raster-analysis/prediction-confidence/gpu-raster-prediction-confidence';
import {getGPURasterPredictionConfidenceParameterValues} from '../../../src/raster-analysis/prediction-confidence/prediction-confidence-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  referenceCalibration,
  referenceConfidence,
  referenceNegativeLogLikelihood
} from './prediction-confidence-reference';
import {makeConfidenceOutput} from './prediction-confidence-test-outputs';

const ID = 'confidence-check';

function makeProps(
  context: KernelAuditContext,
  cellCount = 2,
  classCount = 2,
  memberCount = 1,
  binCount = 0,
  fit = false
): GPURasterPredictionConfidenceProps {
  const {view} = context;
  return {
    id: ID,
    grid: makeGPURasterMetadata({width: cellCount, height: 1}),
    input: Array.from({length: memberCount}, (_, member) =>
      Array.from(
        {length: classCount},
        (_, classIndex): GPURasterBand<'float32'> => ({
          id: `member-${member}-class-${classIndex}`,
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', cellCount)}
        })
      )
    ),
    inputKind: fit ? 'logit' : 'probability',
    calibration: binCount
      ? {
          binCount,
          reference: {
            id: 'reference',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', cellCount)}
          },
          temperatureScaling: fit ? {parameters: view('float32', 3)} : undefined
        }
      : undefined,
    output: makeConfidenceOutput(view, cellCount, classCount, memberCount > 1, binCount, fit)
  };
}

it('checks grid, member/class shape and native band layouts before declaring work', () => {
  const context = createKernelAuditContext(ID);
  try {
    const props = makeProps(context);
    const member = props.input[0];
    const band = member[0];
    const wrongBand = {...band, format: 'uint32'};
    const strided = context.graph.createDataView(context.view('float32', 4).buffer, {
      format: 'float32',
      length: 2,
      byteStride: 8
    });
    const cases: [unknown, RegExp][] = [
      [{grid: undefined}, /^confidence-check grid must supply/],
      [{grid: {...props.grid, width: 0}}, /^confidence-check grid dimensions must be positive/],
      [
        {grid: {...props.grid, affine: [1, 0, 0, 0, -1, NaN]}},
        /^confidence-check grid affine must be six finite values/
      ],
      [
        {grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}},
        /^confidence-check grid affine must be invertible/
      ],
      [
        {grid: {...props.grid, width: 4194305}},
        /^confidence-check grid cellCount must be at most 4194304/
      ],
      [{input: null}, /^confidence-check input must be a member-major array/],
      [{input: []}, /^confidence-check memberCount must be an integer in \[1, 16\]/],
      [
        {input: Array(17).fill(member)},
        /^confidence-check memberCount must be an integer in \[1, 16\]/
      ],
      [{input: [[band]]}, /^confidence-check classCount must be an integer in \[2, 32\]/],
      [
        {input: [Array(33).fill(band)]},
        /^confidence-check classCount must be an integer in \[2, 32\]/
      ],
      [
        {
          grid: {...props.grid, width: 2 ** 20},
          input: [Array(32).fill(band), Array(32).fill(band)]
        },
        /^confidence-check input value count must be at most 33554432/
      ],
      [{input: [member, [band]]}, /^confidence-check input\[1\] must contain exactly 2/],
      [
        {input: [[undefined, band]]},
        /^confidence-check input\[0\]\[0\] must be a float32 raster band/
      ],
      [{input: [[wrongBand, band]]}, /^confidence-check input\[0\]\[0\].format must be float32/],
      [
        {input: [[{...band, storage: {kind: 'buffer', values: strided}}, band]]},
        /^confidence-check input\[0\]\[0\].storage.values/
      ],
      [
        {input: [[{...band, storage: {kind: 'buffer', values: context.view('float32', 1)}}, band]]},
        /^confidence-check input\[0\]\[0\] values must cover/
      ],
      [{inputKind: 'scores'}, /^confidence-check inputKind must be probability or logit/],
      [{input: [member, member]}, /^confidence-check output.ensemble is required/],
      [{output: undefined}, /^confidence-check output must supply/]
    ];
    const before = getAuditResourceCounts(context);
    for (const [changes, error] of cases) {
      expect(
        () => new GPURasterPredictionConfidence({...props, ...(changes as object)})
      ).toThrowError(error);
    }
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('rejects invalid output, calibration and temperature ports with named limits', () => {
  const context = createKernelAuditContext(ID);
  try {
    const props = makeProps(context, 2, 2, 2, 4, true);
    const {output, calibration} = props;
    const fit = calibration!.temperatureScaling!;
    const calibrationOutput = output.calibration!;
    const fitOutput = calibrationOutput.temperatureScaling!;
    const withFit = (changes: object) => ({
      ...calibration,
      temperatureScaling: {...fit, ...changes}
    });
    const outputWithFit = (changes: object) => ({
      ...output,
      calibration: {...calibrationOutput, temperatureScaling: {...fitOutput, ...changes}}
    });
    const firstInput = props.input[0][0];
    if (firstInput.storage.kind !== 'buffer') throw new Error('fixture expects a buffer band');
    const cases: [object, RegExp][] = [
      [
        {output: {...output, maximumProbability: context.view('uint32', 2)}},
        /^confidence-check output.maximumProbability .*float32/
      ],
      [
        {output: {...output, margin: context.view('float32', 1)}},
        /^confidence-check output.margin must have at least 2 rows/
      ],
      [
        {output: {...output, maximumProbability: firstInput.storage.values}},
        /^confidence-check outputs must not share buffers with inputs: output.maximumProbability conflicts with input\[0\]\[0\]/
      ],
      [
        {output: {...output, validity: output.argmaxClass}},
        /^confidence-check output.validity must use a distinct output buffer/
      ],
      [
        {
          output: {
            ...output,
            ensemble: {...output.ensemble, meanProbability: context.view('float32', 2)}
          }
        },
        /^confidence-check output.ensemble.meanProbability must have at least 4 rows/
      ],
      [
        {output: {...output, calibration: undefined}},
        /^confidence-check calibration and output.calibration must be supplied together/
      ],
      [
        {calibration: {...calibration, binCount: 0}},
        /^confidence-check calibration.binCount must be an integer in \[1, 64\]/
      ],
      [
        {calibration: {...calibration, binCount: 65}},
        /^confidence-check calibration.binCount must be an integer in \[1, 64\]/
      ],
      [
        {calibration: {...calibration, reference: undefined}},
        /^confidence-check calibration.reference must be a uint32/
      ],
      [
        {calibration: {...calibration, reference: firstInput}},
        /^confidence-check calibration.reference.format must be uint32/
      ],
      [
        {calibration: {...calibration, reference: {...calibration!.reference, scale: 2}}},
        /^confidence-check calibration.reference scale and offset must be 1 and 0/
      ],
      [
        {calibration: {...calibration, reference: {...calibration!.reference, noDataValue: -1}}},
        /^confidence-check calibration.reference.noDataValue must be an integer in \[0, 4294967295\]/
      ],
      [
        {
          output: {
            ...output,
            calibration: {...calibrationOutput, binCounts: context.view('uint32', 3)}
          }
        },
        /^confidence-check output.calibration.binCounts must have at least 4 rows/
      ],
      [
        {calibration: {...calibration, temperatureScaling: undefined}},
        /^confidence-check calibration.temperatureScaling and output.calibration.temperatureScaling must be supplied together/
      ],
      [
        {inputKind: 'probability'},
        /^confidence-check calibration.temperatureScaling requires inputKind logit/
      ],
      [
        {calibration: withFit({maximumIterations: -1})},
        /^confidence-check calibration.temperatureScaling.maximumIterations must be an integer in \[0, 32\]/
      ],
      [
        {calibration: withFit({maximumIterations: 33})},
        /^confidence-check calibration.temperatureScaling.maximumIterations must be an integer in \[0, 32\]/
      ],
      [
        {calibration: withFit({parameters: context.view('uint32', 3)})},
        /^confidence-check calibration.temperatureScaling.parameters .*float32/
      ],
      [
        {calibration: withFit({parameters: context.view('float32', 4)})},
        /^confidence-check calibration.temperatureScaling.parameters must have 3 rows/
      ],
      [
        {output: outputWithFit({status: undefined})},
        /^confidence-check output.calibration.temperatureScaling.status must supply/
      ],
      [
        {
          output: outputWithFit({
            status: {...fitOutput.status, validity: context.view('uint32', 2)}
          })
        },
        /^confidence-check output.calibration.temperatureScaling.status.validity must have 1 rows/
      ],
      [
        {
          output: outputWithFit({
            status: {...fitOutput.status, complete: context.view('uint32', 1)}
          })
        },
        /^confidence-check .*status.complete/
      ]
    ];
    for (const [changes, error] of cases) {
      expect(() => new GPURasterPredictionConfidence({...props, ...changes})).toThrowError(error);
    }
  } finally {
    context.device.destroy();
  }
});

it('packs ordered float32 temperature parameters and refuses out-of-range options', () => {
  const pack = getGPURasterPredictionConfidenceParameterValues;
  expect(pack()).toEqual(new Float32Array([1 / 16, 16, 0.001]));
  expect(pack({minimumTemperature: 2, maximumTemperature: 2, tolerance: 0.5})).toEqual(
    new Float32Array([2, 2, 0.5])
  );
  expect(() => pack({minimumTemperature: NaN})).toThrowError(
    /^raster-prediction-confidence minimumTemperature must be a finite number in \[0.0625, 16\]/
  );
  expect(() => pack({maximumTemperature: 17})).toThrowError(
    /^raster-prediction-confidence maximumTemperature must be a finite number in \[0.0625, 16\]/
  );
  expect(() => pack({minimumTemperature: 3, maximumTemperature: 2})).toThrowError(
    /^raster-prediction-confidence minimumTemperature must be at most maximumTemperature/
  );
  expect(() => pack({tolerance: 0})).toThrowError(
    /^raster-prediction-confidence tolerance must be a finite number in/
  );
});

it('refuses missing raster storage and non-sampled textures for both prediction and reference', () => {
  const context = createKernelAuditContext(ID);
  try {
    const {graph} = context;
    const props = makeProps(context, 2, 2, 1, 4);
    const prediction = props.input[0][0];
    const reference = props.calibration!.reference;
    const makeView = (format: 'r32float' | 'r32uint') =>
      graph.createTextureView(
        graph.createTransientTexture({
          id: format,
          format,
          width: 2,
          height: 1,
          usage: Texture.COPY_DST
        })
      );
    const predictionView = makeView('r32float');
    const referenceView = makeView('r32uint');
    const cases = [
      [
        {input: [[{...prediction, storage: {kind: 'buffer'}}, props.input[0][1]]]},
        'input[0][0].storage.values must be one packed buffer view'
      ],
      [
        {input: [[{...prediction, storage: {kind: 'texture'}}, props.input[0][1]]]},
        'input[0][0].storage.view must be a graph texture view'
      ],
      [
        {
          input: [
            [{...prediction, storage: {kind: 'texture', view: predictionView}}, props.input[0][1]]
          ]
        },
        'input[0][0].storage.view.texture.usage must include Texture.SAMPLE'
      ],
      [
        {calibration: {...props.calibration, reference: {...reference, storage: {kind: 'buffer'}}}},
        'calibration.reference.storage.values must be one packed buffer view'
      ],
      [
        {
          calibration: {...props.calibration, reference: {...reference, storage: {kind: 'texture'}}}
        },
        'calibration.reference.storage.view must be a graph texture view'
      ],
      [
        {
          calibration: {
            ...props.calibration,
            reference: {...reference, storage: {kind: 'texture', view: referenceView}}
          }
        },
        'calibration.reference.storage.view.texture.usage must include Texture.SAMPLE'
      ]
    ] as const;
    const before = getAuditResourceCounts(context);
    for (const [changes, message] of cases) {
      expect(
        () =>
          new GPURasterPredictionConfidence({
            ...props,
            ...changes
          } as unknown as GPURasterPredictionConfidenceProps)
      ).toThrowError(`${ID} ${message}`);
    }
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('preserves graph resources after a conversion dispatch refusal and accepts a same-ID retry', () => {
  const context = createKernelAuditContext(ID);
  try {
    const props = makeProps(context, 524288);
    const unfit = new GPURasterPredictionConfidence(props);
    const before = getAuditResourceCounts(context);
    expect(() => context.graph.add(unfit)).toThrowError(
      /^confidence-check grid.width raster conversion workgroups must be at most 65535/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const corrected = new GPURasterPredictionConfidence({
      ...props,
      grid: {...props.grid, width: 262144, height: 2}
    });
    expect(() => context.graph.add(corrected)).not.toThrow();
    expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before.nodes);
  } finally {
    context.device.destroy();
  }
});

it('captures nested fields and declares audited, correctly sized indirect fit rounds', () => {
  const context = createKernelAuditContext(ID);
  const otherContext = createKernelAuditContext('other-graph');
  try {
    const props = makeProps(context, 289, 32, 16, 64, true);
    const fit = props.calibration!.temperatureScaling!;
    fit.maximumIterations = 32;
    const contributor = new GPURasterPredictionConfidence(props);
    const before = getAuditResourceCounts(otherContext);
    expect(() => contributor.getCommandNodes(otherContext.graph)).toThrowError(
      /^confidence-check views must belong to the target graph/
    );
    expect(getAuditResourceCounts(otherContext)).toEqual(before);
    fit.maximumIterations = 0;
    props.calibration!.binCount = 2;
    props.output.ensemble = undefined;
    props.output.calibration!.temperatureScaling!.status.iterationCount = otherContext.view(
      'uint32',
      1
    );
    (props.input[0] as GPURasterBand<'float32'>[]).pop();
    props.grid.width = 1;

    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const sources = kernels.filter(kernel =>
      /confidence-check-(surfaces|publish-|temperature-|calibration-)/.test(kernel.id)
    );
    expect(sources.length).toBeGreaterThan(100);
    for (const kernel of sources) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    const surface = sources.find(kernel => kernel.id === 'confidence-check-surfaces')!;
    expect(surface.source).toContain('const CELL_COUNT = 289u;');
    expect(surface.source).toContain('const CLASS_COUNT = 32u;');
    expect(surface.source).toContain('const MEMBER_COUNT = 16u;');
    expect(
      sources.find(kernel => kernel.id === 'confidence-check-calibration-contribute')!.source
    ).toContain('const BIN_COUNT = 64u;');
    for (const name of ['surfaces', 'temperature-objective-final', 'calibration-reduce']) {
      const source = sources.find(kernel => kernel.id === `confidence-check-${name}`)!.source;
      expect(new WgslReflect(source).entry.compute, name).toHaveLength(1);
    }
    const gatedNodes = nodes.filter(node => /temperature-(objective|reduce)-\d/.test(node.id));
    expect(gatedNodes).toHaveLength(64);
    for (const node of gatedNodes) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    expect(
      nodes.find(node => node.id === 'confidence-check-temperature-objective-final')!.condition
    ).toBeUndefined();
  } finally {
    context.device.destroy();
    otherContext.device.destroy();
  }
});

it('compiles a graph that orders fit, scaled surfaces, and calibration through their buffer uses', () => {
  const context = createKernelAuditContext(ID);
  Object.defineProperty(context.device, 'props', {
    value: {...context.device.props, _cacheShaders: false, _cachePipelines: false}
  });
  vi.spyOn(context.device, 'createComputePipeline').mockImplementation(
    props => ({id: props.id, hash: '', destroy() {}}) as ComputePipeline
  );
  try {
    const props = makeProps(context, 289, 3, 2, 8, true);
    props.calibration!.temperatureScaling!.maximumIterations = 2;
    const contributor = new GPURasterPredictionConfidence(props);
    context.graph.add(contributor);
    const compiled = context.graph.compile();
    try {
      expect(compiled.preflight.fitsDeviceLimits).toBe(true);
      expect(compiled.preflight.conditionalNodeCount).toBe(4);
      expect(compiled.stats.nodeOrder).toHaveLength(compiled.preflight.nodes.length);
      const stages = [
        'temperature-initialize',
        'temperature-objective-seed',
        'temperature-reduce-seed-1',
        'temperature-seed',
        'temperature-objective-0',
        'temperature-reduce-0-1',
        'temperature-narrow-0',
        'temperature-publish',
        'surfaces',
        'calibration-contribute',
        'calibration-publish'
      ].map(stage => compiled.stats.nodeOrder.indexOf(`${ID}-${stage}`));
      expect(stages.every(position => position >= 0)).toBe(true);
      expect(stages).toEqual([...stages].sort((first, second) => first - second));
      expect(compiled.stats.nodeOrder.length).toBeLessThanOrEqual(
        contributor.estimatedCommandNodeCount
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    context.device.destroy();
  }
});

it('has hand-checkable float64 confidence, ties, and equal-mean disagreement', () => {
  const uniform = referenceConfidence([[0.25, 0.25, 0.25, 0.25]], 'probability');
  expect(uniform).toMatchObject({
    argmaxClass: 0,
    maximumProbability: 0.25,
    margin: 0,
    normalizedEntropy: 1
  });
  expect(referenceConfidence([[0, 1, 0, 0]], 'probability')).toMatchObject({
    argmaxClass: 1,
    maximumProbability: 1,
    margin: 1,
    normalizedEntropy: 0
  });
  expect(referenceConfidence([[0, 0.5, 0.5, 0]], 'probability')).toMatchObject({
    argmaxClass: 1,
    maximumProbability: 0.5,
    margin: 0
  });
  const agreement = referenceConfidence(
    [
      [0.5, 0.5],
      [0.5, 0.5]
    ],
    'probability'
  );
  const disagreement = referenceConfidence(
    [
      [1, 0],
      [0, 1]
    ],
    'probability'
  );
  expect(agreement.meanProbability).toEqual(disagreement.meanProbability);
  expect(agreement).toMatchObject({
    expectedEntropy: Math.LN2,
    mutualInformation: 0,
    variationRatio: 0
  });
  expect(disagreement).toMatchObject({
    predictiveEntropy: Math.LN2,
    expectedEntropy: 0,
    mutualInformation: Math.LN2,
    variationRatio: 0.5
  });
  expect(referenceConfidence([[10000, 9999]], 'logit').maximumProbability).toBeCloseTo(
    1 / (1 + Math.exp(-1)),
    14
  );
  expect(
    referenceConfidence(
      [
        [1, 0],
        [NaN, 1]
      ],
      'probability'
    )
  ).toMatchObject({argmaxClass: 0xffffffff, validity: 0});
});

it('matches hand-computed calibration bins, unhalved Brier and stable labeled likelihood', () => {
  const cells = [
    [0.5, 0.5],
    [0.75, 0.25],
    [0, 1],
    [0, 0],
    [1, 0]
  ].map(value => referenceConfidence([value], 'probability'));
  expect(referenceCalibration(cells, [0, 1, 1, 0, 0xffffffff], 4)).toMatchObject({
    binCounts: [0, 0, 1, 2],
    meanConfidence: [NaN, NaN, 0.5, 0.875],
    accuracy: [NaN, NaN, 1, 0.5],
    validCount: 3,
    expectedCalibrationError: 1.25 / 3,
    maximumCalibrationError: 0.5,
    brierScore: 1.625 / 3
  });
  expect(referenceNegativeLogLikelihood([[[1000, -1000]]], [1], 1)).toBe(2000);
  expect(
    referenceNegativeLogLikelihood(
      [
        [
          [1000, -1000],
          [-1000, 1000]
        ]
      ],
      [1],
      1
    )
  ).toBe(Math.LN2);
  const labels = [0, 0, 0, 1];
  const logits = labels.map(() => [[2, 0]]);
  const optimum = 2 / Math.log(3);
  const loss = referenceNegativeLogLikelihood(logits, labels, optimum);
  expect(loss).toBeCloseTo(-0.75 * Math.log(0.75) - 0.25 * Math.log(0.25), 14);
  expect(loss).toBeLessThan(referenceNegativeLogLikelihood(logits, labels, optimum + 0.25));
  expect(loss).toBeLessThan(referenceNegativeLogLikelihood(logits, labels, optimum - 0.25));
});

it('uses stored confidence for binning and retains a true-class exponential tail in the oracle', () => {
  const prediction = referenceConfidence([[0.75, 0.25 + 2 ** -25]], 'probability');
  expect(prediction.maximumProbability).toBeLessThan(0.75);
  expect(Math.fround(prediction.maximumProbability)).toBe(0.75);
  expect(referenceCalibration([prediction], [0], 4).binCounts).toEqual([0, 0, 0, 1]);
  const loss = referenceNegativeLogLikelihood([[[0, -40]]], [0], 1);
  expect(loss).toBeGreaterThan(0);
  expect(loss).toBe(Math.log1p(Math.exp(-40)));
});

it('ranks an ensemble with unequal softmax tails even when its published means coincide', () => {
  const prediction = referenceConfidence(
    [
      [4, 0],
      [-16, 0]
    ],
    'logit',
    1 / 16
  );
  expect(prediction.meanProbability).toEqual([0.5, 0.5]);
  expect(prediction.argmaxClass).toBe(1);
  expect(Math.abs(prediction.margin / Math.exp(-64) - 1)).toBeLessThan(1e-14);
  expect(referenceCalibration([prediction], [0], 1).accuracy).toEqual([0]);
});
