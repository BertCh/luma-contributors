// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  GPUSpatialSyntheticControl,
  type GPUSpatialDifferenceInDifferencesProps,
  type GPUSpatialSyntheticControlFitProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control';
import {
  computeSpatialDifferenceInDifferencesOnCPU,
  computeSpatialSyntheticControlOnCPU,
  isSpatialPlaceboAtLeastAsExtreme
} from '../../../src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit';
import {CPUSpatialSyntheticControlOperation} from '../../../src/gpu-spatial-analysis/synthetic-control/cpu-spatial-synthetic-control-operation';
import {
  GPUSpatialSyntheticControlOperation,
  type SpatialSyntheticControlOperationProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control-operation';
import {readSpatialCausalResult} from '../../../src/gpu-spatial-analysis/synthetic-control/spatial-causal-result';
import {
  getGPUSpatialDifferenceInDifferencesParameterValues,
  getGPUSpatialSyntheticControlParameterValues
} from '../../../src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters';
import {
  createDifferenceViews,
  createSyntheticViews,
  differenceRows,
  DIFFERENCE_OPTIONS,
  DIFFERENCE_ORACLE,
  fitThreeUnitOracle,
  SYNTHETIC_OPTIONS,
  syntheticOutcomes,
  SLOW_SYNTHETIC_OPTIONS,
  slowSyntheticOutcomes,
  ADJACENT_PLACEBO_ERRORS,
  GROUP_CONSTANT_OPTIONS,
  groupConstantDifferenceRows,
  differenceRowsWithCommonLargeOutcome,
  HETEROGENEOUS_OPTIONS,
  heterogeneousDifferenceRows,
  EXTREME_SYNTHETIC_OPTIONS,
  extremeSyntheticOutcomes
} from './spatial-causal-oracle';

const SYNTHETIC_REFUSALS: [
  RegExp,
  (props: GPUSpatialSyntheticControlFitProps, context: KernelAuditContext) => void
][] = [
  [
    /unitCount must be an integer in \[3, 24\]/,
    props => {
      props.unitCount = 25;
    }
  ],
  [
    /periodCount must be an integer in \[2, 128\]/,
    props => {
      props.periodCount = 1;
    }
  ],
  [
    /preTreatmentPeriodCount must be an integer in \[1, 3\]/,
    props => {
      props.preTreatmentPeriodCount = 4;
    }
  ],
  [
    /treatedUnitRow must be an integer in \[0, 2\]/,
    props => {
      props.treatedUnitRow = 3;
    }
  ],
  [
    /maximumIterations must be an integer in \[0, 256\]/,
    props => {
      props.maximumIterations = 257;
    }
  ],
  [
    /outcomes must have 12 rows/,
    (props, context) => {
      props.outcomes = context.view('float32', 11);
    }
  ],
  [
    /parameters must have 1 rows/,
    (props, context) => {
      props.parameters = context.view('float32', 2);
    }
  ],
  [
    /output\.weights must have 3 rows/,
    (props, context) => {
      props.output.weights = context.view('float32', 2);
    }
  ],
  [
    /output\.effects must have 4 rows/,
    (props, context) => {
      props.output.effects = context.view('float32', 5);
    }
  ],
  [
    /output\.counterfactual must have 4 rows/,
    (props, context) => {
      props.output.counterfactual = context.view('float32', 3);
    }
  ],
  [
    /output\.fitErrors.*float32x2/,
    (props, context) => {
      props.output.fitErrors = context.view(
        'float32',
        3
      ) as unknown as typeof props.output.fitErrors;
    }
  ],
  [
    /output\.placeboStatistics must have 3 rows/,
    (props, context) => {
      props.output.placeboStatistics = context.view('float32', 2);
    }
  ],
  [
    /output\.pValue must have 1 rows/,
    (props, context) => {
      props.output.pValue = context.view('float32', 2);
    }
  ],
  [
    /output\.validity must have 3 rows/,
    (props, context) => {
      props.output.validity = context.view('uint32', 2);
    }
  ],
  [
    /output\.status\.converged must have 1 rows/,
    (props, context) => {
      props.output.status.converged = context.view('uint32', 2);
    }
  ],
  [
    /output\.status\.overflow.*supported/,
    (props, context) => {
      Object.assign(props.output.status, {overflow: context.view('uint32', 1)});
    }
  ],
  [
    /output views must use distinct buffers/,
    props => {
      props.output.counterfactual = props.output.effects;
    }
  ],
  [
    /outputs must not share buffers with inputs/,
    props => {
      props.output.pValue = props.parameters;
    }
  ]
];

for (const [message, revise] of SYNTHETIC_REFUSALS) {
  it(`refuses synthetic control construction for ${message.source}`, () => {
    const context = createKernelAuditContext('causal-synthetic-refusal');
    try {
      const props = createSyntheticViews(context);
      revise(props, context);
      expect(() => new GPUSpatialSyntheticControl(props)).toThrow(
        new RegExp(`^spatial-synthetic-control .*${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });
}

const DIFFERENCE_REFUSALS: [
  RegExp,
  (props: GPUSpatialDifferenceInDifferencesProps, context: KernelAuditContext) => void
][] = [
  [
    /unitCount must be an integer in \[4, 256\]/,
    props => {
      props.unitCount = 3;
    }
  ],
  [
    /treatment must have 8 rows/,
    (props, context) => {
      props.treatment = context.view('uint32', 7);
    }
  ],
  [
    /clusterIds.*uint32/,
    (props, context) => {
      props.clusterIds = context.view('float32', 8) as unknown as typeof props.clusterIds;
    }
  ],
  [
    /spatialWeights\.offsets must have 9 rows/,
    (props, context) => {
      props.spatialWeights.offsets = context.view('uint32', 8);
    }
  ],
  [
    /spatialWeights must be a single packed square CSR port/,
    props => {
      Object.assign(props.spatialWeights, {chunks: []});
    }
  ],
  [
    /spatialWeights\.neighbors length must be an integer in \[1, 56\]/,
    (props, context) => {
      props.spatialWeights.neighbors = context.view('uint32', 57);
    }
  ],
  [
    /weights.*length/,
    (props, context) => {
      props.spatialWeights.weights = context.view('float32', 4);
    }
  ],
  [
    /output\.exposure must have 8 rows/,
    (props, context) => {
      props.output.exposure = context.view('float32', 7);
    }
  ],
  [
    /output\.coefficients must have 3 rows/,
    (props, context) => {
      props.output.coefficients = context.view('float32', 2);
    }
  ],
  [
    /output\.standardErrors must have 3 rows/,
    (props, context) => {
      props.output.standardErrors = context.view('float32', 2);
    }
  ],
  [
    /output\.clusterCount must have 1 rows/,
    (props, context) => {
      props.output.clusterCount = context.view('uint32', 2);
    }
  ],
  [
    /spatialWeights\.status\.complete must have 1 rows/,
    (props, context) => {
      props.spatialWeights.status = {complete: context.view('uint32', 2)};
    }
  ],
  [
    /weights\.status\.requiredCount needs.*overflow/,
    (props, context) => {
      props.spatialWeights.status = {requiredCount: context.view('uint32', 1)};
    }
  ]
];

for (const [message, revise] of DIFFERENCE_REFUSALS) {
  it(`refuses spillover DiD construction for ${message.source}`, () => {
    const context = createKernelAuditContext('causal-difference-refusal');
    try {
      const props = createDifferenceViews(context);
      revise(props, context);
      expect(() => new GPUSpatialSyntheticControl(props)).toThrow(
        new RegExp(`^spatial-difference-in-differences.*${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });
}

it('validates both packed tolerance fields and refuses unknown methods', () => {
  expect(() => getGPUSpatialSyntheticControlParameterValues(0)).toThrow(
    /^spatial-synthetic-control tolerance.*finite number/
  );
  expect(() => getGPUSpatialDifferenceInDifferencesParameterValues(Infinity)).toThrow(
    /^spatial-difference-in-differences relativeRankTolerance.*finite number/
  );
  const context = createKernelAuditContext('causal-method');
  try {
    const props = createSyntheticViews(context);
    const invalid = {...props, method: 'unknown'} as unknown as GPUSpatialSyntheticControlFitProps;
    expect(() => new GPUSpatialSyntheticControl(invalid)).toThrow(
      /^spatial-synthetic-control method/
    );
  } finally {
    context.device.destroy();
  }
});

it('retains snapped group and budget and emits gated projection kernels', () => {
  const context = createKernelAuditContext('causal-synthetic-kernels');
  try {
    const props = createSyntheticViews(context);
    props.maximumIterations = 2;
    const firstWeights = props.output.weights;
    const contributor = new GPUSpatialSyntheticControl(props);
    props.maximumIterations = 0;
    props.treatedUnitRow = 0;
    props.output.weights = context.view('float32', 2);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(8);
    const projections = nodes.filter(node => node.id.includes('-project-'));
    expect(projections).toHaveLength(2);
    for (const node of projections) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    expect(contributor.props.output).toHaveProperty('weights', firstWeights);
    const shaders = getGPUCommandNodeKernelSources(nodes)
      .map(({source}) => source)
      .join('\n');
    expect(shaders).toContain('const TREATED_UNIT_ROW = 1u;');
    expect(shaders).toContain('const WEIGHTS_START = 4u;');
    expect(shaders).toContain('candidates[row] - threshold');
    expect(shaders).toContain('dispatch[dispatchOffset + 0u] = 0u;');
    expect(shaders).toContain('atLeastAsExtreme(errors, observed)');
    expect(shaders).toContain('simplexGap(start)');
  } finally {
    context.device.destroy();
  }
});

it('checks positive completeness evidence and keeps the DiD node estimate as an upper bound', () => {
  const context = createKernelAuditContext('causal-difference-kernels');
  try {
    const props = createDifferenceViews(context);
    const contributor = new GPUSpatialSyntheticControl(props);
    props.spatialWeights.status = undefined;
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const shaders = getGPUCommandNodeKernelSources(nodes)
      .map(({source}) => source)
      .join('\n');
    expect(shaders).toContain('source_complete[source_completeOffset] == 0u');
    expect(shaders).toContain('getLoadBalancedContribution');
    expect(shaders).toContain('residual * rows[unit].y / exposureSquare');
  } finally {
    context.device.destroy();
  }
});

it('matches the closed-form nonuniform fit and exhaustive placebo rank on CPU', () => {
  const outcomes = syntheticOutcomes();
  const expected = fitThreeUnitOracle(outcomes, 1);
  const result = computeSpatialSyntheticControlOnCPU(
    {
      outcomes,
      parameters: getGPUSpatialSyntheticControlParameterValues(4e-7)
    },
    {...SYNTHETIC_OPTIONS, maximumIterations: 256}
  );
  expect(expected.weights).toEqual([0.75, 0, 0.25]);
  expect(expected.pValue[0]).toBe(1 / 3);
  for (const [name, values] of Object.entries(expected)) {
    const actual = result[name as keyof typeof expected];
    values.forEach((value, index) => expect(actual[index]).toBeCloseTo(value, 3));
  }
  expect(Array.from(result.validity)).toEqual([1, 1, 1]);
  expect(result.complete[0]).toBe(1);
  expect(result.unresolvedCount[0]).toBe(0);
});

it('reports provisional uniform weights, and withholds inference at a zero-iteration budget', () => {
  const result = computeSpatialSyntheticControlOnCPU(
    {
      outcomes: syntheticOutcomes(),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    },
    {...SYNTHETIC_OPTIONS, maximumIterations: 0}
  );
  expect(Array.from(result.weights)).toEqual([0.5, 0, 0.5]);
  expect(result.iterationCount[0]).toBe(0);
  expect(result.iterationLimitReached[0]).toBe(1);
  expect(result.unresolvedCount[0]).toBe(3);
  expect(result.pValue[0]).toBeNaN();
});

it('counts every all-zero error tie, even with a zero-iteration budget', () => {
  const result = computeSpatialSyntheticControlOnCPU(
    {
      outcomes: new Float32Array(12),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    },
    {...SYNTHETIC_OPTIONS, maximumIterations: 0}
  );
  expect(Array.from(result.fitErrors)).toEqual(new Array(6).fill(0));
  expect(result.converged[0]).toBe(1);
  expect(result.pValue[0]).toBe(1);
});

it('matches the DiD coefficients and clustered errors derived from the panel residuals', () => {
  const rows = differenceRows();
  const result = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...rows,
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    },
    DIFFERENCE_OPTIONS
  );
  for (const [name, values] of Object.entries(DIFFERENCE_ORACLE)) {
    const actual = result[name as keyof typeof DIFFERENCE_ORACLE];
    values.forEach((value, index) => expect(actual[index]).toBeCloseTo(value, 5));
  }
  expect(result.clusterCount[0]).toBe(4);
  expect(result.validity[0]).toBe(1);
  expect(result.complete[0]).toBe(1);
});

it('distinguishes rank deficiency, inadequate cluster support and invalid rows on CPU', () => {
  const rows = {
    ...differenceRows(),
    parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
  };
  const rankLoss = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...rows,
      weights: new Float32Array(rows.weights.length)
    },
    DIFFERENCE_OPTIONS
  );
  expect(rankLoss.validity[0]).toBe(0);
  expect(rankLoss.invalidCount[0]).toBe(0);
  expect(rankLoss.coefficients[1]).toBeNaN();

  const oneCluster = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...rows,
      clusterIds: new Uint32Array(8)
    },
    DIFFERENCE_OPTIONS
  );
  expect(oneCluster.clusterCount[0]).toBe(1);
  expect(oneCluster.validity[0]).toBe(1);
  expect(oneCluster.complete[0]).toBe(0);
  expect(oneCluster.standardErrors[1]).toBeNaN();

  rows.treatment[0] = 2;
  const invalid = computeSpatialDifferenceInDifferencesOnCPU(rows, DIFFERENCE_OPTIONS);
  expect(invalid.invalidCount[0]).toBe(1);
  expect(invalid.validity[0]).toBe(0);
});

it('withholds DiD exposure and estimates from a malformed uploaded CPU weight matrix', () => {
  const rows = differenceRows();
  rows.neighbors[0] = 1; // A self edge in row 1.
  const invalid = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...rows,
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    },
    DIFFERENCE_OPTIONS
  );
  expect(invalid.inputIncomplete[0]).toBe(1);
  expect(invalid.complete[0]).toBe(0);
  expect(Array.from(invalid.exposure).every(Number.isNaN)).toBe(true);
});

it.each([
  2, 257
])('keeps a poor slow-direction fit provisional through all %i CPU updates', maximumIterations => {
  const result = computeSpatialSyntheticControlOnCPU(
    {
      outcomes: slowSyntheticOutcomes(),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    },
    {...SLOW_SYNTHETIC_OPTIONS, maximumIterations}
  );
  expect(result.validity[0]).toBe(1);
  expect(result.iterationCount[0]).toBe(maximumIterations);
  expect(result.iterationLimitReached[0]).toBe(1);
  expect(result.converged[0]).toBe(0);
  expect(result.pValue[0]).toBeNaN();
  expect(result.counterfactual[2]).toBeCloseTo(30 * (1 - 1 / 786432) ** maximumIterations, 4);
});

it('applies the command-node iteration cap only to the GPU graph operation', () => {
  const props: SpatialSyntheticControlOperationProps = {
    ...SLOW_SYNTHETIC_OPTIONS,
    maximumIterations: 257,
    outcomes: 'outcomes',
    parameters: 'parameters',
    output: {
      weights: 'weights',
      counterfactual: 'counterfactual',
      effects: 'effects',
      fitErrors: 'fitErrors',
      placeboStatistics: 'placeboStatistics',
      pValue: 'pValue',
      validity: 'validity',
      status: {
        complete: 'complete',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached',
        unresolvedCount: 'unresolvedCount'
      }
    }
  };
  expect(() => new CPUSpatialSyntheticControlOperation(props)).not.toThrow();
  expect(() => new GPUSpatialSyntheticControlOperation(props)).toThrow(
    /maximumIterations.*\[0, 256\]/
  );
});

it('orders adjacent finite placebo ratios strictly and preserves inclusive zero-denominator ties', () => {
  const {placebo, observed} = ADJACENT_PLACEBO_ERRORS;
  expect(isSpatialPlaceboAtLeastAsExtreme(...placebo, ...observed)).toBe(false);
  expect(isSpatialPlaceboAtLeastAsExtreme(...observed, ...placebo)).toBe(true);
  expect(isSpatialPlaceboAtLeastAsExtreme(0, 1, 0, 2)).toBe(true);
  expect(isSpatialPlaceboAtLeastAsExtreme(0, 0, 0, 0)).toBe(true);
});

it('uses informative pre-contrasts on CPU even beside a common very large outcome', () => {
  const result = computeSpatialSyntheticControlOnCPU(
    {
      outcomes: extremeSyntheticOutcomes(),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    },
    EXTREME_SYNTHETIC_OPTIONS
  );
  expect(result.converged[0]).toBe(1);
  expect(result.validity[0]).toBe(1);
  expect(Array.from(result.weights)).toEqual([0, 1, 0]);
});

it('rejects exactly group-constant nonzero exposure on CPU', () => {
  const result = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...groupConstantDifferenceRows(),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues(1e-7)
    },
    GROUP_CONSTANT_OPTIONS
  );
  expect(result.validity[0]).toBe(0);
  expect(result.complete[0]).toBe(0);
  expect(result.invalidCount[0]).toBe(0);
});

it.each([false, true])('preserves an outcome change beside 2^26 (unequal windows %s)', unequal => {
  const result = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...differenceRowsWithCommonLargeOutcome(unequal),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    },
    {...DIFFERENCE_OPTIONS, periodCount: unequal ? 5 : 4}
  );
  expect(result.complete[0]).toBe(1);
  expect(result.coefficients[1]).toBeCloseTo(unequal ? 1 / 3 : 0.5, 6);
  expect(result.coefficients[2]).toBe(0);
});

function namedDifferenceProps(): Extract<
  SpatialSyntheticControlOperationProps,
  {method: 'difference-in-differences'}
> {
  return {
    ...DIFFERENCE_OPTIONS,
    method: 'difference-in-differences',
    outcomes: 'outcomes',
    parameters: 'parameters',
    treatment: 'treatment',
    clusterIds: 'clusterIds',
    spatialWeights: {offsets: 'offsets', neighbors: 'neighbors', weights: 'spatialWeights'},
    output: {
      exposure: 'exposure',
      coefficients: 'fit',
      standardErrors: 'standardErrors',
      validity: 'validity',
      clusterCount: 'clusterCount',
      status: {
        complete: 'complete',
        invalidCount: 'invalidCount',
        inputIncomplete: 'inputIncomplete'
      }
    }
  };
}

it('refuses upstream unresolved work in the direct, named GPU and named CPU forms', () => {
  const context = createKernelAuditContext('causal-unresolved-source');
  try {
    const direct = createDifferenceViews(context);
    direct.spatialWeights.status = {
      overflow: context.view('uint32', 1),
      unresolvedCount: context.view('uint32', 1)
    };
    expect(() => new GPUSpatialSyntheticControl(direct)).toThrow(
      /weights\.status\.unresolvedCount cannot be qualified/
    );
    const named = namedDifferenceProps();
    const evidence = {overflow: 'sourceOverflow', unresolvedCount: 'sourceUnresolved'};
    named.spatialWeights.status = evidence;
    for (const Operation of [
      GPUSpatialSyntheticControlOperation,
      CPUSpatialSyntheticControlOperation
    ]) {
      expect(() => new Operation(named)).toThrow(
        /spatialWeights\.status\.unresolvedCount cannot be qualified/
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('refuses absent input ports before graph lowering', () => {
  const context = createKernelAuditContext('causal-absent-ports');
  try {
    const direct = createDifferenceViews(context);
    Reflect.deleteProperty(direct.spatialWeights, 'neighbors');
    expect(() => new GPUSpatialSyntheticControl(direct)).toThrow(
      /^spatial-difference-in-differences spatialWeights\.neighbors must be a packed uint32 view/
    );
    const named = namedDifferenceProps();
    for (const Operation of [
      GPUSpatialSyntheticControlOperation,
      CPUSpatialSyntheticControlOperation
    ]) {
      Reflect.deleteProperty(named, 'outcomes');
      expect(() => new Operation(named)).toThrow(
        /inputs\.outcomes must be a non-empty graph value name/
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('labels the DiD result estimand and documents the assumption exposed by heterogeneous effects', () => {
  const {inference, coefficients, ...rows} = computeSpatialDifferenceInDifferencesOnCPU(
    {
      ...heterogeneousDifferenceRows(),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    },
    HETEROGENEOUS_OPTIONS
  );
  const result = readSpatialCausalResult(
    {...namedDifferenceProps(), ...HETEROGENEOUS_OPTIONS},
    {...rows, fit: coefficients}
  );
  expect(result.method).toBe('difference-in-differences');
  if (result.method !== 'difference-in-differences') throw new Error('unexpected result method');
  expect(result.inference).toEqual(inference);
  expect(result.inference.estimand).toContain('at fixed exposure');
  expect(result.inference.assumptions).toContain(
    'The direct treatment effect is common across units and exposure levels.'
  );
  // Individual direct effects of 0 and 2 can induce [direct, spillover] = [0,1].
  expect(Array.from(result.coefficients)).toEqual([-0.5, 0, 1]);
});
