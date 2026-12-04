// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUSpatialInterferenceSensitivity,
  type GPUSpatialInterferenceSensitivityProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/gpu-spatial-interference-sensitivity';
import {
  CPUSpatialInterferenceSensitivityOperation,
  computeSpatialInterferenceSensitivityOnCPU
} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/cpu-spatial-interference-sensitivity-operation';
import {
  GPUSpatialInterferenceSensitivityOperation,
  type SpatialInterferenceSensitivityOperationProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/gpu-spatial-interference-sensitivity-operation';
import {computeSpatialDifferenceInDifferencesOnCPU} from '../../../src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createDifferenceViews} from './spatial-causal-oracle';
import {
  createInterferenceFixture,
  encodeInterferenceNetwork,
  INTERFERENCE_PANEL_OPTIONS,
  recomputeInterferenceFit
} from './interference-sensitivity-oracle';

function createSensitivityViews(context: KernelAuditContext) {
  const {method: _method, spatialWeights, output, ...panel} = createDifferenceViews(context);
  const second = createDifferenceViews(context);
  return {
    ...panel,
    configurations: [
      {spatialWeights, output: {...output, supportCounts: context.view('uint32x4', 1)}},
      {
        spatialWeights: second.spatialWeights,
        output: {...second.output, supportCounts: context.view('uint32x4', 1)}
      }
    ]
  };
}

type SensitivityViews = ReturnType<typeof createSensitivityViews>;
const REFUSALS: [
  RegExp,
  (props: SensitivityViews, context: KernelAuditContext) => GPUSpatialInterferenceSensitivityProps
][] = [
  [/configurations must be an array/, props => ({...props, configurations: null!})],
  [
    /configurations length must be an integer in \[1, 16\]/,
    props => ({
      ...props,
      configurations: []
    })
  ],
  [
    /configurations length must be an integer in \[1, 16\]/,
    props => ({
      ...props,
      configurations: Array(17).fill(props.configurations[0])
    })
  ],
  [
    /configurations\[0\] must supply spatialWeights and output/,
    props => ({
      ...props,
      configurations: Array(1)
    })
  ],
  [
    /configurations\[0\]\.spatialWeights must be a square CSR port/,
    props => {
      props.configurations[0].spatialWeights = null!;
      return props;
    }
  ],
  [
    /configurations\[0\]\.output must be a caller-owned view map/,
    props => {
      props.configurations[0].output = null!;
      return props;
    }
  ],
  [
    /configurations\[0\]\.output\.status must be a map of uint32 scalar views/,
    props => {
      props.configurations[0].output.status = null!;
      return props;
    }
  ],
  [
    /configurations\[0\]\.output\.status\.overflow.*supported/,
    (props, context) => {
      Object.assign(props.configurations[0].output.status, {overflow: context.view('uint32', 1)});
      return props;
    }
  ],
  [
    /configurations\[0\]\.output\.supportCounts must be a view/,
    props => {
      props.configurations[0].output.supportCounts = null!;
      return props;
    }
  ],
  [
    /configurations\[0\]\.output\.supportCounts must have 1 rows/,
    (props, context) => {
      props.configurations[0].output.supportCounts = context.view('uint32x4', 2);
      return props;
    }
  ],
  [
    /configurations\[0\]\.output\.supportCounts.*uint32x4/,
    (props, context) => {
      const {output} = props.configurations[0];
      output.supportCounts = context.view('float32x4', 1) as unknown as typeof output.supportCounts;
      return props;
    }
  ],
  [
    /configurations output views must use distinct buffers/,
    props => {
      props.configurations[1].output.supportCounts = props.configurations[0].output.supportCounts;
      return props;
    }
  ],
  [
    /outputs must not share buffers with inputs.*configurations\[0\].*configurations\[1\]/,
    props => {
      props.configurations[0].output.status.complete =
        props.configurations[1].spatialWeights.status!.complete!;
      return props;
    }
  ]
];

for (const [message, revise] of REFUSALS) {
  it(`refuses construction for ${message.source}`, () => {
    const context = createKernelAuditContext('interference-refusal');
    try {
      const props = revise(createSensitivityViews(context), context);
      expect(() => new GPUSpatialInterferenceSensitivity(props)).toThrow(
        new RegExp(`^spatial-interference-sensitivity ${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });
}

it('rejects missing and aliased support graph destinations in both operation forms', () => {
  const props: SpatialInterferenceSensitivityOperationProps = {
    ...INTERFERENCE_PANEL_OPTIONS,
    outcomes: 'outcomes',
    parameters: 'parameters',
    treatment: 'treatment',
    clusterIds: 'clusterIds',
    configurations: [
      {
        spatialWeights: {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'},
        output: {
          exposure: 'exposure',
          coefficients: 'coefficients',
          standardErrors: 'standardErrors',
          validity: 'validity',
          clusterCount: 'clusterCount',
          supportCounts: '',
          status: {
            complete: 'complete',
            invalidCount: 'invalidCount',
            inputIncomplete: 'inputIncomplete'
          }
        }
      }
    ]
  };
  for (const Operation of [
    GPUSpatialInterferenceSensitivityOperation,
    CPUSpatialInterferenceSensitivityOperation
  ]) {
    const {output} = props.configurations[0];
    output.supportCounts = '';
    expect(() => new Operation(props)).toThrow(
      /^spatial-interference-sensitivity outputs\.configuration-0-supportCounts\.value must be a non-empty graph value name/
    );
    output.supportCounts = output.coefficients;
    expect(() => new Operation(props)).toThrow(
      /^spatial-interference-sensitivity outputs\.configuration-0-supportCounts must name a graph value/
    );
  }
});

it('declares bounded, configuration-local diagnostics from captured views', () => {
  const context = createKernelAuditContext('interference-snapshot');
  const other = createKernelAuditContext('different-graph');
  try {
    const props = createSensitivityViews(context);
    const contributor = new GPUSpatialInterferenceSensitivity(props);
    props.unitCount = 1;
    props.configurations[0].output.supportCounts = other.view('uint32x4', 1);
    props.configurations[0].output.status.inputIncomplete = other.view('uint32', 1);
    props.configurations.splice(1);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(contributor.estimatedCommandNodeCount).toBe(16);
    const diagnosticNodes = nodes.filter(node => node.id.endsWith('-support'));
    expect(diagnosticNodes.map(node => node.id)).toEqual([
      'spatial-interference-sensitivity-configuration-0-support',
      'spatial-interference-sensitivity-configuration-1-support'
    ]);
    for (const node of diagnosticNodes) {
      const source = getGPUCommandNodeKernelSources([node])[0].source;
      expect(source).toContain('unit < 8u');
      expect(source).toContain('inputIncomplete[inputIncompleteOffset] == 0u');
      expect(source).toContain('supportCounts[supportCountsOffset + 3u] = counts.w;');
    }
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(
      /^spatial-interference-sensitivity views must belong to the target graph/
    );
  } finally {
    other.device.destroy();
    context.device.destroy();
  }
});

it('matches hand-derived estimates and an independent dense DiD fit on CPU', () => {
  const {panel, configurations} = createInterferenceFixture();
  const mappings = configurations.map(configuration => ({
    ...encodeInterferenceNetwork(configuration.network, configuration.strength),
    inputIncomplete: configuration.inputIncomplete
  }));
  const fits = computeSpatialInterferenceSensitivityOnCPU(
    {...panel, configurations: mappings},
    INTERFERENCE_PANEL_OPTIONS
  );
  expect(fits).toHaveLength(configurations.length);
  for (const [index, configuration] of configurations.entries()) {
    const expected = recomputeInterferenceFit(panel, configuration);
    const fit = fits[index];
    expect(Array.from(fit.exposure)).toEqual(configuration.exposure);
    expect(Array.from(fit.supportCounts)).toEqual(configuration.supportCounts);
    const exposureScale = Math.max(...expected.exposure) || 1;
    for (const [component, value] of expected.standardErrors.entries()) {
      if (Number.isNaN(value)) expect(fit.standardErrors[component]).toBeNaN();
      else {
        const scale = component === 2 ? exposureScale : 1;
        expect(fit.standardErrors[component] * scale).toBeCloseTo(value * scale, 6);
      }
    }
    for (const output of [
      'validity',
      'clusterCount',
      'complete',
      'invalidCount',
      'inputIncomplete'
    ] as const) {
      expect(Array.from(fit[output])).toEqual(expected[output]);
    }
    for (const coefficients of [configuration.coefficients, expected.coefficients]) {
      for (const [component, value] of coefficients.entries()) {
        if (Number.isNaN(value)) expect(fit.coefficients[component]).toBeNaN();
        else {
          expect(Math.abs(fit.coefficients[component] - value)).toBeLessThanOrEqual(
            5e-7 + 1e-6 * Math.abs(value)
          );
        }
      }
    }
  }
  const standalone = computeSpatialDifferenceInDifferencesOnCPU(
    {...panel, ...mappings[0]},
    INTERFERENCE_PANEL_OPTIONS
  );
  for (const field of ['exposure', 'coefficients', 'standardErrors'] as const) {
    expect(new Uint32Array(fits[0][field].buffer)).toEqual(
      new Uint32Array(standalone[field].buffer)
    );
  }
});

it('distinguishes unqualified support from invalid outcomes and insufficient clusters', () => {
  const {panel, configurations} = createInterferenceFixture();
  const [{network, strength}] = configurations;
  const rows = {...panel, configurations: [encodeInterferenceNetwork(network, strength)]};
  const [oneCluster] = computeSpatialInterferenceSensitivityOnCPU(
    {...rows, clusterIds: new Uint32Array(panel.treatment.length)},
    INTERFERENCE_PANEL_OPTIONS
  );
  expect(Array.from(oneCluster.supportCounts)).toEqual([1, 2, 1, 2]);
  expect(oneCluster.validity[0]).toBe(1);
  expect(oneCluster.complete[0]).toBe(0);
  expect(oneCluster.standardErrors.every(Number.isNaN)).toBe(true);

  panel.outcomes[0] = NaN;
  const [invalidOutcome] = computeSpatialInterferenceSensitivityOnCPU(
    rows,
    INTERFERENCE_PANEL_OPTIONS
  );
  expect(Array.from(invalidOutcome.supportCounts)).toEqual([1, 2, 1, 2]);
  expect(invalidOutcome.invalidCount[0]).toBe(1);
  expect(invalidOutcome.validity[0]).toBe(0);

  panel.treatment[5] = 2;
  const [invalidTreatment] = computeSpatialInterferenceSensitivityOnCPU(
    rows,
    INTERFERENCE_PANEL_OPTIONS
  );
  expect(Array.from(invalidTreatment.supportCounts)).toEqual([0, 0, 0, 0]);
  expect(invalidTreatment.invalidCount[0]).toBe(2);
});

it('refuses a missing CPU configuration before fitting it', () => {
  const {panel} = createInterferenceFixture();
  expect(() =>
    computeSpatialInterferenceSensitivityOnCPU(
      {...panel, configurations: Array(1)},
      INTERFERENCE_PANEL_OPTIONS
    )
  ).toThrow(
    /^spatial-interference-sensitivity configurations\[0\] must supply offsets, neighbors and weights/
  );
});

it('applies the caller rank tolerance to a full-rank but weak exposure column', () => {
  const {panel} = createInterferenceFixture();
  const configuration = {
    network: [[[3, 1]], [[3, 1]], [[4, 1 + 2 ** -15]], [], [], []] as const,
    strength: 1,
    supportCounts: [0, 3, 3, 0],
    exposure: [1, 1, 1 + 2 ** -15, 0, 0, 0],
    coefficients: [NaN, NaN, NaN]
  };
  const mapping = encodeInterferenceNetwork(configuration.network, configuration.strength);
  // The normalized within-group RMS is about 1.02e-5.
  for (const [tolerance, validity] of [
    [1e-4, 0],
    [1e-6, 1]
  ]) {
    panel.parameters[0] = tolerance;
    const expected = recomputeInterferenceFit(panel, configuration);
    const [fit] = computeSpatialInterferenceSensitivityOnCPU(
      {...panel, configurations: [mapping]},
      INTERFERENCE_PANEL_OPTIONS
    );
    expect(expected.validity[0]).toBe(validity);
    expect(fit.validity[0]).toBe(validity);
    expect(Array.from(fit.supportCounts)).toEqual([0, 3, 3, 0]);
  }
});

it('reports malformed CSR arguments at the failing configuration index', () => {
  const {
    panel,
    configurations: [{network, strength}]
  } = createInterferenceFixture();
  const valid = encodeInterferenceNetwork(network, strength);
  for (const [change, message] of [
    [{offsets: undefined}, /offsets must be a Uint32Array/],
    [{neighbors: undefined}, /neighbors must be a Uint32Array/],
    [{weights: undefined}, /weights must be a Float32Array/],
    [{offsets: valid.offsets.subarray(1)}, /offsets must have 7 rows/],
    [{weights: valid.weights.subarray(1)}, /weights must have 6 rows/]
  ] as const) {
    const invalid = {...valid, ...change} as typeof valid;
    expect(() =>
      computeSpatialInterferenceSensitivityOnCPU(
        {...panel, configurations: [valid, invalid]},
        INTERFERENCE_PANEL_OPTIONS
      )
    ).toThrow(
      new RegExp(`^spatial-interference-sensitivity configurations\\[1\\]\\.${message.source}`)
    );
  }
});

it('accepts 17 valid host mappings and rejects an empty configuration array', () => {
  const {
    panel,
    configurations: [{network, strength}]
  } = createInterferenceFixture();
  const mapping = encodeInterferenceNetwork(network, strength);
  const fits = computeSpatialInterferenceSensitivityOnCPU(
    {...panel, configurations: Array.from({length: 17}, () => mapping)},
    INTERFERENCE_PANEL_OPTIONS
  );
  expect(fits).toHaveLength(17);
  for (const fit of fits) {
    expect(Array.from(fit.coefficients)).toEqual([2, 5, 4]);
    expect(Array.from(fit.supportCounts)).toEqual([1, 2, 1, 2]);
  }
  expect(() =>
    computeSpatialInterferenceSensitivityOnCPU(
      {...panel, configurations: []},
      INTERFERENCE_PANEL_OPTIONS
    )
  ).toThrow(/^spatial-interference-sensitivity configurations must be nonempty/);
});
