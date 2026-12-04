// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  addPointCloudRuleClassificationRecipe,
  getGPUPointCloudRuleClassificationParameterValues,
  GPUPointCloudRuleClassification,
  type GPUPointCloudRuleClassificationProps
} from '../../../src/pointcloud-analysis/rule-classification/index';
import {
  createNullWebGPUDevice,
  createVectorView,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CLIPPED_PLANE_ROWS,
  countFixtureAgreement,
  evaluateRuleFixture,
  HAND_COUNTED_CONFUSION_MATRIX,
  PDAL_RULE_LABELS,
  PDAL_RULE_PIPELINE,
  PDAL_RULE_RETURNS_CSV,
  readFixtureColumns,
  readPDALFixtureLabels,
  RULE_SETTINGS
} from './rule-classification-reference';

function makeValidationFixture(pointCount = 7) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(format: Format, length = 1) =>
    createTransientView(graph, `rule-view-${serial++}`, format, length);
  const props = {
    id: 'rule-test',
    returnNumber: view('uint32', pointCount),
    mask: view('uint32', pointCount),
    parameters: view('float32', 7),
    features: {shapes: view('float32x3', pointCount), status: view('uint32', pointCount)},
    height: {heights: view('float32', pointCount), status: view('uint32', pointCount)},
    ground: {
      kind: 'cloth' as const,
      groundMask: view('uint32', pointCount),
      validity: view('uint32', pointCount),
      status: {complete: view('uint32')}
    },
    plane: {
      sourceRows: view('uint32', 3),
      validity: view('uint32'),
      status: {
        count: view('uint32'),
        requiredCount: view('uint32'),
        overflow: view('uint32'),
        code: view('uint32'),
        iterationCount: view('uint32'),
        converged: view('uint32'),
        iterationLimitReached: view('uint32'),
        approximation: view('uint32')
      }
    },
    output: {
      classifications: view('uint32', pointCount),
      validity: view('uint32', pointCount),
      status: {
        complete: view('uint32'),
        invalidCount: view('uint32'),
        inputIncomplete: view('uint32')
      }
    }
  } satisfies GPUPointCloudRuleClassificationProps;
  return {device, graph, view, props};
}

it('evaluates the explicit PDAL rule labels and hand-counted asymmetric matrix', () => {
  expect(evaluateRuleFixture()).toEqual(PDAL_RULE_LABELS);
  expect(countFixtureAgreement(PDAL_RULE_LABELS)).toEqual(HAND_COUNTED_CONFUSION_MATRIX);
  expect(evaluateRuleFixture({settings: {...RULE_SETTINGS, minimumPlaneSupport: 8}})).toEqual([
    2,
    1,
    1,
    5,
    5,
    1,
    1,
    1,
    5,
    1,
    ...Array(6).fill(0xffffffff),
    1,
    1,
    1
  ]);
  const missing = 0xffffffff;
  expect(evaluateRuleFixture({planeEvidence: 'malformed'})).toEqual([
    2,
    missing,
    missing,
    5,
    5,
    missing,
    1,
    1,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing,
    missing,
    1,
    1,
    1
  ]);
  expect(
    evaluateRuleFixture({planeEvidence: 'clipped', planeSupport: 8, planeRows: CLIPPED_PLANE_ROWS})
  ).toEqual(PDAL_RULE_LABELS.map((label, index) => (index === 9 ? missing : label)));
  expect(evaluateRuleFixture({groundComplete: false})).toEqual(Array(19).fill(0xffffffff));
});

it('checks the PDAL fixture assignments themselves against the hand labels', () => {
  const [reader, ferry, assign, writer] = PDAL_RULE_PIPELINE.pipeline;
  expect(reader).toMatchObject({type: 'readers.text', filename: 'returns.csv'});
  expect(ferry).toMatchObject({type: 'filters.ferry', dimensions: '=>Prediction'});
  expect(assign.type).toBe('filters.assign');
  expect(writer).toMatchObject({
    type: 'writers.text',
    order: 'FixtureRow,Classification,Prediction'
  });

  const predicates = {
    '==': (value: number, bound: number) => value === bound,
    '!=': (value: number, bound: number) => value !== bound,
    '<=': (value: number, bound: number) => value <= bound,
    '>=': (value: number, bound: number) => value >= bound
  };
  // Execute only the fixture's literal assignments and conjunctions of numeric comparisons.
  const assignments = assign.value.map(expression => {
    const assignment = /^Prediction = (\d+)(?: WHERE (.+))?$/.exec(expression);
    if (!assignment) throw new Error(`Invalid fixture assignment: ${expression}`);
    const checks =
      assignment[2]?.split(' && ').map(condition => {
        const match = /^([A-Za-z]+) (==|!=|<=|>=) (-?\d+(?:\.\d+)?)$/.exec(condition);
        if (!match) throw new Error(`Invalid fixture predicate: ${condition}`);
        const test = predicates[match[2] as keyof typeof predicates];
        return (row: Readonly<Record<string, number>>) => {
          if (!Object.hasOwn(row, match[1]))
            throw new Error(`Missing fixture dimension ${match[1]}`);
          return test(row[match[1]], Number(match[3]));
        };
      }) ?? [];
    return {label: Number(assignment[1]), checks};
  });
  const rows = readFixtureColumns(PDAL_RULE_RETURNS_CSV);
  const outputCsv = [
    '"FixtureRow","Classification","Prediction"',
    ...rows
      .map(row => {
        const matched = assignments.filter(({checks}) => checks.every(check => check(row)));
        return [row['FixtureRow'], row['Classification'], matched.at(-1)?.label].join(',');
      })
      .reverse()
  ].join('\n');
  expect(readPDALFixtureLabels(outputCsv)).toEqual(PDAL_RULE_LABELS);
});

it('packs each threshold in WGSL order and refuses values outside the named limits', () => {
  expect(Array.from(getGPUPointCloudRuleClassificationParameterValues(RULE_SETTINGS))).toEqual([
    0.5, 2, 2, 7, 0.5, 1, 2
  ]);
  const refusals = [
    ['minimumBuildingPlanarity', -0.125, 'finite number in \\[0, 1\\]'],
    ['minimumBuildingHeight', 1e100, 'finite number in \\[0, Infinity\\]'],
    ['maximumBuildingReturnNumber', 1.5, 'integer in \\[1, 15\\]'],
    ['minimumPlaneSupport', 2, 'integer in \\[3, 131072\\]'],
    ['maximumVegetationPlanarity', 1.25, 'finite number in \\[0, 1\\]'],
    ['minimumVegetationHeight', NaN, 'finite number in \\[0, Infinity\\]'],
    ['minimumVegetationReturnNumber', 16, 'integer in \\[1, 15\\]']
  ] as const;
  for (const [name, value, limit] of refusals) {
    expect(() =>
      getGPUPointCloudRuleClassificationParameterValues({...RULE_SETTINGS, [name]: value})
    ).toThrow(new RegExp(`^gpu-pointcloud-rule-classification ${name} must be an? ${limit}`));
  }
});

it('refuses nonzero float32 subnormal thresholds and keeps the smallest normal threshold', () => {
  const subnormal = 2 ** -149;
  expect(() =>
    getGPUPointCloudRuleClassificationParameterValues({
      ...RULE_SETTINGS,
      minimumVegetationHeight: subnormal
    })
  ).toThrow(
    /^gpu-pointcloud-rule-classification minimumVegetationHeight must encode zero or a normal float32/
  );
  expect(
    getGPUPointCloudRuleClassificationParameterValues({
      ...RULE_SETTINGS,
      minimumVegetationHeight: 2 ** -126
    })[5]
  ).toBe(2 ** -126);
  expect(
    evaluateRuleFixture({
      settings: {...RULE_SETTINGS, minimumVegetationHeight: subnormal},
      zeroHeightRow: 7
    })[7]
  ).toBe(0xffffffff);
});

it('refuses wrong formats, row counts, status fields and aliases at construction', () => {
  const {device, view, props} = makeValidationFixture();
  try {
    const refusals: [object, RegExp][] = [
      [{returnNumber: view('float32', 7)}, /^rule-test returnNumber must be packed.*uint32/],
      [{returnNumber: view('uint32', 16777217)}, /^rule-test returnNumber.length.*16777216/],
      [{parameters: view('float32', 6)}, /^rule-test parameters must have 7 rows/],
      [{mask: view('uint32', 6)}, /^rule-test mask must have 7 rows/],
      [{features: undefined}, /^rule-test features must supply shapes and status/],
      [
        {features: {...props.features, shapes: view('float32', 7)}},
        /^rule-test features.shapes must be packed.*float32x3/
      ],
      [
        {features: {...props.features, status: view('uint32', 6)}},
        /^rule-test features.status must have 7 rows/
      ],
      [{height: undefined}, /^rule-test height must supply heights and status/],
      [
        {height: {...props.height, heights: view('float32', 6)}},
        /^rule-test height.heights must have 7 rows/
      ],
      [
        {height: {...props.height, status: view('float32', 7)}},
        /^rule-test height.status must be packed.*uint32/
      ],
      [{ground: undefined}, /^rule-test ground must supply groundMask and evidence/],
      [
        {ground: {...props.ground, kind: 'other'}},
        /^rule-test ground.kind must be ground, smrf or cloth/
      ],
      [
        {ground: {...props.ground, groundMask: view('uint32', 6)}},
        /^rule-test ground.groundMask must have 7 rows/
      ],
      [
        {ground: {...props.ground, validity: view('uint32', 6)}},
        /^rule-test ground.validity must have 7 rows/
      ],
      [
        {ground: {...props.ground, status: undefined}},
        /^rule-test ground.status must supply complete/
      ],
      [
        {ground: {...props.ground, status: {complete: view('uint32', 2)}}},
        /^rule-test ground.status.complete must have 1 rows/
      ],
      [{plane: undefined}, /^rule-test plane must supply compact source rows and status/],
      [{plane: {...props.plane, status: undefined}}, /^rule-test plane.status must supply count/],
      [
        {plane: {...props.plane, sourceRows: view('uint32', 131073)}},
        /^rule-test plane.sourceRows.length.*131072/
      ],
      [
        {
          plane: {...props.plane, status: {...props.plane.status, requiredCount: view('uint32', 2)}}
        },
        /^rule-test plane.status.requiredCount must have 1 rows/
      ],
      [
        {
          plane: {
            ...props.plane,
            status: {...props.plane.status, iterationLimitReached: view('uint32', 2)}
          }
        },
        /^rule-test plane.status.iterationLimitReached must have 1 rows/
      ],
      [{output: undefined}, /^rule-test output must supply caller-owned views/],
      [
        {output: {...props.output, validity: view('uint32', 6)}},
        /^rule-test output.validity must have 7 rows/
      ],
      [
        {output: {...props.output, status: undefined}},
        /^rule-test output.status must supply scalar views/
      ],
      [
        {output: {...props.output, status: {...props.output.status, overflow: view('uint32')}}},
        /^rule-test .*output.status.overflow/
      ],
      [
        {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
        /^rule-test output.status.complete must have 1 rows/
      ],
      [
        {output: {...props.output, classifications: props.returnNumber}},
        /^rule-test outputs must not share buffers with inputs: output.classifications conflicts with returnNumber/
      ],
      [
        {output: {...props.output, classifications: props.output.validity}},
        /^rule-test .*output.classifications.*output.validity/
      ]
    ];
    for (const [override, error] of refusals) {
      expect(() => new GPUPointCloudRuleClassification({...props, ...override})).toThrow(error);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots nested ports and declares bounded atomic scatter and packed shape reads', () => {
  const {device, graph, view, props} = makeValidationFixture();
  try {
    const classifier = new GPUPointCloudRuleClassification(props);
    const originalClasses = props.output.classifications;
    props.output.classifications = view('uint32', 1);
    props.features.shapes = view('float32x3', 1);
    props.plane.sourceRows = view('uint32', 0);
    props.ground.status.complete = view('uint32', 2);
    expect(classifier.output.classifications).toBe(originalClasses);
    const nodes = classifier.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(classifier.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('rule-test-scatter-plane-membership')).toContain('atomicStore');
    expect(sources.get('rule-test-scatter-plane-membership')).toContain('index >= liveCount');
    const ruleSource = sources.get('rule-test-evaluate-non-ground-rules');
    const evidenceSource = sources.get('rule-test-check-evidence');
    expect(ruleSource).toContain('shapesOffset + 3u * index + 1u');
    expect(evidenceSource).toContain('groundComplete');
    const thresholdDeclaration = 'var<storage, read> thresholds: array<u32>;';
    expect(ruleSource).toContain(thresholdDeclaration);
    expect(evidenceSource).toContain(thresholdDeclaration);
  } finally {
    device.destroy();
  }
});

it('rejects a chunked feature view even with the correct logical row count', () => {
  const {device, props, view} = makeValidationFixture();
  try {
    const shapes = createVectorView('shape-chunks', 'float32x3', [
      view('float32x3', 3),
      view('float32x3', 4)
    ]);
    expect(
      () =>
        new GPUPointCloudRuleClassification({
          ...props,
          features: {...props.features, shapes}
        })
    ).toThrow(/^rule-test features.shapes must be one packed view/);
  } finally {
    device.destroy();
  }
});

it('declares classifiers with a zero-capacity plane subview at the end of its backing buffer', () => {
  const {device, graph, props, view} = makeValidationFixture(2);
  try {
    const backing = view('uint32');
    const emptyPrefix = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    const classifier = new GPUPointCloudRuleClassification({
      ...props,
      plane: {...props.plane, sourceRows: emptyPrefix}
    });
    const sources = getParsedKernelSources(classifier.getCommandNodes(graph));
    expect(sources.has('rule-test-scatter-plane-membership')).toBe(false);
    expect(sources.has('rule-test-publish-classifications')).toBe(true);
  } finally {
    device.destroy();
  }
});

it('keeps the original reference read-only even when agreement reads the normalized copy', () => {
  const {device, graph, props, view} = makeValidationFixture();
  try {
    const reference = view('uint32', 7);
    const aliasedValidity = graph.createDataView(reference.buffer, {format: 'uint32', length: 4});
    expect(() =>
      addPointCloudRuleClassificationRecipe(graph, {
        id: 'rule-agreement',
        classification: props,
        referenceLabels: {values: reference},
        agreement: {
          confusionMatrix: view('float32', 16),
          support: view('float32', 4),
          precision: view('float32', 4),
          recall: view('float32', 4),
          f1: view('float32', 4),
          intersectionOverUnion: view('float32', 4),
          validity: aliasedValidity,
          overallAccuracy: view('float32'),
          kappa: view('float32'),
          status: {
            validCount: view('uint32'),
            invalidCount: view('uint32'),
            code: view('uint32'),
            complete: view('uint32')
          }
        }
      })
    ).toThrow(
      /^rule-agreement-classify outputs must not share buffers with inputs: validity conflicts with referenceLabels.values/
    );
  } finally {
    device.destroy();
  }
});
