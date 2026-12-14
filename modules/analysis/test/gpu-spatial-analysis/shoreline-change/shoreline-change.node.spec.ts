// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  addShorelineChangeRecipe,
  getGPUShorelineChangeParameterValues,
  GPU_SHORELINE_CHANGE_PARAMETER_LENGTH,
  type GPUShorelineChangeRecipeProps
} from '../../../src/gpu-spatial-analysis/shoreline-change/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  DSAS_STYLE_SHORES,
  EAST_FACING_OVERLAP,
  OBLIQUE_CROSSING,
  PUBLISHED_DSAS_SHORES,
  referenceShorelineChange,
  REPEATED_BASELINE_SHORES,
  TRANSLATING_SHORES,
  TWO_DATE_SHORES,
  WORKED_ENDPOINT_RATE
} from './shoreline-change-oracle';

function createProps({view}: KernelAuditContext): GPUShorelineChangeRecipeProps {
  return {
    id: 'coast-fixture',
    baseline: {positions: view('float32x2', 3), lineOffsets: view('uint32', 2)},
    shorelines: {positions: view('float32x2', 8), lineOffsets: view('uint32', 5)},
    temporalContext: {
      unit: 'second',
      encoding: 'float32-relative',
      epoch: 0n,
      axis: {kind: 'irregular'}
    },
    queryPositions: view('float32x2', 2),
    transectIds: view('uint32', 2),
    radius: view('float32', 1),
    baselineCandidateCapacity: 64,
    pairCapacity: 32,
    dates: view('float32', 4),
    positionalUncertainty: view('float32', 4),
    parameters: view('float32', GPU_SHORELINE_CHANGE_PARAMETER_LENGTH),
    output: {
      transects: {
        positions: view('float32x2', 4),
        lineOffsets: view('uint32', 3),
        validity: view('uint32', 2)
      },
      distances: view('float32', 8),
      validity: view('uint32', 8),
      endpointRate: view('float32x4', 2),
      regressionRate: view('float32x4', 2),
      validCount: view('uint32', 2),
      status: {complete: view('uint32', 1), requiredCandidateCount: view('uint32', 1)}
    }
  };
}

type Refusal = {
  alter: (props: GPUShorelineChangeRecipeProps, context: KernelAuditContext) => void;
  message: string;
};

const refusals: Refusal[] = [
  {
    alter: props => {
      props.baselineLeafCapacity = 3;
    },
    message: 'baselineLeafCapacity must be a power of two'
  },
  {
    alter: props => {
      props.baselineCandidateCapacity = 0;
    },
    message: 'baselineCandidateCapacity must be an integer in [1,'
  },
  {
    alter: props => {
      props.pairCapacity = 0;
    },
    message: 'pairCapacity must be an integer in [1,'
  },
  {
    alter: (props, context) => {
      props.queryPositions = context.view('float32x2', 0);
    },
    message: 'queryPositions rows must be an integer in [1,'
  },
  {
    alter: (props, context) => {
      props.dates = context.view('float32', 0);
    },
    message: 'dates rows must be an integer in [1, 64]'
  },
  {
    alter: (props, context) => {
      props.dates = context.view('float32', 65);
    },
    message: 'dates rows must be an integer in [1, 64]'
  },
  {
    alter: (props, context) => {
      props.baseline.positions = context.view('float32x2', 1);
    },
    message: 'baseline.positions rows must be an integer in [2,'
  },
  {
    alter: (props, context) => {
      props.baseline.lineOffsets = context.view('uint32', 1);
    },
    message: 'baseline.lineOffsets rows must be an integer in [2,'
  },
  {
    alter: (props, context) => {
      props.shorelines.positions = context.view('float32x2', 1);
    },
    message: 'shorelines.positions rows must be an integer in [2,'
  },
  {
    alter: (props, context) => {
      props.shorelines.lineOffsets = context.view('uint32', 1);
    },
    message: 'shorelines.lineOffsets rows must be an integer in [2,'
  },
  {
    alter: (props, context) => {
      props.shorelines.featureOffsets = context.view('uint32', 4);
    },
    message: 'dates must have 3 rows'
  },
  {
    alter: (props, context) => {
      props.radius = context.view('float32', 2);
    },
    message: 'radius must have 1 rows'
  },
  {
    alter: (props, context) => {
      props.transectIds = context.view('uint32', 1);
    },
    message: 'transectIds must have 2 rows'
  },
  {
    alter: (props, context) => {
      props.parameters = context.view('float32', 3);
    },
    message: 'parameters must have 65 rows'
  },
  {
    alter: (props, context) => {
      props.positionalUncertainty = context.view('float32', 2);
    },
    message: 'positionalUncertainty must have 4 rows'
  },
  {
    alter: (props, context) => {
      props.output.distances = context.view('float32', 7);
    },
    message: 'output.distances must have 8 rows'
  },
  {
    alter: (props, context) => {
      props.output.endpointRate = context.view(
        'float32',
        2
      ) as unknown as GraphDataView<'float32x4'>;
    },
    message: 'output.endpointRate must be packed'
  },
  {
    alter: (props, context) => {
      props.output.status.complete = context.view('uint32', 2);
    },
    message: 'output.status.complete must have 1 rows'
  },
  {
    alter: (props, context) => {
      props.output.status.requiredCandidateCount = context.view('uint32', 2);
    },
    message: 'output.status.requiredCandidateCount must have 1 rows'
  },
  {
    alter: (props, context) => {
      Object.assign(props.output.status, {invalidCount: context.view('uint32', 1)});
    },
    message: 'output.status.invalidCount is unsupported'
  },
  {
    alter: props => {
      props.output.validCount = props.transectIds;
    },
    message:
      'outputs must not share buffers with inputs: output.validCount conflicts with transectIds'
  },
  {
    alter: props => {
      props.temporalContext.unit = 'millisecond';
    },
    message: 'does not support millisecond times; it reads second'
  },
  {
    alter: props => {
      props.temporalContext.encoding = 'double-single';
    },
    message: 'does not support double-single times; it reads float32-relative'
  },
  {
    alter: props => {
      props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'};
    },
    message: 'does not support longitude-latitude coordinates'
  }
];

it.each(refusals)('refuses $message before mutating the caller graph', ({alter, message}) => {
  const context = createKernelAuditContext('shoreline-refusal');
  try {
    const props = createProps(context);
    alter(props, context);
    const before = getAuditResourceCounts(context);
    expect(() => addShorelineChangeRecipe(context.graph, props)).toThrow(
      `coast-fixture ${message}`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('packs two-sided t criticals, both reaches and the orientation sign', () => {
  const values = getGPUShorelineChangeParameterValues({
    landwardDistance: 12,
    seawardDistance: 30,
    seawardSide: 'right',
    confidenceLevel: 0.95
  });
  expect(values.length).toBe(65);
  expect(Array.from(values.subarray(0, 3))).toEqual([12, 30, -1]);
  expect(values[3]).toBeCloseTo(12.706204736, 5); // t(1), upper probability 0.975
  expect(values[4]).toBeCloseTo(4.30265273, 6); // t(2), upper probability 0.975
  expect(values[64]).toBeCloseTo(1.998971517, 6); // t(62), upper probability 0.975
  const settings = {landwardDistance: 0, seawardDistance: 30, seawardSide: 'left'} as const;
  expect(() =>
    getGPUShorelineChangeParameterValues({...settings, seawardDistance: Infinity})
  ).toThrow('shoreline-change seawardDistance must be a finite number');
  expect(() => getGPUShorelineChangeParameterValues({...settings, landwardDistance: -1})).toThrow(
    'shoreline-change landwardDistance must be non-negative'
  );
  expect(() => getGPUShorelineChangeParameterValues({...settings, seawardDistance: 1e-60})).toThrow(
    'shoreline-change landwardDistance and seawardDistance must include at least one positive'
  );
  expect(() =>
    getGPUShorelineChangeParameterValues({...settings, seawardSide: 'north' as 'left'})
  ).toThrow('shoreline-change seawardSide must be left or right');
  expect(() => getGPUShorelineChangeParameterValues({...settings, confidenceLevel: 1})).toThrow(
    'shoreline-change confidenceLevel must be in (0, 1)'
  );
  expect(() =>
    getGPUShorelineChangeParameterValues({...settings, confidenceLevel: Number.MIN_VALUE})
  ).toThrow('shoreline-change confidenceLevel must produce positive finite float32');
  expect(() => getGPUShorelineChangeParameterValues(settings, new Float32Array(64))).toThrow(
    'shoreline-change parameter destination must have 65 rows'
  );
});

it('wires original axes, separates loss stages and uses atomic selection before bounded regression', () => {
  const context = createKernelAuditContext('shoreline-declaration');
  try {
    const props = createProps(context);
    const result = addShorelineChangeRecipe(context.graph, props);
    expect(result.outputs.transectIds).toBe(props.transectIds);
    expect(result.outputs.transects.sourceIds).toBe(props.transectIds);
    expect(result.outputs.dates).toBe(props.dates);
    expect(result.outputs.distances).toBe(props.output.distances);
    expect(result.outputs.status.requiredCandidateCount).toBe(
      props.output.status.requiredCandidateCount
    );
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'baseline-referencing',
      'shoreline-intersection',
      'crossing-selection'
    ]);
    expect(result.status.stages[2].status.complete).toBe(props.output.status.complete);
    const kernels = getGPUCommandNodeKernelSources(
      (context.graph as unknown as {nodes: unknown[]}).nodes
    );
    const selectIndex = kernels.findIndex(kernel => kernel.id.includes('select-crossings'));
    const publishIndex = kernels.findIndex(kernel => kernel.id.includes('publish-crossings'));
    const rateIndex = kernels.findIndex(kernel => kernel.id.includes('coast-fixture-rates'));
    expect(selectIndex).toBeGreaterThanOrEqual(0);
    expect(kernels[selectIndex].source).toContain('atomicMax(&keys');
    expect(kernels[selectIndex].source).toContain('crossingKey(dot(other - origin, normal))');
    expect(publishIndex).toBeGreaterThan(selectIndex);
    expect(rateIndex).toBeGreaterThan(publishIndex);
    expect(kernels[rateIndex].source).toContain('const DATE_COUNT: u32 = 4u');
    expect(kernels[rateIndex].source).toContain('result.count - 2u');
    expect(kernels[rateIndex].source).toContain('if (result.count < 3u)');
    const precheck = kernels.find(kernel => kernel.id.includes('check-crossing-coordinates'));
    expect(precheck?.source).toContain('atomicAdd(&unresolvedCoordinates');
    const cast = kernels.find(kernel => kernel.id.includes('cast-transects'));
    expect(cast?.source).toContain('upperBoundSegmentRanks');
  } finally {
    context.device.destroy();
  }
});

it('derives opposite signed translation rates, selects point and overlap hits, and keeps missing rows', () => {
  const [eastbound, northbound, missing] = referenceShorelineChange(TRANSLATING_SHORES);
  expect(eastbound.positions).toEqual([7, -10, 7, 10]);
  expect(northbound.positions).toEqual([40, 7, 20, 7]);
  expect(eastbound.distances).toEqual([5, -5, -1, NaN, -3]);
  expect(northbound.distances).toEqual([-6, 4, 0, NaN, 2]);
  expect(eastbound.endpointRate).toEqual([2, 1, 1, 3]);
  expect(northbound.endpointRate).toEqual([-2, 1, -3, -1]);
  expect(eastbound.regressionRate).toEqual([2, 0, 2, 2]);
  expect(northbound.regressionRate).toEqual([-2, 0, -2, -2]);
  expect(missing.validity).toEqual([0, 0, 0, 0, 0]);
  expect(missing.validCount).toBe(0);
  expect(missing.endpointRate).toEqual([NaN, NaN, NaN, NaN]);
});

it('recovers the synthetic slope and half-width set by construction', () => {
  const [worked] = referenceShorelineChange(DSAS_STYLE_SHORES);
  expect(worked.validCount).toBe(4);
  expect(worked.endpointRate[0]).toBeCloseTo(WORKED_ENDPOINT_RATE, 12);
  expect(worked.endpointRate[1]).toBeCloseTo(5 / 6, 12);
  for (const [index, expected] of [1.34, 0.5, 0.84, 1.84].entries()) {
    expect(worked.regressionRate[index]).toBeCloseTo(expected, 12);
  }
});

it('checks the independent DSAS survey transcription to the printed rate precision', () => {
  const [worked] = referenceShorelineChange(PUBLISHED_DSAS_SHORES);
  expect(worked.validCount).toBe(12);
  expect(worked.endpointRate[0].toFixed(2)).toBe('1.09');
  expect(worked.regressionRate[0].toFixed(2)).toBe('1.34');
  // The published figure prints 0.50. The labeled dates and distances give 0.49130003.
  expect(worked.regressionRate[1]).toBeCloseTo(0.49130003, 7);
  expect(worked.regressionRate[1].toFixed(2)).toBe('0.49');
});

it('independently establishes both overlap endpoints, the oblique crossing, and repeated vertices', () => {
  expect(referenceShorelineChange(EAST_FACING_OVERLAP)[0].distances).toEqual([2]);
  expect(referenceShorelineChange(OBLIQUE_CROSSING)[0].distances[0]).toBeCloseTo(5 / 3, 9);
  const [repeated, invalid] = referenceShorelineChange(REPEATED_BASELINE_SHORES);
  expect(repeated.positions).toEqual([0, 0, 0, 40]);
  expect(repeated.transectValidity).toBe(1);
  expect(repeated.distances).toEqual([1, 5, 9]);
  expect(invalid.transectValidity).toBe(0);
  expect(invalid.validity).toEqual([0, 0, 0]);
});

it('omits OLS with two dated crossings while retaining the analytical endpoint rate', () => {
  const [two] = referenceShorelineChange({...TWO_DATE_SHORES, years: [0, 2, NaN]});
  expect(two.validCount).toBe(2);
  expect(two.endpointRate).toEqual([2, 2.5, -0.5, 4.5]);
  expect(two.regressionRate).toEqual([NaN, NaN, NaN, NaN]);
});
