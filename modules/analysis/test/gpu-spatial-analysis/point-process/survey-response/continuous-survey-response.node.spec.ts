// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeContinuousSurveyResponseOnCPU,
  GPUContinuousSurveyResponse,
  type GPUContinuousSurveyResponseProps
} from '../../../../src/gpu-spatial-analysis/point-process/survey-response/index';
import {computeSpatialSampleLocalVarianceOnCPU} from '../../../../src/gpu-spatial-analysis/point-process/survey-sample/cpu-spatial-sample-local-variance-operation';
import {
  getGPUSpatialSampleLocalVarianceParameterValues,
  GPUSpatialSampleLocalVariance
} from '../../../../src/gpu-spatial-analysis/point-process/survey-sample/gpu-spatial-sample-local-variance';
import {
  auditKernelCase,
  formatKernelAuditFindings,
  getKernelAuditResultFailures
} from '../../../analysis-core/kernel-audit/kernel-audit-runner';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {estimateSurveyVarianceOnCPU} from '../survey-sample-reference';
import {
  enumerateSurveyInclusionProbabilities,
  getConstantWeightedVarianceDraws,
  getReserveTraversalDraw,
  getSurveyPhaseDraw,
  getUnitStratum,
  getVarianceFixture,
  LEGACY_PHASE_DRAWS,
  MISSING_ROW,
  PHASE_DRAWS,
  RESERVE_TRAVERSAL_CASES,
  SURVEY_SHAPE
} from './continuous-survey-response-reference';

it('enumerates distinct unit inclusion over all four independent phase pairs', () => {
  const marginal = enumerateSurveyInclusionProbabilities();
  expect([...marginal]).toEqual([0.5, 0.5, 0, 0.5, 0, 0.5, 0.75, 0.5, 0.5, 0.5, 0.75, 0.5]);
  // Over the four draws, the HT total of a constant equals the ten responding units.
  // The two permanent nonrespondents have zero probability and fall outside this estimand.
  let total = 0;
  for (const draw of PHASE_DRAWS) {
    const input = getSurveyPhaseDraw(draw.phases);
    const output = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
    expect([...output.sourceRows]).toEqual([
      ...draw.sourceRows,
      ...Array.from({length: 6 - draw.units.length}, () => MISSING_ROW)
    ]);
    expect([...output.strata.subarray(0, draw.units.length)]).toEqual(
      draw.units.map(getUnitStratum)
    );
    expect([...output.inclusionProbabilities.subarray(0, draw.units.length)]).toEqual(
      draw.units.map(unit => marginal[unit])
    );
    expect(output.status.count[0]).toBe(draw.units.length);
    expect(output.status.requiredCount[0]).toBe(draw.units.length);
    expect(output.status.overflow[0]).toBe(0);
    expect(output.status.complete[0]).toBe(Number(draw.shortfall === 0));
    expect(output.status.unresolvedCount[0]).toBe(draw.shortfall);
    expect(output.status.inputIncomplete[0]).toBe(0);
    for (const probability of output.inclusionProbabilities.subarray(0, draw.units.length)) {
      expect(probability > 0 && probability <= 1).toBe(true);
      total += 1 / probability;
    }
  }
  expect(total / PHASE_DRAWS.length).toBeCloseTo(10, 13);
});

it('distinguishes a valid local estimate from exact finite design variance', () => {
  const {draws, designVariance} = getConstantWeightedVarianceDraws();
  expect(draws.map(draw => draw.total)).toEqual([3, 4, 4, 4]);
  expect(designVariance).toBe(3 / 16);
  for (const {positions, values, probabilities, total} of draws) {
    const local = computeSpatialSampleLocalVarianceOnCPU(
      positions,
      values,
      probabilities,
      'constant-weighted-response',
      7
    );
    expect(local.status.invalidCount[0]).toBe(0);
    expect(local.validity[0]).toBe(Number(total === 4));
    if (total === 4) {
      expect(local.variance[0]).toBe(0);
    } else {
      expect(local.variance[0]).toBeNaN();
    }
  }
});

it.each(PHASE_DRAWS.slice(0, 2))('resolves variance availability in stratum 0 on $name', draw => {
  const input = getSurveyPhaseDraw(draw.phases);
  const units = draw.units.filter(unit => getUnitStratum(unit) === 0);
  const {positions, values} = getVarianceFixture(units);
  const output = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  const probabilities = Float32Array.from(
    [...output.inclusionProbabilities].filter((_, row) => output.strata[row] === 0)
  );
  const variance = computeSpatialSampleLocalVarianceOnCPU(
    positions,
    values,
    probabilities,
    'finite-response-variance',
    7
  );
  expect(variance.status.invalidCount[0]).toBe(0);
  if (draw.shortfall > 0) {
    expect(variance.validity[0]).toBe(0);
    expect(variance.variance[0]).toBeNaN();
  } else {
    const expected = estimateSurveyVarianceOnCPU(positions, values, probabilities);
    expect(expected).toBeGreaterThan(0);
    expect(variance.validity[0]).toBe(1);
    expect(variance.variance[0]).toBeCloseTo(expected, 6);

    const unknown = computeContinuousSurveyResponseOnCPU(
      {...input, inclusionProbabilities: undefined},
      SURVEY_SHAPE
    );
    const unknownProbabilities = Float32Array.from(
      [...unknown.inclusionProbabilities].filter((_, row) => unknown.strata[row] === 0)
    );
    const missing = computeSpatialSampleLocalVarianceOnCPU(positions, values, unknownProbabilities);
    expect(missing.status.invalidCount[0]).toBe(4);
    expect(missing.validity[0]).toBe(0);
    expect(missing.variance[0]).toBeNaN();
  }
});

it('requires a full population for the explicit finite census shortcut', () => {
  const positions = Float32Array.of(0, 0);
  const values = Float32Array.of(2);
  const probabilities = Float32Array.of(1);
  const compute = (populationCount?: number) =>
    computeSpatialSampleLocalVarianceOnCPU(
      positions,
      values,
      probabilities,
      'certainty',
      populationCount
    );
  expect(compute().variance[0]).toBe(0);
  expect(compute(1).variance[0]).toBe(0);
  expect(compute(2).variance[0]).toBeNaN();
  expect(compute(2).validity[0]).toBe(0);
  expect(compute(2).status.invalidCount[0]).toBe(0);
  expect(compute(0).validity[0]).toBe(0);
  expect([...getGPUSpatialSampleLocalVarianceParameterValues(2)]).toEqual([2]);
  expect(() => getGPUSpatialSampleLocalVarianceParameterValues(0, 'certainty')).toThrow(
    /^certainty populationCount must be an integer in \[1, 4294967295\]/
  );
});

it('requires exactly one packed uint32 parameter row for local variance', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const values = createTransientView(graph, 'values', 'float32', 1);
    const props = {
      id: 'certainty',
      positions: createTransientView(graph, 'positions', 'float32x2', 1),
      values,
      inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 1),
      output: {
        variance: createTransientView(graph, 'variance', 'float32', 1),
        validity: createTransientView(graph, 'validity', 'uint32', 1),
        status: {invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)}
      }
    };
    const parameters = createTransientView(graph, 'parameters', 'uint32', 2);
    expect(() => new GPUSpatialSampleLocalVariance({...props, parameters})).toThrow(
      /^certainty parameters must have exactly 1 rows/
    );
    expect(
      () => new GPUSpatialSampleLocalVariance({...props, parameters: values as never})
    ).toThrow(/^certainty parameters must be packed.*uint32/);
  } finally {
    device.destroy();
  }
});

it('distinguishes output overflow from reserve exhaustion and suppresses truncated probabilities', () => {
  const input = getSurveyPhaseDraw(PHASE_DRAWS[1].phases);
  const output = computeContinuousSurveyResponseOnCPU(input, {...SURVEY_SHAPE, outputCapacity: 2});
  expect([...output.sourceRows]).toEqual([0, 1]);
  expect([...output.strata]).toEqual([0, 0]);
  expect([...output.inclusionProbabilities]).toEqual([NaN, NaN]);
  expect(Object.values(output.status).map(word => word[0])).toEqual([2, 6, 1, 0, 0, 0]);

  input.waveStatus[7] = 4;
  const incomplete = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  expect([...incomplete.sourceRows]).toEqual([0, 1, 3, 5, MISSING_ROW, MISSING_ROW]);
  expect([...incomplete.inclusionProbabilities]).toEqual(new Array(6).fill(NaN));
  expect(Object.values(incomplete.status).map(word => word[0])).toEqual([4, 4, 0, 0, 2, 1]);
});

it.each(LEGACY_PHASE_DRAWS)('uses the legacy policy marginals on $name', draw => {
  const marginal = enumerateSurveyInclusionProbabilities(LEGACY_PHASE_DRAWS);
  expect([...marginal]).toEqual([0, 0.5, 0, 0.5, 0, 0.5, 0, 0.75, 0.5, 0.5, 0.75, 0.5]);
  const input = getSurveyPhaseDraw(draw.phases, true);
  const output = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  const padding = new Array<number>(6 - draw.sourceRows.length).fill(MISSING_ROW);
  expect([...output.sourceRows]).toEqual([...draw.sourceRows, ...padding]);
  expect([...output.strata]).toEqual([MISSING_ROW, ...draw.units.map(getUnitStratum), ...padding]);
  expect([...output.inclusionProbabilities]).toEqual([
    NaN,
    ...draw.units.map(unit => marginal[unit]),
    ...padding.map(() => NaN)
  ]);
  expect(output.status.unresolvedCount[0]).toBe(draw.shortfall);
});

it.each(RESERVE_TRAVERSAL_CASES)('publishes the ordered result for $name', fixture => {
  const {input, shape} = getReserveTraversalDraw(fixture);
  const output = computeContinuousSurveyResponseOnCPU(input, shape);
  expect([...output.sourceRows]).toEqual(fixture.sourceRows);
  expect([...output.strata]).toEqual(fixture.outputStrata);
  expect([...output.inclusionProbabilities]).toEqual(fixture.probabilities);
  expect(Object.values(output.status).map(word => word[0])).toEqual(fixture.status);
});

it.each([
  ['provenance', 48],
  ['waveStatus', 8],
  ['strata', 12],
  ['mask', 12]
] as const)('rejects a missing %s array even with no live primary rows', (name, length) => {
  const input = getSurveyPhaseDraw(PHASE_DRAWS[0].phases);
  input.waveStatus.fill(0);
  const malformed: Partial<typeof input> = {...input};
  delete malformed[name];
  expect(() =>
    computeContinuousSurveyResponseOnCPU(malformed as typeof input, SURVEY_SHAPE)
  ).toThrow(new RegExp(`^continuous-survey-response ${name} must have exactly ${length} elements`));
});

it('rejects duplicate primary identities and missing random identity rows', () => {
  const input = getSurveyPhaseDraw(PHASE_DRAWS[1].phases);
  input.frameIds[1] = input.frameIds[0];
  expect(computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE).status.inputIncomplete[0]).toBe(
    1
  );
  input.frameIds[1] = MISSING_ROW;
  expect(computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE).status.inputIncomplete[0]).toBe(
    1
  );
});

it('ignores padded rows and reserve strata with no primary quota', () => {
  const input = getSurveyPhaseDraw(PHASE_DRAWS[1].phases);
  input.waveStatus.set([2, 2, 2, 0]);
  input.strata.fill(MISSING_ROW, 2, 6);
  input.mask[1] = 0;
  const result = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  expect([...result.sourceRows]).toEqual([
    0,
    6,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW,
    MISSING_ROW
  ]);
  expect(Object.values(result.status).map(word => word[0])).toEqual([2, 2, 0, 1, 0, 0]);
  input.waveStatus.set([0, 0, 0, 0]);
  const empty = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  expect([...empty.sourceRows]).toEqual(new Array(6).fill(MISSING_ROW));
  expect(Object.values(empty.status).map(word => word[0])).toEqual([0, 0, 0, 1, 0, 0]);
});

it('marks nonpositive, subnormal, nonfinite and above-one probabilities unavailable', () => {
  const input = getSurveyPhaseDraw(PHASE_DRAWS[3].phases);
  input.inclusionProbabilities.set([0, 2 ** -149, Infinity, 1.01, NaN, 1]);
  const output = computeContinuousSurveyResponseOnCPU(input, SURVEY_SHAPE);
  expect(output.status.complete[0]).toBe(1);
  expect([...output.inclusionProbabilities]).toEqual([NaN, NaN, NaN, NaN, NaN, 1]);
});

it('validates construction once and declares ordered selection with fixed field offsets', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id: 'survey-response-construction'});
  try {
    const sourceRows = createTransientView(graph, 'source-rows', 'uint32', 6);
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const props: GPUContinuousSurveyResponseProps = {
      id: 'response',
      ...SURVEY_SHAPE,
      provenance: createTransientView(graph, 'provenance', 'uint32x4', 12),
      waveStatus: createTransientView(graph, 'wave-status', 'uint32x4', 2),
      strata: createTransientView(graph, 'strata', 'uint32', 12),
      mask: createTransientView(graph, 'mask', 'uint32', 12),
      frameIds: createTransientView(graph, 'frame-ids', 'uint32', 12),
      inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 12),
      output: {
        sourceRows,
        strata: createTransientView(graph, 'selected-strata', 'uint32', 6),
        inclusionProbabilities: createTransientView(graph, 'selected-probabilities', 'float32', 6),
        status: {
          count,
          requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1),
          complete: createTransientView(graph, 'complete', 'uint32', 1),
          unresolvedCount: createTransientView(graph, 'unresolved-count', 'uint32', 1),
          inputIncomplete: createTransientView(graph, 'input-incomplete', 'uint32', 1)
        }
      }
    };
    for (const [change, message] of [
      [{waves: 0}, /^response waves must be an integer in \[1, 1024\]/],
      [{capacity: 0}, /^response capacity must be an integer in \[1, 1024\]/],
      [{waves: 1024}, /^response waves times capacity must be an integer in \[1, 1024\]/],
      [{stratumCount: 65}, /^response stratumCount must be an integer in \[1, 64\]/],
      [{capacity: 5}, /^response output capacity must be an integer in \[1, 5\]/],
      [{frameIds: undefined}, /^response frameIds must be supplied with inclusionProbabilities/],
      [{provenance: props.waveStatus}, /^response provenance must have exactly 12 rows/],
      [{waveStatus: props.provenance}, /^response waveStatus must have exactly 2 rows/],
      [{strata: sourceRows}, /^response strata must have exactly 12 rows/],
      [{mask: props.provenance}, /^response mask must be packed.*uint32/],
      [{frameIds: sourceRows}, /^response frameIds must have exactly 12 rows/],
      [
        {inclusionProbabilities: props.output.inclusionProbabilities},
        /^response inclusionProbabilities must have exactly 12 rows/
      ],
      [
        {output: {...props.output, sourceRows: props.mask}},
        /^response output capacity must be an integer in \[1, 6\]/
      ],
      [
        {output: {...props.output, strata: count}},
        /^response output\.strata must have exactly 6 rows/
      ],
      [
        {output: {...props.output, inclusionProbabilities: props.inclusionProbabilities}},
        /^response output\.inclusionProbabilities must have exactly 6 rows/
      ],
      [
        {output: {...props.output, status: {...props.output.status, unresolvedCount: sourceRows}}},
        /^response output\.status\.unresolvedCount must have exactly 1 rows/
      ],
      [
        {output: {...props.output, status: {...props.output.status, approximation: count}}},
        /^response output\.status\.approximation/
      ],
      [
        {output: {...props.output, strata: sourceRows}},
        /^response output\.sourceRows and output\.strata must not overlap/
      ],
      [
        {output: {...props.output, status: {...props.output.status, count: sourceRows}}},
        /^response output\.status\.count must contain one uint32 row/
      ]
    ] as const) {
      expect(
        () =>
          new GPUContinuousSurveyResponse({...props, ...change} as GPUContinuousSurveyResponseProps)
      ).toThrow(message);
    }

    const contributor = new GPUContinuousSurveyResponse(props);
    props.capacity = 12;
    props.output.status.count = props.output.status.overflow;
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.props.output.status.count).toBe(count);
    expect(nodes.map(node => node.id)).toEqual([
      'response-select',
      'response-provenance',
      'response-publish-status'
    ]);
    const [selection] = getGPUCommandNodeKernelSources(nodes.slice(0, 1));
    expect(selection.source).toContain('const WAVE_CAPACITY = 6u;');
    expect(selection.source).toContain('provenanceOffset + 4u * row + 3u');
    expect(selection.source).toContain('filled[stratum] >= quota[stratum]');
  } finally {
    device.destroy();
  }
});

it.each([1, 2])('audits 1024 total slots with %i waves and every optional binding', waves => {
  const capacity = 1024 / waves;
  const result = auditKernelCase({
    exportName: 'GPUContinuousSurveyResponse',
    name: `1024 ordered wave slots in ${waves} waves with finite identities and probabilities`,
    build: ({graph, view}) =>
      graph.add(
        new GPUContinuousSurveyResponse({
          waves,
          capacity,
          stratumCount: 64,
          provenance: view('uint32x4', 1024),
          waveStatus: view('uint32x4', waves),
          strata: view('uint32', 1024),
          mask: view('uint32', 1024),
          frameIds: view('uint32', 1024),
          inclusionProbabilities: view('float32', 1024),
          output: {
            sourceRows: view('uint32', capacity),
            strata: view('uint32', capacity),
            inclusionProbabilities: view('float32', capacity),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              complete: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              inputIncomplete: view('uint32', 1)
            }
          }
        })
      )
  });
  const failures = getKernelAuditResultFailures(result);
  expect(failures, formatKernelAuditFindings(failures)).toEqual([]);
});
