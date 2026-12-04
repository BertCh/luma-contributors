// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContinuousSpatialSampleOperation,
  type ContinuousSpatialSampleOperationProps
} from '../../../../src/gpu-spatial-analysis/point-process/gpu-continuous-spatial-sample-operation';
import {
  CPUContinuousSurveyResponseOperation,
  GPUContinuousSurveyResponseOperation,
  type ContinuousSurveyResponseOperationProps
} from '../../../../src/gpu-spatial-analysis/point-process/survey-response/index';
import {CPUSpatialSampleLocalVarianceOperation} from '../../../../src/gpu-spatial-analysis/point-process/survey-sample/cpu-spatial-sample-local-variance-operation';
import {
  GPUSpatialSampleLocalVarianceOperation,
  type SpatialSampleLocalVarianceOperationProps
} from '../../../../src/gpu-spatial-analysis/point-process/survey-sample/gpu-spatial-sample-local-variance-operation';
import {
  getGPUSpatialSampleLocalVarianceParameterValues,
  GPUSpatialSampleLocalVariance
} from '../../../../src/gpu-spatial-analysis/point-process/survey-sample/gpu-spatial-sample-local-variance';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {
  runOperationGraph,
  type OperationGraphRows
} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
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

const PORTS = {
  ...SURVEY_SHAPE,
  provenance: 'provenance',
  waveStatus: 'waveStatus',
  strata: 'strata',
  mask: 'responses',
  frameIds: 'frameIds',
  inclusionProbabilities: 'probabilities',
  output: {
    sourceRows: 'sourceRows',
    strata: 'selectedStrata',
    inclusionProbabilities: 'selectedProbabilities',
    status: {
      count: 'count',
      requiredCount: 'requiredCount',
      overflow: 'overflow',
      complete: 'complete',
      unresolvedCount: 'unresolvedCount',
      inputIncomplete: 'inputIncomplete'
    }
  }
} satisfies ContinuousSurveyResponseOperationProps;

const OUTPUT_NAMES = [
  PORTS.output.sourceRows,
  PORTS.output.strata,
  PORTS.output.inclusionProbabilities,
  ...Object.values(PORTS.output.status)
];

function getInputPorts(draw: ReturnType<typeof getSurveyPhaseDraw>) {
  return {
    provenance: {format: 'uint32x4', values: draw.provenance},
    waveStatus: {format: 'uint32x4', values: draw.waveStatus},
    strata: {format: 'uint32', values: draw.strata},
    responses: {format: 'uint32', values: draw.mask},
    frameIds: {format: 'uint32', values: draw.frameIds},
    probabilities: {format: 'float32', values: draw.inclusionProbabilities}
  } as const;
}

function expectExactResponse(
  output: Record<string, OperationGraphRows>,
  sourceRows: readonly number[],
  strata: readonly number[],
  probabilities: readonly number[],
  status: readonly number[]
): void {
  expect([...output['sourceRows']]).toEqual(sourceRows);
  expect([...output['selectedStrata']]).toEqual(strata);
  expect([...output['selectedProbabilities']]).toEqual(probabilities);
  expect(Object.values(PORTS.output.status).map(name => output[name][0])).toEqual(status);
}

it.each(PHASE_DRAWS)('matches the independent finite-phase oracle for $name', async draw => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = getInputPorts(getSurveyPhaseDraw(draw.phases));
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUContinuousSurveyResponseOperation(PORTS)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUContinuousSurveyResponseOperation(PORTS)]
  });
  const padding = new Array<number>(6 - draw.units.length).fill(MISSING_ROW);
  const marginal = enumerateSurveyInclusionProbabilities();
  for (const output of [gpu, cpu]) {
    expectExactResponse(
      output,
      [...draw.sourceRows, ...padding],
      [...draw.units.map(getUnitStratum), ...padding],
      [...draw.units.map(unit => marginal[unit]), ...padding.map(() => NaN)],
      [draw.units.length, draw.units.length, 0, Number(draw.shortfall === 0), draw.shortfall, 0]
    );
  }
});

it.each(
  RESERVE_TRAVERSAL_CASES
)('keeps the ordered selection for $name in both backends', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, shape} = getReserveTraversalDraw(fixture);
  const props = {...PORTS, ...shape};
  for (const operation of [
    new GPUContinuousSurveyResponseOperation(props),
    new CPUContinuousSurveyResponseOperation(props)
  ]) {
    const output = await runOperationGraph(device, {
      inputs: getInputPorts(input),
      outputs: OUTPUT_NAMES,
      operations: [operation]
    });
    expectExactResponse(
      output,
      fixture.sourceRows,
      fixture.outputStrata,
      fixture.probabilities,
      fixture.status
    );
  }
});

it('carries the corrected marginal for the first reserve after a fixed legacy site', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const draw = LEGACY_PHASE_DRAWS[1];
  const output = await runOperationGraph(device, {
    inputs: getInputPorts(getSurveyPhaseDraw(draw.phases, true)),
    outputs: OUTPUT_NAMES,
    operations: [new GPUContinuousSurveyResponseOperation(PORTS)]
  });
  expectExactResponse(
    output,
    [0, 1, 3, 5, 7, 10],
    [MISSING_ROW, 0, 0, 1, 0, 1],
    [NaN, 0.5, 0.5, 0.5, 0.75, 0.75],
    [6, 6, 0, 1, 0, 0]
  );
});

it('distinguishes input loss, output truncation and unavailable probability evidence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const draw = getSurveyPhaseDraw(PHASE_DRAWS[1].phases);
  const inputs = getInputPorts(draw);
  const truncated = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUContinuousSurveyResponseOperation({...PORTS, outputCapacity: 2})]
  });
  expectExactResponse(truncated, [0, 1], [0, 0], [NaN, NaN], [2, 6, 1, 0, 0, 0]);

  draw.inclusionProbabilities[0] = Infinity;
  draw.inclusionProbabilities[6] = 0;
  const unavailable = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUContinuousSurveyResponseOperation(PORTS)]
  });
  expectExactResponse(
    unavailable,
    [0, 1, 3, 5, 6, 10],
    [0, 0, 0, 1, 0, 1],
    [NaN, 0.5, 0.5, 0.5, NaN, 0.75],
    [6, 6, 0, 1, 0, 0]
  );

  draw.waveStatus[7] = 2;
  const incomplete = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUContinuousSurveyResponseOperation(PORTS)]
  });
  expectExactResponse(
    incomplete,
    [0, 1, 3, 5, MISSING_ROW, MISSING_ROW],
    [0, 0, 0, 1, MISSING_ROW, MISSING_ROW],
    new Array(6).fill(NaN),
    [4, 4, 0, 0, 2, 1]
  );
});

it.each([
  {
    name: 'known after replacement',
    draw: PHASE_DRAWS[1],
    hasProbabilities: true,
    validity: 1,
    invalidCount: 0
  },
  {
    name: 'unknown after replacement',
    draw: PHASE_DRAWS[1],
    hasProbabilities: false,
    validity: 0,
    invalidCount: 4
  },
  {
    name: 'fewer than four after exhaustion',
    draw: PHASE_DRAWS[0],
    hasProbabilities: true,
    validity: 0,
    invalidCount: 0
  }
])('uses the selected probabilities for local variance when $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const draw = getSurveyPhaseDraw(fixture.draw.phases);
  const {probabilities, ...ordinaryInputs} = getInputPorts(draw);
  const selected = await runOperationGraph(device, {
    inputs: fixture.hasProbabilities ? {...ordinaryInputs, probabilities} : ordinaryInputs,
    outputs: OUTPUT_NAMES,
    operations: [
      new GPUContinuousSurveyResponseOperation({
        ...PORTS,
        inclusionProbabilities: fixture.hasProbabilities ? PORTS.inclusionProbabilities : undefined
      })
    ]
  });
  const selectedUnits: number[] = [];
  const selectedProbabilities: number[] = [];
  for (let row = 0; row < selected['count'][0]; row++) {
    if (selected['selectedStrata'][row] !== 0) continue;
    selectedUnits.push(draw.frameIds[selected['sourceRows'][row]]);
    selectedProbabilities.push(selected['selectedProbabilities'][row]);
  }
  expect(selectedUnits).toEqual(fixture.draw.units.filter(unit => getUnitStratum(unit) === 0));
  const {positions, values} = getVarianceFixture(selectedUnits);
  const varianceProps = {
    rowCount: selectedUnits.length,
    parameters: 'parameters',
    positions: 'positions',
    values: 'values',
    inclusionProbabilities: 'probabilities',
    output: {variance: 'variance', validity: 'validity', status: {invalidCount: 'invalidCount'}}
  } satisfies SpatialSampleLocalVarianceOperationProps;
  const varianceInputs = {
    positions: {format: 'float32x2', values: positions},
    values: {format: 'float32', values},
    probabilities: {format: 'float32', values: Float32Array.from(selectedProbabilities)},
    parameters: {format: 'uint32', values: getGPUSpatialSampleLocalVarianceParameterValues(7)}
  } as const;
  const outputs = ['variance', 'validity', 'invalidCount'];
  const gpu = await runOperationGraph(device, {
    inputs: varianceInputs,
    outputs,
    operations: [new GPUSpatialSampleLocalVarianceOperation(varianceProps)]
  });
  const cpu = await runOperationGraph(device, {
    inputs: varianceInputs,
    outputs,
    operations: [new CPUSpatialSampleLocalVarianceOperation(varianceProps)]
  });
  const expected = estimateSurveyVarianceOnCPU(
    positions,
    values,
    varianceInputs.probabilities.values
  );
  for (const output of [gpu, cpu]) {
    expect(output['validity'][0]).toBe(fixture.validity);
    expect(output['invalidCount'][0]).toBe(fixture.invalidCount);
    if (fixture.validity) {
      expect(expected).toBeGreaterThan(0);
      // Absolute tolerance for float32 neighborhood and dense-solve arithmetic.
      expect(Math.abs(output['variance'][0] - expected)).toBeLessThan(3e-5);
    } else {
      expect(output['variance'][0]).toBeNaN();
    }
  }
});

it('certifies the local calculation even when the exact finite design variance differs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {draws, designVariance} = getConstantWeightedVarianceDraws();
  expect(draws.map(draw => draw.total)).toEqual([3, 4, 4, 4]);
  expect(designVariance).toBe(3 / 16);
  for (const draw of draws) {
    const props = {
      rowCount: draw.values.length,
      parameters: 'parameters',
      positions: 'positions',
      values: 'values',
      inclusionProbabilities: 'probabilities',
      output: {variance: 'variance', validity: 'validity', status: {invalidCount: 'invalidCount'}}
    } satisfies SpatialSampleLocalVarianceOperationProps;
    const inputs = {
      positions: {format: 'float32x2', values: draw.positions},
      values: {format: 'float32', values: draw.values},
      probabilities: {format: 'float32', values: draw.probabilities},
      parameters: {format: 'uint32', values: getGPUSpatialSampleLocalVarianceParameterValues(7)}
    } as const;
    for (const operation of [
      new GPUSpatialSampleLocalVarianceOperation(props),
      new CPUSpatialSampleLocalVarianceOperation(props)
    ]) {
      const result = await runOperationGraph(device, {
        inputs,
        operations: [operation],
        outputs: ['variance', 'validity', 'invalidCount']
      });
      expect(result['validity'][0]).toBe(Number(draw.total === 4));
      expect(result['invalidCount'][0]).toBe(0);
      if (draw.total === 4) {
        expect(result['variance'][0]).toBe(0);
      } else {
        expect(result['variance'][0]).toBeNaN();
      }
    }
  }
});

it('replays certainty draws against different population counts on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'population-count',
    format: 'uint32',
    length: 1
  });
  const buffers: Buffer[] = [];
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values?: Float32Array
  ) => {
    const buffer = values ? createInputBuffer(device, values) : createOutputBuffer(device, 1);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, 1)};
  };
  try {
    const positions = view('positions', 'float32x2', Float32Array.of(0, 0));
    const values = view('values', 'float32', Float32Array.of(2));
    const probabilities = view('probabilities', 'float32', Float32Array.of(1));
    const variance = view('variance', 'float32');
    const validity = view('validity', 'uint32');
    const invalidCount = view('invalid-count', 'uint32');
    graph.add(
      new GPUSpatialSampleLocalVariance({
        positions: positions.view,
        values: values.view,
        inclusionProbabilities: probabilities.view,
        parameters: parameters.importToGraph(graph),
        output: {
          variance: variance.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const populationCount of [1, 2, 0, 1]) {
        parameters.write(
          populationCount === 0
            ? Uint32Array.of(0)
            : getGPUSpatialSampleLocalVarianceParameterValues(populationCount)
        );
        submitGraph(device, compiled, undefined);
        expect(await readUint32(validity.buffer, 1)).toEqual([Number(populationCount === 1)]);
        expect(await readUint32(invalidCount.buffer, 1)).toEqual([0]);
        expect(await readFloat32(variance.buffer, 1)).toEqual([populationCount === 1 ? 0 : NaN]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('reads actual sampler waves and preserves original primary and reserve rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const capacity = 4;
  const positions = Float32Array.of(0, 0, 4, 0);
  const strata = Uint32Array.of(0, 1, 0, 1, 0, 1, 0, 1);
  const vertices = {format: 'float32x2', values: positions} as const;
  const sampler = {
    frameRowCount: 2,
    frame: {type: 'line', positions: 'vertices'},
    seed: 788,
    replicate: 42,
    spacing: 1,
    waves: 2,
    capacity,
    maximumCandidates: 8,
    output: {
      positions: 'positions',
      designWeights: 'designWeights',
      provenance: 'provenance',
      status: 'waveStatus'
    }
  } satisfies ContinuousSpatialSampleOperationProps;
  const samplerOutputs = Object.values(sampler.output);
  const baseline = await runOperationGraph(device, {
    inputs: {vertices},
    outputs: samplerOutputs,
    operations: [new GPUContinuousSpatialSampleOperation(sampler)]
  });
  for (const replace of [false, true]) {
    const mask = new Uint32Array(8).fill(1);
    if (replace) mask[1] = 0;
    const result = await runOperationGraph(device, {
      inputs: {
        vertices,
        strata: {format: 'uint32', values: strata},
        responses: {format: 'uint32', values: mask}
      },
      outputs: [...OUTPUT_NAMES, ...samplerOutputs],
      operations: [
        new GPUContinuousSpatialSampleOperation(sampler),
        new GPUContinuousSurveyResponseOperation({
          ...PORTS,
          capacity,
          outputCapacity: capacity,
          frameIds: undefined,
          inclusionProbabilities: undefined
        })
      ]
    });
    for (const name of samplerOutputs) {
      const actual = result[name];
      const expected = baseline[name];
      expect(new Uint8Array(actual.buffer, actual.byteOffset, actual.byteLength)).toEqual(
        new Uint8Array(expected.buffer, expected.byteOffset, expected.byteLength)
      );
    }
    expect([...result['waveStatus']]).toEqual([4, 4, 4, 0, 4, 4, 4, 0]);
    expectExactResponse(
      result,
      replace ? [0, 2, 3, 5] : [0, 1, 2, 3],
      replace ? [0, 0, 1, 1] : [0, 1, 0, 1],
      [NaN, NaN, NaN, NaN],
      [4, 4, 0, 1, 0, 0]
    );
    expect([...result['designWeights']]).toEqual(new Array(8).fill(1));
    expect([...result['provenance']]).toEqual([
      0, 42, 0, 0, 0, 42, 1, 0, 0, 42, 2, 0, 0, 42, 3, 0, 0, 43, 0, 1, 0, 43, 1, 1, 0, 43, 2, 1, 0,
      43, 3, 1
    ]);
  }
});
