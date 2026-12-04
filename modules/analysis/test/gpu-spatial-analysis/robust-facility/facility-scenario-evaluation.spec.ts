// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURobustFacilityChoice} from '../../../src/gpu-spatial-analysis/robust-facility/gpu-robust-facility-choice';
import {GPUFacilityScenarioEvaluation} from '../../../src/gpu-spatial-analysis/robust-facility/scenario-evaluation/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateFacilityScenarioReference,
  FACILITY_SCENARIO_ALPHA,
  FACILITY_SCENARIO_CANDIDATE_IDS,
  FACILITY_SCENARIO_DEMAND,
  FACILITY_SCENARIO_SELECTED_FACILITIES,
  FACILITY_SCENARIO_TRAVEL_COSTS,
  rankFacilityScenarioReference
} from './facility-scenario-evaluation-reference';
import {computeRobustFacilityChoiceReference} from './robust-facility-reference';

type Ranking = ReturnType<typeof computeRobustFacilityChoiceReference>;
type Matrix = readonly (readonly number[])[];
const FLOAT_RANKING_PORTS = [
  'scenarioMinimum',
  'regrets',
  'maximumRegret',
  'conditionalValueAtRisk',
  'expectedCost'
] as const;
const GUARD = 123456;

function createResources(device: Device) {
  const graph = new GPUCommandGraph(device, {id: 'facility-scenario-evaluation-headless'});
  const buffers: Buffer[] = [];
  function allocateOutput<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  return {
    graph,
    allocateOutput,
    allocateInput<Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array
    ) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
    },
    makeRankingOutputs(name: string, decisionCount: number, scenarioCount: number) {
      const floatPorts = {
        scenarioMinimum: allocateOutput(`${name}-minimums`, 'float32', scenarioCount),
        regrets: allocateOutput(`${name}-regrets`, 'float32', decisionCount * scenarioCount),
        maximumRegret: allocateOutput(`${name}-maximum-regret`, 'float32', decisionCount),
        conditionalValueAtRisk: allocateOutput(`${name}-tail-risk`, 'float32', decisionCount),
        expectedCost: allocateOutput(`${name}-expected-cost`, 'float32', decisionCount)
      };
      const selected = allocateOutput(`${name}-selected`, 'uint32', 3);
      const complete = allocateOutput(`${name}-complete`, 'uint32', 1);
      const invalidCount = allocateOutput(`${name}-invalid`, 'uint32', 1);
      return {
        floatPorts,
        selected,
        complete,
        invalidCount,
        output: {
          scenarioMinimum: floatPorts.scenarioMinimum.view,
          regrets: floatPorts.regrets.view,
          maximumRegret: floatPorts.maximumRegret.view,
          conditionalValueAtRisk: floatPorts.conditionalValueAtRisk.view,
          expectedCost: floatPorts.expectedCost.view,
          selectedDecisions: selected.view,
          status: {complete: complete.view, invalidCount: invalidCount.view}
        }
      };
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type RankingOutputs = ReturnType<ReturnType<typeof createResources>['makeRankingOutputs']>;

async function expectRanking(outputs: RankingOutputs, expected: Ranking): Promise<void> {
  for (const name of FLOAT_RANKING_PORTS) {
    expect(await readFloat32(outputs.floatPorts[name].buffer), name).toEqual(expected[name]);
  }
  expect(await readUint32(outputs.selected.buffer)).toEqual(expected.selectedDecisions);
  expect(await readUint32(outputs.complete.buffer)).toEqual([expected.complete]);
  expect(await readUint32(outputs.invalidCount.buffer)).toEqual([expected.invalidCount]);
}

type DemandFrame = {
  readonly selectedFacilities: Matrix;
  readonly travelCosts: Matrix;
  readonly demand: Matrix;
  readonly candidateIds: readonly number[];
  readonly alpha: number;
  /** Ordered as candidates, travel costs, demand. */
  readonly certificates?: readonly [number, number, number];
  readonly pinnedCosts?: Matrix;
  readonly pinnedCostBits?: readonly number[];
  readonly pinnedDecisions?: readonly number[];
  readonly pinnedIds?: readonly number[];
};

function packMatrix(matrix: Matrix) {
  const values = Float32Array.from(matrix.flat());
  return {values, rows: getPackedRows(values, matrix[0].length)};
}

function getPackedRows(values: Float32Array | Uint32Array, columnCount: number) {
  return Array.from({length: values.length / columnCount}, (_, row) => {
    const offset = row * columnCount;
    return Array.from(values.subarray(offset, offset + columnCount));
  });
}

async function compareDemandFrames(device: Device, frames: readonly DemandFrame[]): Promise<void> {
  const first = frames[0];
  const decisionCount = first.selectedFacilities.length;
  const selectCount = first.selectedFacilities[0].length;
  const facilityCount = first.travelCosts.length;
  const demandCount = first.travelCosts[0].length;
  const scenarioCount = first.demand.length;
  const resources = createResources(device);
  const {graph, allocateInput, allocateOutput} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const selectedFacilities = allocateInput(
      'facility-rows',
      'uint32',
      new Uint32Array(decisionCount * selectCount)
    );
    const ids = allocateInput('candidate-ids', 'uint32', new Uint32Array(decisionCount + 1));
    const candidateIds = graph.createDataView(ids.view.buffer, {
      format: 'uint32',
      length: decisionCount,
      byteOffset: 4
    });
    const travelCosts = allocateInput(
      'travel-costs',
      'float32',
      new Float32Array(facilityCount * demandCount)
    );
    const demand = allocateInput(
      'scenario-demand',
      'float32',
      new Float32Array(scenarioCount * demandCount)
    );
    const parameters = allocateInput('alpha', 'float32', Float32Array.of(0));
    const candidatesComplete = allocateInput('candidates-complete', 'uint32', Uint32Array.of(1));
    const costsComplete = allocateInput('travel-costs-complete', 'uint32', Uint32Array.of(1));
    const demandComplete = allocateInput('upstream-demand-complete', 'uint32', Uint32Array.of(1));
    const costs = allocateOutput('output-costs', 'float32', decisionCount * scenarioCount);
    const inputIncomplete = allocateOutput('input-incomplete', 'uint32', 1);
    const selectionStorage = allocateOutput('selected-identities', 'uint32', 5);
    selectionStorage.buffer.write(Uint32Array.of(GUARD, GUARD, GUARD, GUARD, GUARD));
    const selectedDecisionIds = graph.createDataView(selectionStorage.view.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 4
    });
    const ranking = resources.makeRankingOutputs('demand', decisionCount, scenarioCount);
    graph.add(
      new GPUFacilityScenarioEvaluation({
        decisionCount,
        scenarioCount,
        candidateIds,
        candidatesComplete: first.certificates ? candidatesComplete.view : undefined,
        parameters: parameters.view,
        scenario: {
          kind: 'demand',
          facilityCount,
          selectCount,
          demandCount,
          selectedFacilities: selectedFacilities.view,
          travelCosts: travelCosts.view,
          demand: demand.view,
          costsComplete: first.certificates ? costsComplete.view : undefined,
          demandComplete: first.certificates ? demandComplete.view : undefined
        },
        output: {
          ...ranking.output,
          costs: costs.view,
          selectedDecisionIds,
          status: {...ranking.output.status, inputIncomplete: inputIncomplete.view}
        }
      })
    );
    compiled = graph.compile();
    for (const frame of frames) {
      const packedFacilities = Uint32Array.from(frame.selectedFacilities.flat());
      const packedIds = Uint32Array.of(GUARD, ...frame.candidateIds);
      const candidateIds = Array.from(packedIds.subarray(1));
      selectedFacilities.buffer.write(packedFacilities);
      ids.buffer.write(packedIds);
      const packedTravelCosts = packMatrix(frame.travelCosts);
      const packedDemand = packMatrix(frame.demand);
      const packedAlpha = Float32Array.of(frame.alpha);
      travelCosts.buffer.write(packedTravelCosts.values);
      demand.buffer.write(packedDemand.values);
      parameters.buffer.write(packedAlpha);
      if (frame.certificates) {
        candidatesComplete.buffer.write(Uint32Array.of(frame.certificates[0]));
        costsComplete.buffer.write(Uint32Array.of(frame.certificates[1]));
        demandComplete.buffer.write(Uint32Array.of(frame.certificates[2]));
      }
      submitGraph(device, compiled);

      const expected = frame.pinnedCosts
        ? rankFacilityScenarioReference(
            frame.pinnedCosts,
            candidateIds,
            packedAlpha[0],
            frame.certificates
          )
        : evaluateFacilityScenarioReference(
            getPackedRows(packedFacilities, selectCount),
            packedTravelCosts.rows,
            packedDemand.rows,
            candidateIds,
            packedAlpha[0],
            frame.certificates
          );
      expect(await readFloat32(costs.buffer)).toEqual(expected.costs.flat());
      await expectRanking(ranking, expected);
      expect(await readUint32(inputIncomplete.buffer)).toEqual([expected.inputIncomplete]);
      const publishedIdentities = await readUint32(selectionStorage.buffer);
      expect(publishedIdentities).toEqual([GUARD, ...expected.selectedDecisionIds, GUARD]);
      if (frame.pinnedCostBits) {
        expect(await readUint32(costs.buffer)).toEqual(frame.pinnedCostBits);
      }
      if (frame.pinnedDecisions) {
        expect(await readUint32(ranking.selected.buffer)).toEqual(frame.pinnedDecisions);
      }
      if (frame.pinnedIds) {
        expect(publishedIdentities.slice(1, 4)).toEqual(frame.pinnedIds);
      }
    }
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
}

describe('GPU facility scenario evaluation', () => {
  it('evaluates every two-facility plan and suppresses rankings on each upstream loss condition', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const baseline: DemandFrame = {
      selectedFacilities: FACILITY_SCENARIO_SELECTED_FACILITIES,
      travelCosts: FACILITY_SCENARIO_TRAVEL_COSTS,
      demand: FACILITY_SCENARIO_DEMAND,
      candidateIds: FACILITY_SCENARIO_CANDIDATE_IDS,
      alpha: FACILITY_SCENARIO_ALPHA,
      certificates: [1, 1, 1]
    };
    const zeroDemand = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0]
    ];
    const largeDemand = zeroDemand.map(row => row.map(() => 2 ** 59));
    const largeCosts = FACILITY_SCENARIO_TRAVEL_COSTS.map(row => row.map(() => 2 ** 59));
    const unreachable = FACILITY_SCENARIO_TRAVEL_COSTS.map(row => row.map(() => Infinity));
    // Decision 0 is cheapest in scenario 0 but infeasible in the other scenarios.
    const missingFirstSite = [
      [0, 1, 1, 2],
      [Infinity, 0, 1, 2],
      [Infinity, 1, 0, 2]
    ];
    await compareDemandFrames(device, [
      baseline,
      {...baseline, certificates: [0, 1, 1]},
      {...baseline, certificates: [1, 2, 1]},
      {...baseline, certificates: [1, 1, 0]},
      {...baseline, travelCosts: missingFirstSite},
      {...baseline, travelCosts: [[0, 1, 1, 2], [Infinity, 0, 1, NaN], missingFirstSite[2]]},
      {...baseline, demand: [[-1, 6, 7, 1], ...baseline.demand.slice(1)]},
      {...baseline, demand: largeDemand, travelCosts: largeCosts},
      {
        ...baseline,
        demand: zeroDemand,
        selectedFacilities: [
          [1, 1],
          [3, 0],
          [0, 1]
        ]
      },
      {...baseline, demand: zeroDemand, travelCosts: unreachable, candidateIds: [0x80000000, 5, 1]},
      baseline
    ]);
  });

  it('handles a one-row demand segment, facility row 31 and unreachable alternatives', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const travelCosts = Array.from({length: 32}, (_, facility) => [
      facility === 0 ? 2 ** 59 : Infinity
    ]);
    const frame: DemandFrame = {
      selectedFacilities: [
        [31, 0],
        [30, 31]
      ],
      travelCosts,
      demand: [[0], [2 ** 59]],
      candidateIds: [77, 21],
      alpha: 0.5,
      certificates: [1, 1, 1]
    };
    const recoveredCosts = travelCosts.map((row, facility) => (facility === 30 ? [4] : row));
    await compareDemandFrames(device, [frame, {...frame, travelCosts: recoveredCosts}]);
  });

  it('excludes known infeasible plans, preserves their row positions and recovers on replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const frame: DemandFrame = {
      selectedFacilities: [[0], [1]],
      travelCosts: [[Infinity], [5]],
      demand: [[1]],
      candidateIds: [17, 42],
      alpha: 0.5,
      certificates: [1, 1, 1]
    };
    await compareDemandFrames(device, [
      {
        ...frame,
        pinnedCosts: [[Infinity], [5]],
        pinnedDecisions: [1, 1, 1],
        pinnedIds: [42, 42, 42]
      },
      {...frame, travelCosts: [[Infinity], [Infinity]]},
      {...frame, travelCosts: [[NaN], [5]]},
      {...frame, travelCosts: [[4], [5]], pinnedDecisions: [0, 0, 0], pinnedIds: [17, 17, 17]}
    ]);
  });

  it('preserves infeasibility when a generated matrix is reused as supplied costs', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const resources = createResources(device);
    const {graph, allocateInput, allocateOutput} = resources;
    const decisionCount = 2;
    const scenarioCount = 1;
    const candidateIds = allocateInput('candidate-ids', 'uint32', Uint32Array.of(17, 42));
    const parameters = allocateInput('alpha', 'float32', Float32Array.of(0.5));
    const selectedFacilities = allocateInput('facility-rows', 'uint32', Uint32Array.of(0, 1));
    const travelCosts = allocateInput('travel-costs', 'float32', Float32Array.of(Infinity, 1));
    const demand = allocateInput('demand', 'float32', Float32Array.of(1));
    function makeEvaluationOutputs(name: string) {
      const ranking = resources.makeRankingOutputs(name, decisionCount, scenarioCount);
      const costs = allocateOutput(`${name}-costs`, 'float32', decisionCount * scenarioCount);
      const identities = allocateOutput(`${name}-selected-ids`, 'uint32', 3);
      const inputIncomplete = allocateOutput(`${name}-input-incomplete`, 'uint32', 1);
      return {
        ranking,
        costs,
        identities,
        inputIncomplete,
        output: {
          ...ranking.output,
          costs: costs.view,
          selectedDecisionIds: identities.view,
          status: {...ranking.output.status, inputIncomplete: inputIncomplete.view}
        }
      };
    }
    let compiled: ReturnType<typeof graph.compile> | undefined;
    try {
      const generated = makeEvaluationOutputs('generated');
      const reused = makeEvaluationOutputs('reused');
      const common = {
        decisionCount,
        scenarioCount,
        candidateIds: candidateIds.view,
        parameters: parameters.view
      };
      graph.add(
        new GPUFacilityScenarioEvaluation({
          ...common,
          id: 'generate-facility-costs',
          scenario: {
            kind: 'demand',
            facilityCount: 2,
            selectCount: 1,
            demandCount: 1,
            selectedFacilities: selectedFacilities.view,
            travelCosts: travelCosts.view,
            demand: demand.view
          },
          output: generated.output
        })
      );
      graph.add(
        new GPUFacilityScenarioEvaluation({
          ...common,
          id: 'reuse-facility-costs',
          scenario: {kind: 'costs', costs: generated.costs.view, allowInfeasibleCosts: true},
          output: reused.output
        })
      );
      compiled = graph.compile();
      submitGraph(device, compiled);

      const expected: Ranking = {
        scenarioMinimum: [1],
        regrets: [NaN, 0],
        maximumRegret: [NaN, 0],
        conditionalValueAtRisk: [NaN, 1],
        expectedCost: [NaN, 1],
        selectedDecisions: [1, 1, 1],
        complete: 1,
        invalidCount: 0
      };
      for (const result of [generated, reused]) {
        expect(await readUint32(result.costs.buffer)).toEqual([0x7f800000, 0x3f800000]);
        await expectRanking(result.ranking, expected);
        expect(await readUint32(result.identities.buffer)).toEqual([42, 42, 42]);
        expect(await readUint32(result.inputIncomplete.buffer)).toEqual([0]);
      }
    } finally {
      compiled?.destroy();
      resources.destroy();
    }
  });

  it('pins a float32 tree rounding tie independently of the float64 objective', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const slightlyAboveHalf = 0.5 + 3 * 2 ** -24;
    // Lane 0 adds lane 2 before lane 1. Each addition of slightlyAboveHalf rounds down.
    await compareDemandFrames(device, [
      {
        selectedFacilities: [[0], [1]],
        travelCosts: [
          [4, slightlyAboveHalf, slightlyAboveHalf],
          [4, 0.5, 0.5]
        ],
        demand: [[1, 1, 1]],
        candidateIds: [17, 42],
        alpha: 0.5,
        pinnedCosts: [[5], [5]],
        pinnedDecisions: [0, 0, 0],
        pinnedIds: [17, 17, 17]
      }
    ]);
  });

  it('ranks one cell without certificates and preserves the smallest normal demand product', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const frame: DemandFrame = {
      selectedFacilities: [[0]],
      travelCosts: [[2 ** -126]],
      demand: [[0.5]],
      candidateIds: [42],
      alpha: 0.5,
      pinnedCosts: [[0]],
      pinnedCostBits: [0],
      pinnedDecisions: [0, 0, 0],
      pinnedIds: [42, 42, 42]
    };
    await compareDemandFrames(device, [
      frame,
      {...frame, demand: [[1]], pinnedCosts: [[2 ** -126]], pinnedCostBits: [0x00800000]}
    ]);
  });

  it('preserves supplied matrix bytes and the standalone selector ranking bit for bit', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const resources = createResources(device);
    const {graph, allocateInput, allocateOutput} = resources;
    const decisionCount = 3;
    const scenarioCount = 4;
    const cellCount = decisionCount * scenarioCount;
    const candidateIds = allocateInput('candidate-ids', 'uint32', Uint32Array.of(91, 12, 43));
    const parameters = allocateInput('alpha', 'float32', Float32Array.of(FACILITY_SCENARIO_ALPHA));
    const certificate = allocateInput('costs-complete', 'uint32', Uint32Array.of(1));
    const demandCertificate = allocateInput(
      'upstream-demand-complete',
      'uint32',
      Uint32Array.of(1)
    );
    const source = allocateInput('supplied-costs', 'float32', new Float32Array(cellCount));
    const costs = allocateOutput('output-costs', 'float32', cellCount);
    const selectedDecisionIds = allocateOutput('selected-identity', 'uint32', 3);
    const inputIncomplete = allocateOutput('input-incomplete', 'uint32', 1);
    const evaluation = resources.makeRankingOutputs('evaluation', decisionCount, scenarioCount);
    const standalone = resources.makeRankingOutputs('standalone', decisionCount, scenarioCount);
    let compiled: ReturnType<typeof graph.compile> | undefined;
    try {
      const scenario = {
        kind: 'costs' as const,
        costs: source.view,
        costsComplete: certificate.view,
        demandComplete: demandCertificate.view
      };
      graph.add(
        new GPUFacilityScenarioEvaluation({
          decisionCount,
          scenarioCount,
          candidateIds: candidateIds.view,
          parameters: parameters.view,
          scenario,
          output: {
            ...evaluation.output,
            costs: costs.view,
            selectedDecisionIds: selectedDecisionIds.view,
            status: {...evaluation.output.status, inputIncomplete: inputIncomplete.view}
          }
        })
      );
      graph.add(
        new GPURobustFacilityChoice({
          decisionCount,
          scenarioCount,
          costs: source.view,
          parameters: parameters.view,
          costsComplete: certificate.view,
          output: standalone.output
        })
      );
      const generatedCosts = evaluateFacilityScenarioReference(
        FACILITY_SCENARIO_SELECTED_FACILITIES,
        FACILITY_SCENARIO_TRAVEL_COSTS,
        FACILITY_SCENARIO_DEMAND,
        FACILITY_SCENARIO_CANDIDATE_IDS,
        FACILITY_SCENARIO_ALPHA
      ).costs;
      const signedCosts = [
        [2 ** 60, 1, -(2 ** 60), -0],
        [-2, 2, 1, 3],
        [1, 1, 1, 1]
      ];
      const subnormalCosts = [[2 ** -149, 1, 2, -0], ...signedCosts.slice(1)];
      const nonfiniteCosts = [[Infinity, 1, 2, 0], ...signedCosts.slice(1)];
      compiled = graph.compile();
      for (const [matrix, alpha, certified, demandCertified] of [
        [generatedCosts, FACILITY_SCENARIO_ALPHA, 1, 1],
        [generatedCosts, FACILITY_SCENARIO_ALPHA, 1, 0],
        [signedCosts, 0, 1, 1],
        [signedCosts, 0, 0, 1],
        [subnormalCosts, 0, 1, 1],
        [nonfiniteCosts, 0, 1, 1],
        [generatedCosts, 1, 1, 1],
        [generatedCosts, FACILITY_SCENARIO_ALPHA, 1, 1]
      ] as const) {
        const packed = Float32Array.from(matrix.flat());
        source.buffer.write(packed);
        parameters.buffer.write(Float32Array.of(alpha));
        certificate.buffer.write(Uint32Array.of(certified));
        demandCertificate.buffer.write(Uint32Array.of(demandCertified));
        submitGraph(device, compiled);
        expect(await readUint32(costs.buffer)).toEqual(Array.from(new Uint32Array(packed.buffer)));
        const expected = computeRobustFacilityChoiceReference(
          matrix,
          alpha,
          certified * demandCertified
        );
        await expectRanking(evaluation, expected);
        if (demandCertified === 1) {
          for (const name of FLOAT_RANKING_PORTS) {
            expect(await readUint32(evaluation.floatPorts[name].buffer), name).toEqual(
              await readUint32(standalone.floatPorts[name].buffer)
            );
          }
          expect(await readUint32(evaluation.selected.buffer)).toEqual(
            await readUint32(standalone.selected.buffer)
          );
        }
        expect(await readUint32(inputIncomplete.buffer)).toEqual([1 - certified * demandCertified]);
        expect(await readUint32(selectedDecisionIds.buffer)).toEqual(
          expected.selectedDecisions.map(row => FACILITY_SCENARIO_CANDIDATE_IDS[row] ?? 0xffffffff)
        );
      }
    } finally {
      compiled?.destroy();
      resources.destroy();
    }
  });
});
