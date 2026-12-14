// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUFacilityScenarioEvaluation} from '../../../src/gpu-spatial-analysis/robust-facility/scenario-evaluation/gpu-facility-scenario-evaluation';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateGeneratedFacilityScenarioReference,
  GENERATED_FACILITY_ALPHA,
  GENERATED_FACILITY_DEMAND,
  GENERATED_FACILITY_TRAVEL_COSTS,
  MISSING_FACILITY
} from './generated-facility-scenario-reference';

const GUARD = 123456;
const FULL_MASK = [1, 1, 1, 1];
const CANDIDATE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;
const RANKING_STATUS_FIELDS = ['complete', 'inputIncomplete', 'invalidCount'] as const;
const FLOAT_RANKING_FIELDS = [
  'scenarioMinimum',
  'regrets',
  'maximumRegret',
  'conditionalValueAtRisk',
  'expectedCost'
] as const;

type Matrix = readonly (readonly number[])[];
type Frame = {
  readonly mask?: readonly number[];
  readonly travelCosts: Matrix;
  readonly demand: Matrix;
  readonly certificates?: readonly [eligibility: number, travel: number, demand: number];
  readonly expected?: ReturnType<typeof evaluateGeneratedFacilityScenarioReference>;
  readonly pinnedCosts?: Matrix;
  readonly pinnedWinner?: {row: number; identity: number};
};

async function compareFrames(
  device: Device,
  decisionCount: number,
  selectCount: number,
  frames: readonly Frame[]
) {
  const graph = new GPUCommandGraph(device, {id: 'generated-facility-scenario-headless'});
  const storage = new Map<GraphDataView, Buffer>();
  const guarded = new Set<GraphDataView>();
  const first = frames[0];
  const facilityCount = first.travelCosts.length;
  const demandCount = first.travelCosts[0].length;
  const scenarioCount = first.demand.length;
  const cellCount = decisionCount * scenarioCount;
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function allocate<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    useGuards = false
  ) {
    const buffer = createOutputBuffer(device, length + (useGuards ? 2 : 0));
    const backing = importGraphBuffer(graph, name, buffer, format);
    const view = useGuards
      ? graph.createDataView(backing.buffer, {format, length, byteOffset: 4})
      : backing;
    storage.set(view, buffer);
    if (useGuards) {
      guarded.add(view);
      buffer.write(Uint32Array.from({length: length + 2}, () => GUARD));
    }
    return view;
  }

  function getBuffer(view: GraphDataView): Buffer {
    const buffer = storage.get(view);
    if (!buffer) throw new Error('test view has no buffer');
    return buffer;
  }

  async function expectWords(
    view: GraphDataView<'uint32'>,
    words: readonly number[],
    label: string
  ) {
    expect(await readUint32(getBuffer(view)), label).toEqual(
      guarded.has(view) ? [GUARD, ...words, GUARD] : words
    );
  }

  try {
    const mask = first.mask ? allocate('facility-mask', 'uint32', facilityCount, true) : undefined;
    const travelCosts = allocate('travel-costs', 'float32', facilityCount * demandCount);
    const demand = allocate('demand', 'float32', scenarioCount * demandCount);
    const parameters = allocate('alpha', 'float32', 1);
    const certificates = first.certificates
      ? {
          eligibility: allocate('eligibility-complete', 'uint32', 1),
          travel: allocate('travel-complete', 'uint32', 1),
          demand: allocate('demand-complete', 'uint32', 1)
        }
      : undefined;
    const output = {
      costs: allocate('costs', 'float32', cellCount),
      scenarioMinimum: allocate('minimum', 'float32', scenarioCount),
      regrets: allocate('regrets', 'float32', cellCount),
      maximumRegret: allocate('maximum-regret', 'float32', decisionCount),
      conditionalValueAtRisk: allocate('tail-risk', 'float32', decisionCount),
      expectedCost: allocate('expected-cost', 'float32', decisionCount),
      selectedDecisions: allocate('winner-rows', 'uint32', 3),
      selectedDecisionIds: allocate('winner-identities', 'uint32', 3),
      status: {
        complete: allocate('complete', 'uint32', 1),
        inputIncomplete: allocate('input-incomplete', 'uint32', 1),
        invalidCount: allocate('invalid-count', 'uint32', 1)
      },
      candidates: {
        ids: allocate('candidate-ids', 'uint32', decisionCount, true),
        selectedFacilities: allocate(
          'selected-facilities',
          'uint32',
          decisionCount * selectCount,
          true
        ),
        status: {
          count: allocate('count', 'uint32', 1),
          requiredCount: allocate('required-count', 'uint32', 1, true),
          overflow: allocate('overflow', 'uint32', 1),
          complete: allocate('candidates-complete', 'uint32', 1, true)
        }
      }
    };
    graph.add(
      new GPUFacilityScenarioEvaluation({
        decisionCount,
        scenarioCount,
        candidatesComplete: certificates?.eligibility,
        parameters,
        scenario: {
          kind: 'generated-demand',
          facilityCount,
          selectCount,
          demandCount,
          mask,
          travelCosts,
          demand,
          costsComplete: certificates?.travel,
          demandComplete: certificates?.demand
        },
        output
      })
    );
    compiled = graph.compile();
    getBuffer(parameters).write(Float32Array.of(GENERATED_FACILITY_ALPHA));

    for (const [frameIndex, frame] of frames.entries()) {
      const facilityMask = frame.mask ?? Array<number>(facilityCount).fill(1);
      const frameCertificates = frame.certificates ?? ([1, 1, 1] as const);
      if (mask) getBuffer(mask).write(Uint32Array.of(GUARD, ...facilityMask, GUARD));
      if (certificates) {
        getBuffer(certificates.eligibility).write(Uint32Array.of(frameCertificates[0]));
        getBuffer(certificates.travel).write(Uint32Array.of(frameCertificates[1]));
        getBuffer(certificates.demand).write(Uint32Array.of(frameCertificates[2]));
      }
      getBuffer(travelCosts).write(Float32Array.from(frame.travelCosts.flat()));
      getBuffer(demand).write(Float32Array.from(frame.demand.flat()));
      submitGraph(device, compiled);

      const label = `frame ${frameIndex + 1}`;
      const expected =
        frame.expected ??
        evaluateGeneratedFacilityScenarioReference(
          facilityMask,
          selectCount,
          decisionCount,
          frame.travelCosts,
          frame.demand,
          frameCertificates,
          frame.pinnedCosts
        );
      const {candidates} = output;
      await expectWords(candidates.ids, expected.candidates.ids, `${label} candidate IDs`);
      await expectWords(
        candidates.selectedFacilities,
        expected.candidates.selectedFacilities,
        `${label} facility rows`
      );
      for (const field of CANDIDATE_STATUS_FIELDS) {
        await expectWords(
          candidates.status[field],
          [expected.candidates.status[field]],
          `${label} candidates ${field}`
        );
      }
      expect(await readFloat32(getBuffer(output.costs)), `${label} diagnostic costs`).toEqual(
        expected.costs.flat()
      );
      for (const field of FLOAT_RANKING_FIELDS) {
        // Fixtures use exact integers or halves, so equality also rejects unexpected NaNs.
        expect(await readFloat32(getBuffer(output[field])), `${label} ${field}`).toEqual(
          expected[field]
        );
      }
      for (const field of RANKING_STATUS_FIELDS) {
        await expectWords(output.status[field], [expected[field]], `${label} ${field}`);
      }
      const selectedDecisions = frame.pinnedWinner
        ? Array<number>(3).fill(frame.pinnedWinner.row)
        : expected.selectedDecisions;
      const selectedDecisionIds = frame.pinnedWinner
        ? Array<number>(3).fill(frame.pinnedWinner.identity)
        : expected.selectedDecisionIds;
      await expectWords(output.selectedDecisions, selectedDecisions, `${label} winner rows`);
      await expectWords(output.selectedDecisionIds, selectedDecisionIds, `${label} winner IDs`);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of storage.values()) buffer.destroy();
  }
}

describe('GPUFacilityScenarioEvaluation generated-demand', () => {
  it('matches all six pairs and replays sparse, tied, infeasible and uncertified pools', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const baseline: Frame = {
      mask: FULL_MASK,
      travelCosts: GENERATED_FACILITY_TRAVEL_COSTS,
      demand: GENERATED_FACILITY_DEMAND,
      certificates: [1, 1, 1],
      pinnedWinner: {row: 2, identity: 9}
    };
    await compareFrames(device, 6, 2, [
      baseline,
      {...baseline, mask: [3, 0, 5, 7], pinnedWinner: {row: 1, identity: 9}},
      {
        ...baseline,
        // Only [0,3] and [1,2] cover all four demand rows at zero cost. Row 2 wins
        // all three objective ties even though its ID (9) is greater than row 3's ID (6).
        travelCosts: [
          [0, 0, 1, 1],
          [0, 1, 0, 1],
          [1, 0, 1, 0],
          [1, 1, 0, 0]
        ],
        demand: [
          [1, 1, 1, 1],
          [1, 1, 1, 1]
        ]
      },
      {
        ...baseline,
        travelCosts: [
          [Infinity, 1, 1, 1],
          [Infinity, 0, 1, 1],
          [1, 1, 0, 1],
          [1, 1, 1, 0]
        ],
        pinnedWinner: undefined
      },
      {
        ...baseline,
        demand: [
          [NaN, 1, 1, 1],
          [1, 1, 1, 1]
        ],
        pinnedWinner: undefined
      },
      {...baseline, certificates: [2, 1, 1], pinnedWinner: undefined},
      {...baseline, certificates: [1, 0, 1], pinnedWinner: undefined},
      {...baseline, certificates: [1, 1, 0], pinnedWinner: undefined},
      {
        ...baseline,
        mask: [0, 0, 7, 0],
        // No candidate reaches demand validation. All rows are padding, so invalidCount stays zero.
        demand: [
          [NaN, 1, 1, 1],
          [1, 1, 1, 1]
        ],
        pinnedWinner: {row: MISSING_FACILITY, identity: MISSING_FACILITY}
      },
      baseline
    ]);
  });

  it('withholds every ranking when the retained prefix omits the exhaustive winner', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const baseline: Frame = {
      mask: FULL_MASK,
      travelCosts: GENERATED_FACILITY_TRAVEL_COSTS,
      demand: GENERATED_FACILITY_DEMAND,
      pinnedWinner: {row: MISSING_FACILITY, identity: MISSING_FACILITY}
    };
    await compareFrames(device, 2, 2, [
      baseline,
      {...baseline, mask: [1, 0, 0, 7], pinnedWinner: {row: 0, identity: 9}},
      baseline
    ]);
  });

  it('pins the generated winner for a float32 reduction tree tie', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const slightlyAboveHalf = 0.5 + 3 * 2 ** -24;
    // Lane zero adds lane two and then lane one. The excess in each add is less than
    // half an ulp at the running sum, so the first facility rounds to 4.5 and then 5.
    await compareFrames(device, 2, 1, [
      {
        travelCosts: [
          [4, slightlyAboveHalf, slightlyAboveHalf],
          [4, 0.5, 0.5]
        ],
        demand: [[1, 1, 1]],
        pinnedCosts: [[5], [5]],
        pinnedWinner: {row: 0, identity: 1}
      }
    ]);
  });

  it('enumerates all 300 pairs across workgroups with the implicit 25-row eligibility mask', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const travelCosts = Array.from({length: 25}, () => [0]);
    const demand = [[1]];
    const expected = evaluateGeneratedFacilityScenarioReference(
      Array<number>(25).fill(1),
      2,
      300,
      travelCosts,
      demand
    );
    expect(expected.candidates.status).toEqual({
      count: 300,
      requiredCount: 300,
      overflow: 0,
      complete: 1
    });
    expect(expected.candidates.selectedFacilities.slice(598)).toEqual([23, 24]);
    await compareFrames(device, 300, 2, [{travelCosts, demand, expected}]);
  });

  it('reports the exact maximum combination count and encodes facility row 31 in a uint32 ID', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const travelCosts = Array.from({length: 32}, () => [0]);
    const demand = [[0]];
    // The first two eight-site tuples in the 9-site subproblem are also the first two in
    // the 32-site pool, whose total count is 32! / (8! * 24!) = 10,518,300.
    const prefix = evaluateGeneratedFacilityScenarioReference(
      Array<number>(9).fill(1),
      8,
      2,
      travelCosts,
      demand
    );
    await compareFrames(device, 2, 8, [
      {
        travelCosts,
        demand,
        expected: {
          ...prefix,
          candidates: {
            ...prefix.candidates,
            status: {...prefix.candidates.status, requiredCount: 10518300}
          }
        }
      }
    ]);
    await compareFrames(device, 2, 8, [
      {
        travelCosts,
        demand,
        mask: Array.from({length: 32}, (_, facility) => Number(facility < 7 || facility === 31)),
        pinnedWinner: {row: 0, identity: 0x8000007f}
      }
    ]);
  });
});
