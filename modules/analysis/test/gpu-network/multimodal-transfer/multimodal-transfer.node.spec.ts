// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  prepareGPUNetworkMultimodalTransfer,
  readGPUNetworkMultimodalJourney,
  type NetworkMultimodalTransferProps
} from '../../../src/gpu-network/multimodal-transfer/index';
import {computeNetworkTimeRoutingOnCPU} from '../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  enumerateMultimodalJourneys,
  getJourneyLegs,
  JOURNEY_CASES,
  makeDirectWalkTieFixture,
  makeEmptyMultimodalFixture,
  makeMultimodalFixture,
  makeThroughRideFixture
} from './multimodal-transfer-oracle';

const CLOCK_END = 16_777_216;

it('packs distinct boarding and alighting states and two cost rows per transition', () => {
  const props = makeMultimodalFixture();
  const prepared = prepareGPUNetworkMultimodalTransfer(props);
  expect(prepared.stateCount).toBe(10);
  expect(prepared.transitionCount).toBe(9);
  expect(prepared.endpoints).toEqual(Uint32Array.of(0, 9));
  expect(prepared.stateVertices).toEqual(Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 9));
  expect(prepared.transitions).toEqual(
    Uint32Array.of(0, 9, 0, 1, 1, 6, 1, 6, 5, 4, 7, 4, 7, 4, 6, 7, 4, 9)
  );
  expect(prepared.costs).toEqual(
    Float32Array.of(
      0,
      35,
      CLOCK_END - 35,
      CLOCK_END,
      0,
      5,
      CLOCK_END - 5,
      CLOCK_END,
      10,
      20,
      10,
      20,
      12,
      24,
      12,
      24,
      21,
      25,
      21,
      25,
      24,
      30,
      24,
      30,
      32,
      40,
      32,
      40,
      0,
      4,
      CLOCK_END - 4,
      CLOCK_END,
      0,
      3,
      CLOCK_END - 3,
      CLOCK_END
    )
  );
  expect(prepared.schedule.kind).toBe('time-windows');
  expect(prepared.schedule.temporalContext).toEqual(props.timetable.schedule.temporalContext);
  props.timetable.transitions.fill(0);
  props.timetable.costs.fill(0);
  expect(prepared.transitions.slice(4, 6)).toEqual(Uint32Array.of(1, 6));
  expect(prepared.costs.slice(8, 12)).toEqual(Float32Array.of(10, 20, 10, 20));
});

it.each(JOURNEY_CASES)('$name', fixture => {
  const props = makeMultimodalFixture(fixture.walking);
  const oracle = enumerateMultimodalJourneys(props, fixture.departure);
  expect(oracle.arrivalTime).toBe(fixture.arrival);
  const expectedCount = Number.isFinite(fixture.arrival) ? (fixture.optimalJourneyCount ?? 1) : 0;
  expect(oracle.optimalJourneys).toHaveLength(expectedCount);
  const prepared = prepareGPUNetworkMultimodalTransfer(props);
  const routing = computeNetworkTimeRoutingOnCPU({
    ...prepared,
    departure: Float32Array.of(fixture.departure)
  });
  const journey = readGPUNetworkMultimodalJourney(prepared, routing);
  expect(journey.arrivalTime).toBe(oracle.arrivalTime);
  expect(journey.status).toEqual({complete: 1, invalidCount: 0, iterationLimitReached: 0});
  if (expectedCount === 0) expect(journey.legs).toEqual([]);
  else expect(oracle.optimalJourneys).toContainEqual(getJourneyLegs(journey));
  if (fixture.waits) expect(journey.legs.map(leg => leg.waitSeconds)).toEqual(fixture.waits);
  if (fixture.timetableRows) {
    expect(
      journey.legs.flatMap(({transition}) =>
        transition.kind === 'transit' ? [transition.timetableRow] : []
      )
    ).toEqual(fixture.timetableRows);
  }
});

it('uses the direct walk when both paths can install the same arrival in sweep one', () => {
  const departure = Float32Array.of(5);
  const props = makeDirectWalkTieFixture();
  const transitOnly = prepareGPUNetworkMultimodalTransfer({...props, directWalkSeconds: undefined});
  const transit = computeNetworkTimeRoutingOnCPU({...transitOnly, departure});
  expect(
    readGPUNetworkMultimodalJourney(transitOnly, transit).legs.map(leg => leg.transition.kind)
  ).toEqual(['access', 'transit', 'egress']);
  expect(transit.arrivals[transitOnly.endpoints[1]]).toBe(23);

  const prepared = prepareGPUNetworkMultimodalTransfer(props);
  const routing = computeNetworkTimeRoutingOnCPU({...prepared, departure});
  const journey = readGPUNetworkMultimodalJourney(prepared, routing);
  expect(journey.arrivalTime).toBe(23);
  expect(journey.legs.map(leg => leg.transition.kind)).toEqual(['direct-walk']);
});

it('preserves a through ride past a stop closed to boarding and alighting', () => {
  const fixture = makeThroughRideFixture();
  const prepared = prepareGPUNetworkMultimodalTransfer(fixture.props);
  const routing = computeNetworkTimeRoutingOnCPU({
    ...prepared,
    departure: Float32Array.of(fixture.departure)
  });
  const journey = readGPUNetworkMultimodalJourney(prepared, routing);
  expect(fixture.props.timetable.transitions).toEqual(Uint32Array.of(0, 2));
  expect(journey.arrivalTime).toBe(fixture.arrival);
  expect(getJourneyLegs(journey)).toEqual(fixture.legs);
});

it('keeps empty transition and cost arrays at zero logical rows for CPU routing', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeEmptyMultimodalFixture());
  expect(prepared.transitionCount).toBe(0);
  expect(prepared.transitionDetails).toHaveLength(0);
  expect(prepared.transitions).toHaveLength(0);
  expect(prepared.costs).toHaveLength(0);
  const routing = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  expect(readGPUNetworkMultimodalJourney(prepared, routing)).toEqual({
    arrivalTime: Infinity,
    legs: [],
    status: {complete: 1, invalidCount: 0, iterationLimitReached: 0}
  });
});

it('snapshots the egress membership before an access getter can clear the caller array', () => {
  const props = makeMultimodalFixture();
  const egress = [...props.egress];
  const access = [
    {
      stopId: 'Entry',
      get walkSeconds() {
        egress.length = 0;
        return 3;
      },
      modeChangeSeconds: 2
    }
  ];
  const prepared = prepareGPUNetworkMultimodalTransfer({...props, access, egress});
  expect(egress).toHaveLength(0);
  expect(prepared.transitionCount).toBe(9);
  expect(prepared.transitionDetails).toHaveLength(9);
  expect(prepared.transitions.slice(-2)).toEqual(Uint32Array.of(4, 9));
  expect(prepared.costs.slice(-4)).toEqual(Float32Array.of(0, 3, CLOCK_END - 3, CLOCK_END));
  const routing = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  expect(readGPUNetworkMultimodalJourney(prepared, routing).arrivalTime).toBe(33);
});

it('accepts durations at the whole-second cap and the last possible departure', () => {
  for (const duration of [0, 1, CLOCK_END]) {
    const props = makeMultimodalFixture({
      access: [],
      egress: [],
      transfers: [],
      directWalkSeconds: duration
    });
    const prepared = prepareGPUNetworkMultimodalTransfer(props);
    const lastDeparture = CLOCK_END - duration;
    const nextDeparture = lastDeparture === CLOCK_END ? CLOCK_END + 2 : lastDeparture + 1;
    for (const departure of [lastDeparture, nextDeparture]) {
      const routing = computeNetworkTimeRoutingOnCPU({
        ...prepared,
        departure: Float32Array.of(departure)
      });
      const journey = readGPUNetworkMultimodalJourney(prepared, routing);
      const expected = departure === lastDeparture ? CLOCK_END : Infinity;
      expect(journey.arrivalTime).toBe(expected);
      expect(journey.status.complete).toBe(1);
    }
  }
});

it('publishes a budget-limited incumbent without certifying its parent chain', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer({
    ...makeMultimodalFixture(),
    maximumIterations: 1
  });
  const routing = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  expect(readGPUNetworkMultimodalJourney(prepared, routing)).toEqual({
    arrivalTime: 40,
    legs: [],
    status: {complete: 0, invalidCount: 0, iterationLimitReached: 1}
  });
});

const CONSTRUCTION_REFUSALS: [string, (props: NetworkMultimodalTransferProps) => object][] = [
  ['timetable must be a prepared transit timetable', () => ({timetable: null})],
  [
    'timetable.schedule.kind must be transit-timetable',
    ({timetable}) => ({
      timetable: {...timetable, schedule: {...timetable.schedule, kind: 'time-windows'}}
    })
  ],
  [
    'schedule.temporalContext must declare a float32-relative clock',
    ({timetable}) => ({
      timetable: {...timetable, schedule: {...timetable.schedule, temporalContext: null}}
    })
  ],
  [
    'timetable.schedule.temporalContext.unit must be second',
    ({timetable}) => ({
      timetable: {
        ...timetable,
        schedule: {
          ...timetable.schedule,
          temporalContext: {...timetable.schedule.temporalContext, unit: 'millisecond'}
        }
      }
    })
  ],
  [
    'timetable.stopIds must be an array',
    ({timetable}) => ({
      timetable: {...timetable, stopIds: null}
    })
  ],
  [
    'timetable.stopIds count must be an integer in [1, 127]',
    ({timetable}) => ({
      timetable: {...timetable, stopIds: Array.from({length: 128}, (_, stopRow) => String(stopRow))}
    })
  ],
  [
    'timetable.stopIds must contain unique nonempty strings',
    ({timetable}) => ({
      timetable: {...timetable, stopIds: ['Entry', 'Entry', 'Exit', 'MidLeft']}
    })
  ],
  [
    'timetable.transitions must be packed uint32x2 pairs',
    ({timetable}) => ({
      timetable: {...timetable, transitions: Uint32Array.of(0)}
    })
  ],
  [
    'timetable.costs must be packed float32x2 pairs',
    ({timetable}) => ({
      timetable: {...timetable, costs: new Uint32Array(10)}
    })
  ],
  [
    'timetable.costs (scalar words) must have 10 rows',
    ({timetable}) => ({
      timetable: {...timetable, costs: new Float32Array(8)}
    })
  ],
  [
    'timetable.transitions[0] must index timetable.stopIds',
    ({timetable}) => ({
      timetable: {
        ...timetable,
        transitions: Uint32Array.of(0, 4, ...timetable.transitions.slice(2))
      }
    })
  ],
  [
    'timetable.costs[0].departureTime must be an integer in [0, 16777216]',
    ({timetable}) => ({
      timetable: {...timetable, costs: Float32Array.of(0.5, ...timetable.costs.slice(1))}
    })
  ],
  [
    'timetable.costs[0].arrivalTime must be an integer in [10, 16777216]',
    ({timetable}) => ({
      timetable: {...timetable, costs: Float32Array.of(10, 9, ...timetable.costs.slice(2))}
    })
  ],
  ['access must be an array of stop links', () => ({access: null})],
  ['egress must be an array of stop links', () => ({egress: null})],
  ['transfers must be an array of transfer links', () => ({transfers: null})],
  [
    'combined transitionCount must be an integer in [0, 4096]',
    ({access}) => ({
      access: Array.from({length: 4096}, () => access[0])
    })
  ],
  [
    'maximumIterations must be an integer in [0, 65536]',
    () => ({
      maximumIterations: 65_537
    })
  ],
  ['directWalkSeconds must be an integer in [0, 16777216]', () => ({directWalkSeconds: -1})],
  ['access[0] must be a stop link', () => ({access: [null]})],
  ['egress[0] must be a stop link', () => ({egress: [null]})],
  ['transfers[0] must be a transfer link', () => ({transfers: [null]})],
  [
    'access[0].stopId must reference timetable.stopIds',
    () => ({
      access: [{stopId: 'Unknown', walkSeconds: 1}]
    })
  ],
  [
    'egress[0].stopId must reference timetable.stopIds',
    () => ({
      egress: [{stopId: 'Unknown', walkSeconds: 1}]
    })
  ],
  [
    'transfers[0].fromStopId must reference timetable.stopIds',
    () => ({
      transfers: [{fromStopId: 'Unknown', toStopId: 'MidRight', walkSeconds: 1}]
    })
  ],
  [
    'transfers[0].toStopId must reference timetable.stopIds',
    () => ({
      transfers: [{fromStopId: 'MidLeft', toStopId: 'Unknown', walkSeconds: 1}]
    })
  ],
  [
    'access[0].walkSeconds must be an integer in [0, 16777216]',
    () => ({
      access: [{stopId: 'Entry', walkSeconds: 0.5}]
    })
  ],
  [
    'egress[0].modeChangeSeconds must be an integer in [0, 16777216]',
    () => ({
      egress: [{stopId: 'Exit', walkSeconds: 0, modeChangeSeconds: NaN}]
    })
  ],
  [
    'transfers[0] total seconds must be an integer in [0, 16777216]',
    () => ({
      transfers: [
        {fromStopId: 'MidLeft', toStopId: 'MidRight', walkSeconds: CLOCK_END, modeChangeSeconds: 1}
      ]
    })
  ]
];

it.each(CONSTRUCTION_REFUSALS)('refuses %s', (message, patch) => {
  const props = makeMultimodalFixture();
  expect(() => prepareGPUNetworkMultimodalTransfer({...props, ...patch(props)})).toThrow(
    `prepareGPUNetworkMultimodalTransfer ${message}`
  );
});

it('refuses missing props with the preparer ID', () => {
  expect(() =>
    prepareGPUNetworkMultimodalTransfer(undefined as unknown as NetworkMultimodalTransferProps)
  ).toThrow(
    'prepareGPUNetworkMultimodalTransfer props must supply timetable and directed walking links'
  );
});

it('refuses a broken predecessor path from a mismatched readback', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeMultimodalFixture());
  const readback = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  readback.predecessorTransitions[prepared.endpoints[1]] = 1;
  expect(() => readGPUNetworkMultimodalJourney(prepared, readback)).toThrow(
    'readGPUNetworkMultimodalJourney readback.predecessorTransitions must identify directed transitions'
  );
});

it('refuses a same-endpoints predecessor with incompatible timetable times', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeMultimodalFixture());
  const readback = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  expect(readback.predecessorTransitions[6]).toBe(2);
  readback.predecessorTransitions[6] = 3;
  expect(() => readGPUNetworkMultimodalJourney(prepared, readback)).toThrow(
    'transit legs must be boardable and match the scheduled arrival'
  );
});

it('refuses a correct arrival from a transit leg the passenger could not board', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeMultimodalFixture());
  const readback = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  readback.arrivals[1] = 11;
  expect(() => readGPUNetworkMultimodalJourney(prepared, readback)).toThrow(
    'transit legs must be boardable and match the scheduled arrival'
  );
});

it('refuses a walking parent with a label that drops the mode-change duration', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeMultimodalFixture());
  const readback = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  readback.arrivals[1] = 8;
  expect(() => readGPUNetworkMultimodalJourney(prepared, readback)).toThrow(
    'walking legs must match the walk and mode-change duration'
  );
});

it('refuses arrival bits inconsistent with the destination label', () => {
  const prepared = prepareGPUNetworkMultimodalTransfer(makeMultimodalFixture());
  const readback = computeNetworkTimeRoutingOnCPU({...prepared, departure: Float32Array.of(5)});
  readback.summary[3] = new Uint32Array(Float32Array.of(34).buffer)[0];
  expect(() => readGPUNetworkMultimodalJourney(prepared, readback)).toThrow(
    'readback.summary arrival bits must match the destination label'
  );
});
