// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeNetworkTimeRoutingOnCPU} from '../../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  prepareGPUNetworkTransitFeed,
  type NetworkTransitFeedProps
} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/index';
import {
  makeExpectedTransitFeedSummary,
  makeHandTimetable,
  makeTransitFeed,
  MISSING_TRANSITION,
  TRANSIT_FEED_QUERIES
} from './transit-feed-oracle';

it('packs the hand-expanded timetable and gives reordered input tables the same row identities', () => {
  const feed = makeTransitFeed();
  const expected = makeHandTimetable();
  const prepared = prepareGPUNetworkTransitFeed(feed);
  expect(prepared).toEqual(expected);
  expect(
    prepareGPUNetworkTransitFeed({
      serviceDays: [...feed.serviceDays].reverse(),
      stopIds: [...feed.stopIds].reverse(),
      trips: [...feed.trips].reverse(),
      stopTimes: [...feed.stopTimes].reverse(),
      serviceCalendars: [...(feed.serviceCalendars ?? [])].reverse(),
      calendarExceptions: [...(feed.calendarExceptions ?? [])].reverse(),
      frequencies: [...(feed.frequencies ?? [])].reverse()
    })
  ).toEqual(expected);
  expect(feed.stopIds).toEqual(['D', 'B', 'X', 'A', 'C']);
  expect(feed.stopTimes[0].stopId).toBe('C');
  expect(feed.frequencies?.[0].startTime).toBe('01:00:50');
});

for (const query of TRANSIT_FEED_QUERIES) {
  it(`matches hand routing for ${query.name}`, () => {
    const prepared = prepareGPUNetworkTransitFeed(makeTransitFeed());
    const endpoints = Uint32Array.of(query.source, 3);
    const departure = Float32Array.of(query.departure);
    const actual = computeNetworkTimeRoutingOnCPU({...prepared, endpoints, departure});
    expect(actual).toEqual(
      computeNetworkTimeRoutingOnCPU({...makeHandTimetable(), endpoints, departure})
    );
    expect(actual.arrivals).toEqual(Float32Array.from(query.arrivals));
    expect(actual.elapsedTimes).toEqual(
      Float32Array.from(query.arrivals, arrival => arrival - query.departure)
    );
    expect(actual.predecessorTransitions).toEqual(Uint32Array.from(query.predecessors));
    expect(actual.summary).toEqual(makeExpectedTransitFeedSummary(query.arrivals[3]));
    expect(actual.status.invalidCount).toEqual(Uint32Array.of(0));
    expect(actual.status.iterationLimitReached).toEqual(Uint32Array.of(0));
    expect(actual.status.iterationCount).toEqual(Uint32Array.of(query.iterationCount));
    expect(actual.status.converged).toEqual(Uint32Array.of(1));
  });
}

const basicFeed = {
  serviceDays: [{date: '20260307', epoch: 1_772_859_600n}],
  stopIds: ['A', 'B'],
  trips: [{tripId: 'trip', serviceId: 'service'}],
  stopTimes: [
    {tripId: 'trip', stopId: 'A', stopSequence: 0, arrivalTime: 0, departureTime: 1},
    {tripId: 'trip', stopId: 'B', stopSequence: 5, arrivalTime: 3, departureTime: 3}
  ],
  serviceCalendars: [
    {
      serviceId: 'service',
      startDate: '20260307',
      endDate: '20260308',
      monday: 0,
      tuesday: 0,
      wednesday: 0,
      thursday: 0,
      friday: 0,
      saturday: 1,
      sunday: 0
    }
  ],
  calendarExceptions: [{serviceId: 'service', date: '20260308', exceptionType: 1}],
  frequencies: [{tripId: 'trip', startTime: 10, endTime: 20, headwaySeconds: 5, exactTimes: 1}]
} satisfies NetworkTransitFeedProps;

const [firstStop, lastStop] = basicFeed.stopTimes;
const [calendar] = basicFeed.serviceCalendars;
const [exception] = basicFeed.calendarExceptions;
const [frequency] = basicFeed.frequencies;
const [serviceDay] = basicFeed.serviceDays;

it('applies a weekday flag within the calendar range and returns isolated stops', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    serviceDays: [{date: '20260308', epoch: serviceDay.epoch + 82_800n}],
    calendarExceptions: []
  });
  expect(result.stateVertices).toEqual(Uint32Array.of(0, 1));
  expect(result.transitions).toEqual(new Uint32Array());
  expect(result.costs).toEqual(new Float32Array());
});

it('runs on both active service dates including the inclusive calendar end', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    serviceDays: [serviceDay, {date: '20260308', epoch: serviceDay.epoch + 82_800n}],
    serviceCalendars: [{...calendar, sunday: 1}],
    calendarExceptions: [],
    frequencies: []
  });
  expect(result.transitions).toEqual(Uint32Array.of(0, 1, 0, 1));
  expect(result.costs).toEqual(Float32Array.of(1, 3, 82_801, 82_803));
});

it('excludes the aligned end of an exact frequency window', () => {
  const result = prepareGPUNetworkTransitFeed(basicFeed);
  expect(result.costs).toEqual(Float32Array.of(10, 12, 15, 17));
});

it('expands the headway value that passed validation', () => {
  let headwayReads = 0;
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    frequencies: [
      {
        ...frequency,
        startTime: 100,
        endTime: 125,
        get headwaySeconds() {
          return ++headwayReads === 1 ? 10 : -10;
        }
      }
    ]
  });
  expect(headwayReads).toBe(1);
  expect(result.costs).toEqual(Float32Array.of(100, 102, 110, 112, 120, 122));
});

it('validates and uses the same captured stop list', () => {
  let stopListReads = 0;
  const extraStops = Array.from({length: 255}, (_, stop) => `extra-${stop}`);
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    get stopIds() {
      return ++stopListReads < 3 ? basicFeed.stopIds : [...basicFeed.stopIds, ...extraStops];
    }
  });
  expect(stopListReads).toBe(1);
  expect(result.stateCount).toBe(2);
  expect(result.stopIds).toEqual(['A', 'B']);
});

it('uses captured stop-sequence, calendar, and exception values after validation', () => {
  let sequenceReads = 0;
  let weekdayReads = 0;
  let exceptionReads = 0;
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    serviceDays: [serviceDay, {date: '20260308', epoch: serviceDay.epoch + 82_800n}],
    stopTimes: [
      {
        ...firstStop,
        get stopSequence() {
          return ++sequenceReads === 1 ? 0 : 10;
        }
      },
      lastStop
    ],
    serviceCalendars: [
      {
        ...calendar,
        get saturday(): 0 | 1 {
          return ++weekdayReads === 1 ? 1 : 0;
        }
      }
    ],
    calendarExceptions: [
      {
        ...exception,
        get exceptionType(): 1 | 2 {
          return ++exceptionReads === 1 ? 1 : 2;
        }
      }
    ],
    frequencies: []
  });
  expect([sequenceReads, weekdayReads, exceptionReads]).toEqual([1, 1, 1]);
  expect(result.costs).toEqual(Float32Array.of(1, 3, 82_801, 82_803));
});

it('accepts adjacent frequency windows and omits the template departure', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    frequencies: [frequency, {...frequency, startTime: 20, endTime: 21}]
  });
  expect(result.costs).toEqual(Float32Array.of(10, 12, 15, 17, 20, 22));
});

for (const {name, pickupType, dropOffType, transitions, costs} of [
  {
    name: 'pickup prohibited',
    pickupType: 1,
    dropOffType: 0,
    transitions: [0, 1, 0, 2],
    costs: [1, 3, 1, 7]
  },
  {
    name: 'drop-off prohibited',
    pickupType: 0,
    dropOffType: 1,
    transitions: [0, 2, 1, 2],
    costs: [1, 7, 4, 7]
  }
] as const) {
  it(`packs only legal rides with ${name} at the middle stop`, () => {
    const result = prepareGPUNetworkTransitFeed({
      ...basicFeed,
      stopIds: ['A', 'B', 'C'],
      stopTimes: [
        firstStop,
        {...lastStop, departureTime: 4, pickupType, dropOffType},
        {...lastStop, stopId: 'C', stopSequence: 9, arrivalTime: 7, departureTime: 8}
      ],
      frequencies: []
    });
    expect(result.transitions).toEqual(Uint32Array.from(transitions));
    expect(result.costs).toEqual(Float32Array.from(costs));
  });
}

it('permits a zero-time transfer between trips at the same stop', () => {
  const timetable = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    stopIds: ['A', 'B', 'C'],
    trips: [...basicFeed.trips, {tripId: 'connecting-trip', serviceId: 'service'}],
    stopTimes: [
      firstStop,
      {...lastStop, arrivalTime: 100, departureTime: 100},
      {...firstStop, tripId: 'connecting-trip', stopId: 'B', arrivalTime: 100, departureTime: 100},
      {...lastStop, tripId: 'connecting-trip', stopId: 'C', arrivalTime: 130, departureTime: 130}
    ],
    frequencies: []
  });
  const result = computeNetworkTimeRoutingOnCPU({
    ...timetable,
    endpoints: Uint32Array.of(0, 2),
    departure: Float32Array.of(1)
  });
  expect(result.arrivals).toEqual(Float32Array.of(1, 100, 130));
  expect(result.predecessorTransitions).toEqual(Uint32Array.of(MISSING_TRANSITION, 0, 1));
});

it('shifts arrivals and departures at later stops from the first-stop frequency departure', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    stopIds: ['A', 'B', 'C'],
    stopTimes: [
      firstStop,
      {...lastStop, departureTime: 4},
      {...lastStop, stopId: 'C', stopSequence: 9, arrivalTime: 7, departureTime: 8}
    ]
  });
  expect(result.transitions).toEqual(Uint32Array.of(0, 1, 0, 1, 0, 2, 0, 2, 1, 2, 1, 2));
  expect(result.costs).toEqual(Float32Array.of(10, 12, 15, 17, 10, 16, 15, 21, 13, 16, 18, 21));
});

it('retains repeated ride rows as separate predecessor identities', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    frequencies: [],
    trips: [...basicFeed.trips, {tripId: 'duplicate-ride', serviceId: 'service'}],
    stopTimes: [
      ...basicFeed.stopTimes,
      {...firstStop, tripId: 'duplicate-ride'},
      {...lastStop, tripId: 'duplicate-ride'}
    ]
  });
  expect(result.transitions).toEqual(Uint32Array.of(0, 1, 0, 1));
  expect(result.costs).toEqual(Float32Array.of(1, 3, 1, 3));
  expect(
    computeNetworkTimeRoutingOnCPU({
      ...result,
      endpoints: Uint32Array.of(0, 1),
      departure: Float32Array.of(1)
    }).predecessorTransitions
  ).toEqual(Uint32Array.of(0xffffffff, 0));
});

it('keeps adjacent seconds distinct at the accepted float32 horizon', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    frequencies: [],
    stopTimes: [
      {...firstStop, departureTime: 16_777_215},
      {...lastStop, arrivalTime: 16_777_216, departureTime: 16_777_216}
    ]
  });
  expect(result.costs).toEqual(Float32Array.of(16_777_215, 16_777_216));
});

it('accepts the transition limit without dropping the last departure', () => {
  const result = prepareGPUNetworkTransitFeed({
    ...basicFeed,
    frequencies: [{...frequency, startTime: 0, endTime: 4096, headwaySeconds: 1}]
  });
  expect(result.transitionCount).toBe(4096);
  expect(result.costs.slice(-2)).toEqual(Float32Array.of(4095, 4097));
});

const refusals: [patch: Partial<NetworkTransitFeedProps>, message: string][] = [
  [{serviceDays: []}, 'serviceDays must contain at least one service date and epoch'],
  [
    {serviceDays: [{...serviceDay, date: '20260229'}]},
    'serviceDays.date must be a valid Gregorian date in YYYYMMDD form'
  ],
  [
    {serviceDays: [{...serviceDay, epoch: 1n << 63n}]},
    'serviceDays.epoch must be signed Int64 bigint UTC seconds'
  ],
  [{serviceDays: [serviceDay, serviceDay]}, 'serviceDays.date must be unique'],
  [
    {serviceDays: [serviceDay, {...serviceDay, date: '20260308'}]},
    'serviceDays.epoch must increase in service date order'
  ],
  [
    {serviceDays: [serviceDay, {date: '20270101', epoch: serviceDay.epoch + 16_777_217n}]},
    'serviceDays.epoch span in seconds must be at most 16777216'
  ],
  [{stopIds: []}, 'stopIds count must be an integer in [1, 256]'],
  [
    {stopIds: Array.from({length: 257}, (_, stop) => String(stop))},
    'stopIds count must be an integer in [1, 256]'
  ],
  [{stopIds: ['A', '']}, 'stopIds must contain nonempty strings'],
  [{stopIds: ['A', 'A']}, 'stopIds must be unique'],
  [
    {serviceCalendars: [{...calendar, serviceId: ''}]},
    'serviceCalendars.serviceId must be a nonempty string'
  ],
  [
    {serviceCalendars: [{...calendar, startDate: '2026037'}]},
    'serviceCalendars.startDate must be a valid Gregorian date in YYYYMMDD form'
  ],
  [
    {serviceCalendars: [{...calendar, endDate: '20260431'}]},
    'serviceCalendars.endDate must be a valid Gregorian date in YYYYMMDD form'
  ],
  [
    {serviceCalendars: [{...calendar, endDate: '20260306'}]},
    'serviceCalendars.endDate must be on or after startDate'
  ],
  [
    {serviceCalendars: [{...calendar, monday: 2 as 1}]},
    'serviceCalendars weekday flags must each be 0 or 1'
  ],
  [{serviceCalendars: [calendar, calendar]}, 'serviceCalendars.serviceId must be unique'],
  [
    {calendarExceptions: [{...exception, serviceId: ''}]},
    'calendarExceptions.serviceId must be a nonempty string'
  ],
  [
    {calendarExceptions: [{...exception, date: '00000308'}]},
    'calendarExceptions.date must be a valid Gregorian date in YYYYMMDD form'
  ],
  [
    {calendarExceptions: [{...exception, exceptionType: 3 as 1}]},
    'calendarExceptions.exceptionType must be 1 (add) or 2 (remove)'
  ],
  [
    {calendarExceptions: [exception, {...exception, exceptionType: 2}]},
    'calendarExceptions must contain at most one row per serviceId and date'
  ],
  [{trips: [{tripId: '', serviceId: 'service'}]}, 'trips.tripId must be a nonempty string'],
  [
    {trips: [{tripId: 'trip', serviceId: 'missing'}]},
    'trips.serviceId must reference serviceCalendars or calendarExceptions'
  ],
  [{trips: [...basicFeed.trips, ...basicFeed.trips]}, 'trips.tripId must be unique'],
  [
    {stopTimes: [{...firstStop, tripId: 'missing'}, lastStop]},
    'stopTimes.tripId must reference trips'
  ],
  [
    {stopTimes: [{...firstStop, stopId: 'missing'}, lastStop]},
    'stopTimes.stopId must reference stopIds'
  ],
  [
    {stopTimes: [{...firstStop, stopSequence: -1}, lastStop]},
    'stopTimes.stopSequence must be an integer in [0, 4294967295]'
  ],
  [
    {stopTimes: [{...firstStop, arrivalTime: '1:99:00'}, lastStop]},
    'stopTimes.arrivalTime must be H:MM:SS with minutes and seconds in [00, 59] or whole seconds'
  ],
  [
    {stopTimes: [{...firstStop, departureTime: 1.25}, lastStop]},
    'stopTimes.departureTime must be an integer in [0, 16777216]'
  ],
  [
    {stopTimes: [{...firstStop, arrivalTime: 2}, lastStop]},
    'stopTimes.departureTime must be at or after arrivalTime'
  ],
  [
    {stopTimes: [{...firstStop, pickupType: 2 as 1}, lastStop]},
    'stopTimes.pickupType must be 0 or 1'
  ],
  [
    {stopTimes: [firstStop, {...lastStop, dropOffType: 3 as 1}]},
    'stopTimes.dropOffType must be 0 or 1'
  ],
  [{stopTimes: [firstStop]}, 'stopTimes must contain at least two rows per trip'],
  [
    {stopTimes: [firstStop, {...lastStop, stopSequence: 0}]},
    'stopTimes.stopSequence must be unique within each trip'
  ],
  [
    {stopTimes: [firstStop, {...lastStop, arrivalTime: 0}]},
    'stopTimes.arrivalTime must be at or after the previous stop departureTime'
  ],
  [{frequencies: [{...frequency, tripId: 'missing'}]}, 'frequencies.tripId must reference trips'],
  [
    {frequencies: [{...frequency, exactTimes: 0}]},
    'frequencies.exactTimes must be 1 for exact departures'
  ],
  [
    {frequencies: [{...frequency, headwaySeconds: 0}]},
    'frequencies.headwaySeconds must be an integer in [1, 4294967295]'
  ],
  [{frequencies: [{...frequency, endTime: 10}]}, 'frequencies.endTime must be after startTime'],
  [
    {frequencies: [frequency, {...frequency, startTime: 19, endTime: 30}]},
    'frequencies windows must not overlap within a trip'
  ],
  [
    {frequencies: [{...frequency, startTime: 0, endTime: 4097, headwaySeconds: 1}]},
    'transitionCount must be at most 4096'
  ],
  [
    {frequencies: [{...frequency, startTime: 16_777_215, endTime: 16_777_216}]},
    'costs relative arrival seconds must be at most 16777216'
  ]
];

for (const [patch, message] of refusals) {
  it(`refuses invalid input when ${message}`, () => {
    expect(() => prepareGPUNetworkTransitFeed({...basicFeed, ...patch})).toThrow(
      `prepareGPUNetworkTransitFeed ${message}`
    );
  });
}

it('reports a named refusal for malformed runtime tables', () => {
  for (const [input, message] of [
    [null, 'props must supply feed tables'],
    [{...basicFeed, stopTimes: null}, 'stopTimes must be an array'],
    [{...basicFeed, trips: [null]}, 'trips must contain row objects']
  ] as const) {
    expect(() => prepareGPUNetworkTransitFeed(input as unknown as NetworkTransitFeedProps)).toThrow(
      `prepareGPUNetworkTransitFeed ${message}`
    );
  }
});
