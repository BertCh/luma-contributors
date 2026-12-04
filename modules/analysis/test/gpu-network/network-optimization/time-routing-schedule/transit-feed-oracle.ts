// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  NetworkTransitFeedProps,
  NetworkTransitFeedResult,
  NetworkTransitStopTime
} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/index';

const SATURDAY_EPOCH = 1_772_859_600n;
export const MISSING_TRANSITION = 0xffffffff;

export function makeTransitFeed(): NetworkTransitFeedProps {
  const weekdays = {
    monday: 1,
    tuesday: 0,
    wednesday: 0,
    thursday: 0,
    friday: 0,
    saturday: 1,
    sunday: 1
  } as const;
  return {
    // Local noon minus 12 elapsed hours moves by 23 hours on spring-forward Sunday.
    serviceDays: [
      {date: '20260308', epoch: SATURDAY_EPOCH + 82_800n},
      {date: '20260309', epoch: SATURDAY_EPOCH + 169_200n},
      {date: '20260307', epoch: SATURDAY_EPOCH}
    ],
    stopIds: ['D', 'B', 'X', 'A', 'C'],
    trips: [
      {tripId: 'bridge', serviceId: 'sunday-only'},
      {tripId: 'local', serviceId: 'weekend'},
      {tripId: 'shuttle', serviceId: 'special'},
      {tripId: 'express', serviceId: 'weekend'},
      {tripId: 'second-express', serviceId: 'weekend'}
    ],
    stopTimes: [
      timedStop('bridge', 'C', 90, '01:00:20'),
      timedStop('local', 'A', 0, '23:59:59', '24:00:00'),
      timedStop('shuttle', 'C', 10, '6:00:00', '6:01:00'),
      timedStop('express', 'B', 50, '24:00:10'),
      timedStop('second-express', 'A', 8, 86_407),
      {...timedStop('bridge', 'X', 40, '01:00:15'), pickupType: 1, dropOffType: 1},
      timedStop('local', 'B', 80, '24:00:30'),
      timedStop('shuttle', 'D', 20, '6:01:04'),
      timedStop('bridge', 'B', 5, '01:00:10'),
      timedStop('express', 'A', 30, '24:00:05'),
      timedStop('second-express', 'B', 9, 86_410)
    ],
    serviceCalendars: [
      {...weekdays, serviceId: 'weekend', startDate: '20260307', endDate: '20260308'},
      {...weekdays, serviceId: 'special', startDate: '20260306', endDate: '20260306'}
    ],
    calendarExceptions: [
      {serviceId: 'special', date: '20260308', exceptionType: 1},
      {serviceId: 'weekend', date: '20260308', exceptionType: 2},
      {serviceId: 'sunday-only', date: '20260308', exceptionType: 1}
    ],
    frequencies: [
      {
        tripId: 'shuttle',
        startTime: '01:00:50',
        endTime: '01:00:51',
        headwaySeconds: 10,
        exactTimes: 1
      },
      {
        tripId: 'shuttle',
        startTime: '01:00:20',
        endTime: '01:00:39',
        headwaySeconds: 10,
        exactTimes: 1
      }
    ]
  };
}

function timedStop(
  tripId: string,
  stopId: string,
  stopSequence: number,
  arrivalTime: string | number,
  departureTime = arrivalTime
): NetworkTransitStopTime {
  return {tripId, stopId, stopSequence, arrivalTime, departureTime};
}

/** Hand-expanded rides in canonical row order, using arithmetic on the service-day clocks. */
export function makeHandTimetable(): NetworkTransitFeedResult {
  return {
    stateCount: 5,
    transitionCount: 7,
    formats: {stateVertices: 'uint32', transitions: 'uint32x2', costs: 'float32x2'},
    stopIds: ['A', 'B', 'C', 'D', 'X'],
    stateVertices: Uint32Array.of(0, 1, 2, 3, 4),
    transitions: Uint32Array.of(0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 3, 2, 3),
    costs: Float32Array.of(
      86_400,
      86_430, // Saturday local at 24:00:00.
      86_405,
      86_410, // Saturday express overtakes it.
      86_407,
      86_410, // A second express arrives at the same time.
      86_410,
      86_420, // Sunday bridge is 82_800 + 3_610 to 82_800 + 3_620.
      86_420,
      86_424, // Sunday shuttle duration is 6:01:04 - 6:01:00 = 4 seconds.
      86_430,
      86_434, // A 10-second headway strictly below the 86_439 window end.
      86_450,
      86_454 // Start of a separate window.
    ),
    schedule: {
      kind: 'transit-timetable',
      temporalContext: {
        unit: 'second',
        epoch: SATURDAY_EPOCH,
        encoding: 'float32-relative',
        axis: {kind: 'irregular'}
      }
    }
  };
}

const MISSING = MISSING_TRANSITION;

/** Hand-traced arrivals and predecessor row IDs, using the rows listed above. */
export const TRANSIT_FEED_QUERIES = [
  {
    name: 'overtaking and two exact transfers',
    source: 0,
    departure: 86_400,
    arrivals: [86_400, 86_410, 86_420, 86_424, Infinity],
    predecessors: [MISSING, 1, 3, 4, MISSING],
    iterationCount: 2
  },
  {
    name: 'boarding a later tied service exactly at its departure',
    source: 0,
    departure: 86_407,
    arrivals: [86_407, 86_410, 86_420, 86_424, Infinity],
    predecessors: [MISSING, 2, 3, 4, MISSING],
    iterationCount: 2
  },
  {
    name: 'missing the last express by one second',
    source: 0,
    departure: 86_408,
    arrivals: [86_408, Infinity, Infinity, Infinity, Infinity],
    predecessors: [MISSING, MISSING, MISSING, MISSING, MISSING],
    iterationCount: 1
  },
  {
    name: 'waiting for the next frequency departure',
    source: 2,
    departure: 86_421,
    arrivals: [Infinity, Infinity, 86_421, 86_434, Infinity],
    predecessors: [MISSING, MISSING, MISSING, 5, MISSING],
    iterationCount: 2
  },
  {
    name: 'waiting after a frequency window closes',
    source: 2,
    departure: 86_440,
    arrivals: [Infinity, Infinity, 86_440, 86_454, Infinity],
    predecessors: [MISSING, MISSING, MISSING, 6, MISSING],
    iterationCount: 2
  }
];

/** Every hand-traced query targets stop D, which is physical vertex and state 3. */
export function makeExpectedTransitFeedSummary(destinationArrival: number): Uint32Array {
  const destinationState = Number.isFinite(destinationArrival) ? 3 : MISSING_TRANSITION;
  const arrivalBits = new Uint32Array(Float32Array.of(destinationArrival).buffer)[0];
  return Uint32Array.of(1, 1, destinationState, arrivalBits);
}
