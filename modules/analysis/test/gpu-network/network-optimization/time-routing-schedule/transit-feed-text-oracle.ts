// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkTransitFeedTextProps} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/gtfs-text/index';
import type {
  NetworkTransitFeedProps,
  NetworkTransitFeedResult
} from '../../../../src/gpu-network/network-optimization/time-routing-schedule/feed/network-transit-feed-parameters';

const SATURDAY_EPOCH = 1_772_859_600n;
const SERVICE_DAYS = [
  {date: '20260308', epoch: SATURDAY_EPOCH + 82_800n},
  {date: '20260307', epoch: SATURDAY_EPOCH}
];

export const TEXT_FEED = {
  serviceDays: SERVICE_DAYS,
  tables: {
    'stops.txt': [
      '\uFEFF"stop_name","stop_id"',
      'Terminal,Z',
      'Platform 1,1',
      '"Central, upper level","A,""Central"""',
      'Platform 001,"001"',
      ''
    ].join('\r\n'),
    'trips.txt': [
      'route_id,service_id,trip_id',
      'R,9,5',
      'R,009,"005"',
      'R,"X,""extra""","Q,""loop"""'
    ].join('\n'),
    'stop_times.txt': [
      'arrival_time,stop_id,trip_id,stop_sequence,departure_time,pickup_type,drop_off_type',
      '24:00:10,1,005,010,24:00:11,,',
      '01:00:20,"A,""Central""",5,8,01:00:20,,',
      '6:00:04,Z,"Q,""loop""",5,6:00:04,,',
      '24:00:05,"A,""Central""","005",2,24:00:06,1,1',
      '"23:59:59",001,005,000,"24:00:00",,',
      '01:00:09,1,5,3,01:00:10,0,0',
      '6:00:00,"A,""Central""","Q,""loop""",1,6:00:00,,'
    ].join('\n'),
    'calendar.txt': [
      'end_date,start_date,sunday,saturday,friday,thursday,wednesday,tuesday,monday,service_id',
      '20260308,20260307,1,1,0,0,0,0,0,009',
      '20260308,20260307,1,0,0,0,0,0,0,9'
    ].join('\n'),
    'calendar_dates.txt': [
      'date,exception_type,service_id',
      '20260308,2,"009"',
      '20260308,1,"X,""extra"""'
    ].join('\n'),
    'frequencies.txt': [
      'headway_secs,end_time,exact_times,start_time,trip_id',
      '010,01:00:39,1,01:00:20,"Q,""loop"""'
    ].join('\n')
  }
} satisfies NetworkTransitFeedTextProps;

export function makeStructuredFeed(): NetworkTransitFeedProps {
  const weekdays = {monday: 0, tuesday: 0, wednesday: 0, thursday: 0, friday: 0} as const;
  const dates = {startDate: '20260307', endDate: '20260308'};
  return {
    serviceDays: SERVICE_DAYS,
    stopIds: ['Z', '1', 'A,"Central"', '001'],
    trips: [
      {tripId: '005', serviceId: '009'},
      {tripId: '5', serviceId: '9'},
      {tripId: 'Q,"loop"', serviceId: 'X,"extra"'}
    ],
    stopTimes: [
      {tripId: '005', stopId: '001', stopSequence: 0, arrivalTime: 86_399, departureTime: 86_400},
      {
        tripId: '005',
        stopId: 'A,"Central"',
        stopSequence: 2,
        arrivalTime: 86_405,
        departureTime: 86_406,
        pickupType: 1,
        dropOffType: 1
      },
      {tripId: '005', stopId: '1', stopSequence: 10, arrivalTime: 86_410, departureTime: 86_411},
      {tripId: '5', stopId: '1', stopSequence: 3, arrivalTime: 3_609, departureTime: 3_610},
      {
        tripId: '5',
        stopId: 'A,"Central"',
        stopSequence: 8,
        arrivalTime: 3_620,
        departureTime: 3_620
      },
      {
        tripId: 'Q,"loop"',
        stopId: 'A,"Central"',
        stopSequence: 1,
        arrivalTime: 21_600,
        departureTime: 21_600
      },
      {tripId: 'Q,"loop"', stopId: 'Z', stopSequence: 5, arrivalTime: 21_604, departureTime: 21_604}
    ],
    serviceCalendars: [
      {...weekdays, ...dates, serviceId: '009', saturday: 1, sunday: 1},
      {...weekdays, ...dates, serviceId: '9', saturday: 0, sunday: 1}
    ],
    calendarExceptions: [
      {serviceId: '009', date: '20260308', exceptionType: 2},
      {serviceId: 'X,"extra"', date: '20260308', exceptionType: 1}
    ],
    frequencies: [
      {tripId: 'Q,"loop"', startTime: 3_620, endTime: 3_639, headwaySeconds: 10, exactTimes: 1}
    ]
  };
}

export function makeExpectedTimetable(): NetworkTransitFeedResult {
  return {
    stateCount: 4,
    transitionCount: 4,
    formats: {stateVertices: 'uint32', transitions: 'uint32x2', costs: 'float32x2'},
    stopIds: ['001', '1', 'A,"Central"', 'Z'],
    stateVertices: Uint32Array.of(0, 1, 2, 3),
    transitions: Uint32Array.of(0, 1, 1, 2, 2, 3, 2, 3),
    costs: Float32Array.of(
      86_400,
      86_410, // Saturday local stays aboard through the restricted stop.
      86_410,
      86_420, // Sunday connection is 82,800 + 3,610 to 82,800 + 3,620.
      86_420,
      86_424, // First shuttle uses the four-second duration of the template.
      86_430,
      86_434 // Next departure is 10 seconds later, before the exclusive 86,439 end.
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

export const TEXT_FEED_QUERIES = [
  {
    name: 'two transfers at the exact departures',
    source: 0,
    departure: 86_400,
    arrivals: Float32Array.of(86_400, 86_410, 86_420, 86_424),
    elapsedTimes: Float32Array.of(0, 10, 20, 24),
    predecessors: Uint32Array.of(0xffffffff, 0, 1, 2)
  },
  {
    name: 'missing the first shuttle by one second',
    source: 2,
    departure: 86_421,
    arrivals: Float32Array.of(Infinity, Infinity, 86_421, 86_434),
    elapsedTimes: Float32Array.of(Infinity, Infinity, 0, 13),
    predecessors: Uint32Array.of(0xffffffff, 0xffffffff, 0xffffffff, 3)
  }
];
