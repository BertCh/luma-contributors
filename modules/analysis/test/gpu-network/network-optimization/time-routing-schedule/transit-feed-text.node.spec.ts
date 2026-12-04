// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  prepareGPUNetworkTransitFeed,
  prepareGPUNetworkTransitFeedFromText,
  type NetworkTransitFeedTextProps
} from '../../../../src/gpu-network/index';
import {makeExpectedTimetable, makeStructuredFeed, TEXT_FEED} from './transit-feed-text-oracle';

const SMALL_FEED: NetworkTransitFeedTextProps = {
  serviceDays: [{date: '20260307', epoch: 1_772_859_600n}],
  tables: {
    'stops.txt': 'stop_id\n1\n001\n',
    'trips.txt': 'trip_id,service_id\n007,009\n',
    'stop_times.txt':
      'trip_id,stop_id,stop_sequence,arrival_time,departure_time\n' +
      '007,1,10,24:00:03,24:00:03\n' +
      '007,001,2,23:59:59,24:00:00\n',
    'calendar.txt':
      'service_id,start_date,end_date,monday,tuesday,wednesday,thursday,friday,saturday,sunday\n' +
      '009,20260307,20260307,0,0,0,0,0,1,0\n'
  }
};

type Tables = NetworkTransitFeedTextProps['tables'];

function prepareWithTables(patch: Partial<Tables>) {
  return prepareGPUNetworkTransitFeedFromText({
    ...SMALL_FEED,
    tables: {...SMALL_FEED.tables, ...patch}
  });
}

it('packs the same states, transition rows and float32 words as the structured feed', async () => {
  const actual = await prepareGPUNetworkTransitFeedFromText(TEXT_FEED);
  const structured = prepareGPUNetworkTransitFeed(makeStructuredFeed());
  expect(actual).toEqual(makeExpectedTimetable());
  expect(actual).toEqual(structured);
  expect(new Uint32Array(actual.costs.buffer)).toEqual(new Uint32Array(structured.costs.buffer));
});

it.each([
  'stop_id\n001\n1\n',
  'stop_id\r\n001\n1\n'
])('matches structured stop rows for terminated CSV %j', async stops => {
  const structured = prepareGPUNetworkTransitFeed({
    serviceDays: SMALL_FEED.serviceDays,
    stopIds: ['001', '1'],
    trips: [{tripId: '007', serviceId: '009'}],
    stopTimes: [
      {tripId: '007', stopId: '001', stopSequence: 2, arrivalTime: 86_399, departureTime: 86_400},
      {tripId: '007', stopId: '1', stopSequence: 10, arrivalTime: 86_403, departureTime: 86_403}
    ],
    calendarExceptions: [{serviceId: '009', date: '20260307', exceptionType: 1}]
  });
  await expect(prepareWithTables({'stops.txt': stops})).resolves.toEqual(structured);
});

it.each([
  'stop_id\n001\n""\n1\n',
  'stop_id\n001\n1\n""\n',
  'stop_id\n001\n1\n\n'
])('refuses an empty stop ID in terminated CSV %j', async stops => {
  await expect(prepareWithTables({'stops.txt': stops})).rejects.toThrow(
    /^prepareGPUNetworkTransitFeed stopIds must contain nonempty strings$/
  );
});

it('allows alighting and prohibits boarding at a middle stop with asymmetric flags', async () => {
  const result = await prepareWithTables({
    'stops.txt': 'stop_id\nC\nA\nB\n',
    'stop_times.txt':
      'trip_id,stop_id,stop_sequence,arrival_time,departure_time,pickup_type,drop_off_type\n' +
      '007,A,1,6:00:00,6:00:00,0,0\n' +
      '007,B,2,6:00:10,6:00:11,1,0\n' +
      '007,C,3,6:00:20,6:00:20,0,0\n'
  });
  expect(result.stopIds).toEqual(['A', 'B', 'C']);
  expect(result.transitions).toEqual(Uint32Array.of(0, 1, 0, 2));
  expect(result.costs).toEqual(Float32Array.of(21_600, 21_610, 21_600, 21_620));
});

it('accepts a compatible aligned frequency end and excludes the departure at that end', async () => {
  const timetable = await prepareGPUNetworkTransitFeedFromText({
    ...TEXT_FEED,
    tables: {
      ...TEXT_FEED.tables,
      'frequencies.txt': TEXT_FEED.tables['frequencies.txt'].replace('01:00:39', '01:00:40')
    }
  });
  expect(timetable).toEqual(makeExpectedTimetable());
});

it('accepts omitted optional tables and header-only exception and frequency tables', async () => {
  const ordinary = await prepareGPUNetworkTransitFeedFromText(SMALL_FEED);
  expect(ordinary.stopIds).toEqual(['001', '1']);
  expect(ordinary.transitions).toEqual(Uint32Array.of(0, 1));
  expect(ordinary.costs).toEqual(Float32Array.of(86_400, 86_403));
  await expect(
    prepareWithTables({
      'calendar_dates.txt': 'service_id,date,exception_type\n',
      'frequencies.txt': 'trip_id,start_time,end_time,headway_secs,exact_times\n'
    })
  ).resolves.toEqual(ordinary);
  await expect(
    prepareWithTables({
      'calendar.txt': undefined,
      'calendar_dates.txt': 'service_id,date,exception_type\n009,20260307,1\n'
    })
  ).resolves.toEqual(ordinary);
});

it('requires an object of table contents', async () => {
  await expect(
    prepareGPUNetworkTransitFeedFromText(null as unknown as NetworkTransitFeedTextProps)
  ).rejects.toThrow(
    /^prepareGPUNetworkTransitFeedFromText props must supply tables and serviceDays$/
  );
  await expect(
    prepareGPUNetworkTransitFeedFromText({...SMALL_FEED, tables: [] as unknown as Tables})
  ).rejects.toThrow(
    /^prepareGPUNetworkTransitFeedFromText tables must be an object of GTFS table strings$/
  );
});

const INVALID_TABLES: [keyof Tables, unknown][] = [
  ['stops.txt', undefined],
  ['trips.txt', 1],
  ['stop_times.txt', []],
  ['calendar_dates.txt', null]
];

it.each(INVALID_TABLES)('requires supplied table %s to contain text', async (name, value) => {
  await expect(prepareWithTables({[name]: value} as Partial<Tables>)).rejects.toThrow(
    `prepareGPUNetworkTransitFeedFromText tables[${name}] must be a string`
  );
});

it.each([
  '',
  'stop_id,stop_id\n001,1',
  'stop_id,\n001,other'
])('requires a nonempty, unique header in %j', async stops => {
  await expect(prepareWithTables({'stops.txt': stops})).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[stops.txt] must have a header with nonempty unique column names'
  );
});

it.each([
  ['stops.txt', 'other\n001', 'stop_id'],
  ['trips.txt', 'trip_id\n007', 'service_id'],
  ['stop_times.txt', 'trip_id,stop_id,stop_sequence,arrival_time', 'departure_time'],
  [
    'calendar.txt',
    'service_id,start_date,end_date,monday,tuesday,wednesday,thursday,friday,saturday',
    'sunday'
  ],
  ['calendar_dates.txt', 'service_id,date', 'exception_type'],
  ['frequencies.txt', 'trip_id,start_time,end_time', 'headway_secs']
])('requires the consumed header columns of %s', async (name, table, column) => {
  await expect(prepareWithTables({[name]: table})).rejects.toThrow(
    `prepareGPUNetworkTransitFeedFromText tables[${name}] must have a ${column} column`
  );
});

it.each(['007', '007,009,extra'])('checks the record width for %j', async row => {
  await expect(prepareWithTables({'trips.txt': `trip_id,service_id\n${row}`})).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[trips.txt] record 2 must have 2 fields to match the header'
  );
});

it.each(['', '1e1', '-1', '0x10'])('requires decimal stop_sequence text in %j', async value => {
  await expect(
    prepareWithTables({
      'stop_times.txt': SMALL_FEED.tables['stop_times.txt'].replace(',10,', `,${value},`)
    })
  ).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[stop_times.txt] record 2.stop_sequence must be an unsigned decimal integer'
  );
});

it('requires decimal headways and canonical GTFS codes', async () => {
  await expect(
    prepareWithTables({
      'frequencies.txt':
        'trip_id,start_time,end_time,headway_secs,exact_times\n007,1:00:00,1:00:20,2.0,1'
    })
  ).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[frequencies.txt] record 2.headway_secs must be an unsigned decimal integer'
  );
  await expect(
    prepareWithTables({'calendar_dates.txt': 'service_id,date,exception_type\n009,20260307,0'})
  ).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[calendar_dates.txt] record 2.exception_type must be 1 or 2'
  );
  await expect(
    prepareWithTables({
      'stop_times.txt':
        'trip_id,stop_id,stop_sequence,arrival_time,departure_time,pickup_type\n007,001,0,6:00:00,6:00:00,2'
    })
  ).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[stop_times.txt] record 2.pickup_type must be 0 or 1'
  );
  await expect(
    prepareWithTables({'calendar.txt': SMALL_FEED.tables['calendar.txt']?.replace(',1,0', ',,0')})
  ).rejects.toThrow(
    'prepareGPUNetworkTransitFeedFromText tables[calendar.txt] record 2.saturday must be 0 or 1'
  );
});

it.each([
  'trip_id,start_time,end_time,headway_secs\n007,6:00:00,6:00:30,10',
  'trip_id,start_time,end_time,headway_secs,exact_times\n007,6:00:00,6:00:30,10,',
  'trip_id,start_time,end_time,headway_secs,exact_times\n007,6:00:00,6:00:30,10,0'
])('refuses inexact frequencies with a missing, blank or zero exact_times value', async frequencies => {
  await expect(prepareWithTables({'frequencies.txt': frequencies})).rejects.toThrow(
    /^prepareGPUNetworkTransitFeed frequencies\.exactTimes must be 1 for exact departures$/
  );
});

it('propagates the structured preparer checks for missing times and unknown service IDs', async () => {
  await expect(
    prepareWithTables({
      'stop_times.txt': SMALL_FEED.tables['stop_times.txt'].replace(',24:00:03,', ',,')
    })
  ).rejects.toThrow(/^prepareGPUNetworkTransitFeed stopTimes\.arrivalTime must be H:MM:SS/);
  await expect(prepareWithTables({'calendar.txt': undefined})).rejects.toThrow(
    /^prepareGPUNetworkTransitFeed trips\.serviceId must reference serviceCalendars or calendarExceptions$/
  );
});
