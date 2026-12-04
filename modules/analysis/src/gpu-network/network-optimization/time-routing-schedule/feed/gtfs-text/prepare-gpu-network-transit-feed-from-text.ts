// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../../../analysis-core/kernels/gpu-contributor-utils';
import type {
  NetworkTransitFeedResult,
  NetworkTransitServiceDay
} from '../network-transit-feed-parameters';
import {prepareGPUNetworkTransitFeed} from '../prepare-gpu-network-transit-feed';

export type NetworkTransitFeedTextProps = {
  /** Selected service dates and caller-resolved clock origins, as for the structured preparer. */
  serviceDays: readonly NetworkTransitServiceDay[];
  /** Contents of local GTFS tables keyed by filename. */
  tables: {
    'stops.txt': string;
    'trips.txt': string;
    'stop_times.txt': string;
    'calendar.txt'?: string;
    'calendar_dates.txt'?: string;
    'frequencies.txt'?: string;
  };
};

const TRANSIT_FEED_TEXT_ID = 'prepareGPUNetworkTransitFeedFromText';
const BINARY_CODES = [0, 1] as const;
const EXCEPTION_CODES = [1, 2] as const;
const WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'];

type TextRecord = {
  readText(column: string): string;
  readInteger(column: string): number;
  readCode<Code extends number>(column: string, choices: readonly Code[], defaultCode?: Code): Code;
};

type CSVTextParser =
  typeof import('@loaders.gl/tables/csv/parser').CSVLoaderWithParser.parseTextSync;

/**
 * Maps caller-supplied GTFS Schedule text tables to the bounded CPU transit preparer.
 * IDs and dates stay text. Times are forwarded as service-day H:MM:SS, including hours above 23.
 * Supply well-formed CSV, both arrival and departure times at every stop, and `exact_times=1`
 * on every frequency row. The structured preparer checks service references, clocks and limits.
 */
export async function prepareGPUNetworkTransitFeedFromText(
  props: NetworkTransitFeedTextProps
): Promise<NetworkTransitFeedResult> {
  validateRequirement(
    TRANSIT_FEED_TEXT_ID,
    !!props && typeof props === 'object' && !Array.isArray(props),
    'props must supply tables and serviceDays'
  );
  const {tables, serviceDays} = props;
  validateRequirement(
    TRANSIT_FEED_TEXT_ID,
    !!tables && typeof tables === 'object' && !Array.isArray(tables),
    'tables must be an object of GTFS table strings'
  );
  const {
    'stops.txt': stops,
    'trips.txt': trips,
    'stop_times.txt': stopTimes,
    'calendar.txt': calendar,
    'calendar_dates.txt': calendarDates,
    'frequencies.txt': frequencies
  } = tables;
  const {CSVLoaderWithParser} = await import('@loaders.gl/tables/csv/parser');
  const {parseTextSync: parseText} = CSVLoaderWithParser;

  return prepareGPUNetworkTransitFeed({
    serviceDays,
    stopIds: mapTextTable(parseText, 'stops.txt', stops, ['stop_id'], row =>
      row.readText('stop_id')
    ),
    trips: mapTextTable(parseText, 'trips.txt', trips, ['trip_id', 'service_id'], row => ({
      tripId: row.readText('trip_id'),
      serviceId: row.readText('service_id')
    })),
    stopTimes: mapTextTable(
      parseText,
      'stop_times.txt',
      stopTimes,
      ['trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time'],
      row => ({
        tripId: row.readText('trip_id'),
        stopId: row.readText('stop_id'),
        stopSequence: row.readInteger('stop_sequence'),
        arrivalTime: row.readText('arrival_time'),
        departureTime: row.readText('departure_time'),
        pickupType: row.readCode('pickup_type', BINARY_CODES, 0),
        dropOffType: row.readCode('drop_off_type', BINARY_CODES, 0)
      })
    ),
    serviceCalendars:
      calendar === undefined
        ? undefined
        : mapTextTable(
            parseText,
            'calendar.txt',
            calendar,
            ['service_id', 'start_date', 'end_date', ...WEEKDAYS],
            row => ({
              serviceId: row.readText('service_id'),
              startDate: row.readText('start_date'),
              endDate: row.readText('end_date'),
              monday: row.readCode('monday', BINARY_CODES),
              tuesday: row.readCode('tuesday', BINARY_CODES),
              wednesday: row.readCode('wednesday', BINARY_CODES),
              thursday: row.readCode('thursday', BINARY_CODES),
              friday: row.readCode('friday', BINARY_CODES),
              saturday: row.readCode('saturday', BINARY_CODES),
              sunday: row.readCode('sunday', BINARY_CODES)
            })
          ),
    calendarExceptions:
      calendarDates === undefined
        ? undefined
        : mapTextTable(
            parseText,
            'calendar_dates.txt',
            calendarDates,
            ['service_id', 'date', 'exception_type'],
            row => ({
              serviceId: row.readText('service_id'),
              date: row.readText('date'),
              exceptionType: row.readCode('exception_type', EXCEPTION_CODES)
            })
          ),
    frequencies:
      frequencies === undefined
        ? undefined
        : mapTextTable(
            parseText,
            'frequencies.txt',
            frequencies,
            ['trip_id', 'start_time', 'end_time', 'headway_secs'],
            row => ({
              tripId: row.readText('trip_id'),
              startTime: row.readText('start_time'),
              endTime: row.readText('end_time'),
              headwaySeconds: row.readInteger('headway_secs'),
              exactTimes: row.readCode('exact_times', BINARY_CODES, 0)
            })
          )
  });
}

function mapTextTable<Row>(
  parseText: CSVTextParser,
  name: keyof NetworkTransitFeedTextProps['tables'],
  text: string,
  requiredColumns: readonly string[],
  mapRow: (record: TextRecord) => Row
): Row[] {
  const path = `tables[${name}]`;
  validateRequirement(TRANSIT_FEED_TEXT_ID, typeof text === 'string', `${path} must be a string`);

  // Read the header as data so the loader does not rename duplicate columns. Strip an optional
  // UTF-8 BOM before parsing a quoted first header field. Dynamic typing would lose leading zeros.
  const withoutByteOrderMark = text.startsWith('\uFEFF') ? text.slice(1) : text;
  // GTFS permits LF and CRLF record endings and forbids both inside fields. CSVLoader picks one.
  const contents = withoutByteOrderMark.replaceAll('\r\n', '\n');
  const table = parseText(contents, {
    csv: {
      shape: 'array-row-table',
      header: false,
      dynamicTyping: false,
      delimitersToGuess: [','],
      skipEmptyLines: false
    }
  }) as {data: string[][]};

  // Keep actual empty records, including quoted empty IDs. The loader emits one extra empty
  // record after a terminal newline, which terminates the preceding record in GTFS.
  const lastRecord = table.data.at(-1);
  if (contents.endsWith('\n') && lastRecord?.length === 1 && lastRecord[0] === '') {
    table.data.pop();
  }
  const [header = [], ...rows] = table.data;
  const columns = new Map(header.map((column, index) => [column, index] as const));
  validateRequirement(
    TRANSIT_FEED_TEXT_ID,
    header.length > 0 && !columns.has('') && columns.size === header.length,
    `${path} must have a header with nonempty unique column names`
  );
  for (const column of requiredColumns) {
    validateRequirement(
      TRANSIT_FEED_TEXT_ID,
      columns.has(column),
      `${path} must have a ${column} column`
    );
  }
  return rows.map((cells, index) => {
    const recordPath = `${path} record ${index + 2}`;
    validateRequirement(
      TRANSIT_FEED_TEXT_ID,
      cells.length === header.length,
      `${recordPath} must have ${header.length} fields to match the header`
    );
    const readText = (column: string) => {
      const columnIndex = columns.get(column);
      return columnIndex === undefined ? '' : cells[columnIndex];
    };
    return mapRow({
      readText,
      readInteger(column) {
        const value = readText(column);
        validateRequirement(
          TRANSIT_FEED_TEXT_ID,
          value.length > 0 && !/[^0-9]/.test(value),
          `${recordPath}.${column} must be an unsigned decimal integer`
        );
        return Number(value);
      },
      readCode(column, choices, defaultCode) {
        const value = readText(column);
        const code = value === '' ? defaultCode : choices.find(choice => String(choice) === value);
        validateRequirement(
          TRANSIT_FEED_TEXT_ID,
          code !== undefined,
          `${recordPath}.${column} must be ${choices.join(' or ')}`
        );
        return code;
      }
    });
  });
}
