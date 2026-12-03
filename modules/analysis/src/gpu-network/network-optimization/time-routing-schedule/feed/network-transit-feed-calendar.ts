// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../../../analysis-core/kernels/construction-snapshot';
import {
  validateMaximumCount,
  validateRequirement
} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_TRANSIT_CLOCK_SECOND,
  NETWORK_TRANSIT_FEED_ID,
  type NetworkTransitFeedProps,
  type NetworkTransitServiceCalendar,
  type NetworkTransitServiceDay
} from './network-transit-feed-parameters';

const WEEKDAYS = [
  'sunday',
  'monday',
  'tuesday',
  'wednesday',
  'thursday',
  'friday',
  'saturday'
] as const;

type Service = {
  calendar?: NetworkTransitServiceCalendar;
  exceptions: Map<string, 1 | 2>;
  offsets?: number[];
};

export function prepareNetworkTransitCalendar({
  serviceDays,
  serviceCalendars = [],
  calendarExceptions = []
}: NetworkTransitFeedProps): {epoch: bigint; getServiceOffsets(serviceId: string): number[]} {
  const days = readServiceDays(serviceDays);
  const services = new Map<string, Service>();
  for (const row of serviceCalendars) {
    const calendar = captureConstructionFields(row, [
      'serviceId',
      'startDate',
      'endDate',
      ...WEEKDAYS
    ]);
    const {serviceId, startDate, endDate} = calendar;
    requireServiceId('serviceCalendars.serviceId', serviceId);
    readWeekday('serviceCalendars.startDate', startDate);
    readWeekday('serviceCalendars.endDate', endDate);
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      startDate <= endDate,
      'serviceCalendars.endDate must be on or after startDate'
    );
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      WEEKDAYS.every(weekday => calendar[weekday] === 0 || calendar[weekday] === 1),
      'serviceCalendars weekday flags must each be 0 or 1'
    );
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      !services.has(serviceId),
      'serviceCalendars.serviceId must be unique'
    );
    services.set(serviceId, {calendar, exceptions: new Map()});
  }
  for (const {serviceId, date, exceptionType} of calendarExceptions) {
    requireServiceId('calendarExceptions.serviceId', serviceId);
    readWeekday('calendarExceptions.date', date);
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      exceptionType === 1 || exceptionType === 2,
      'calendarExceptions.exceptionType must be 1 (add) or 2 (remove)'
    );
    let service = services.get(serviceId);
    if (!service) {
      service = {exceptions: new Map()};
      services.set(serviceId, service);
    }
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      !service.exceptions.has(date),
      'calendarExceptions must contain at most one row per serviceId and date'
    );
    service.exceptions.set(date, exceptionType);
  }

  return {
    epoch: days[0].epoch,
    getServiceOffsets(serviceId) {
      const service = services.get(serviceId);
      validateRequirement(
        NETWORK_TRANSIT_FEED_ID,
        service !== undefined,
        'trips.serviceId must reference serviceCalendars or calendarExceptions'
      );
      const {calendar, exceptions} = service;
      service.offsets ??= days.flatMap(({date, weekday, offset}) => {
        const exception = exceptions.get(date);
        const runs =
          exception === undefined
            ? calendar &&
              calendar.startDate <= date &&
              date <= calendar.endDate &&
              calendar[weekday] === 1
            : exception === 1;
        return runs ? [offset] : [];
      });
      return service.offsets;
    }
  };
}

function readServiceDays(serviceDays: readonly NetworkTransitServiceDay[]) {
  validateRequirement(
    NETWORK_TRANSIT_FEED_ID,
    serviceDays.length > 0,
    'serviceDays must contain at least one service date and epoch'
  );
  const days = serviceDays.map(({date, epoch}) => {
    const weekday = readWeekday('serviceDays.date', date);
    validateRequirement(
      NETWORK_TRANSIT_FEED_ID,
      typeof epoch === 'bigint' && BigInt.asIntN(64, epoch) === epoch,
      'serviceDays.epoch must be signed Int64 bigint UTC seconds'
    );
    return {date, epoch, weekday};
  });
  days.sort((left, right) => Number(left.date) - Number(right.date));
  const origin = days[0].epoch;
  return days.map((day, index) => {
    if (index > 0) {
      const previous = days[index - 1];
      validateRequirement(
        NETWORK_TRANSIT_FEED_ID,
        previous.date < day.date,
        'serviceDays.date must be unique'
      );
      validateRequirement(
        NETWORK_TRANSIT_FEED_ID,
        previous.epoch < day.epoch,
        'serviceDays.epoch must increase in service date order'
      );
    }
    const offset = Number(day.epoch - origin);
    validateMaximumCount(
      NETWORK_TRANSIT_FEED_ID,
      'serviceDays.epoch span in seconds',
      offset,
      MAXIMUM_TRANSIT_CLOCK_SECOND
    );
    return {...day, offset};
  });
}

function readWeekday(name: string, date: string): (typeof WEEKDAYS)[number] {
  const requirement = `${name} must be a valid Gregorian date in YYYYMMDD form`;
  validateRequirement(
    NETWORK_TRANSIT_FEED_ID,
    typeof date === 'string' && date.length === 8 && /^[0-9]{8}$/.test(date),
    requirement
  );
  const year = Number(date.slice(0, 4));
  const month = Number(date.slice(4, 6));
  const day = Number(date.slice(6));
  // setUTCFullYear avoids the 1900 offset Date.UTC applies to years 0–99.
  const calendarDate = new Date(0);
  calendarDate.setUTCFullYear(year, month - 1, day);
  validateRequirement(
    NETWORK_TRANSIT_FEED_ID,
    year > 0 &&
      calendarDate.getUTCFullYear() === year &&
      calendarDate.getUTCMonth() === month - 1 &&
      calendarDate.getUTCDate() === day,
    requirement
  );
  return WEEKDAYS[calendarDate.getUTCDay()];
}

function requireServiceId(name: string, serviceId: string): void {
  validateRequirement(
    NETWORK_TRANSIT_FEED_ID,
    typeof serviceId === 'string' && serviceId.length > 0,
    `${name} must be a nonempty string`
  );
}
