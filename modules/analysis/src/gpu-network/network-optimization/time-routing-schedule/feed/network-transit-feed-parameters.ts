// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkTimeRoutingSchedule} from '../../network-time-routing-parameters';

export type NetworkTransitTrip = {
  tripId: string;
  serviceId: string;
};

export type NetworkTransitStopTime = {
  tripId: string;
  stopId: string;
  stopSequence: number;
  /** GTFS H:MM:SS text or whole seconds since the service-day origin. Hours may exceed 23. */
  arrivalTime: string | number;
  departureTime: string | number;
  /** 0 (default) permits boarding, 1 prohibits it. */
  pickupType?: 0 | 1;
  /** 0 (default) permits alighting, 1 prohibits it. */
  dropOffType?: 0 | 1;
};

export type NetworkTransitServiceCalendar = {
  serviceId: string;
  /** Inclusive Gregorian service dates in YYYYMMDD form. */
  startDate: string;
  endDate: string;
  monday: 0 | 1;
  tuesday: 0 | 1;
  wednesday: 0 | 1;
  thursday: 0 | 1;
  friday: 0 | 1;
  saturday: 0 | 1;
  sunday: 0 | 1;
};

export type NetworkTransitCalendarException = {
  serviceId: string;
  date: string;
  /** 1 adds this service on the date, 2 removes it. */
  exceptionType: 1 | 2;
};

export type NetworkTransitFrequency = {
  tripId: string;
  /** First-stop departure bounds in the same form as stop times. */
  startTime: string | number;
  /** Exclusive bound. This adapter also accepts an end aligned with the headway grid. */
  endTime: string | number;
  headwaySeconds: number;
  /** The timetable accepts only 1. Omitted or 0 denotes an inexact headway in GTFS. */
  exactTimes?: 0 | 1;
};

export type NetworkTransitServiceDay = {
  /** Gregorian service date in YYYYMMDD form. */
  date: string;
  /** UTC epoch seconds at local noon of this service date minus 12 elapsed hours. */
  epoch: bigint;
};

export type NetworkTransitFeedProps = {
  /** Selected service dates and their clock origins, including prior days with desired late trips. */
  serviceDays: readonly NetworkTransitServiceDay[];
  /** Stops on this subnetwork, including any isolated query endpoints. */
  stopIds: readonly string[];
  trips: readonly NetworkTransitTrip[];
  stopTimes: readonly NetworkTransitStopTime[];
  serviceCalendars?: readonly NetworkTransitServiceCalendar[];
  calendarExceptions?: readonly NetworkTransitCalendarException[];
  frequencies?: readonly NetworkTransitFrequency[];
};

export type NetworkTransitFeedResult = {
  stateCount: number;
  transitionCount: number;
  formats: {stateVertices: 'uint32'; transitions: 'uint32x2'; costs: 'float32x2'};
  /** Stop identifiers in state and physical vertex order (lexicographic UTF-16 order). */
  stopIds: readonly string[];
  stateVertices: Uint32Array;
  /** Interleaved source and destination state indices. */
  transitions: Uint32Array;
  /** Interleaved departure and arrival seconds relative to the earliest service-day origin. */
  costs: Float32Array;
  schedule: NetworkTimeRoutingSchedule & {kind: 'transit-timetable'};
};

export const NETWORK_TRANSIT_FEED_ID = 'prepareGPUNetworkTransitFeed';

/** Above 2^24 seconds float32 cannot distinguish every adjacent whole-second label. */
export const MAXIMUM_TRANSIT_CLOCK_SECOND = 2 ** 24;
