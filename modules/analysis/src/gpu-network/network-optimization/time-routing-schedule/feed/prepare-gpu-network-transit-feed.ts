// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import {MAXIMUM_STATE_COUNT, MAXIMUM_TRANSITION_COUNT} from '../../network-time-routing-parameters';
import {prepareNetworkTransitCalendar} from './network-transit-feed-calendar';
import {
  MAXIMUM_TRANSIT_CLOCK_SECOND,
  NETWORK_TRANSIT_FEED_ID,
  type NetworkTransitFeedProps,
  type NetworkTransitFeedResult
} from './network-transit-feed-parameters';

type TripStop = {
  state: number;
  sequence: number;
  arrival: number;
  departure: number;
  pickup: boolean;
  dropOff: boolean;
};

type FrequencyWindow = {start: number; end: number; headway: number};
type Trip = {serviceOffsets: number[]; stops: TripStop[]; windows: FrequencyWindow[]};

type Ride = {source: number; destination: number; departure: number; arrival: number};

/**
 * Prepares a bounded transit timetable on the CPU for GPUNetworkTimeRouting or its CPU twin.
 * Each boardable stop connects to every later alightable stop on the same trip instance, allowing
 * passengers to stay aboard through restricted stops. Timetable rows are sorted by source state,
 * destination state, departure and arrival, retaining parallel options and exact duplicates.
 * One state per stop permits zero-time same-stop transfers. Minimum and prohibited transfers
 * require a separately constructed routing graph.
 * The result owns fresh arrays. Upload its columns and use stopIds indices for query endpoints.
 * Query departure must be seconds relative to schedule.temporalContext.epoch, like both cost columns.
 * Input errors or a result beyond the reference router's bounds throw before returning a timetable.
 */
export function prepareGPUNetworkTransitFeed(
  props: NetworkTransitFeedProps
): NetworkTransitFeedResult {
  const tables = captureFeedTables(props);
  const id = NETWORK_TRANSIT_FEED_ID;
  const {stopIds} = tables;
  validateCapacity(id, 'stopIds count', stopIds.length, 1, MAXIMUM_STATE_COUNT);
  const states = new Map<string, number>();
  for (const stopId of stopIds) {
    validateRequirement(
      id,
      typeof stopId === 'string' && stopId.length > 0,
      'stopIds must contain nonempty strings'
    );
  }
  stopIds.sort();
  for (const [state, stopId] of stopIds.entries()) {
    validateRequirement(id, !states.has(stopId), 'stopIds must be unique');
    states.set(stopId, state);
  }

  const {epoch, getServiceOffsets} = prepareNetworkTransitCalendar(tables);
  const trips = new Map<string, Trip>();
  for (const {tripId, serviceId} of tables.trips) {
    validateRequirement(
      id,
      typeof tripId === 'string' && tripId.length > 0,
      'trips.tripId must be a nonempty string'
    );
    validateRequirement(id, !trips.has(tripId), 'trips.tripId must be unique');
    trips.set(tripId, {serviceOffsets: getServiceOffsets(serviceId), stops: [], windows: []});
  }
  for (const row of tables.stopTimes) {
    const {
      tripId,
      stopId,
      stopSequence,
      arrivalTime,
      departureTime,
      pickupType = 0,
      dropOffType = 0
    } = row;
    const trip = trips.get(tripId);
    const state = states.get(stopId);
    validateRequirement(id, trip !== undefined, 'stopTimes.tripId must reference trips');
    validateRequirement(id, state !== undefined, 'stopTimes.stopId must reference stopIds');
    validateCapacity(id, 'stopTimes.stopSequence', stopSequence, 0);
    const arrival = readServiceTime('stopTimes.arrivalTime', arrivalTime);
    const departure = readServiceTime('stopTimes.departureTime', departureTime);
    validateRequirement(
      id,
      arrival <= departure,
      'stopTimes.departureTime must be at or after arrivalTime'
    );
    validateRequirement(
      id,
      pickupType === 0 || pickupType === 1,
      'stopTimes.pickupType must be 0 or 1'
    );
    validateRequirement(
      id,
      dropOffType === 0 || dropOffType === 1,
      'stopTimes.dropOffType must be 0 or 1'
    );
    trip.stops.push({
      state,
      sequence: stopSequence,
      arrival,
      departure,
      pickup: pickupType === 0,
      dropOff: dropOffType === 0
    });
  }
  for (const {tripId, exactTimes, headwaySeconds, startTime, endTime} of tables.frequencies) {
    const trip = trips.get(tripId);
    validateRequirement(id, trip !== undefined, 'frequencies.tripId must reference trips');
    validateRequirement(
      id,
      exactTimes === 1,
      'frequencies.exactTimes must be 1 for exact departures'
    );
    validateCapacity(id, 'frequencies.headwaySeconds', headwaySeconds);
    const start = readServiceTime('frequencies.startTime', startTime);
    const end = readServiceTime('frequencies.endTime', endTime);
    validateRequirement(id, start < end, 'frequencies.endTime must be after startTime');
    trip.windows.push({start, end, headway: headwaySeconds});
  }

  const timetable: Ride[] = [];
  for (const trip of trips.values()) {
    validateTrip(trip);
    if (trip.serviceOffsets.length === 0) continue;
    const rides = getTripRides(trip.stops);
    if (rides.length === 0) continue;
    for (const serviceOffset of trip.serviceOffsets) {
      if (trip.windows.length === 0) {
        appendRides(timetable, rides, serviceOffset, 1, 0);
      } else {
        for (const {start, end, headway} of trip.windows) {
          const instanceCount = 1 + Math.floor((end - start - 1) / headway);
          const offset = serviceOffset + start - trip.stops[0].departure;
          appendRides(timetable, rides, offset, instanceCount, headway);
        }
      }
    }
  }

  timetable.sort(
    (left, right) =>
      left.source - right.source ||
      left.destination - right.destination ||
      left.departure - right.departure ||
      left.arrival - right.arrival
  );
  const transitions = new Uint32Array(2 * timetable.length);
  const costs = new Float32Array(2 * timetable.length);
  for (const [index, ride] of timetable.entries()) {
    transitions[2 * index] = ride.source;
    transitions[2 * index + 1] = ride.destination;
    costs[2 * index] = ride.departure;
    costs[2 * index + 1] = ride.arrival;
  }
  return {
    stateCount: stopIds.length,
    transitionCount: timetable.length,
    formats: {stateVertices: 'uint32', transitions: 'uint32x2', costs: 'float32x2'},
    stopIds,
    stateVertices: Uint32Array.from(stopIds, (_, state) => state),
    transitions,
    costs,
    schedule: {
      kind: 'transit-timetable',
      temporalContext: {
        unit: 'second',
        epoch,
        encoding: 'float32-relative',
        axis: {kind: 'irregular'}
      }
    }
  };
}

function captureFeedTables(props: NetworkTransitFeedProps) {
  validateRequirement(
    NETWORK_TRANSIT_FEED_ID,
    !!props && typeof props === 'object',
    'props must supply feed tables'
  );
  const {
    serviceDays,
    stopIds,
    trips,
    stopTimes,
    serviceCalendars = [],
    calendarExceptions = [],
    frequencies = []
  } = props;
  return {
    serviceDays: captureFeedTable('serviceDays', serviceDays),
    stopIds: captureFeedTable('stopIds', stopIds),
    trips: captureFeedTable('trips', trips),
    stopTimes: captureFeedTable('stopTimes', stopTimes),
    serviceCalendars: captureFeedTable('serviceCalendars', serviceCalendars),
    calendarExceptions: captureFeedTable('calendarExceptions', calendarExceptions),
    frequencies: captureFeedTable('frequencies', frequencies)
  };
}

function captureFeedTable<Row>(name: keyof NetworkTransitFeedProps, rows: readonly Row[]): Row[] {
  const id = NETWORK_TRANSIT_FEED_ID;
  validateRequirement(id, Array.isArray(rows), `${name} must be an array`);
  const snapshot = [...rows];
  if (name !== 'stopIds') {
    for (const row of snapshot) {
      validateRequirement(
        id,
        !!row && typeof row === 'object' && !Array.isArray(row),
        `${name} must contain row objects`
      );
    }
  }
  return snapshot;
}

function readServiceTime(name: string, value: string | number): number {
  const id = NETWORK_TRANSIT_FEED_ID;
  let seconds: number;
  if (typeof value === 'string') {
    const match = /^([0-9]+):([0-5][0-9]):([0-5][0-9])$/.exec(value);
    validateRequirement(
      id,
      !!match && match[0] === value,
      `${name} must be H:MM:SS with minutes and seconds in [00, 59] or whole seconds`
    );
    seconds = Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]);
  } else {
    seconds = value;
  }
  validateCapacity(id, name, seconds, 0, MAXIMUM_TRANSIT_CLOCK_SECOND);
  return seconds;
}

function validateTrip({stops, windows}: Trip): void {
  const id = NETWORK_TRANSIT_FEED_ID;
  validateRequirement(id, stops.length >= 2, 'stopTimes must contain at least two rows per trip');
  stops.sort((left, right) => left.sequence - right.sequence);
  for (let index = 1; index < stops.length; index++) {
    validateRequirement(
      id,
      stops[index - 1].sequence < stops[index].sequence,
      'stopTimes.stopSequence must be unique within each trip'
    );
    validateRequirement(
      id,
      stops[index - 1].departure <= stops[index].arrival,
      'stopTimes.arrivalTime must be at or after the previous stop departureTime'
    );
  }
  windows.sort((left, right) => left.start - right.start);
  for (let index = 1; index < windows.length; index++) {
    validateRequirement(
      id,
      windows[index - 1].end <= windows[index].start,
      'frequencies windows must not overlap within a trip'
    );
  }
}

function getTripRides(stops: readonly TripStop[]): Ride[] {
  const boardings: TripStop[] = [];
  const rides: Ride[] = [];
  for (const stop of stops) {
    if (stop.dropOff) {
      validateMaximumCount(
        NETWORK_TRANSIT_FEED_ID,
        'transitionCount',
        rides.length + boardings.length,
        MAXIMUM_TRANSITION_COUNT
      );
      for (const boarding of boardings) {
        rides.push({
          source: boarding.state,
          destination: stop.state,
          departure: boarding.departure,
          arrival: stop.arrival
        });
      }
    }
    if (stop.pickup) boardings.push(stop);
  }
  return rides;
}

function appendRides(
  timetable: Ride[],
  rides: readonly Ride[],
  offset: number,
  instanceCount: number,
  headway: number
): void {
  validateMaximumCount(
    NETWORK_TRANSIT_FEED_ID,
    'transitionCount',
    timetable.length + rides.length * instanceCount,
    MAXIMUM_TRANSITION_COUNT
  );
  for (let instance = 0; instance < instanceCount; instance++) {
    const shift = offset + instance * headway;
    for (const ride of rides) {
      const arrival = shift + ride.arrival;
      // The source boards no earlier than the first departure; arrival is at or after boarding.
      validateMaximumCount(
        NETWORK_TRANSIT_FEED_ID,
        'costs relative arrival seconds',
        arrival,
        MAXIMUM_TRANSIT_CLOCK_SECOND
      );
      timetable.push({...ride, departure: shift + ride.departure, arrival});
    }
  }
}
