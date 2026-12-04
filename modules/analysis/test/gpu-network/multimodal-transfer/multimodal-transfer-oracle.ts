// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareGPUNetworkTransitFeed} from '../../../src/gpu-network/network-optimization/time-routing-schedule/feed/index';
import type {
  NetworkMultimodalJourney,
  NetworkMultimodalTransferProps
} from '../../../src/gpu-network/multimodal-transfer/index';

// Original synthetic service. List the two-stop trips in a different order from their
// packed timetable rows, and return each trip's stop events in reverse sequence order.
const EARLY_INBOUND_RIDE = {
  tripId: 'inbound-early',
  from: 'Entry',
  to: 'MidLeft',
  departure: 10,
  arrival: 20
};
const RIDES = [
  {tripId: 'return-local', from: 'MidRight', to: 'Exit', departure: 32, arrival: 40},
  {tripId: 'inbound-late', from: 'Entry', to: 'MidLeft', departure: 12, arrival: 24},
  {tripId: 'same-stop-express', from: 'MidLeft', to: 'Exit', departure: 21, arrival: 25},
  {tripId: 'outbound-express', from: 'MidRight', to: 'Exit', departure: 24, arrival: 30},
  EARLY_INBOUND_RIDE
];
const SERVICE_DAY = {date: '20261203', epoch: 1_796_256_000n};
const SERVICE_EXCEPTION = {serviceId: 'normal', date: SERVICE_DAY.date, exceptionType: 1} as const;

type WalkingLinks = Omit<NetworkMultimodalTransferProps, 'timetable' | 'maximumIterations'>;

const STATION_TRANSFER = {
  fromStopId: 'MidLeft',
  toStopId: 'MidRight',
  walkSeconds: 2,
  modeChangeSeconds: 2
};

const WALKING_LINKS: WalkingLinks = {
  access: [{stopId: 'Entry', walkSeconds: 3, modeChangeSeconds: 2}],
  egress: [{stopId: 'Exit', walkSeconds: 2, modeChangeSeconds: 1}],
  transfers: [STATION_TRANSFER],
  directWalkSeconds: 35
};

export const JOURNEY_CASES: readonly {
  name: string;
  departure: number;
  walking?: Partial<WalkingLinks>;
  arrival: number;
  timetableRows?: number[];
  waits?: number[];
  optimalJourneyCount?: number;
}[] = [
  {
    name: 'waits for the first ride and boards the exact transfer',
    departure: 0,
    arrival: 33,
    timetableRows: [0, 3],
    waits: [0, 5, 0, 0, 0]
  },
  {
    name: 'reaches both boarding deadlines exactly',
    departure: 5,
    arrival: 33,
    timetableRows: [0, 3],
    waits: [0, 0, 0, 0, 0]
  },
  {
    name: 'misses the express and waits for the late connection',
    departure: 6,
    walking: {directWalkSeconds: undefined},
    arrival: 43,
    timetableRows: [1, 4],
    waits: [0, 1, 0, 4, 0]
  },
  {
    name: 'chooses a walk when the only feasible connection is slower',
    departure: 6,
    arrival: 41,
    timetableRows: [],
    waits: [0]
  },
  {
    name: 'requires an explicit same-stop transfer',
    departure: 5,
    walking: {
      transfers: [
        STATION_TRANSFER,
        {fromStopId: 'MidLeft', toStopId: 'MidLeft', walkSeconds: 0, modeChangeSeconds: 1}
      ]
    },
    arrival: 28,
    timetableRows: [0, 2],
    waits: [0, 0, 0, 0, 0]
  },
  {
    name: 'does not reverse the directed transfer',
    departure: 5,
    walking: {
      directWalkSeconds: undefined,
      transfers: [{fromStopId: 'MidRight', toStopId: 'MidLeft', walkSeconds: 2}]
    },
    arrival: Infinity,
    timetableRows: [],
    waits: []
  },
  {
    name: 'accepts either optimal itinerary when two inbound rides catch the same express',
    departure: 5,
    walking: {
      directWalkSeconds: undefined,
      transfers: [{...STATION_TRANSFER, walkSeconds: 0, modeChangeSeconds: 0}]
    },
    arrival: 33,
    optimalJourneyCount: 2
  }
];

export function makeMultimodalFixture(
  walking?: Partial<WalkingLinks>,
  rides = RIDES
): NetworkMultimodalTransferProps {
  const timetable = prepareGPUNetworkTransitFeed({
    serviceDays: [SERVICE_DAY],
    stopIds: ['MidRight', 'Exit', 'Entry', 'MidLeft'],
    calendarExceptions: [SERVICE_EXCEPTION],
    trips: rides.map(({tripId}) => ({tripId, serviceId: 'normal'})),
    stopTimes: rides.flatMap(({tripId, from, to, departure, arrival}) => [
      {tripId, stopId: to, stopSequence: 2, departureTime: arrival, arrivalTime: arrival},
      {tripId, stopId: from, stopSequence: 1, departureTime: departure, arrivalTime: departure}
    ])
  });
  return {timetable, ...WALKING_LINKS, ...walking};
}

export function makeDirectWalkTieFixture(): NetworkMultimodalTransferProps {
  // At time 5 access takes 5 s, the ride runs from 10 to 20, and egress takes 3 s.
  // Both the transit path and the 18 s direct walk can install the label 23 in sweep one.
  return makeMultimodalFixture(
    {egress: [{stopId: 'MidLeft', walkSeconds: 3}], transfers: [], directWalkSeconds: 18},
    [EARLY_INBOUND_RIDE]
  );
}

export function makeEmptyMultimodalFixture(): NetworkMultimodalTransferProps {
  return {
    timetable: prepareGPUNetworkTransitFeed({
      serviceDays: [SERVICE_DAY],
      stopIds: ['Isolated'],
      trips: [],
      stopTimes: []
    }),
    access: [],
    egress: []
  };
}

export function makeThroughRideFixture() {
  const stopTimes = [
    {stopId: 'A', stopSequence: 1, arrivalTime: 9, departureTime: 10},
    {
      stopId: 'B',
      stopSequence: 2,
      arrivalTime: 15,
      departureTime: 17,
      pickupType: 1,
      dropOffType: 1
    },
    {stopId: 'C', stopSequence: 3, arrivalTime: 22, departureTime: 22}
  ] as const;
  const [boarding, , alighting] = stopTimes;
  const departure = 5;
  const accessSeconds = 3;
  const egressSeconds = 3;
  const ready = departure + accessSeconds;
  const arrival = alighting.arrivalTime + egressSeconds;
  const props: NetworkMultimodalTransferProps = {
    timetable: prepareGPUNetworkTransitFeed({
      serviceDays: [SERVICE_DAY],
      stopIds: ['B', 'C', 'A'],
      calendarExceptions: [SERVICE_EXCEPTION],
      trips: [{tripId: 'through', serviceId: 'normal'}],
      stopTimes: stopTimes.map(event => ({tripId: 'through', ...event}))
    }),
    access: [{stopId: boarding.stopId, walkSeconds: accessSeconds}],
    egress: [{stopId: alighting.stopId, walkSeconds: egressSeconds}]
  };
  const legs: OracleLeg[] = [
    walkLeg('access', ORIGIN, boarding.stopId, departure, ready),
    {
      kind: 'transit',
      from: boarding.stopId,
      to: alighting.stopId,
      departure: boarding.departureTime,
      arrival: alighting.arrivalTime,
      waitSeconds: boarding.departureTime - ready
    },
    walkLeg('egress', alighting.stopId, DESTINATION, alighting.arrivalTime, arrival)
  ];
  return {props, departure, arrival, legs};
}

type OracleLeg = {
  kind: 'direct-walk' | 'access' | 'transit' | 'transfer' | 'egress';
  from: string;
  to: string;
  departure: number;
  arrival: number;
  waitSeconds: number;
};

const ORIGIN = 'walking origin';
const DESTINATION = 'walking destination';
const CLOCK_END = 2 ** 24;

/** Enumerate feasible ride sequences without state expansion, relaxation, or packed costs. */
export function enumerateMultimodalJourneys(
  links: WalkingLinks,
  departure: number
): {arrivalTime: number; optimalJourneys: OracleLeg[][]} {
  let arrivalTime = Infinity;
  const optimalJourneys: OracleLeg[][] = [];

  function consider(leg: OracleLeg, prefix: OracleLeg[]): void {
    if (leg.arrival > CLOCK_END || leg.arrival > arrivalTime) return;
    if (leg.arrival < arrivalTime) {
      arrivalTime = leg.arrival;
      optimalJourneys.length = 0;
    }
    optimalJourneys.push([...prefix, leg]);
  }

  function board(stopId: string, ready: number, prefix: OracleLeg[], used: Set<string>): void {
    for (const ride of RIDES) {
      if (ride.from !== stopId || ride.departure < ready || used.has(ride.tripId)) continue;
      const rode: OracleLeg[] = [
        ...prefix,
        {
          kind: 'transit',
          from: ride.from,
          to: ride.to,
          departure: ride.departure,
          arrival: ride.arrival,
          waitSeconds: ride.departure - ready
        }
      ];
      for (const egress of links.egress) {
        if (egress.stopId !== ride.to) continue;
        const arrival = ride.arrival + egress.walkSeconds + (egress.modeChangeSeconds ?? 0);
        consider(walkLeg('egress', ride.to, DESTINATION, ride.arrival, arrival), rode);
      }
      for (const transfer of links.transfers ?? []) {
        if (transfer.fromStopId !== ride.to) continue;
        const arrival = ride.arrival + transfer.walkSeconds + (transfer.modeChangeSeconds ?? 0);
        board(
          transfer.toStopId,
          arrival,
          [...rode, walkLeg('transfer', ride.to, transfer.toStopId, ride.arrival, arrival)],
          new Set([...used, ride.tripId])
        );
      }
    }
  }

  if (links.directWalkSeconds !== undefined) {
    consider(
      walkLeg('direct-walk', ORIGIN, DESTINATION, departure, departure + links.directWalkSeconds),
      []
    );
  }
  for (const access of links.access) {
    const ready = departure + access.walkSeconds + (access.modeChangeSeconds ?? 0);
    board(
      access.stopId,
      ready,
      [walkLeg('access', ORIGIN, access.stopId, departure, ready)],
      new Set()
    );
  }
  return {arrivalTime, optimalJourneys};
}

function walkLeg(
  kind: OracleLeg['kind'],
  from: string,
  to: string,
  departure: number,
  arrival: number
): OracleLeg {
  return {kind, from, to, departure, arrival, waitSeconds: 0};
}

export function getJourneyLegs(journey: NetworkMultimodalJourney): OracleLeg[] {
  return journey.legs.map(leg => {
    const {transition, departureTime, arrivalTime, waitSeconds} = leg;
    let from = ORIGIN;
    let to = DESTINATION;
    if (transition.kind === 'transit' || transition.kind === 'transfer') {
      from = transition.fromStopId;
      to = transition.toStopId;
    } else if (transition.kind === 'egress') {
      from = transition.stopId;
    } else if (transition.kind === 'access') {
      to = transition.stopId;
    }
    return {
      kind: transition.kind,
      from,
      to,
      departure: departureTime,
      arrival: arrivalTime,
      waitSeconds
    };
  });
}
