// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MAXIMUM_STATE_COUNT} from '../network-optimization/network-time-routing-parameters';
import type {NetworkTransitFeedResult} from '../network-optimization/time-routing-schedule/feed/index';
import type {NetworkTimeRoutingSchedule} from '../network-optimization/time-routing-schedule/index';

export const MULTIMODAL_TRANSFER_ID = 'prepareGPUNetworkMultimodalTransfer';

/** The reference router needs two states per stop and one state for each walking endpoint. */
export const MAXIMUM_MULTIMODAL_STOP_COUNT = Math.floor((MAXIMUM_STATE_COUNT - 2) / 2);

type NetworkWalkingCost = {
  /** Nonnegative whole seconds for the directed walk, supplied by the caller. */
  walkSeconds: number;
  /** Additional nonnegative whole seconds required to change modes. Defaults to zero. */
  modeChangeSeconds?: number;
};

export type NetworkMultimodalStopLink = NetworkWalkingCost & {stopId: string};
export type NetworkMultimodalTransferLink = NetworkWalkingCost & {
  fromStopId: string;
  toStopId: string;
};

export type NetworkMultimodalTransferProps = {
  /** Packed rides from prepareGPUNetworkTransitFeed, with endpoints indexing stopIds. */
  timetable: Pick<NetworkTransitFeedResult, 'stopIds' | 'transitions' | 'costs' | 'schedule'>;
  /** Directed costs from the walking origin to boarding stops. */
  access: readonly NetworkMultimodalStopLink[];
  /** Directed costs from alighting stops to the walking destination. */
  egress: readonly NetworkMultimodalStopLink[];
  /** Directed alight-to-board links, including any permitted same-stop connections. */
  transfers?: readonly NetworkMultimodalTransferLink[];
  /** Optional walk-only alternative from the origin to the destination. */
  directWalkSeconds?: number;
  /** Combined router sweep budget, including the final no-change sweep. Defaults to stateCount. */
  maximumIterations?: number;
};

type NetworkWalkingTransitionCost = Readonly<Required<NetworkWalkingCost>>;

/** One row of the combined transition table. A transit row retains its input timetable index. */
export type NetworkMultimodalTransition =
  | Readonly<{kind: 'direct-walk'; walkSeconds: number}>
  | (Readonly<{kind: 'access' | 'egress'; stopId: string}> & NetworkWalkingTransitionCost)
  | (Readonly<{kind: 'transfer'; fromStopId: string; toStopId: string}> &
      NetworkWalkingTransitionCost)
  | Readonly<{
      kind: 'transit';
      timetableRow: number;
      fromStopId: string;
      toStopId: string;
      departureTime: number;
      arrivalTime: number;
    }>;

export type NetworkMultimodalTransferResult = {
  stateCount: number;
  transitionCount: number;
  formats: {
    stateVertices: 'uint32';
    transitions: 'uint32x2';
    costs: 'float32x2';
    endpoints: 'uint32';
  };
  /** Identity mapping from routing states to physical vertices. */
  stateVertices: Uint32Array;
  /** Packed directed state pairs in transitionDetails order. */
  transitions: Uint32Array;
  /** Two [departure, arrival] rows per transition. Times use schedule.temporalContext. */
  costs: Float32Array;
  /** [walking origin state, walking destination vertex]. */
  endpoints: Uint32Array;
  schedule: NetworkTimeRoutingSchedule & {kind: 'time-windows'};
  transitionDetails: readonly NetworkMultimodalTransition[];
};
