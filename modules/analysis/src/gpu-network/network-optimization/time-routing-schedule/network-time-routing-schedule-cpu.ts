// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkTimeRoutingSchedule} from '../network-time-routing-parameters';

export function isNetworkTimeRoutingScheduledCostValid(
  kind: NetworkTimeRoutingSchedule['kind'],
  costs: Float32Array,
  edge: number
): boolean {
  const offset = (kind === 'time-windows' ? 4 : 2) * edge;
  const opening = costs[offset];
  const openingArrival = costs[offset + 1];
  if (
    !Number.isFinite(opening) ||
    !Number.isFinite(openingArrival) ||
    opening < 0 ||
    openingArrival < opening
  )
    return false;
  if (kind === 'transit-timetable') return true;
  const closing = costs[offset + 2];
  const closingArrival = costs[offset + 3];
  return (
    Number.isFinite(closing) &&
    Number.isFinite(closingArrival) &&
    closing >= opening &&
    closingArrival >= closing &&
    (opening !== closing || openingArrival === closingArrival)
  );
}

/** Earliest arrival from a transition whose schedule values have already been checked. */
export function getNetworkTimeRoutingScheduledArrival(
  kind: NetworkTimeRoutingSchedule['kind'],
  costs: Float32Array,
  edge: number,
  time: number
): number {
  if (kind === 'transit-timetable') {
    const offset = 2 * edge;
    return time <= costs[offset] ? costs[offset + 1] : Infinity;
  }
  const offset = 4 * edge;
  const opening = costs[offset];
  const openingArrival = costs[offset + 1];
  const closing = costs[offset + 2];
  const closingArrival = costs[offset + 3];
  if (time > closing) return Infinity;
  if (closingArrival < openingArrival || time === closing) return closingArrival;
  if (time <= opening) return openingArrival;
  const openingDuration = openingArrival - opening;
  const closingDuration = closingArrival - closing;
  // A constant duration needs only an addition. Interpolating absolute arrival
  // can round a zero-duration traversal past an exact connecting departure.
  if (openingDuration === closingDuration)
    return Math.min(closingArrival, Math.max(time, openingArrival, time + openingDuration));
  const fraction = (time - opening) / (closing - opening);
  const arrivalTime = openingArrival + fraction * (closingArrival - openingArrival);
  return Math.min(closingArrival, Math.max(time, openingArrival, arrivalTime));
}
