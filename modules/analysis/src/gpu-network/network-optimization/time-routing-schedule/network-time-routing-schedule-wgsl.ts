// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkTimeRoutingSchedule} from '../network-time-routing-parameters';

/** The window wait arc and travel arc are relaxed together in the caller's transition order. */
const TIME_WINDOWS_WGSL = `
fn scheduleClosingTime(edge: u32) -> f32 {
  return costs[costsOffset + 4u * edge + 2u];
}

fn scheduledArrival(edge: u32, time: f32) -> f32 {
  let offset = costsOffset + 4u * edge;
  let opening = costs[offset];
  let openingArrival = costs[offset + 1u];
  let closing = costs[offset + 2u];
  let closingArrival = costs[offset + 3u];
  // The feasible boarding interval is [max(time, opening), closing]. An affine
  // arrival takes its minimum at a boundary; a decreasing one favors waiting.
  if (closingArrival < openingArrival || time >= closing) { return closingArrival; }
  if (time <= opening) { return openingArrival; }
  let openingDuration = openingArrival - opening;
  let closingDuration = closingArrival - closing;
  // Preserve exact transfers through a constant-duration window.
  if (openingDuration == closingDuration) {
    return clamp(time + openingDuration, max(time, openingArrival), closingArrival);
  }
  let fraction = clamp((time - opening) / (closing - opening), 0.0, 1.0);
  let arrivalTime = openingArrival + fraction * (closingArrival - openingArrival);
  return clamp(arrivalTime, max(time, openingArrival), closingArrival);
}

fn isScheduledCostValid(edge: u32) -> bool {
  let offset = costsOffset + 4u * edge;
  let opening = costs[offset];
  let openingArrival = costs[offset + 1u];
  let closing = costs[offset + 2u];
  let closingArrival = costs[offset + 3u];
  return isFiniteValue(opening) && isFiniteValue(openingArrival) &&
    isFiniteValue(closing) && isFiniteValue(closingArrival) &&
    opening >= 0.0 && opening <= closing && openingArrival >= opening &&
    closingArrival >= closing && (opening != closing || openingArrival == closingArrival);
}`;

/** One waiting arc to the exact departure event and one instantaneous schedule lookup. */
const TRANSIT_TIMETABLE_WGSL = `
fn scheduleClosingTime(edge: u32) -> f32 {
  return costs[costsOffset + 2u * edge];
}

fn scheduledArrival(edge: u32, time: f32) -> f32 {
  return costs[costsOffset + 2u * edge + 1u];
}

fn isScheduledCostValid(edge: u32) -> bool {
  let departureTime = scheduleClosingTime(edge);
  let arrivalTime = scheduledArrival(edge, departureTime);
  return isFiniteValue(departureTime) && isFiniteValue(arrivalTime) &&
    departureTime >= 0.0 && arrivalTime >= departureTime;
}`;

export function getNetworkTimeRoutingScheduleWGSL(
  kind: NetworkTimeRoutingSchedule['kind']
): string {
  return kind === 'time-windows' ? TIME_WINDOWS_WGSL : TRANSIT_TIMETABLE_WGSL;
}
