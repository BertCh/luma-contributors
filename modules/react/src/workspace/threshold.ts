// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ThresholdOperator = '<' | '<=' | '=' | '<>' | '>=' | '>';

export type ThresholdRange = {
  minimum?: number;
  maximum?: number;
  excludeMinimum?: boolean;
  excludeMaximum?: boolean;
  /** Calendar times and internally computed boundaries retain exact comparisons. */
  exact?: boolean;
};

export function roundFloat32Threshold(threshold: number) {
  // Keep a threshold outside the float32 range beyond all finite float32 values.
  return Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, Math.fround(threshold)));
}

/**
 * There is no float32 value between a threshold and its nearest float32 value.
 * Treat that one value as equal to the user threshold to match float32 comparisons.
 * Every other observation still compares against the original double.
 */
export function thresholdForValue(value: number, threshold: number) {
  const rounded = Math.fround(threshold);
  return Number.isFinite(rounded) && value === rounded ? rounded : threshold;
}

export function equalsThreshold(value: number, threshold: number) {
  return value === thresholdForValue(value, threshold);
}

export function compareWithThreshold(
  value: number,
  operator: ThresholdOperator,
  threshold: number
) {
  const effective = thresholdForValue(value, threshold);
  switch (operator) {
    case '<':
      return value < effective;
    case '<=':
      return value <= effective;
    case '=':
      return value === effective;
    case '<>':
      return value !== effective;
    case '>=':
      return value >= effective;
    case '>':
      return value > effective;
  }
}

export function isWithinThresholdRange(value: number, minimum: number, maximum: number) {
  return (
    minimum <= maximum &&
    compareWithThreshold(value, '>=', minimum) &&
    compareWithThreshold(value, '<=', maximum)
  );
}

type Interval = Required<Omit<ThresholdRange, 'exact'>>;

/** Express the value-based range as ordered double intervals for indexes and GPU crossfilters. */
export function getThresholdIntervals({
  minimum = -Number.MAX_VALUE,
  maximum = Number.MAX_VALUE,
  excludeMinimum = false,
  excludeMaximum = false,
  exact = false
}: ThresholdRange): Interval[] {
  if (!(minimum <= maximum)) return [];
  const intervals: Interval[] = [];
  const add = (interval: Interval) => {
    if (
      interval.minimum < interval.maximum ||
      (interval.minimum === interval.maximum &&
        !interval.excludeMinimum &&
        !interval.excludeMaximum)
    ) {
      intervals.push(interval);
    }
  };
  let interval = {minimum, maximum, excludeMinimum, excludeMaximum};
  if (!exact) {
    const exceptions = [...new Set([Math.fround(minimum), Math.fround(maximum)])].filter(
      Number.isFinite
    );
    exceptions.sort((left, right) => left - right);
    for (const value of exceptions) {
      const ordinary =
        (value > minimum || (!excludeMinimum && value === minimum)) &&
        (value < maximum || (!excludeMaximum && value === maximum));
      const selected =
        compareWithThreshold(value, excludeMinimum ? '>' : '>=', minimum) &&
        compareWithThreshold(value, excludeMaximum ? '<' : '<=', maximum);
      if (ordinary === selected) continue;
      if (selected) {
        add({minimum: value, maximum: value, excludeMinimum: false, excludeMaximum: false});
      } else {
        add({...interval, maximum: value, excludeMaximum: true});
        interval = {...interval, minimum: value, excludeMinimum: true};
      }
    }
  }
  add(interval);
  return intervals.sort((left, right) => left.minimum - right.minimum);
}

/** Find the slices a threshold range selects in a sorted numeric index. */
export function findThresholdSlices(
  length: number,
  readValue: (index: number) => number,
  range: ThresholdRange
): [number, number][] {
  function findBoundary(limit: number, afterEqual: boolean) {
    let start = 0;
    let end = length;
    while (start < end) {
      const middle = Math.floor((start + end) / 2);
      const value = readValue(middle);
      if (value < limit || (afterEqual && value === limit)) start = middle + 1;
      else end = middle;
    }
    return start;
  }

  const slices: [number, number][] = [];
  for (const interval of getThresholdIntervals(range)) {
    const start = findBoundary(interval.minimum, interval.excludeMinimum);
    const end = findBoundary(interval.maximum, !interval.excludeMaximum);
    if (start >= end) continue;
    const previous = slices.at(-1);
    if (previous?.[1] === start) previous[1] = end;
    else slices.push([start, end]);
  }
  return slices;
}
