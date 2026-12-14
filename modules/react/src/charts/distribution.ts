// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getEqualIntervalBoundary,
  getExtent,
  getMomentScale,
  getQuantile,
  getSortedValues,
  interpolate
} from '../statistics/numeric';

import {findThresholdSlices, isWithinThresholdRange} from '../workspace/threshold';

export {summarizeDistribution} from '../statistics/descriptive';
export type DistributionRange = readonly [number, number];

export type DistributionSelection = {
  bounds: DistributionRange;
  exact?: boolean;
};

/** Supply the host's active bounds for a controlled range. */
export type ResolveDistributionRange = (
  range: DistributionRange
) => DistributionSelection | undefined;

export function getDistributionSelection(
  _values: ArrayLike<number> | undefined,
  range: DistributionRange,
  resolveRange?: ResolveDistributionRange
): DistributionSelection {
  return resolveRange?.(range) ?? {bounds: range};
}

export function isInDistributionSelection(
  value: number,
  _row: number,
  {bounds: [lower, upper], exact}: DistributionSelection
) {
  return exact ? value >= lower && value <= upper : isWithinThresholdRange(value, lower, upper);
}

// Chart inputs are immutable for the lifetime of a reference population.
const orderedObservations = new WeakMap<ArrayLike<number>, number[]>();

function getOrderedObservations(values: ArrayLike<number>) {
  let ordered = orderedObservations.get(values);
  if (!ordered) {
    ordered = getSortedValues(values);
    orderedObservations.set(values, ordered);
  }
  return ordered;
}

function getSelectedSlices(ordered: readonly number[], selection: DistributionSelection) {
  return findThresholdSlices(ordered.length, index => ordered[index], {
    minimum: selection.bounds[0],
    maximum: selection.bounds[1],
    exact: selection.exact
  });
}

export function isSameDistributionSelection(
  values: ArrayLike<number>,
  _rows: readonly number[] | undefined,
  current: DistributionSelection,
  next: DistributionSelection
) {
  if (
    Boolean(current.exact) === Boolean(next.exact) &&
    current.bounds[0] === next.bounds[0] &&
    current.bounds[1] === next.bounds[1]
  )
    return true;
  const ordered = getOrderedObservations(values);
  const currentSlices = getSelectedSlices(ordered, current);
  const nextSlices = getSelectedSlices(ordered, next);
  return (
    currentSlices.length === nextSlices.length &&
    currentSlices.every(
      ([start, end], index) => start === nextSlices[index][0] && end === nextSlices[index][1]
    )
  );
}

export class NaturalBreaksError extends RangeError {
  constructor(
    readonly reason: 'budget' | 'precision',
    message: string
  ) {
    super(message);
    this.name = 'NaturalBreaksError';
  }
}

const MAXIMUM_DISTRIBUTION_COUNT = 4096;
const EXACT_NATURAL_BREAKS_SIZE = 128;
const MAXIMUM_NATURAL_BREAKS_WORK = 160_000_000;
const MAXIMUM_NATURAL_BREAKS_BYTES = 128 * 1024 ** 2;

function validateDistributionCount(count: number) {
  if (!Number.isSafeInteger(count) || count > MAXIMUM_DISTRIBUTION_COUNT) {
    throw new RangeError(
      `Distribution class or bin count must be at most ${MAXIMUM_DISTRIBUTION_COUNT}.`
    );
  }
}

type AddMoments = (weight: number, offset: number, cost: number) => void;
type MergeCosts = (left: number, right: number, delta: number, weight: number) => number;

function mergeSquaredCosts(left: number, right: number, delta: number, weight: number) {
  return left + right + delta ** 2 * weight;
}

function mergeRootCosts(left: number, right: number, delta: number, weight: number) {
  return Math.hypot(left, right, delta * Math.sqrt(weight));
}

/** Store central moments for dyadic blocks, with means relative to each block's last value. */
function getIntervalMoments(
  values: Float64Array,
  starts: number[],
  capacity: number,
  mergeCosts: MergeCosts
) {
  const offsets = new Float64Array(capacity * 2);
  const costs = new Float64Array(capacity * 2);
  const distinct = values.length;

  function build(node: number, first: number, last: number) {
    if (last - first === 1) return;
    const middle = (first + last) / 2;
    const left = node * 2;
    const right = left + 1;
    build(left, first, middle);
    if (middle >= distinct) {
      offsets[node] = offsets[left];
      costs[node] = costs[left];
      return;
    }
    build(right, middle, last);
    const end = Math.min(last, distinct);
    const leftWeight = starts[middle] - starts[first];
    const rightWeight = starts[end] - starts[middle];
    const delta = values[middle - 1] - values[end - 1] + offsets[left] - offsets[right];
    const fraction = leftWeight / (leftWeight + rightWeight);
    offsets[node] = offsets[right] + delta * fraction;
    costs[node] = mergeCosts(costs[left], costs[right], delta, fraction * rightWeight);
  }
  build(1, 0, capacity);

  return (start: number, end: number, add: AddMoments) => {
    const origin = values[end - 1];
    function visit(node: number, first: number, last: number) {
      const clipped = Math.min(last, distinct);
      if (first >= end || clipped <= start) return;
      if (first >= start && clipped <= end) {
        add(
          starts[clipped] - starts[first],
          values[clipped - 1] - origin + offsets[node],
          costs[node]
        );
        return;
      }
      const middle = (first + last) / 2;
      visit(node * 2 + 1, middle, last);
      visit(node * 2, first, middle);
    }
    visit(1, 0, capacity);
  };
}

function getNaturalBreaks(sorted: number[], count: number): number[] {
  const starts = [0];
  for (let index = 1; index < sorted.length; index++) {
    if (sorted[index] !== sorted[index - 1]) starts.push(index);
  }
  const distinct = starts.length;
  if (count >= distinct) return starts.slice(1).map(index => sorted[index]);
  starts.push(sorted.length);

  const exactSearch = distinct <= EXACT_NATURAL_BREAKS_SIZE;
  const depth = Math.ceil(Math.log2(distinct));
  const capacity = exactSearch ? 0 : 2 ** depth;
  const work = (count - 1) * distinct * (exactSearch ? distinct : depth);
  const bytes =
    8 * (distinct + 2 * (distinct + 1) + 4 * capacity) + 4 * (count - 1) * (distinct + 1);
  if (work > MAXIMUM_NATURAL_BREAKS_WORK || bytes > MAXIMUM_NATURAL_BREAKS_BYTES) {
    throw new NaturalBreaksError(
      'budget',
      'Natural breaks exceed the host work or memory limit. Reduce the class count or input size.'
    );
  }

  // Use the available exponent range while keeping the weighted squared span finite.
  const headroom = 2 ** Math.floor((1014 - Math.ceil(Math.log2(sorted.length))) / 2);
  const scale = Math.max(
    Number.MIN_VALUE,
    getMomentScale(sorted[0], sorted[sorted.length - 1]) / headroom
  );
  const values = Float64Array.from({length: distinct}, (_, index) => {
    const original = sorted[starts[index]];
    const scaled = original / scale;
    if (scaled * scale !== original) {
      throw new NaturalBreaksError(
        'precision',
        'Natural breaks cannot preserve the input’s numeric range. Use quantile or equal intervals, or narrow the input range.'
      );
    }
    return scaled;
  });
  // The square-root representation orders costs identically and keeps tiny
  // differences representable when direct squaring would underflow.
  const useRootCosts = values.some(
    (value, index) => index > 0 && value - values[index - 1] < 2 ** -500
  );
  const mergeCosts = useRootCosts ? mergeRootCosts : mergeSquaredCosts;
  const addInterval = exactSearch ? null : getIntervalMoments(values, starts, capacity, mergeCosts);
  let weight = 0;
  let mean = 0;
  let cost = 0;
  function add(addedWeight: number, offset: number, addedCost = 0) {
    const delta = offset - mean;
    const fraction = addedWeight / (weight + addedWeight);
    cost = mergeCosts(cost, addedCost, delta, fraction * weight);
    mean += delta * fraction;
    weight += addedWeight;
  }

  let previous = new Float64Array(distinct + 1);
  let current = new Float64Array(distinct + 1);
  for (let end = 1; end <= distinct; end++) {
    add(starts[end] - starts[end - 1], values[end - 1] - values[0]);
    previous[end] = cost;
  }
  const partitions: Uint32Array[] = [];
  for (let classes = 2; classes <= count; classes++) {
    const splits = new Uint32Array(distinct + 1);
    function findSplit(end: number, minimumSplit: number, maximumSplit: number) {
      weight = 0;
      mean = 0;
      cost = 0;
      const lastSplit = Math.min(maximumSplit, end - 1);
      const origin = values[end - 1];
      if (lastSplit + 1 < end) addInterval?.(lastSplit + 1, end, add);

      let best = Infinity;
      for (let split = lastSplit; split >= minimumSplit; split--) {
        add(starts[split + 1] - starts[split], values[split] - origin);
        const candidate = useRootCosts ? Math.hypot(previous[split], cost) : previous[split] + cost;
        if (candidate <= best) {
          best = candidate;
          splits[end] = split;
        }
      }
      current[end] = best;
    }

    function partition(first: number, last: number, minimumSplit: number, maximumSplit: number) {
      if (first > last) return;
      const end = Math.floor((first + last) / 2);
      findSplit(end, minimumSplit, maximumSplit);
      partition(first, end - 1, minimumSplit, splits[end]);
      partition(end + 1, last, splits[end], maximumSplit);
    }

    // Check every predecessor on small inputs. Larger inputs use the monotone
    // split bounds, seeding each backward scan with one stable interval query.
    if (exactSearch) {
      for (let end = classes; end <= distinct; end++) findSplit(end, classes - 1, end - 1);
    } else {
      partition(classes, distinct, classes - 1, distinct - 1);
    }
    partitions.push(splits);
    [previous, current] = [current, previous];
  }

  const breaks: number[] = [];
  let end = distinct;
  for (const splits of partitions.reverse()) {
    end = splits[end];
    breaks.push(sorted[starts[end]]);
  }
  return breaks.reverse();
}

export function getClassBreaks(
  values: ArrayLike<number>,
  count: number,
  method: 'quantile' | 'equal' | 'natural'
): number[] {
  if (!Number.isInteger(count) || count < 2) return [];
  validateDistributionCount(count);
  const [minimum, maximum] = getExtent(values);
  if (!(maximum > minimum)) return [];
  const sorted = method === 'equal' ? [] : getSortedValues(values);
  if (method === 'natural') return getNaturalBreaks(sorted, count);
  const breaks: number[] = [];
  for (let index = 1; index < count; index++) {
    const threshold =
      method === 'equal'
        ? getEqualIntervalBoundary(minimum, maximum, index, count)
        : getQuantile(sorted, index / count);
    if (threshold > (breaks.at(-1) ?? minimum)) breaks.push(threshold);
  }
  return breaks;
}

type DistributionBin = {
  lower: number;
  upper: number;
  midpoint: number;
  count: number;
  min: number;
  max: number;
};

export function getDistributionBinIndex(bins: readonly DistributionBin[], value: number) {
  let first = 0;
  let last = bins.length - 1;
  while (first < last) {
    const middle = Math.floor((first + last) / 2);
    if (value < bins[middle].upper) last = middle;
    else first = middle + 1;
  }
  return first;
}

/** Find the occupied bins touched by the selection's actual observations. */
export function getSelectedDistributionBins(
  values: ArrayLike<number>,
  bins: readonly DistributionBin[],
  selection: DistributionSelection
) {
  const selected = new Set<number>();
  if (!bins.length) return selected;
  const ordered = getOrderedObservations(values);
  for (const [start, end] of getSelectedSlices(ordered, selection)) {
    const first = getDistributionBinIndex(bins, ordered[start]);
    const last = getDistributionBinIndex(bins, ordered[end - 1]);
    for (let index = first; index <= last; index++) {
      if (bins[index].count) selected.add(index);
    }
  }
  return selected;
}

export function getDistributionBins(values: ArrayLike<number>, count: number): DistributionBin[] {
  const requested = Number.isInteger(count) && count >= 1 ? count : 1;
  validateDistributionCount(requested);
  const [minimum, maximum] = getExtent(values);
  if (maximum < minimum) return [];
  const size = maximum === minimum ? 1 : requested;
  const boundaries = Array.from({length: size + 1}, (_, index) =>
    getEqualIntervalBoundary(minimum, maximum, index, size)
  );
  const bins = Array.from({length: size}, (_, index) => {
    const lower = boundaries[index];
    const upper = boundaries[index + 1];
    return {
      lower,
      upper,
      midpoint: interpolate(lower, upper, 0.5),
      count: 0,
      min: Infinity,
      max: -Infinity
    };
  });
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    const bin = bins[getDistributionBinIndex(bins, value)];
    bin.count++;
    bin.min = Math.min(bin.min, value);
    bin.max = Math.max(bin.max, value);
  }
  return bins;
}

export function getBinRange(
  bins: DistributionBin[],
  start: number,
  end: number
): DistributionRange | null {
  let first = Math.min(start, end);
  let last = Math.max(start, end);
  while (first <= last && !bins[first].count) first++;
  while (first <= last && !bins[last].count) last--;
  return first <= last ? [bins[first].min, bins[last].max] : null;
}
