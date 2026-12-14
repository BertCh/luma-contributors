// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getClassBreaks} from '../charts/distribution';
import {formatRelationshipValue} from '../charts/relationship';

export type MapStyle = {
  /** An empty field applies one color to every feature. */
  field: string;
  method: 'equal' | 'natural' | 'quantile' | 'symmetric';
  classes: number;
  palette: string;
  reversed: boolean;
  color: string;
  opacity: number;
  /** Point radius or line width in pixels. */
  size: number;
  outline: boolean;
};

export const PALETTES = {
  Ember: [
    '#32146b',
    '#602099',
    '#9825a2',
    '#c73691',
    '#e45172',
    '#fa7457',
    '#ff993c',
    '#ffc34a',
    '#ffe766'
  ],
  Viridis: [
    '#45216e',
    '#423c91',
    '#345dac',
    '#277fa3',
    '#159b93',
    '#35b97d',
    '#87d353',
    '#cfe948',
    '#ffed64'
  ],
  Ocean: [
    '#e3f6f6',
    '#bceae7',
    '#8edcd5',
    '#59c9c6',
    '#2bb0b9',
    '#168da8',
    '#196b95',
    '#174977',
    '#142b5d'
  ],
  Diverging: [
    '#363494',
    '#4f71bc',
    '#82aed9',
    '#c0dcf0',
    '#fff6df',
    '#fcd2a1',
    '#f58d63',
    '#db4542',
    '#9e183f'
  ],
  'Plum–teal': [
    '#632477',
    '#9051a1',
    '#bd87c5',
    '#e7cce2',
    '#f6f6ed',
    '#bfe8dc',
    '#6cc8b2',
    '#239485',
    '#07595b'
  ]
};
export const CLASS_COUNTS = [2, 3, 4, 5, 6, 7, 8, 9];
export const COMPACT_COUNT = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1
});

export function createMapStyle(field = ''): MapStyle {
  return {
    field,
    method: 'quantile',
    classes: 7,
    palette: 'Ember',
    reversed: false,
    color: '#3455dc',
    opacity: 0.85,
    size: 4,
    outline: true
  };
}

/** Validate the same style limits at host and project input boundaries. */
export function validateMapStyle(style: MapStyle): MapStyle {
  if (
    typeof style?.field !== 'string' ||
    typeof style.palette !== 'string' ||
    typeof style.reversed !== 'boolean' ||
    typeof style.outline !== 'boolean'
  ) {
    throw new TypeError('Invalid map style. Expected field, palette, reversed and outline.');
  }
  if (!['equal', 'natural', 'quantile', 'symmetric'].includes(style.method)) {
    throw new RangeError('Invalid map style settings. Unsupported classification method.');
  }
  if (!CLASS_COUNTS.includes(style.classes)) {
    throw new RangeError('Invalid map style settings. Classes must be an integer from 2 to 9.');
  }
  if (!(style.size > 0 && style.size <= 128) || typeof style.size !== 'number') {
    throw new RangeError(
      'Invalid map style settings. Size must be greater than 0 and at most 128.'
    );
  }
  if (!(style.opacity >= 0 && style.opacity <= 1) || typeof style.opacity !== 'number') {
    throw new RangeError('Invalid map style settings. Opacity must be from 0 to 1.');
  }
  if (typeof style.color !== 'string' || !/^#[0-9a-f]{6}$/i.test(style.color)) {
    throw new RangeError('Invalid map style settings. Color must be a six-digit hex color.');
  }
  return style;
}

export function getPaletteName(name: string): keyof typeof PALETTES {
  return Object.hasOwn(PALETTES, name) ? (name as keyof typeof PALETTES) : 'Ember';
}

export function getColors(style: MapStyle, count: number) {
  const stops = PALETTES[getPaletteName(style.palette)];
  const colors = Array.from({length: count}, (_, index) => {
    const fraction = count === 1 ? 0.5 : index / (count - 1);
    return stops[Math.round(fraction * (stops.length - 1))];
  });
  return style.reversed ? colors.reverse() : colors;
}

export function formatTicks(boundaries: number[], lowest: number[], highest: number[]) {
  const lowerLimits = [-Infinity];
  const upperLimits = [Infinity];
  for (const value of highest) lowerLimits.push(Math.max(lowerLimits.at(-1)!, value));
  for (let index = lowest.length - 1; index >= 0; index--)
    upperLimits.push(Math.min(upperLimits.at(-1)!, lowest[index]));
  upperLimits.reverse();
  const distinct = new Set(boundaries).size;
  for (let precision = 4; precision < 17; precision++) {
    const ticks = boundaries.map(value => formatRelationshipValue(value, precision));
    if (new Set(ticks).size !== distinct) continue;
    if (
      ticks.every((tick, index) => {
        const displayed = Number(tick);
        return index === ticks.length - 1
          ? displayed >= lowerLimits[index]
          : displayed > lowerLimits[index] && displayed <= upperLimits[index];
      })
    )
      return ticks;
  }
  return boundaries.map(String);
}

export function classifyMapValues(
  values: readonly number[],
  method: MapStyle['method'],
  count: number
) {
  let minimum = Infinity;
  let maximum = -Infinity;
  let missing = 0;
  for (const value of values) {
    if (Number.isFinite(value)) {
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    } else {
      missing++;
    }
  }
  if (method === 'symmetric' && minimum <= maximum) {
    maximum = Math.max(Math.abs(minimum), Math.abs(maximum));
    minimum = -maximum;
  }
  const breaks =
    method === 'symmetric'
      ? getClassBreaks([minimum, maximum], count, 'equal')
      : getClassBreaks(values, count, method);
  const colorCount = minimum <= maximum ? breaks.length + 1 : 0;
  const lowest = Array<number>(colorCount).fill(Infinity);
  const highest = Array<number>(colorCount).fill(-Infinity);
  const counts = Array<number>(colorCount).fill(0);
  const categories = values.map(value => {
    if (!Number.isFinite(value)) return colorCount;
    let index = 0;
    while (index < breaks.length && value >= breaks[index]) index++;
    counts[index]++;
    lowest[index] = Math.min(lowest[index], value);
    highest[index] = Math.max(highest[index], value);
    return index;
  });
  const ticks = colorCount ? formatTicks([minimum, ...breaks, maximum], lowest, highest) : [];
  const classes = counts.map((classCount, index) => {
    const lower = ticks[index];
    const upper = ticks[index + 1];
    const limit = index < breaks.length ? '<' : '';
    return {label: lower === upper ? lower : `${lower} – ${limit}${upper}`, count: classCount};
  });
  return {breaks, categories, classes, missing};
}

export const mapClassifications = new WeakMap<
  readonly number[],
  {
    values: readonly number[];
    method: MapStyle['method'];
    count: number;
    classification: ReturnType<typeof classifyMapValues>;
  }
>();

export function getMapClassification(values: readonly number[], {method, classes}: MapStyle) {
  const previous = mapClassifications.get(values);
  if (
    previous?.method === method &&
    previous.count === classes &&
    (previous.values === values ||
      (previous.values.length === values.length &&
        previous.values.every((value, index) => Object.is(value, values[index]))))
  )
    return previous.classification;
  const classification = classifyMapValues(values, method, classes);
  mapClassifications.set(values, {
    values: Object.isFrozen(values) ? values : [...values],
    method,
    count: classes,
    classification
  });
  return classification;
}

/** Colors and breaks feed the chart. Each feature's category indexes the full legend. */
export function getMapEncoding(
  style: MapStyle,
  values: readonly number[]
): {
  colors: string[];
  breaks: number[];
  fills: string[];
  classes: {label: string; color: string; count: number}[];
  categories: number[];
} {
  validateMapStyle(style);
  if (!style.field) {
    return {
      colors: [style.color],
      breaks: [],
      fills: values.map(() => style.color),
      classes: [{label: 'All features', color: style.color, count: values.length}],
      categories: values.map(() => 0)
    };
  }
  const classification = getMapClassification(values, style);
  const colors = getColors(style, classification.classes.length);
  const classes = classification.classes.map((entry, index) => ({...entry, color: colors[index]}));
  if (classification.missing) {
    classes.push({label: 'No data', color: '#acb5c3', count: classification.missing});
  }
  const {breaks, categories} = classification;
  const fills = categories.map(index => classes[index].color);
  return {colors, breaks: [...breaks], fills, classes, categories: categories.slice()};
}
