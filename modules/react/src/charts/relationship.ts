// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFraction} from '../statistics/numeric';
import {analyzePairs} from '../statistics/relationship';

export function formatRelationshipValue(value: number, precision = 5) {
  const rounded = Number(value.toPrecision(precision));
  const text = String(rounded);
  if (text.length <= precision + 2 && Number.isFinite(rounded)) return text;
  const [coefficient, exponent] = value.toExponential(precision - 1).split('e');
  return `${Number(coefficient)}e${Number(exponent)}`;
}

function getTickValues(minimum: number, maximum: number) {
  if (!(minimum <= maximum)) return [];
  if (minimum === maximum) return [minimum];
  const target = (maximum - minimum) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const step = [1, 2, 2.5, 5, 10].map(factor => factor * magnitude).find(size => size >= target);
  if (!step || !Number.isFinite(step)) return [minimum, maximum];
  const first = Math.ceil(minimum / step);
  if (!Number.isSafeInteger(first)) return [minimum, maximum];
  const values = Array.from({length: 5}, (_, offset) => (first + offset) * step);
  return values.filter(value => value >= minimum && value <= maximum);
}

function createAxis(minimum: number, maximum: number) {
  const span = maximum - minimum;
  const position = (value: number) => getFraction(value, minimum, maximum);

  const origin = span > 0 && span < Math.abs(minimum) / 1000 ? minimum : 0;
  const ticks = getTickValues(minimum - origin, maximum - origin).map(value => ({
    position: origin ? value / span : position(value),
    label: formatRelationshipValue(value)
  }));
  return {position, ticks, origin};
}

export function getRelationship(
  xValues: ArrayLike<number>,
  yValues: ArrayLike<number>,
  includeRanks = false
) {
  const {indices, predictor, response, fit, summary} = analyzePairs(xValues, yValues, includeRanks);
  const horizontalAxis = createAxis(predictor.min, predictor.max);
  const verticalAxis = createAxis(response.min, response.max);
  const points = indices.map(index => ({
    index,
    horizontal: horizontalAxis.position(xValues[index]),
    vertical: verticalAxis.position(yValues[index])
  }));
  return {points, horizontalAxis, verticalAxis, fit, summary};
}
