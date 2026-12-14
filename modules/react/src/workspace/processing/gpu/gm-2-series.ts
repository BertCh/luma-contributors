// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {reportProgress} from '../motion-progress';
import {readGroup, readTime} from '../motion-time';
import type {ToolRun} from '../types';
import {packNumericColumn} from './pack';

export type TimedRow = {index: number; time: number};
export type Series = {identifier: string | number; rows: TimedRow[]};
export type TimedSelection = Pick<ToolRun, 'layer' | 'rows' | 'values'>;

function createTimedSeries(input: TimedSelection, groupField: string) {
  const groups = new Map<Series['identifier'], Series>();
  const readTimestamp = readTime(input);
  function addRow(row: number, index: number) {
    const identifier = groupField
      ? readGroup(input.layer.features[row].properties[groupField], row)
      : 'All';
    let group = groups.get(identifier);
    if (!group) {
      group = {identifier, rows: []};
      groups.set(identifier, group);
    }
    group.rows.push({index, time: readTimestamp(row)});
  }
  function getSortedSeries() {
    for (const group of groups.values())
      group.rows.sort((first, second) => first.time - second.time);
    return Array.from(groups.values());
  }
  return {addRow, getSortedSeries};
}

export function prepareTimedGroups(input: TimedSelection, groupField: string) {
  const series = createTimedSeries(input, groupField);
  for (const [index, row] of input.rows.entries()) series.addRow(row, index);
  return series.getSortedSeries();
}

export async function packTimedGroups(input: ToolRun, groupField: string) {
  const series = createTimedSeries(input, groupField);
  for (const [index, row] of input.rows.entries()) {
    if (index % 8192 === 0)
      await reportProgress(input, (0.2 * index) / input.rows.length, 'Packing time series');
    series.addRow(row, index);
  }
  return series.getSortedSeries();
}

export function packMeasurements(input: ToolRun) {
  const values = packNumericColumn(input, input.values['measurement']);
  for (const [index, missing] of values.missing.entries()) {
    if (missing) values.values[index] = NaN;
  }
  return values.values;
}
