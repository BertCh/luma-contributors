// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {exposeSelection} from './selection';
import type {CommandPipelineResult} from '../core/command-graph';
import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPU_COLUMN_PROFILE_STATISTIC as FIELD,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT as FIELD_COUNT,
  type GPUGroupStatistic
} from '@luma-contributors/analysis/dataframe-analysis';
import type {DataframeGroup, DataframeOutputs, DataframeProfile, DataframeResult} from './types';

type FieldRange = {buffer: Buffer; offset: number; length: number};

type Execution = CommandPipelineResult<DataframeOutputs>;

/** Pack disjoint statistics in a single mapping, with one entry per requested value. */
async function readFields(device: Device, fields: FieldRange[]) {
  const staging = device.createBuffer({
    byteLength: fields.reduce((length, field) => length + field.length * 4, 0),
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  try {
    const encoder = device.createCommandEncoder();
    try {
      let destinationOffset = 0;
      for (const {buffer, offset, length} of fields) {
        encoder.copyBufferToBuffer({
          sourceBuffer: buffer,
          sourceOffset: offset * 4,
          destinationBuffer: staging,
          destinationOffset,
          size: length * 4
        });
        destinationOffset += length * 4;
      }
      device.submit(encoder.finish());
    } catch (error) {
      encoder.destroy();
      throw error;
    }
    const bytes = await staging.readAsync();
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  } finally {
    staging.destroy();
  }
}

function checkIndex(name: string, index: number, length: number) {
  if (!Number.isInteger(index) || index < 0 || index >= length)
    throw new RangeError(`Dataframe ${name} must be in [0, ${length})`);
}

export function exposeDataframe(
  device: Device,
  columnCount: number,
  execution: Execution
): DataframeResult {
  const {profile, groups} = execution.outputs;
  const summaries = new Map<number, Promise<DataframeProfile>>();

  function checkCurrent() {
    if (!execution.isCurrent()) throw new Error('Dataframe result is no longer current');
  }

  async function readProfile(column: number) {
    if (!profile) throw new Error('Dataframe profile requires histogramBinCount');
    const data = await readFields(device, [
      {buffer: profile.counts, offset: column * 2, length: 2},
      {buffer: profile.statistics, offset: column * FIELD_COUNT, length: FIELD_COUNT}
    ]);
    const value = (index: number) => data.getFloat32((index + 2) * 4, true);
    return Object.freeze({
      count: data.getUint32(0, true),
      nullCount: data.getUint32(4, true),
      minimum: value(FIELD.minimum),
      maximum: value(FIELD.maximum),
      sum: value(FIELD.sum),
      mean: value(FIELD.mean),
      variance: value(FIELD.variance),
      sampleVariance: value(FIELD.sampleVariance),
      standardDeviation: value(FIELD.standardDeviation),
      distinctEstimate: value(FIELD.distinctEstimate)
    });
  }

  return {
    ...execution.outputs,
    selection:
      execution.outputs.selection &&
      exposeSelection(
        execution.outputs.selection,
        execution,
        execution.outputs.selection.rows.byteLength / 4
      ),
    revision: execution.revision,
    isCurrent: execution.isCurrent,
    retain: execution.retain,
    async readProfile(column: number) {
      checkIndex('column', column, columnCount);
      checkCurrent();
      let pending = summaries.get(column);
      if (!pending) {
        pending = readProfile(column).catch(error => {
          summaries.delete(column);
          throw error;
        });
        summaries.set(column, pending);
      }
      const summary = await pending;
      checkCurrent();
      return summary;
    },
    async readGroup(group: number, column: number): Promise<DataframeGroup> {
      if (!groups) throw new Error('Dataframe groups require groupCount');
      checkIndex('group', group, groups.groupCount);
      checkIndex('column', column, columnCount);
      checkCurrent();
      const selected = groups.columns[column];
      const names = (Object.keys(selected) as GPUGroupStatistic[]).filter(
        name => name !== 'zScore' && name !== 'percentiles'
      );
      const fields: FieldRange[] = [{buffer: groups.rowCount, offset: group, length: 1}];
      for (const name of names) fields.push({buffer: selected[name]!, offset: group, length: 1});
      if (selected.percentiles) {
        fields.push({
          buffer: selected.percentiles,
          offset: group * groups.percentileCount,
          length: groups.percentileCount
        });
      }
      const data = await readFields(device, fields);
      checkCurrent();
      const statistics: Partial<Record<(typeof names)[number], number>> = {};
      for (const [index, name] of names.entries()) {
        const offset = (index + 1) * 4;
        statistics[name] =
          name === 'count' || name === 'uniqueCount'
            ? data.getUint32(offset, true)
            : data.getFloat32(offset, true);
      }
      return {
        rowCount: data.getUint32(0, true),
        ...statistics,
        ...(selected.percentiles && {
          percentiles: Array.from({length: groups.percentileCount}, (_, index) =>
            data.getFloat32((names.length + 1 + index) * 4, true)
          )
        })
      };
    }
  };
}
