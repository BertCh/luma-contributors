// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, test, vi} from 'vitest';
import {GPUResidentExplorer} from '../src/exploration/gpu-resident-explorer';
import {GPUKeplerScalarSelection} from '../src/selection/gpu-scalar-selection';
import {KeplerPredicateSubmissions} from '../src/selection/kepler-predicate-submissions';
import {selectRangeOnCPU, sortSourceRowsOnCPU} from './submitmask-reference';

test('the CPU oracles distinguish null predicates, stable ties, NaNs and a short page', () => {
  const values = [3, 2, 1, 3, -2, NaN];
  const validity = [1, 0, 1, 1, 1, 1];
  expect(selectRangeOnCPU(values, validity, 2, 3)).toEqual([1, 0, 0, 1, 0, 0]);
  const ascending = sortSourceRowsOnCPU(values, validity, 'ascending');
  expect(ascending.slice(1, 4)).toEqual([2, 0, 3]);
  expect(ascending.slice(4, 7)).toEqual([5, 1]);
  expect(sortSourceRowsOnCPU(values, validity, 'descending')).toEqual([0, 3, 2, 4, 5, 1]);
});

test('submission-aware construction accepts only a boolean option', () => {
  const device = new NullDevice({});
  const submissionAware = 'yes' as unknown as boolean;
  try {
    expect(() => new GPUKeplerScalarSelection({device, filters: [], submissionAware})).toThrow(
      'kepler-scalar-selection submissionAware must be a boolean'
    );
    expect(
      () => new GPUResidentExplorer({device, columns: {}, dimensions: [], submissionAware})
    ).toThrow('resident-explorer submissionAware must be a boolean');
  } finally {
    device.destroy();
  }
});

test('only the submitted encoder grants reuse and older queued writers block it', () => {
  const device = new NullDevice({});
  const abandoned = device.createCommandEncoder();
  const olderCaller = device.createCommandEncoder();
  const newerCaller = device.createCommandEncoder();
  const replacement = device.createCommandEncoder();
  try {
    const submissions = new KeplerPredicateSubmissions();
    submissions.record(abandoned, 0, true);
    expect(submissions.acknowledgeSubmission(newerCaller)).toBe(false);
    expect(submissions.canReuse(0)).toBe(false);
    submissions.discard(abandoned);
    expect(submissions.acknowledgeSubmission(abandoned)).toBe(false);

    submissions.record(olderCaller, 0, true);
    expect(() => submissions.discard()).toThrow('discardEncoding requires the command encoder');
    submissions.record(newerCaller, 1, true);
    expect(submissions.acknowledgeSubmission(newerCaller)).toBe(true);
    const initialSubmission = submissions.getSubmission(1);
    expect(submissions.isSubmitted(1)).toBe(true);
    expect(submissions.canReuse(1)).toBe(false);
    expect(submissions.acknowledgeSubmission(olderCaller)).toBe(true);
    expect(submissions.isSubmitted(1)).toBe(false);
    expect(submissions.getSubmission(1)).toBeNull();
    expect(submissions.canReuse(1)).toBe(false);

    submissions.record(replacement, 0, true);
    submissions.record(replacement, 1, true);
    expect(submissions.acknowledgeSubmission(replacement)).toBe(true);
    expect(submissions.acknowledgeSubmission(replacement)).toBe(false);
    expect(submissions.isSubmitted(1)).toBe(true);
    expect(submissions.canReuse(1)).toBe(true);
    const repairedSubmission = submissions.getSubmission(1);
    expect(repairedSubmission).not.toBe(initialSubmission);
    submissions.record(newerCaller, 1, false);
    submissions.acknowledgeSubmission(newerCaller);
    expect(submissions.getSubmission(1)).toBe(repairedSubmission);

    submissions.record(newerCaller, 1, false);
    submissions.discard(newerCaller);
    expect(submissions.isSubmitted(1)).toBe(true);
    submissions.record(olderCaller, -1, true);
    expect(submissions.canReuse(1)).toBe(false);
    expect(submissions.acknowledgeSubmission(olderCaller)).toBe(true);
    expect(submissions.isSubmitted(1)).toBe(false);
  } finally {
    for (const encoder of [abandoned, olderCaller, newerCaller, replacement]) encoder.destroy();
    device.destroy();
  }
});

test('a standalone scalar selection cannot encode or certify a submitted mask after device loss', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const buffer = device.createBuffer({data: Float32Array.of(1), usage: Buffer.STORAGE});
  const values = new GPUVector({
    name: 'value',
    type: 'data',
    format: 'float32',
    data: [new GPUData({buffer, format: 'float32', length: 1})]
  });
  const selection = new GPUKeplerScalarSelection({
    device,
    columns: {value: values},
    filters: [],
    submissionAware: true
  });
  const encoder = device.createCommandEncoder();
  const pending = device.createCommandEncoder();
  const isLost = vi.spyOn(device, 'isLost', 'get');
  try {
    const revision = selection.acquireRevision();
    selection.submitFrame();
    expect(selection.isCurrent(revision)).toBe(true);
    selection.encode(pending);
    device.submit(pending.finish());
    isLost.mockReturnValue(true);
    expect(() => selection.encode(encoder)).toThrow('Scalar selection device is lost');
    expect(() => selection.submitFrame()).toThrow('Scalar selection device is lost');
    expect(selection.acknowledgeSubmission(pending)).toBe(false);
    expect(selection.isCurrent(revision)).toBe(false);
  } finally {
    isLost.mockRestore();
    encoder.destroy();
    pending.destroy();
    await selection.close(Promise.resolve());
    buffer.destroy();
    device.destroy();
  }
});
