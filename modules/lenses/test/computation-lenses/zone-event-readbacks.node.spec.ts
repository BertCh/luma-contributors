// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import fleet from '../../../../website/src/gpu/runs/entries/recipes-trajectories/fleet-dwell-zone-events-recipe';
import events from '../../../../website/src/gpu/runs/entries/recipes-trajectories/zone-events';
import type {OperationRunSpec} from '../../../../website/src/gpu/runs/define-run';
import {refreshRunPeekEntries} from '../../../../website/src/gpu/runs/run-readbacks';

vi.mock('../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (spec: unknown) => spec
}));

it.each([
  'count',
  'totals',
  'both'
] as const)('H6 a rejected %s refresh replaces prior clean fleet readbacks', async failure => {
  const failed = new Set<string>();
  const values = {
    positions: Float32Array.of(0, 0),
    zones: Uint32Array.of(0),
    count: Uint32Array.of(1),
    totals: Float32Array.of(12),
    clean: Uint32Array.of(0)
  };
  const buffers = Object.fromEntries(
    Object.entries(values).map(([name, value]) => [
      name,
      {
        readAsync: async () => {
          if (failed.has(name)) throw new Error('read failed');
          return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
        }
      }
    ])
  );
  const peeks = new Map(
    Object.entries(values).map(([name, value]) => [
      buffers[name],
      {
        format: value instanceof Float32Array ? 'float32' : 'uint32',
        data: null as Float32Array | Uint32Array | Int32Array | null,
        revision: -1
      }
    ])
  );
  const spec = fleet as unknown as OperationRunSpec<unknown, unknown>;
  let readout: string | undefined;
  const apply = () => {
    readout = spec.interaction!.resolve!({x: 0, y: 0, unitX: 0, unitY: 0}, {
      inputs: {
        homes: [
          [0, 0],
          [1, 1],
          [2, 2]
        ],
        world: {width: 10, height: 10}
      },
      outputs: {
        eventPositions: buffers['positions'],
        eventZones: buffers['zones'],
        eventCount: buffers['count'],
        zoneTotals: buffers['totals'],
        eventOverflow: buffers['clean'],
        eventCandidateOverflow: buffers['clean'],
        scratchCandidateOverflow: buffers['clean']
      },
      values: {zoneSize: 1},
      peek: (buffer: unknown) => peeks.get(buffer as (typeof buffers)[string])?.data
    } as never).readout;
  };
  let revision = 0;
  const refresh = async () => {
    const committed = await refreshRunPeekEntries(
      peeks,
      buffer => buffer.readAsync(),
      ++revision,
      () => true
    );
    expect(committed).toBe(true);
    apply();
  };
  await refresh();
  expect(readout).toBe('zone A · 1 crossings · dwell 12 s');
  if (failure !== 'totals') failed.add('count');
  if (failure !== 'count') failed.add('totals');
  await refresh();
  if (failure !== 'totals') expect(readout).toContain('crossings pending');
  else expect(readout).toContain('1 crossings');
  if (failure !== 'count') expect(readout).toContain('dwell unavailable');
  else expect(readout).toContain('dwell 12 s');
  failed.clear();
  await refresh();
  expect(readout).toBe('zone A · 1 crossings · dwell 12 s');
});

for (const [name, entry] of [
  ['fleet', fleet],
  ['events', events]
] as const) {
  it.each([
    'positions',
    'count',
    'zones',
    'totals'
  ] as const)(`G7 ${name} resolver handles missing %s independently`, missing => {
    const outputs = {
      eventPositions: 'positions',
      eventZones: 'zones',
      eventCount: 'count',
      count: 'count',
      zoneTotals: 'totals',
      eventOverflow: 'clean',
      eventCandidateOverflow: 'clean',
      scratchCandidateOverflow: 'clean'
    };
    const readbacks: Record<string, Float32Array | Uint32Array | undefined> = {
      positions: Float32Array.of(0, 0),
      zones: Uint32Array.of(0),
      count: Uint32Array.of(1),
      totals: Float32Array.of(12),
      clean: Uint32Array.of(0)
    };
    delete readbacks[missing];
    const spec = entry as unknown as OperationRunSpec<unknown, unknown>;
    const result = spec.interaction!.resolve!({x: 0, y: 0, unitX: 0, unitY: 0}, {
      inputs: {
        homes: [
          [0, 0],
          [1, 1],
          [2, 2]
        ],
        world: {width: 10, height: 10}
      },
      outputs,
      values: {zoneSize: 1},
      peek: (output: string) => readbacks[output]
    } as never);
    if (missing === 'count' || missing === 'zones')
      expect(result.readout).toMatch(/crossings (pending|unavailable)/);
    else expect(result.readout).toContain('1 crossings');
    if (name === 'fleet') {
      if (missing === 'totals') expect(result.readout).toMatch(/dwell (pending|unavailable)/);
      else expect(result.readout).toContain('dwell 12 s');
    }
  });
}
