// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUSpatialLag} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {expect, it, vi} from 'vitest';
import {LinkedInspector} from '../src/inspection';
import {getRelationship} from '../src/charts/relationship';
import {rememberBrushMask} from '../src/inspection/brush-mask';
import {createRelationshipLagSession} from '../src/inspection/relationship-lag-session';
import {getSpatialLag} from '../src/statistics/spatial-lag';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';

it('keeps the column and CSR resident while a changed visibility flag updates both sides of a lag', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship lag requires WebGPU.');
  const values = Float64Array.from({length: 67}, (_, row) => row - 32);
  values[4] = NaN;
  const weights = {
    offsets: [0, 2, 4, 5, 6, 7, 8, ...Array<number>(61).fill(8)],
    neighbors: [31, 33, 31, 33, 4, 32, 31, 33],
    weights: [1, 1, 1, 3, 1, 1, 1, 0]
  };
  const create = vi.spyOn(device, 'createBuffer');
  const session = await createRelationshipLagSession(device, values, weights);
  try {
    function findBuffer(name: string) {
      const index = create.mock.calls.findIndex(([props]) => 'id' in props && props.id === name);
      const result = create.mock.results[index];
      if (result?.type !== 'return') throw new Error('Missing lag buffer ' + name);
      return result.value;
    }
    const mask = vi.spyOn(findBuffer('lag-visibility'), 'write');
    const unchanged = ['lag-neighbors', 'lag-observations', 'lag-offsets', 'lag-weights'].map(
      name => vi.spyOn(findBuffer(name), 'write')
    );
    const full = await session.read(values);
    // Host weighted means accumulate in float64. Compare at the GPU result precision.
    expect(full).toEqual(getSpatialLag(values, weights).map(Math.fround));
    expect(full[0]).toBe(0);
    expect(full[1]).toBe(0.5);
    expect(full[2]).toBeNaN();
    expect(full[5]).toBeNaN();
    expect(mask).toHaveBeenCalledOnce();
    const filtered = values.slice();
    filtered[33] = NaN;
    expect(await session.read(filtered)).toEqual(getSpatialLag(filtered, weights));
    expect(mask).toHaveBeenLastCalledWith(Uint32Array.of(0), 33 * 4);
    await session.read(filtered);
    expect(mask).toHaveBeenCalledTimes(2);
    const flags = new Uint32Array(values.length).fill(1);
    flags[31] = 0;
    const brush = device.createBuffer({usage: Buffer.STORAGE, data: flags});
    const release = vi.fn();
    try {
      const rows = Array.from(flags.keys()).filter(row => flags[row]);
      rememberBrushMask(rows, Array.from(values), {
        mask: brush,
        isCurrent: () => true,
        retain: () => release
      });
      const brushed = values.slice();
      brushed[31] = NaN;
      expect(await session.read(brushed, rows)).toEqual(getSpatialLag(brushed, weights));
      expect(release).toHaveBeenCalledOnce();
      expect(mask).toHaveBeenCalledTimes(2);
      expect(brush.destroyed).toBe(false);
    } finally {
      brush.destroy();
    }
    const hidden = filtered.fill(NaN);
    expect(await session.read(hidden)).toEqual(getSpatialLag(hidden, weights));
    for (const write of unchanged) expect(write).not.toHaveBeenCalled();
    session.destroy();
    await expect(session.read(values)).rejects.toThrow(/unavailable/);
  } finally {
    session.destroy();
    vi.restoreAllMocks();
  }
}, 60000);

it('refuses malformed CSR and numerical collisions before upload', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship lag requires WebGPU.');
  const weights = {offsets: [0, 1, 2], neighbors: [1, 0]};
  await expect(
    createRelationshipLagSession(device, [1, 2], {...weights, neighbors: [1.5, 0]})
  ).rejects.toThrow(/neighbor indices/);
  await expect(createRelationshipLagSession(device, [1, 1 + 1e-7], weights)).rejects.toThrow(
    /coincide/
  );
  await expect(
    createRelationshipLagSession(device, [1, 2], {...weights, weights: [1e-100, 1]})
  ).rejects.toThrow(/float32/);
});

it('preserves a relationship whose neighboring means differ by half a float32 step', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship lag requires WebGPU.');
  const values = [16777216, 16777218];
  const weights = {
    offsets: [0, 2048, 4096],
    neighbors: Uint32Array.from({length: 4096}, (_, edge) => (edge < 2048 ? 0 : edge % 2))
  };
  const session = await createRelationshipLagSession(device, values, weights);
  try {
    const expected = getSpatialLag(values, weights);
    const actual = await session.read(values);
    expect(actual).toEqual(expected);
    expect(getRelationship(values, actual).summary).toEqual(
      getRelationship(values, expected).summary
    );
  } finally {
    session.destroy();
  }
}, 60000);

it('keeps the selector live while calculating and falls back for colliding values', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Relationship lag requires WebGPU.');
  provideSharedDevice(device);
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const props = {
    field: 'Measure',
    labels: ['A', 'B'],
    rows: [0, 1],
    colors: ['red'],
    breaks: [],
    range: null,
    selected: null,
    onRangeChange: vi.fn(),
    onHover: vi.fn(),
    onSelect: vi.fn(),
    spatialWeights: {
      offsets: [0, 2048, 4096],
      neighbors: Uint32Array.from({length: 4096}, (_, index) => (index < 2048 ? 1 : 0))
    }
  };
  function render(values: number[]) {
    flushSync(() =>
      root.render(
        createElement(LinkedInspector, {
          ...props,
          columns: [{key: 'Measure', values}]
        })
      )
    );
  }
  try {
    render([1, 2]);
    flushSync(() => host.querySelectorAll<HTMLButtonElement>('[role="tab"]')[1].click());
    expect(host.textContent).toContain('Calculating neighbor means');
    expect(host.querySelector('select')?.disabled).toBe(false);
    await vi.waitFor(() => expect(host.textContent).toContain('WebGPU sums · CPU float64 means'), {
      timeout: 30000
    });
    expect(host.querySelectorAll('circle[role="button"]')).toHaveLength(2);
    render([1, 1 + 1e-7]);
    expect(host.querySelectorAll('circle[role="button"]')).toHaveLength(0);
    await vi.waitFor(() => expect(host.textContent).toContain('CPU'));
  } finally {
    root.unmount();
    host.remove();
    provideSharedDevice(null);
  }
}, 60000);

it.each([
  [NaN, 1],
  [1, NaN]
])(
  'rejects a nonfinite GPU result pair before reading the lag column',
  async (first, second) => {
    const device = await getWebGPUTestDevice();
    if (!device) throw new Error('Relationship lag requires WebGPU.');
    const corrupt = device.createBuffer({
      usage: Buffer.COPY_SRC,
      data: Float32Array.of(first, second, 1, 1)
    });
    const replace = vi
      .spyOn(GPUSpatialLag.prototype, 'getCommandNodes')
      .mockImplementation(function (this: GPUSpatialLag, graph) {
        const output = this.props.output;
        const input = graph.importBuffer(
          {
            id: 'test-lag-result',
            usage: Buffer.COPY_SRC,
            byteLength: corrupt.byteLength
          },
          corrupt
        );
        return [
          {
            id: 'test-invalid-lag',
            type: 'copy',
            resources: [
              {buffer: input, usage: 'copy-source'},
              {buffer: output, usage: 'copy-destination'}
            ],
            compile: () => ({
              encode({commandEncoder, getBuffer}) {
                commandEncoder.copyBufferToBuffer({
                  sourceBuffer: getBuffer(input),
                  destinationBuffer: getBuffer(output),
                  size: corrupt.byteLength
                });
              }
            })
          }
        ];
      });
    try {
      const session = await createRelationshipLagSession(device, [1, 2], {
        offsets: [0, 1, 2],
        neighbors: [1, 0]
      });
      try {
        await expect(session.read([1, 2])).rejects.toThrow(/invalid weighted sum/);
      } finally {
        session.destroy();
      }
    } finally {
      replace.mockRestore();
      corrupt.destroy();
    }
  },
  60000
);
