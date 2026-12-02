// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  defineOperationRun,
  type RunAfterState,
  type RunDrawState
} from '../../../../../website/src/gpu/runs/define-run';
import * as tensorField from '../../../src/raster-analysis/tensor-field/index';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: vi.fn()
}));

it('draws only converged tensor rows and uses the renderer line width', async () => {
  await import(
    '../../../../../website/src/gpu/runs/entries/raster-embeddings-flow/tensor-field-eigen'
  );
  const [specification] = vi.mocked(defineOperationRun).mock.calls[0];
  // The glyph stride samples (1,1) and (4,1) in this grid.
  const cellCount = 10;
  const limitedCell = 6;
  const convergedCell = 9;
  const inputs = {
    grid: {width: 5, height: 2, affine: [1, 0, 0, 0, -1, 2]},
    bounds: [0, 0, 5, 2]
  };
  const validity = new Uint32Array(cellCount);
  const flags = tensorField.GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS;
  validity[limitedCell] = flags.validity | flags.iterationLimitReached;
  validity[convergedCell] = flags.validity | flags.converged;
  const anisotropy = new Float32Array(4 * cellCount);
  anisotropy[4 * convergedCell] = 1;
  const vectors = new Float32Array(4 * cellCount);
  vectors.set([1, 0, 0, 1], 4 * limitedCell);
  vectors.set([Math.SQRT1_2, Math.SQRT1_2, -Math.SQRT1_2, Math.SQRT1_2], 4 * convergedCell);
  const axes = new Float32Array(2 * cellCount);
  axes.set([1, 1], 2 * limitedCell);
  axes.set([Math.SQRT2, 0], 2 * convergedCell);
  const readable = (data: Float32Array | Uint32Array) => ({
    buffer: {readAsync: async () => new Uint8Array(data.buffer)}
  });
  const outputs = {
    magnitude: {},
    eigenvectors: readable(vectors),
    axes: readable(axes),
    anisotropy: readable(anisotropy),
    validity: readable(validity)
  };
  const upload = vi.fn((_id: string, _format: string, data: Float32Array) => data);
  const extra = await specification.afterRun!({
    inputs,
    outputs,
    upload
  } as unknown as RunAfterState<unknown, unknown>);
  const heatmap = upload.mock.calls[0][2];
  expect(heatmap[limitedCell]).toBeNaN();
  expect(heatmap[convergedCell]).toBe(1);
  const segments = upload.mock.calls[1][2];
  expect(segments).toHaveLength(12 * 4);
  expect(segments[0]).toBeGreaterThan(4.5);
  expect(typeof specification.draw).toBe('function');
  if (typeof specification.draw !== 'function') throw new Error('Expected the run draw callback');
  const layers = specification.draw({inputs, outputs, extra} as RunDrawState<unknown, unknown>);
  const lines = layers.find(layer => layer.layer === 'lines');
  expect(lines).toEqual({layer: 'lines', segments});
});
