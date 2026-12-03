// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUBayesianChangeAccumulation} from '../../../src/gpu-spatial-analysis/bayesian-change/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeBayesianChangeOracle} from './bayesian-change-oracle';

const GUARD = 73;
// The non-dyadic fixture has at most five observations per prefix. The longer fixture
// uses powers of two with exact fixed-point log evidence.
const POSTERIOR_ABSOLUTE_TOLERANCE = 3e-5;

function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let nextBuffer = 0;

  function input<Format extends 'float32x3' | 'uint32'>(
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const components = format === 'float32x3' ? 3 : 1;
    const rowCount = values.length / components;
    const padded =
      format === 'float32x3'
        ? new Float32Array(values.length + components).fill(GUARD)
        : new Uint32Array(values.length + components).fill(GUARD);
    padded.set(values, components);
    const buffer = createInputBuffer(device, padded);
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, `input-${nextBuffer++}`, buffer, format, rowCount + 1);
    const view = graph.createDataView(backing.buffer, {
      format,
      length: rowCount,
      byteOffset: 4 * components
    });
    return {
      view,
      write(contents: Float32Array | Uint32Array) {
        buffer.write(contents, view.byteOffset);
      }
    };
  }

  function destination<Format extends 'float32x4' | 'uint32'>(format: Format, rows: number) {
    const components = format === 'float32x4' ? 4 : 1;
    const elements = (rows + 2) * components;
    const buffer = createOutputBuffer(device, elements);
    buffers.push(buffer);
    buffer.write(
      format === 'float32x4'
        ? new Float32Array(elements).fill(GUARD)
        : new Uint32Array(elements).fill(GUARD)
    );
    const backing = importGraphBuffer(graph, `output-${nextBuffer++}`, buffer, format, rows + 2);
    return {
      view: graph.createDataView(backing.buffer, {
        format,
        length: rows,
        byteOffset: 4 * components
      }),
      async read() {
        const values =
          format === 'float32x4' ? await readFloat32(buffer) : await readUint32(buffer);
        expect(values.slice(0, components)).toEqual(Array(components).fill(GUARD));
        expect(values.slice(-components)).toEqual(Array(components).fill(GUARD));
        return values.slice(components, -components);
      }
    };
  }

  function createOutput(rowCount: number) {
    const posterior = destination('float32x4', rowCount);
    const validity = destination('uint32', rowCount);
    const invalidCount = destination('uint32', 1);
    const complete = destination('uint32', 1);
    const approximation = destination('uint32', 1);
    return {
      output: {
        posterior: posterior.view,
        validity: validity.view,
        status: {
          invalidCount: invalidCount.view,
          complete: complete.view,
          approximation: approximation.view
        }
      },
      async read() {
        return {
          posterior: await posterior.read(),
          validity: await validity.read(),
          invalidCount: (await invalidCount.read())[0],
          complete: (await complete.read())[0],
          approximation: (await approximation.read())[0]
        };
      }
    };
  }

  return {
    graph,
    input,
    createOutput,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type HarnessOutput = ReturnType<ReturnType<typeof createHarness>['createOutput']>;

async function withBayesianChange(
  device: Device,
  epochCount: number,
  priors: Float32Array,
  likelihoods: Float32Array,
  mask: Uint32Array | undefined,
  run: (controls: {evaluate: HarnessOutput['read']; writeInputs: () => void}) => Promise<void>
): Promise<void> {
  const harness = createHarness(device);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const priorInput = harness.input('float32x3', priors);
    const likelihoodInput = harness.input('float32x3', likelihoods);
    const maskInput = mask && harness.input('uint32', mask);
    const {output, read} = harness.createOutput(likelihoods.length / 3);
    harness.graph.add(
      new GPUBayesianChangeAccumulation({
        epochCount,
        priors: priorInput.view,
        likelihoods: likelihoodInput.view,
        mask: maskInput?.view,
        output
      })
    );
    const executable = harness.graph.compile();
    compiled = executable;
    await run({
      evaluate() {
        submitGraph(device, executable);
        return read();
      },
      writeInputs() {
        priorInput.write(priors);
        likelihoodInput.write(likelihoods);
        if (mask && maskInput) maskInput.write(mask);
      }
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
    }
  }
}

function expectOracle(
  actual: Awaited<ReturnType<HarnessOutput['read']>>,
  expected: ReturnType<typeof computeBayesianChangeOracle>
) {
  expect(actual.validity).toEqual(Array.from(expected.validity));
  expect(actual.invalidCount).toBe(expected.invalidCount);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.approximation).toBe(expected.approximation);
  expect(actual.posterior).toHaveLength(expected.posterior.length);
  for (const [component, value] of expected.posterior.entries()) {
    if (Number.isNaN(value)) {
      expect(actual.posterior[component]).toBeNaN();
    } else {
      expect(Number.isFinite(actual.posterior[component])).toBe(true);
      expect(Math.abs(actual.posterior[component] - value)).toBeLessThanOrEqual(
        POSTERIOR_ABSOLUTE_TOLERANCE
      );
    }
  }
}

it('scans objects across workgroup boundaries and replays newly arrived or malformed observations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const objectCount = 103;
  const epochCount = 5;
  const rowCount = epochCount * objectCount;
  const priors = new Float32Array(3 * objectCount);
  const likelihoods = new Float32Array(3 * rowCount);
  const mask = new Uint32Array(rowCount).fill(1);
  for (let object = 0; object < objectCount; object++) {
    priors.set(object % 2 ? [0.25, 0.25, 0.5] : [0.5, 0.25, 0.25], 3 * object);
    likelihoods.set(
      [0.25, 1, 0.5, NaN, Infinity, -1, 0.43, 0.25, 1, 0.5, 0.25, 0.125, 1, 1, 1],
      3 * epochCount * object
    );
    mask[object * epochCount + 1] = 0;
  }
  mask[0] = 0;

  await withBayesianChange(
    device,
    epochCount,
    priors,
    likelihoods,
    mask,
    async ({evaluate, writeInputs}) => {
      const run = async () => {
        const actual = await evaluate();
        expectOracle(actual, computeBayesianChangeOracle(priors, likelihoods, epochCount, mask));
        return actual;
      };
      const initial = await run();
      expect(initial.complete).toBe(1);
      // Object 51 begins at row 255. Its missing row 256 is in the next workgroup.
      expect(initial.posterior.slice(256 * 4, 257 * 4)).toEqual(
        initial.posterior.slice(255 * 4, 256 * 4)
      );

      likelihoods.set([0.5, 1, 0.5], 256 * 3);
      mask[256] = 7;
      likelihoods.set([0, 2, 0], 257 * 3);
      priors.set([NaN, 1, 0], 101 * 3);
      priors.set([0, 0, 0], 102 * 3);
      writeInputs();
      const updated = await run();
      expect(updated.invalidCount).toBe(11);
      expect(updated.complete).toBe(0);
      expect(updated.validity[258]).toBe(1);
      expect(updated.posterior[256 * 4 + 1]).toBeGreaterThan(initial.posterior[256 * 4 + 1]);
      expect(updated.posterior.slice(255 * 4, 256 * 4)).toEqual(
        initial.posterior.slice(255 * 4, 256 * 4)
      );

      likelihoods.set([0.43, 0.25, 1], 257 * 3);
      priors.set([0.25, 0.25, 0.5], 101 * 3);
      priors.set([0.5, 0.25, 0.25], 102 * 3);
      writeInputs();
      expect((await run()).complete).toBe(1);
    }
  );
});

it('recovers after extreme contrary evidence and preserves exact zero support over 256 epochs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const epochCount = 256;
  const rowCount = 4 * epochCount;
  const smallest = 2 ** -149;
  const priors = new Float32Array([
    0.5,
    0.25,
    0.25,
    0.25,
    0.5,
    0.25,
    0.5,
    0.25,
    0.25,
    1,
    2 * smallest,
    0
  ]);
  const likelihoods = new Float32Array(3 * rowCount).fill(1);
  for (let epoch = 0; epoch < epochCount; epoch++) {
    likelihoods.set(epoch < 128 ? [smallest, 1, 1] : [1, smallest, smallest], 3 * epoch);
    likelihoods.set(
      [smallest, epoch === 0 ? 2 * smallest : smallest, smallest],
      3 * (epochCount + epoch)
    );
    likelihoods.set([-0, 1, 0], 3 * (2 * epochCount + epoch));
  }
  likelihoods.set([2 * smallest, 0.5, 0], 3 * (3 * epochCount));
  likelihoods.set([1, 0, 1], 3 * (3 * epochCount + 1));
  likelihoods.set([0, 1, 1], 3 * (3 * epochCount + 2));

  await withBayesianChange(
    device,
    epochCount,
    priors,
    likelihoods,
    undefined,
    async ({evaluate}) => {
      const actual = await evaluate();
      expectOracle(actual, computeBayesianChangeOracle(priors, likelihoods, epochCount));
      expect(actual.posterior[127 * 4]).toBe(0);
      expect(actual.posterior[255 * 4]).toBeCloseTo(0.5, 5);
      expect(actual.posterior.slice(767 * 4, 768 * 4)).toEqual([0, 1, 0, 1]);
      expect(actual.invalidCount).toBe(254);
    }
  );
});

it('carries the first observation of an object across the third scan level', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const epochCount = 3;
  const objectCount = 21_846;
  const rowCount = objectCount * epochCount;
  const priors = new Float32Array(3 * objectCount);
  for (let object = 0; object < objectCount; object++) {
    priors.set([0.5, 0.25, 0.25], 3 * object);
  }
  const likelihoods = new Float32Array(3 * rowCount).fill(1);
  const mask = new Uint32Array(rowCount).fill(1);
  // The last object begins at the last lane of the last block before 256 * 256.
  const firstRow = 65_535;
  likelihoods.set([0.25, 1, 0.5], 3 * firstRow);
  mask[firstRow + 1] = 0;
  const oracle = computeBayesianChangeOracle(
    priors.subarray(priors.length - 3),
    likelihoods.subarray(3 * firstRow),
    epochCount,
    mask.subarray(firstRow)
  );

  await withBayesianChange(device, epochCount, priors, likelihoods, mask, async ({evaluate}) => {
    const actual = await evaluate();
    expect(actual.validity).toHaveLength(rowCount);
    expect(actual.validity.every(value => value === 1)).toBe(true);
    expectOracle(
      {
        ...actual,
        posterior: actual.posterior.slice(4 * firstRow),
        validity: actual.validity.slice(firstRow)
      },
      oracle
    );
    expect(actual.posterior.slice(4 * (firstRow + 1), 4 * (firstRow + 2))).toEqual(
      actual.posterior.slice(4 * firstRow, 4 * (firstRow + 1))
    );
  });
});

it('resolves normal change weights and permits flush-to-zero at the subnormal boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const epochCount = 127;
  const priors = new Float32Array([1, 1, 1]);
  const likelihoods = new Float32Array(3 * epochCount);
  for (let epoch = 0; epoch < epochCount; epoch++) {
    likelihoods.set([1, 0.5, 0.5], 3 * epoch);
  }
  const oracle = computeBayesianChangeOracle(priors, likelihoods, epochCount);
  const normalComponent = (epochCount - 3) * 4 + 3;
  const boundaryComponent = (epochCount - 1) * 4 + 3;
  const relativeTolerance = 1e-4;
  expect(oracle.posterior[normalComponent]).toBe(2 ** -124);
  expect(oracle.posterior[boundaryComponent]).toBe(2 ** -126);

  await withBayesianChange(
    device,
    epochCount,
    priors,
    likelihoods,
    undefined,
    async ({evaluate}) => {
      const actual = await evaluate();
      expectOracle(actual, oracle);
      expect(
        Math.abs(actual.posterior[normalComponent] / oracle.posterior[normalComponent] - 1)
      ).toBeLessThanOrEqual(relativeTolerance);
      // At the last epoch the two scaled change weights are both 2^-127. WGSL may
      // flush either or both before addition, even though their exact sum is normal.
      const retainedFraction =
        actual.posterior[boundaryComponent] / oracle.posterior[boundaryComponent];
      expect(
        [0, 0.5, 1].some(fraction => Math.abs(retainedFraction - fraction) <= relativeTolerance)
      ).toBe(true);
    }
  );
});

it('publishes a complete empty result without requiring likelihood or posterior rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const priors = new Float32Array([1, 0, 0]);
  const likelihoods = new Float32Array(0);
  await withBayesianChange(device, 0, priors, likelihoods, undefined, async ({evaluate}) => {
    expectOracle(await evaluate(), computeBayesianChangeOracle(priors, likelihoods, 0));
  });
});

it('destroys caller buffers when fixture compilation fails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allocate = device.createBuffer.bind(device);
  const allocated: Buffer[] = [];
  const allocationSpy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = allocate(props);
    allocated.push(buffer);
    return buffer;
  });
  const compilationSpy = vi
    .spyOn(GPUCommandGraph.prototype, 'compile')
    .mockImplementationOnce(() => {
      throw new Error('fixture compilation failed');
    });
  try {
    await expect(
      withBayesianChange(
        device,
        1,
        new Float32Array([1, 1, 1]),
        new Float32Array([1, 1, 1]),
        undefined,
        async () => {
          throw new Error('fixture unexpectedly compiled');
        }
      )
    ).rejects.toThrow('fixture compilation failed');
    expect(allocated).toHaveLength(7);
    expect(allocated.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    compilationSpy.mockRestore();
    allocationSpy.mockRestore();
    for (const buffer of allocated) {
      if (!buffer.destroyed) buffer.destroy();
    }
  }
});
