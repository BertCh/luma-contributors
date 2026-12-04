// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUVolumeSplatFit,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH
} from '../../../src/splat-analysis/volume-fit/index';
import {
  GPUVolumeSplatFitSequence,
  GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES,
  type GPUVolumeSplatFitSequenceFrame,
  type GPUVolumeSplatFitSequenceProps
} from '../../../src/splat-analysis/volume-fit/sequence/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {measureFrameError, sampleAnalyticVolume} from './volume-splat-fit-sequence-reference';
import {makeSequenceOutput, type VolumeFitTestFormat} from './volume-splat-fit-sequence-test-utils';

const IDENTIFIER = 'volume-sequence-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends VolumeFitTestFormat>(format: Format, length: number) =>
    createTransientView(graph, `volume-sequence-view-${viewCount++}`, format, length);
  const frame = (): GPUVolumeSplatFitSequenceFrame => ({
    volume: {values: view('float32', 5), validity: view('uint32', 5)},
    output: makeSequenceOutput(view, 2, 2)
  });
  const props = (
    frames: readonly GPUVolumeSplatFitSequenceFrame[]
  ): GPUVolumeSplatFitSequenceProps => ({
    id: IDENTIFIER,
    search: 'exhaustive',
    dimensions: [5, 1, 1],
    parameters: view('float32', GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH),
    splatCount: 2,
    batchSize: 5,
    maximumIterations: 2,
    frames
  });
  return {device, graph, view, frame, props};
}

it('refuses malformed, empty, excessive and over-budget sequences with named limits', () => {
  const {device, frame, props} = makeFixture();
  try {
    expect(
      () => new GPUVolumeSplatFitSequence(props({} as GPUVolumeSplatFitSequenceFrame[]))
    ).toThrow(/^volume-sequence-test frames must be an array of frame descriptors/);
    expect(() => new GPUVolumeSplatFitSequence(props([]))).toThrow(
      /^volume-sequence-test frames\.length must be an integer in \[1, 32\]/
    );
    expect(
      () =>
        new GPUVolumeSplatFitSequence(
          props(
            new Array<GPUVolumeSplatFitSequenceFrame>(
              GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES + 1
            )
          )
        )
    ).toThrow(/^volume-sequence-test frames\.length must be an integer in \[1, 32\]/);
    expect(
      () => new GPUVolumeSplatFitSequence(props(new Array<GPUVolumeSplatFitSequenceFrame>(1)))
    ).toThrow(/^volume-sequence-test-frame-0 frames entry must be a frame descriptor/);
    expect(
      () =>
        new GPUVolumeSplatFitSequence({
          ...props(Array.from({length: GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES}, frame)),
          maximumIterations: 128
        })
    ).toThrow(/^volume-sequence-test estimated command node count must be at most 32768/);
  } finally {
    device.destroy();
  }
});

it('validates every frame and whole-frame metric port before declaring graph resources', () => {
  const {device, frame, props, view} = makeFixture();
  try {
    const first = frame();
    const second = frame();
    const originalError = second.output.frameError;
    expect(
      () =>
        new GPUVolumeSplatFitSequence({
          ...props([first]),
          dimensions: [] as unknown as GPUVolumeSplatFitSequenceProps['dimensions']
        })
    ).toThrow(/^volume-sequence-test dimensions must have 3 axes/);
    second.volume.values = view('float32', 4);
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test-frame-1 volume\.values must have 5 rows/
    );
    second.volume.values = view('float32', 5);
    second.output.frameError = undefined as unknown as typeof originalError;
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test-frame-1 output\.frameError must be an object/
    );
    second.output.frameError = {
      ...originalError,
      maximumAbsoluteError: view(
        'uint32',
        1
      ) as unknown as typeof originalError.maximumAbsoluteError
    };
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test-frame-1 output\.frameError\.maximumAbsoluteError must be packed, uint32-aligned float32/
    );
    second.output.frameError = {...originalError, validCount: view('uint32', 2)};
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test-frame-1 output\.frameError\.validCount must have 1 rows/
    );
  } finally {
    device.destroy();
  }
});

it('refuses output overlaps across frames and read/write binding conflicts in a frame', () => {
  const {device, graph, frame, props, view} = makeFixture();
  try {
    const first = frame();
    const second = frame();
    const originalError = second.output.frameError;
    second.output.frameError = {
      ...originalError,
      rootMeanSquaredError: first.output.frameError.rootMeanSquaredError
    };
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test frames\[0\]\.output\.frameError\.rootMeanSquaredError .*frames\[1\]\.output\.frameError\.rootMeanSquaredError .*must not overlap/
    );
    second.output.frameError = originalError;

    const sharedBuffer = view('float32', 2).buffer;
    second.output.densityScale = graph.createDataView(sharedBuffer, {format: 'float32', length: 1});
    second.output.frameError.maximumAbsoluteError = graph.createDataView(sharedBuffer, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test-frame-1 output\.frameError\.maximumAbsoluteError must not share a buffer with read-only output\.densityScale/
    );

    second.output.frameError.maximumAbsoluteError = view('float32', 1);
    const inputAndOutput = view('float32', 5);
    first.volume.values = inputAndOutput;
    second.output.frameError.maximumAbsoluteError = graph.createDataView(inputAndOutput.buffer, {
      format: 'float32',
      length: 1
    });
    expect(() => new GPUVolumeSplatFitSequence(props([first, second]))).toThrow(
      /^volume-sequence-test outputs must not share buffers with inputs: frames\[1\]\.output\.frameError\.maximumAbsoluteError conflicts with frames\[0\]\.volume\.values/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots frame descriptors and binds GPU-only slot retention within its node budget', () => {
  const {device, graph, frame, props, view} = makeFixture();
  try {
    const frames = [frame(), frame()];
    const originalValues = frames[1].volume.values;
    const originalError = frames[1].output.frameError.maximumAbsoluteError;
    const options = props(frames);
    const dimensions: [number, number, number] = [5, 1, 1];
    options.dimensions = dimensions;
    const sequence = new GPUVolumeSplatFitSequence(options);
    dimensions[0] = 7;
    options.maximumIterations = 0;
    frames[1].output.frameError.maximumAbsoluteError = view('float32', 1);
    frames[1].volume.values = view('float32', 7);
    frames.reverse();
    frames.push(frame());

    recordWGSLKernelNodes(graph);
    const nodes = sequence.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(sequence.estimatedCommandNodeCount);
    const getRecord = (suffix: string) => getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-${suffix}`);
    const cold = getRecord('frame-0-initialize-splats');
    const warm = getRecord('frame-1-initialize-splats');
    const retained = getRecord('frame-0-retain-accepted-fit');
    const reset = getRecord('reset-accepted-fit');
    expect(cold?.bindings).toHaveLength(7);
    expect(warm?.bindings).toHaveLength(8);
    expect(warm?.constants['COLUMNS']).toBe(5);
    expect(warm?.body).toContain('1u + index * WEIGHTS_PER_SPLAT');
    expect(retained?.body).toContain('if (fitValidity[fitValidityOffset] == 0u) { return; }');
    expect(retained?.bindings[2].view).toBe(warm?.bindings[6].view);
    expect(reset?.bindings[0].view).toBe(retained?.bindings[2].view);
    expect(nodes[0].id).toBe(`${IDENTIFIER}-reset-accepted-fit`);
    expect(getRecord('frame-1-retain-accepted-fit')).toBeUndefined();
    expect(getRecord('frame-2-initialize-splats')).toBeUndefined();
    expect(getRecord('frame-1-classify-density')?.bindings[0].view).toBe(originalValues);
    expect(getRecord('frame-1-publish-frame-error')?.bindings[2].view).toBe(originalError);
    expect(getRecord('frame-1-round-1-sample-and-evaluate')?.indirect).toBe(true);
    for (const kernel of [
      warm,
      retained,
      getRecord('frame-1-weight-tile-errors'),
      getRecord('frame-1-publish-frame-error')
    ]) {
      expect(kernel).toBeDefined();
      if (kernel) {
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    }
  } finally {
    device.destroy();
  }
});

it('takes one shared spatial context snapshot before reading two frame descriptors', () => {
  const {device, frame, props} = makeFixture();
  try {
    let datumReads = 0;
    const first = frame();
    const second = frame();
    const sequence = new GPUVolumeSplatFitSequence({
      ...props([
        {
          get volume() {
            expect(datumReads).toBe(1);
            return first.volume;
          },
          output: first.output
        },
        second
      ]),
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        get datum() {
          datumReads++;
          return `local-datum-${datumReads}`;
        }
      }
    });
    expect(datumReads).toBe(1);
    expect(sequence.spatialContext.datum).toBe('local-datum-1');
  } finally {
    device.destroy();
  }
});

it('preserves standalone shader bodies, ordered bindings and overrides from the NX fit', () => {
  const {device, graph, frame, props} = makeFixture();
  try {
    const {
      frames: [first],
      ...settings
    } = props([frame()]);
    const fit = new GPUVolumeSplatFit({...settings, ...first});
    recordWGSLKernelNodes(graph);
    fit.getCommandNodes(graph);

    // Bodies come from the pre-sequence Git blobs at 35e197a2f, after substituting the
    // initialization phase, bounds and 5-by-1-by-1 fixture shape where used in the templates.
    const expected = [
      {
        name: 'initialize-splats',
        body: 'c1151237bdc65826dd2ae569dd1e54759493ab49c3fb309ee60238d760d89afb',
        bindings: `settings:f32:read runState:u32:read density:f32:read peak:f32:read
          eligiblePrefix:u32:read importancePrefix:u32:read weights:f32:read_write`,
        constants: {COLUMNS: 5, ROWS: 1, VOXEL_COUNT: 5, INITIAL_AMPLITUDE_SCALE: 0.5},
        invocationCount: 2,
        indirect: false
      },
      {
        name: 'round-0-differentiate',
        body: '35293594596e5223eb16d20dbc447f3d2a8dd08a5616087033130d32b5719b41',
        bindings: `eligiblePrefix:u32:read weights:f32:read batchRows:u32:read
          batchResiduals:f32:read terms:f32:read_write`,
        constants: {COLUMNS: 5, ROWS: 1, SPLAT_COUNT: 2, VOXEL_COUNT: 5, BATCH_COUNT: 5},
        invocationCount: 10,
        indirect: true
      },
      {
        name: 'round-0-sums-tiles',
        body: '9957cb49e94c400da411991d5f53fc13d2d424328785d61c248725bf19ac92c1',
        bindings: 'terms:f32:read sums:f32:read_write',
        constants: {BATCH_COUNT: 5},
        invocationCount: 15,
        indirect: true
      },
      {
        name: 'round-0-adam-update',
        body: 'ccd31d456e505e556c5783e4d3b09696989f224a7721ead9e672753eecf727b0',
        bindings: `gradients:f32:read weights:f32:read_write firstMoment:f32:read_write
          secondMoment:f32:read_write parameters:f32:read iterations:u32:read`,
        constants: {},
        invocationCount: 14,
        indirect: true
      },
      {
        name: 'round-0-project',
        body: '14b4e34f32a6820341bb3d5ed30ccab190521d267975e3c6cf69f6b4a17cf06d',
        bindings: 'weights:f32:read_write',
        constants: {},
        invocationCount: 14,
        indirect: true
      },
      {
        name: 'publish-splats',
        body: 'fc9dfa0cddbf74b5c18e8c11c1a3cb571e333a730987969e361877a3c4188afb',
        bindings: `settings:f32:read weights:f32:read fitValidity:u32:read positions:f32:read_write
          scales:f32:read_write rotations:f32:read_write opacities:f32:read_write`,
        constants: {},
        invocationCount: 2,
        indirect: false
      },
      {
        name: 'measure-voxel-error',
        body: '4fa726df9181859959576e728e7d5e46278bf861495e72ee2383021a73187df5',
        bindings: `settings:f32:read fitValidity:u32:read peak:f32:read density:f32:read
          positions:f32:read scales:f32:read opacities:f32:read encodedErrors:u32:read_write`,
        constants: {COLUMNS: 5, ROWS: 1, SPLAT_COUNT: 2},
        invocationCount: 5,
        indirect: false
      },
      {
        name: 'publish-tile-error',
        body: '469335452465f52786732a468bf936465c2a619fe3848082204e8e15b6962eda',
        bindings: `encodedErrors:u32:read peak:f32:read maximumError:f32:read_write
          rootMeanSquaredError:f32:read_write peakSignalToNoiseRatio:f32:read_write
          validCount:u32:read_write precisionLimited:u32:read_write`,
        constants: {COLUMNS: 5, ROWS: 1, LAYERS: 1, TILE_COLUMNS: 2, TILE_ROWS: 1},
        invocationCount: 2,
        indirect: false
      }
    ];
    for (const {name, body, bindings, constants, invocationCount, indirect} of expected) {
      const kernel = getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-${name}`);
      if (!kernel) throw new Error(`Missing standalone kernel ${name}`);
      expect(createHash('sha256').update(kernel.body).digest('hex'), name).toBe(body);
      expect(
        kernel.bindings.map(binding => `${binding.name}:${binding.type}:${binding.access}`),
        name
      ).toEqual(bindings.split(/\s+/));
      expect(kernel.constants, name).toEqual({
        ...constants,
        INVOCATION_COUNT: invocationCount,
        WGSL_KERNEL_DISPATCH_X: 1,
        WGSL_KERNEL_DISPATCH_Y: 1
      });
      expect(kernel.indirect, name).toBe(indirect);
    }
  } finally {
    device.destroy();
  }
});

it('checks graph membership of the final frame before recording the first one', () => {
  const {device, graph, frame, props} = makeFixture();
  const foreign = makeFixture();
  try {
    const first = frame();
    const second = frame();
    second.output.frameError.validCount = foreign.view('uint32', 1);
    const sequence = new GPUVolumeSplatFitSequence(props([first, second]));
    recordWGSLKernelNodes(graph);
    expect(() => sequence.getCommandNodes(graph)).toThrow(
      /^volume-sequence-test-frame-1 views must belong to the target graph/
    );
    expect(getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-reset-accepted-fit`)).toBeUndefined();
  } finally {
    device.destroy();
    foreign.device.destroy();
  }
});

it('checks the direct CPU error against unequal tile populations and analytic translation', () => {
  const dimensions = [5, 1, 1] as const;
  const weighted = measureFrameError(
    {
      dimensions,
      values: new Float32Array([0, 3, 0, 4, 12]),
      validity: new Uint32Array([1, 1, 0, 0, 1])
    },
    []
  );
  expect(weighted.validCount).toBe(3);
  expect(weighted.maximumAbsoluteError).toBe(12);
  expect(weighted.rootMeanSquaredError).toBe(Math.sqrt(51));
  expect(weighted.peakSignalToNoiseRatio).toBeCloseTo(20 * Math.log10(12 / Math.sqrt(51)), 12);

  const first = {centre: [1.5, 0.5, 0.5], sigma: [1, 1, 1], amplitude: 2} as const;
  const translated = {...first, centre: [2.5, 0.5, 0.5]} as const;
  const values = sampleAnalyticVolume(dimensions, [translated], [0, 0, 0], 1);
  expect(values[2]).toBe(2);
  expect(values[1]).toBe(Math.fround(2 * Math.exp(-0.5)));
  expect(measureFrameError({dimensions, values}, [translated]).rootMeanSquaredError).toBeLessThan(
    1e-7
  );
  expect(measureFrameError({dimensions, values}, [first]).rootMeanSquaredError).toBeGreaterThan(
    0.5
  );
  expect(measureFrameError({dimensions, values: new Float32Array(5).fill(NaN)}, [first])).toEqual({
    maximumAbsoluteError: NaN,
    rootMeanSquaredError: NaN,
    peakSignalToNoiseRatio: NaN,
    validCount: 0
  });
});
