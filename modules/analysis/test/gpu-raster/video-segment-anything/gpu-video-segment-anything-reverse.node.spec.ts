// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {
  GPUGraphVectorFormat,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {planEfficientTAMFrame} from '../../../src/raster-analysis/video-segment-anything/efficienttam-frame';
import {getGPUVideoSegmentAnythingOutputSizes} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {getEfficientTAMCheckpointLayout} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {GPUVideoSegmentAnythingOperation} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything-operation';
import {
  GPUVideoSegmentAnything,
  type GPUVideoSegmentAnythingProps
} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {band, FIXTURE_CONFIGURATION, FIXTURE_GRID} from './efficienttam-fixture';
import {createFixtureFrameOperationProps} from './efficienttam-operation-fixture';
import {createReverseHistoryReference} from './efficienttam-reverse-reference';

it('indexes descending histories across evictions, refusals, restart and reset', () => {
  const history = createReverseHistoryReference<number>();
  expect(history.apply('track', 15, 15)).toBe(false);
  expect(history.apply('initialize', 16, 16)).toBe(true);
  expect(history.historyFor(15)).toEqual([16]);
  expect(history.apply('track', 14, 14)).toBe(false);
  for (let frame = 15; frame >= 1; frame--) expect(history.apply('track', frame, frame)).toBe(true);
  expect(history.historyFor(0)).toEqual([16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]);
  expect(history.apply('track', 0, 0)).toBe(true);
  expect(history.state).toEqual([2, 15, 16, 0]);
  expect(history.spatialSlots).toEqual([16, 3, 2, 1, 0, 5, 4]);
  expect(history.pointerSlots).toEqual([16, 0, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]);
  expect(history.apply('track', 0xffffffff, 100)).toBe(false);
  expect(history.apply('initialize', 22)).toBe(false);
  expect(history.state).toEqual([2, 15, 16, 0]);
  expect(history.apply('initialize', 22, 22)).toBe(true);
  expect(history.state).toEqual([2, 0, 0, 22]);
  expect(history.historyFor(21)).toEqual([22]);
  expect(history.spatialSlots).toEqual([22, 3, 2, 1, 0, 5, 4]);
  expect(history.apply('track', 21, 21)).toBe(true);
  expect(history.spatialSlots).toEqual([22, 21, 2, 1, 0, 5, 4]);
  expect(history.apply('reset', 21)).toBe(true);
  expect(history.state).toEqual([0, 0, 0, 0]);
  expect(history.historyFor(20)).toBeUndefined();
  expect(history.spatialSlots).toEqual([22, 21, 2, 1, 0, 5, 4]);

  expect(history.apply('initialize', 31, 31)).toBe(true);
  for (let frame = 30; frame >= 1; frame--) expect(history.apply('track', frame, frame)).toBe(true);
  expect(history.state).toEqual([2, 15, 0, 1]);
  expect(history.apply('track', 0, 0)).toBe(true);
  expect(history.state).toEqual([2, 15, 1, 0]);
  expect(history.spatialSlots).toEqual([31, 0, 5, 4, 3, 2, 1]);
});

it('validates direct reverse frame index and state bindings at construction', () => {
  const {device, graph, view} = createKernelAuditContext('reverse-frame-ports');
  try {
    const sizes = getGPUVideoSegmentAnythingOutputSizes(
      FIXTURE_GRID,
      FIXTURE_CONFIGURATION,
      'reverse'
    );
    const {groups} = getEfficientTAMCheckpointLayout(FIXTURE_CONFIGURATION);
    const imageBand = () => band(view('float32', sizes.maskLogits));
    const props: GPUVideoSegmentAnythingProps = {
      id: 'reverse-frame',
      device,
      stage: 'track',
      direction: 'reverse',
      frameIndex: view('uint32', 1),
      grid: FIXTURE_GRID,
      configuration: FIXTURE_CONFIGURATION,
      image: [imageBand(), imageBand(), imageBand()],
      weights: Object.fromEntries(
        Array.from(groups, ([name, length]) => [name, view('float32', length)])
      ),
      memory: view('float32', sizes.memory),
      memoryState: view('uint32', sizes.memoryState),
      output: {
        maskLogits: view('float32', sizes.maskLogits),
        lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
        iou: view('float32', 1),
        objectScoreLogit: view('float32', 1),
        status: {complete: view('uint32', 1)}
      }
    };
    expect(() => new GPUVideoSegmentAnything(props)).not.toThrow();
    const copyOnly = graph.createTransientBuffer({
      id: 'reverse-index-copy-only',
      byteLength: 4,
      usage: Buffer.COPY_SRC
    });
    const noStorage = graph.createDataView(copyOnly, {format: 'uint32', length: 1});
    const refusals: [Partial<GPUVideoSegmentAnythingProps>, string][] = [
      [{direction: 'backward' as never}, "direction must be 'forward' or 'reverse'"],
      [{direction: 'forward'}, 'frameIndex must be omitted for direction forward'],
      [{frameIndex: undefined}, 'frameIndex must be a packed uint32 view with 1 rows'],
      [
        {frameIndex: view('float32', 1) as unknown as GraphDataView<'uint32'>},
        'frameIndex must be packed, uint32-aligned uint32 GPU data'
      ],
      [{frameIndex: view('uint32', 2)}, 'frameIndex must have 1 rows'],
      [{frameIndex: noStorage}, 'frameIndex buffer must have STORAGE usage'],
      [
        {frameIndex: props.output.status.complete},
        'outputs must not share buffers with inputs: output.status.complete conflicts with frameIndex'
      ],
      [{memoryState: view('uint32', 3)}, 'memoryState must have 4 rows']
    ];
    for (const [override, message] of refusals) {
      expect(() => new GPUVideoSegmentAnything({...props, ...override})).toThrow(
        `reverse-frame ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('declares a reverse-only index input and uses the selected state shape for named reset', () => {
  const props = createFixtureFrameOperationProps('track');
  const reverse = {...props, direction: 'reverse' as const};
  expect(
    () => new GPUVideoSegmentAnythingOperation({...props, direction: 'left' as never})
  ).toThrow("named-track direction must be 'forward' or 'reverse'");
  expect(() => new GPUVideoSegmentAnythingOperation({...props, frameIndex: 'frame-index'})).toThrow(
    'named-track frameIndex must be omitted for direction forward'
  );
  for (const frameIndex of [undefined, '']) {
    expect(() => new GPUVideoSegmentAnythingOperation({...reverse, frameIndex})).toThrow(
      'named-track frameIndex must name a one-row uint32 graph input for direction reverse'
    );
  }
  expect(
    () => new GPUVideoSegmentAnythingOperation({...reverse, frameIndex: props.memoryState})
  ).toThrow(
    'named-track outputs.memoryState must name a graph value ("history-state") that no other port uses'
  );
  const track = new GPUVideoSegmentAnythingOperation({...reverse, frameIndex: 'frame-index'});
  expect(track.ports['frameIndex']).toBe('frame-index');
  expect(track.contract.values).toContainEqual({value: 'frame-index', access: 'read'});
  expect(track.contract.values).toContainEqual({
    value: 'history-state',
    access: 'read-write',
    shape: {length: 4}
  });
  const resetProps = {
    stage: 'reset',
    direction: 'reverse',
    memoryState: props.memoryState
  } as const;
  expect(
    () => new GPUVideoSegmentAnythingOperation({...resetProps, frameIndex: 'index' as never})
  ).toThrow('video-segment-anything-reset stage reset requires frameIndex to be omitted');
  const reset = new GPUVideoSegmentAnythingOperation(resetProps);
  expect(reset.contract.values).toEqual([
    {value: 'history-state', access: 'read-write', shape: {length: 4}}
  ]);
  expect(reset.contract.outputs).toBeUndefined();
  const forwardSizes = getGPUVideoSegmentAnythingOutputSizes(FIXTURE_GRID, FIXTURE_CONFIGURATION);
  const reverseSizes = getGPUVideoSegmentAnythingOutputSizes(
    FIXTURE_GRID,
    FIXTURE_CONFIGURATION,
    'reverse'
  );
  expect(forwardSizes.memoryState).toBe(3);
  expect(reverseSizes).toEqual({...forwardSizes, memoryState: 4});
  expect(() =>
    getGPUVideoSegmentAnythingOutputSizes(FIXTURE_GRID, undefined, 'left' as never)
  ).toThrow("video-segment-anything direction must be 'forward' or 'reverse'");

  const {device, graph, view} = createKernelAuditContext('reverse-reset');
  const unexpected = () => {
    throw new Error('Reset must resolve only memoryState');
  };
  const lower = (vector: GraphVectorView) =>
    reset.createNodes({
      graph,
      resolveVector: <Format extends GPUGraphVectorFormat>(port: string) => {
        expect(port).toBe('memoryState');
        return vector as GraphVectorView<Format>;
      },
      resolveScalar: unexpected,
      resolveTexture: unexpected,
      resolveTextureView: unexpected
    });
  try {
    const getState = (length: number) =>
      createVectorView(props.memoryState, 'uint32', [view('uint32', length)]);
    expect(() => lower(getState(3))).toThrow(
      'video-segment-anything-reset memoryState must have 4 rows'
    );
    const kernels = getGPUCommandNodeKernelSources([lower(getState(4))]);
    expect(kernels).toHaveLength(1);
    expect(kernels[0].source).toContain('fillTarget[fillTargetOffset + index] = 0u;');
  } finally {
    device.destroy();
  }
});

it('specializes reverse admission and index commit while retaining the same gather and physical writes', () => {
  const shape = {
    initialize: false,
    pointCount: 0,
    hasBox: false,
    hasMask: false,
    imageValidity: [false, false, false]
  };
  const forward = planEfficientTAMFrame(FIXTURE_CONFIGURATION, FIXTURE_GRID, shape);
  const reverse = planEfficientTAMFrame(FIXTURE_CONFIGURATION, FIXTURE_GRID, {
    ...shape,
    reverse: true
  });
  const getKernel = (program: typeof forward, name: string) => {
    const step = program.steps.find(
      candidate => candidate.kind === 'kernel' && candidate.name === name
    );
    if (step?.kind !== 'kernel') throw new Error(`Missing EfficientTAM kernel ${name}`);
    return step;
  };
  const admission = getKernel(reverse, 'mask-unused-history');
  expect(admission.reads['frameIndex'].length).toBe(1);
  expect(admission.body).toContain('minimumSteps <= 0xffffffffu - previousFrame');
  expect(admission.body).toContain(
    'previousFrame > currentFrame && previousFrame - currentFrame == 1u'
  );
  expect(getKernel(forward, 'mask-unused-history').reads['frameIndex']).toBeUndefined();
  for (const name of ['commit-memory', 'publish-grid-mask']) {
    expect(getKernel(reverse, name).body).toBe(getKernel(forward, name).body);
  }
  const advance = getKernel(reverse, 'advance-memory-state');
  expect(advance.body).toContain('if (complete[completeOffset] == 0u) { return; }');
  expect(advance.body).toContain('bankState[bankStateOffset + 3u] = frameIndex[frameIndexOffset];');
  expect(getKernel(forward, 'advance-memory-state').reads['frameIndex']).toBeUndefined();
  const restart = planEfficientTAMFrame(FIXTURE_CONFIGURATION, FIXTURE_GRID, {
    ...shape,
    initialize: true,
    hasMask: true,
    reverse: true
  });
  const restartState = getKernel(restart, 'advance-memory-state');
  expect(restartState.body).toContain('bankState[bankStateOffset] = 2u;');
  expect(restartState.body).toContain(
    'bankState[bankStateOffset + 3u] = frameIndex[frameIndexOffset];'
  );
});
