// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterSuperpixels,
  type GPURasterSuperpixelsProps
} from '../../../src/raster-analysis/superpixels/gpu-raster-superpixels';
import {
  getGPURasterSuperpixelsParameterValues,
  GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH
} from '../../../src/raster-analysis/superpixels/superpixels-parameters';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  enumerateRefinement,
  makeConnectivityBudgetScene,
  makeLastClassRefinementScene,
  makeMulticellRefinementScene,
  makeSeparatedRefinementScene,
  makeSingleFaceRefinementScene,
  MISSING_CLASS,
  type RefinementScene
} from './superpixel-refinement-reference';
import {makeRefinementOutput} from './superpixel-refinement-test-utils';
import {makeGrid, makeOutput} from './superpixels-test-utils';

type SlicResult = {
  labels: number[];
  validity: number[];
  status: Record<keyof GPURasterSuperpixelsProps['output']['status'], number>;
};
type RunRefinement = (
  scene: RefinementScene,
  compactness?: number
) => Promise<{
  plain: SlicResult;
  refined: SlicResult;
  classes: ReturnType<typeof enumerateRefinement>;
}>;

async function withGraph(
  device: Device,
  scene: RefinementScene,
  maximumIterations: number,
  check: (run: RunRefinement) => Promise<void>,
  {
    maximumSlicIterations = 4,
    maximumConnectivityIterations = 8
  }: {
    maximumSlicIterations?: number;
    maximumConnectivityIterations?: number;
  } = {}
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const cellCount = scene.width * scene.height;
  const parameters = new GPUParameterBuffer(device, {
    id: 'refinement-test-parameters',
    format: 'float32',
    length: GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH
  });
  const buffers = new Map<GraphDataView, Buffer>();
  const packed = <Format extends 'uint32' | 'float32'>(format: Format, rows: number) => {
    const buffer = createOutputBuffer(device, rows);
    const view = importGraphBuffer(graph, `test-view-${buffers.size}`, buffer, format, rows);
    buffers.set(view, buffer);
    return view;
  };
  const uint32 = (rows: number) => packed('uint32', rows);
  try {
    const features = packed('float32', cellCount);
    const validity = uint32(cellCount);
    const seeds = uint32(cellCount);
    // Prefix the packed float32x2 view by two words so the shader must apply its binding offset.
    const weightBuffer = createOutputBuffer(device, cellCount * 2 + 2);
    const weightHandle = graph.importBuffer(
      {
        id: 'refinement-test-weights',
        byteLength: weightBuffer.byteLength,
        usage: weightBuffer.usage
      },
      weightBuffer
    );
    const weights = graph.createDataView(weightHandle, {
      format: 'float32x2',
      length: cellCount,
      byteOffset: 8
    });
    buffers.set(weights, weightBuffer);
    const shape: Omit<GPURasterSuperpixelsProps, 'output'> = {
      grid: makeGrid(scene.width, scene.height),
      seedSpacing: scene.seedSpacing,
      bands: [
        {id: 'feature', format: 'float32', storage: {kind: 'buffer', values: features}, validity}
      ],
      maximumIterations: maximumSlicIterations,
      maximumConnectivityIterations,
      parameters: parameters.importToGraph(graph)
    };
    const plain = makeOutput(uint32, cellCount);
    const classes = makeRefinementOutput(uint32, cellCount);
    const refined = {...makeOutput(uint32, cellCount), refinement: classes};
    graph.add(new GPURasterSuperpixels({...shape, id: 'plain', output: plain}));
    graph.add(
      new GPURasterSuperpixels({
        ...shape,
        id: 'refined',
        output: refined,
        refinement: {seeds, weights, classCount: scene.classCount, maximumIterations}
      })
    );
    const compiled = graph.compile();
    try {
      const read = (view: GraphDataView<'uint32'>) => readUint32(buffers.get(view)!, view.length);
      const readStatus = async <Status extends Record<string, GraphDataView<'uint32'>>>(
        status: Status
      ) =>
        Object.fromEntries(
          await Promise.all(
            Object.entries(status).map(
              async ([name, view]) => [name, (await read(view))[0]] as const
            )
          )
        ) as Record<keyof Status, number>;
      const readSlic = async (output: typeof plain): Promise<SlicResult> => ({
        labels: await read(output.labels),
        validity: await read(output.validity),
        status: await readStatus(output.status)
      });
      await check(async (frame, compactness = 1) => {
        buffers.get(features)!.write(frame.features);
        buffers.get(validity)!.write(frame.validity);
        buffers.get(seeds)!.write(frame.seeds);
        weightBuffer.write(frame.weights, 8);
        if (Number.isNaN(compactness)) {
          const raw = new Float32Array(GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH);
          raw[0] = compactness;
          parameters.write(raw);
        } else {
          parameters.write(getGPURasterSuperpixelsParameterValues({compactness}));
        }
        submitGraph(device, compiled);
        return {
          plain: await readSlic(plain),
          refined: await readSlic(refined),
          classes: {
            classLabels: await read(classes.classLabels),
            validity: await read(classes.validity),
            diagnostics: await read(classes.diagnostics),
            status: await readStatus(classes.status)
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

function expectSource(result: Awaited<ReturnType<RunRefinement>>, scene: RefinementScene): void {
  expect(result.refined).toEqual(result.plain);
  expect(result.refined.labels).toEqual(scene.sourceLabels);
  expect(result.refined.validity).toEqual(Array.from(scene.validity));
}

it('refines the enumerated masked graph, then replays changed affinities, marks and invalid inputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeSeparatedRefinementScene();
  await withGraph(device, scene, 8, async run => {
    for (const frame of [
      scene,
      makeSeparatedRefinementScene('resolved'),
      makeSeparatedRefinementScene('disabled'),
      makeSeparatedRefinementScene('invalid'),
      scene
    ]) {
      const result = await run(frame);
      expectSource(result, frame);
      expect(result.classes).toEqual(enumerateRefinement(frame, 8));
    }
    const unusable = await run(scene, NaN);
    expect(unusable.refined).toEqual(unusable.plain);
    expect(unusable.classes).toEqual({
      classLabels: Array(16).fill(MISSING_CLASS),
      validity: Array(16).fill(0),
      diagnostics: Array(16).fill(0),
      status: {
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        complete: 0,
        unresolvedCount: 0,
        invalidCount: 0
      }
    });
    expect((await run(scene)).classes).toEqual(enumerateRefinement(scene, 8));
  });
});

it('publishes seed-only and one-hop results on budget exhaustion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeSeparatedRefinementScene();
  for (const budget of [0, 1]) {
    await withGraph(device, scene, budget, async run => {
      const result = await run(scene);
      expectSource(result, scene);
      expect(result.classes).toEqual(enumerateRefinement(scene, budget));
      expect(result.classes.status.iterationLimitReached).toBe(1);
    });
  }
});

it('commits a class 7 offer at score word 127 in the second score workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeLastClassRefinementScene();
  await withGraph(device, scene, 1, async run => {
    const result = await run(scene);
    expectSource(result, scene);
    expect(result.classes).toEqual(enumerateRefinement(scene, 1));
    expect(result.classes.classLabels[14]).toBe(7);
    expect(result.classes.classLabels[15]).toBe(7);
    expect(result.classes.validity[15]).toBe(1);
    expect(result.classes.status.iterationLimitReached).toBe(1);
  });
});

it('blocks a reachable class across rejected NaN and negative affinities and rearms on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positive = makeSingleFaceRefinementScene(1);
  await withGraph(device, positive, 4, async run => {
    for (const weight of [NaN, -1]) {
      const rejected = makeSingleFaceRefinementScene(weight);
      const result = await run(rejected);
      expectSource(result, rejected);
      expect(result.classes).toEqual(enumerateRefinement(rejected, 4));
      expect(result.classes.classLabels).toEqual([0, MISSING_CLASS]);
      expect(result.classes.status.unresolvedCount).toBe(1);
      expect(result.classes.status.invalidCount).toBe(1);
    }
    const result = await run(positive);
    expect(result.classes).toEqual(enumerateRefinement(positive, 4));
    expect(result.classes.classLabels).toEqual([0, 0]);
    expect(result.classes.status.complete).toBe(1);
  });
});

it('uses the largest shared-face affinity and clamps a whole region seeded off its root', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeMulticellRefinementScene();
  await withGraph(device, scene, 4, async run => {
    for (const frame of [scene, makeMulticellRefinementScene(true), scene]) {
      const result = await run(frame);
      expectSource(result, frame);
      expect(result.classes).toEqual(enumerateRefinement(frame, 4));
    }
  });
  await withGraph(
    device,
    scene,
    4,
    async run => {
      const result = await run(scene);
      expectSource(result, scene);
      expect(result.refined.status.complete).toBe(0);
      expect(result.classes).toEqual(enumerateRefinement(scene, 4, false));
      expect(result.classes.status.converged).toBe(1);
    },
    {maximumSlicIterations: 1}
  );
});

it('preserves classes on provisional component roots and reports a conflict after the roots join', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const partial = makeConnectivityBudgetScene(false);
  await withGraph(
    device,
    partial,
    4,
    async run => {
      const result = await run(partial);
      expectSource(result, partial);
      expect(result.refined.labels).toEqual([0, MISSING_CLASS, 2, 0, 0, 2]);
      expect(result.refined.status.iterationLimitReached).toBe(1);
      expect(result.refined.status.complete).toBe(0);
      expect(result.classes).toEqual(enumerateRefinement(partial, 4, false));
      expect(result.classes.classLabels).toEqual([0, MISSING_CLASS, 1, 0, 0, 1]);
      expect(result.classes.status.converged).toBe(1);
      expect(result.classes.status.complete).toBe(0);
    },
    {maximumConnectivityIterations: 1}
  );

  const joined = makeConnectivityBudgetScene(true);
  await withGraph(device, joined, 4, async run => {
    const result = await run(joined);
    expectSource(result, joined);
    expect(result.refined.status.complete).toBe(1);
    expect(result.classes).toEqual(enumerateRefinement(joined, 4));
    expect(result.classes.diagnostics).toEqual([4, 0, 4, 4, 4, 4]);
    expect(result.classes.status.unresolvedCount).toBe(1);
  });
});
