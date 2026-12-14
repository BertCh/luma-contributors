// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUSplatTrainingStep,
  getGPUSplatTrainingStepWeightValues,
  type GPUSplatTrainingStepProps
} from '../../../src/splat-analysis/training/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  decodeReferenceSplats,
  differenceOptimizerWeights,
  differencePhysicalSplats,
  getOrderedPixelScene,
  renderTrainingReference
} from './splat-training-reference';

function makeDeclarationFixture(width = 9, height = 2, splatCount = 3, maximumTileSplats = 3) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let next = 0;
  function view<Format extends 'float32' | 'float32x3' | 'uint32'>(format: Format, length: number) {
    return createTransientView(graph, `fixture-${next++}`, format, length);
  }
  const weightCount = 9 * splatCount;
  const props: GPUSplatTrainingStepProps = {
    search: 'exhaustive',
    width,
    height,
    depths: view('float32', splatCount),
    targetColors: view('float32x3', width * height),
    maximumTileSplats,
    maximumIterations: 2,
    optimizerParameters: view('float32', 6),
    output: {
      renderedColors: view('float32x3', width * height),
      loss: view('float32', 1),
      gradients: view('float32', weightCount),
      optimizerGradients: view('float32', weightCount),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        approximation: view('uint32', 1)
      },
      optimizer: {
        weights: view('float32', weightCount),
        firstMoment: view('float32', weightCount),
        secondMoment: view('float32', weightCount),
        lossHistory: view('float32', 3),
        status: {
          iterationCount: view('uint32', 1),
          converged: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          invalidCount: view('uint32', 1)
        }
      }
    }
  };
  return {device, graph, props, view};
}

it('checks the independent loss and derivatives against a two-layer pixel by hand', () => {
  const {image, splats} = getOrderedPixelScene();
  const rendered = renderTrainingReference(image, splats);
  expect(Array.from(rendered.colors)).toEqual([0.5, 0, 0.125]);
  expect(rendered.loss).toBeCloseTo(23 / 120, 13);
  const physical = differencePhysicalSplats(image, splats);
  expect(physical[1]).toBe(0);
  expect(physical[2]).toBeCloseTo(-1 / 24, 9);
  expect(physical[3]).toBeCloseTo(-1 / 6, 9);
  expect(physical[9]).toBeCloseTo(1 / 6, 9);
  expect(physical[12]).toBeCloseTo(5 / 12, 9);
  expect(Array.from(physical.slice(13))).toEqual([0, 0, 0, 0, 0]);

  const weights = splats.flatMap(splat => Array.from(getGPUSplatTrainingStepWeightValues(splat)));
  const optimizer = differenceOptimizerWeights(
    image,
    weights,
    splats.map(splat => splat.depth)
  );
  expect(optimizer[3]).toBeCloseTo(-1 / 32, 8);
  expect(optimizer[12]).toBeCloseTo(5 / 48, 8);
});

it('checks the sign and doubled off-diagonal covariance derivative by hand', () => {
  const image = {width: 1, height: 1, targetColors: [0, 0, 0]};
  const splats = [
    {color: [1, 0, 0], opacity: 0.5, mean: [-0.5, 1.5], covariance: [1, 0, 1], depth: 0}
  ] as const;
  const loss = Math.exp(-1) / 6;
  expect(renderTrainingReference(image, splats).loss).toBeCloseTo(loss, 13);
  const derivatives = differencePhysicalSplats(image, splats);
  expect(derivatives[4]).toBeCloseTo(loss, 9);
  expect(derivatives[5]).toBeCloseTo(-loss, 9);
  expect(derivatives[6]).toBeCloseTo(loss / 2, 9);
  expect(derivatives[7]).toBeCloseTo(-loss, 9);
  expect(derivatives[8]).toBeCloseTo(loss / 2, 9);
});

it('packs a correlated covariance and rejects invalid physical splats', () => {
  const splat = {
    color: [0.3, 0.2, 0.1],
    opacity: 0.25,
    mean: [4.5, 2.5],
    covariance: [4, -2, 2]
  } as const;
  const weights = getGPUSplatTrainingStepWeightValues(splat);
  expect(weights).toEqual(
    new Float32Array([0.3, 0.2, 0.1, -Math.log(3), 4.5, 2.5, Math.log(2), -1, 0])
  );
  const decoded = decodeReferenceSplats(weights, [0])[0];
  expect(decoded.covariance[0]).toBeCloseTo(4, 6);
  expect(decoded.covariance[1]).toBeCloseTo(-2, 6);
  expect(decoded.covariance[2]).toBeCloseTo(2, 6);
  expect(decoded.opacity).toBeCloseTo(splat.opacity, 6);
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, covariance: [1, 2, 1]})).toThrow(
    /^gpu-splat-training-step splat.covariance must be finite and positive definite/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, opacity: 0})).toThrow(
    /^gpu-splat-training-step splat.opacity must be in/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, color: [17, 0, 0]})).toThrow(
    /^gpu-splat-training-step splat.color\[0\].*\[-16, 16\]/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, opacity: 1e-30})).toThrow(
    /^gpu-splat-training-step splat.opacityLogit.*\[-32, 32\]/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, mean: [0, 16385]})).toThrow(
    /^gpu-splat-training-step splat.mean\[1\].*\[-16384, 16384\]/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, covariance: [0.001, 0, 1]})).toThrow(
    /^gpu-splat-training-step splat.logDiagonalX.*\[-3, 3\]/
  );
  expect(() => getGPUSplatTrainingStepWeightValues({...splat, covariance: [1, 17, 290]})).toThrow(
    /^gpu-splat-training-step splat.skew.*\[-16, 16\]/
  );
  for (const [field, tuple, count] of [
    ['color', [1, 0, 0, 0], 3],
    ['mean', [0.5], 2],
    ['covariance', [1, 0, 1, 0], 3]
  ] as const) {
    const malformed = {...splat, [field]: tuple} as unknown as Parameters<
      typeof getGPUSplatTrainingStepWeightValues
    >[0];
    expect(() => getGPUSplatTrainingStepWeightValues(malformed)).toThrow(
      new RegExp(`^gpu-splat-training-step splat\\.${field} must have exactly ${count} components`)
    );
  }
});

it('refuses unsupported shapes, layouts, status and buffer aliases at construction', () => {
  const {device, props, view} = makeDeclarationFixture();
  try {
    const {output} = props;
    const wrongStatus = {...output.status, overflow: view('uint32', 1)};
    const wrongAdamStatus = {...output.optimizer.status, complete: view('uint32', 1)};
    const cases: [Partial<GPUSplatTrainingStepProps>, RegExp][] = [
      [{search: 'indexed' as never}, /search must be 'exhaustive'/],
      [{width: 257}, /width must be an integer in \[1, 256\]/],
      [{height: 0}, /height must be an integer in \[1, 256\]/],
      [{depths: view('float32', 257)}, /depths\.length must be an integer in \[1, 256\]/],
      [{depths: view('float32', 0)}, /depths\.length must be an integer in \[1, 256\]/],
      [{depths: view('uint32', 3) as unknown as GraphDataView<'float32'>}, /depths .*float32/],
      [{maximumTileSplats: 65}, /maximumTileSplats must be an integer in \[1, 64\]/],
      [{maximumIterations: 0}, /maximumIterations must be an integer in \[1, 10000\]/],
      [{maximumIterations: 10001}, /maximumIterations must be an integer in \[1, 10000\]/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /does not support longitude-latitude coordinates/
      ],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'}},
        /units meters are not supported/
      ],
      [{targetColors: view('float32x3', 17)}, /targetColors must have 18 rows/],
      [{optimizerParameters: view('float32', 5)}, /optimizerParameters must have 6 rows/],
      [{output: undefined}, /output must be given/],
      [{output: {...output, optimizer: undefined as never}}, /output.optimizer must be given/],
      [{output: {...output, status: undefined as never}}, /output.status must be an object/],
      [{output: {...output, status: wrongStatus}}, /output.status.overflow has no writer/],
      [
        {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
        /output.status.complete must have 1 rows/
      ],
      [
        {output: {...output, optimizer: {...output.optimizer, status: undefined as never}}},
        /output.optimizer.status must be an object/
      ],
      [
        {output: {...output, optimizer: {...output.optimizer, status: wrongAdamStatus}}},
        /output.optimizer.status.complete has no writer/
      ],
      [
        {output: {...output, optimizer: {...output.optimizer, lossHistory: view('float32', 2)}}},
        /output.optimizer.lossHistory must have 3 rows/
      ],
      [
        {output: {...output, gradients: output.optimizerGradients}},
        /output.gradients.*output.optimizerGradients.*ranges must not overlap/
      ],
      [
        {output: {...output, renderedColors: props.targetColors}},
        /output\.renderedColors chunk 0 and targetColors chunk 0 logical byte ranges must not overlap/
      ]
    ];
    for (const [overrides, pattern] of cases) {
      expect(() => new GPUSplatTrainingStep({...props, ...overrides})).toThrow(
        new RegExp(`^gpu-splat-training-step ${pattern.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('accepts shared backing storage across dispatches and checks co-bound ranges and usages', () => {
  const {device, graph, props, view} = makeDeclarationFixture(1, 1, 1, 1);
  try {
    const backing = view('float32', 67).buffer;
    const depths = graph.createDataView(backing, {format: 'float32', length: 1});
    const loss = graph.createDataView(backing, {format: 'float32', length: 1, byteOffset: 256});
    const approximation = graph.createDataView(backing, {
      format: 'uint32',
      length: 1,
      byteOffset: 260
    });
    const output = {...props.output, loss, status: {...props.output.status, approximation}};
    const contribution = new GPUSplatTrainingStep({...props, depths, output});
    expect(contribution.getCommandNodes(graph).at(-1)?.id).toBe(
      'gpu-splat-training-step-project-weights'
    );

    expect(
      () =>
        new GPUSplatTrainingStep({
          ...props,
          depths,
          output: {
            ...output,
            status: {
              ...output.status,
              complete: approximation,
              approximation: props.output.status.approximation
            }
          }
        })
    ).toThrow(
      /^gpu-splat-training-step (?=.*output\.loss)(?=.*output\.status\.complete).*aligned binding byte ranges must not overlap/
    );

    const targetColors = graph.createDataView(backing, {format: 'float32x3', length: 1});
    const renderedColors = graph.createDataView(backing, {
      format: 'float32x3',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUSplatTrainingStep({
          ...props,
          targetColors,
          output: {...props.output, renderedColors}
        })
    ).toThrow(
      /^gpu-splat-training-step output\.renderedColors must not share a buffer with read-only targetColors in one dispatch/
    );
  } finally {
    device.destroy();
  }
});

it('rejects a tape above the device storage limit before declaring scratch', () => {
  const {device, graph, props} = makeDeclarationFixture(32, 32, 4, 4);
  const createScratch = vi.spyOn(graph, 'createTransientBuffer');
  try {
    Object.assign(device.limits, {maxStorageBufferBindingSize: 16 * 1024});
    const contribution = new GPUSplatTrainingStep(props);
    expect(() => contribution.getCommandNodes(graph)).toThrow(
      /^gpu-splat-training-step pixelTape needs 32768 bytes in one binding \(limit 16384\)/
    );
    expect(createScratch).not.toHaveBeenCalled();
  } finally {
    createScratch.mockRestore();
    device.destroy();
  }
});

it('snapshots nested ports and keeps the largest command plan within its bound', () => {
  const {device, graph, props, view} = makeDeclarationFixture(256, 256, 256, 64);
  try {
    const contribution = new GPUSplatTrainingStep(props);
    const complete = props.output.status.complete;
    const weights = props.output.optimizer.weights;
    props.width = 1;
    props.maximumTileSplats = 0;
    props.output.status.complete = view('uint32', 2);
    props.output.optimizer.weights = view('float32', 1);
    expect(contribution.output.status.complete).toBe(complete);
    expect(contribution.output.optimizer.weights).toBe(weights);
    const nodes = contribution.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contribution.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.constantsById.get('gpu-splat-training-step-forward')).toMatchObject({
      IMAGE_WIDTH: 256,
      TILE_CAPACITY: 64
    });
    expect(sources.get('gpu-splat-training-step-forward')).toContain(
      'transmittance *= 1.0 - alpha'
    );
    expect(sources.get('gpu-splat-training-step-reverse')).toContain('splat.color - suffixColor');
    expect(sources.get('gpu-splat-training-step-reverse')).not.toMatch(/\/\s*\(1\.0\s*-\s*alpha\)/);
    expect(sources.get('gpu-splat-training-step-tile-gradients')).toContain(
      'precisionX * precisionY'
    );
    expect(nodes.at(-2)?.id).toBe('gpu-splat-training-step-adam-update');
    expect(nodes.at(-1)?.id).toBe('gpu-splat-training-step-project-weights');
    expect(sources.get('gpu-splat-training-step-forward')).toContain('getColorAdditionError');
  } finally {
    device.destroy();
  }
});
