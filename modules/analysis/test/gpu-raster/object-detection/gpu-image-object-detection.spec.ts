// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  createObjectDetectionPlan,
  getObjectDetectionNodes,
  type GPUImageObjectDetectionProps
} from '../../../src/raster-analysis/object-detection/gpu-image-object-detection';
import {
  createObjectDetectionProjectorPointwise,
  interleaveObjectDetectionFeatureTaps
} from '../../../src/raster-analysis/object-detection/object-detection-backbone';
import {
  createDecoderCrossAttention,
  createObjectDetectionReferenceSine
} from '../../../src/raster-analysis/object-detection/object-detection-decoder';
import {
  ObjectDetectionGraph,
  type DetectionFloatView
} from '../../../src/raster-analysis/object-detection/object-detection-graph';
import {
  getGPUImageObjectDetectionParameterValues,
  getImageObjectDetectionWeightLayout,
  planImageObjectDetectionWeights,
  resolveImageObjectDetectionModel
} from '../../../src/raster-analysis/object-detection/object-detection-parameters';
import {publishObjectDetections} from '../../../src/raster-analysis/object-detection/object-detection-output';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  DEFORMABLE_FIXTURE,
  TEST_DETECTION_TOPOLOGY,
  deformableAttentionOnCPU,
  detectObjectsOnCPU,
  getTestDetectionImage,
  getTestDetectionWeights,
  selectDetectionsOnCPU
} from './object-detection-reference';

const MAXIMUM_SHARD_BYTES = 4096;

function createTestGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  let serial = 0;
  const importBuffer = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    owned.push(buffer);
    return {
      buffer,
      view: graph.createDataView(
        graph.importBuffer(
          {id: `detection-test-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
          buffer
        ),
        {format, length}
      )
    };
  };
  return {
    graph,
    inputFloat(values: ArrayLike<number>) {
      return importBuffer(
        createInputBuffer(device, Float32Array.from(values)),
        'float32',
        values.length
      );
    },
    inputUint(values: Uint32Array) {
      return importBuffer(createInputBuffer(device, values), 'uint32', values.length);
    },
    output<Format extends 'float32' | 'float32x4' | 'uint32'>(format: Format, length: number) {
      const wordCount = length * (format === 'float32x4' ? 4 : 1);
      const buffer = device.createBuffer({
        byteLength: wordCount * 4,
        usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
      });
      buffer.write(new Uint32Array(wordCount).fill(0x3f000000));
      return importBuffer(buffer, format, length);
    },
    destroy() {
      for (const buffer of owned) buffer.destroy();
    }
  };
}

function band(
  id: string,
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id, format: 'float32', storage: {kind: 'buffer', values}, validity};
}

function createDetectionOutputs(resources: ReturnType<typeof createTestGraph>, capacity: number) {
  const boxes = resources.output('float32x4', capacity);
  const scores = resources.output('float32', capacity);
  const classes = resources.output('uint32', capacity);
  const queries = resources.output('uint32', capacity);
  const count = resources.output('uint32', 1);
  const requiredCount = resources.output('uint32', 1);
  const overflow = resources.output('uint32', 1);
  const invalidCount = resources.output('uint32', 1);
  const complete = resources.output('uint32', 1);
  const output: GPUImageObjectDetectionProps['output'] = {
    boxes: boxes.view,
    scores: scores.view,
    classIds: classes.view,
    queryIds: queries.view,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      invalidCount: invalidCount.view,
      complete: complete.view
    }
  };
  return {
    boxes,
    scores,
    classes,
    queries,
    output,
    async readStatus() {
      const words = await Promise.all(
        [count, requiredCount, overflow, invalidCount, complete].map(word =>
          readUint32(word.buffer)
        )
      );
      return words.flat();
    }
  };
}

it('matches hand-indexed window taps, non-unit reference frequencies and negative C2f activations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = createTestGraph(device);
  const {graph} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const topology = TEST_DETECTION_TOPOLOGY;
    const {layout} = planImageObjectDetectionWeights('rf-stages', topology, 3, MAXIMUM_SHARD_BYTES);
    const weights = layout.bufferLengths.map(length => new Float32Array(length));
    const pointwiseNames = ['projector.cv1', 'projector.cv2'] as const;
    for (const name of pointwiseNames) {
      const {buffer, offset} = layout.tensors[`${name}.bn.bias`];
      weights[buffer].set([-1, 1], offset);
    }
    const commands = new ObjectDetectionGraph(
      graph,
      'rf-stages',
      layout,
      weights.map(shard => resources.inputFloat(shard).view)
    );
    const invalid = resources.output('uint32', 1);
    invalid.buffer.write(Uint32Array.of(0));
    const tapWords = Array.from({length: 4 * 5 * 4}, (_, word) => word);
    const taps = interleaveObjectDetectionFeatureTaps(
      commands,
      topology,
      [
        resources.inputFloat(tapWords).view,
        resources.inputFloat(tapWords.map(word => word + 1000)).view
      ],
      invalid.view
    );
    const sine = createObjectDetectionReferenceSine(
      commands,
      {...topology, queryCount: 1},
      resources.inputFloat([0.25, 0.5, 0.125, 0.75]).view
    );
    const observe = (name: string, source: DetectionFloatView) => {
      const destination = resources.output('float32', source.length);
      commands.dispatch(
        name,
        source.length,
        [
          ['source', source],
          ['destination', destination.view, 'read_write']
        ],
        'destination[destinationOffset + index] = source[sourceOffset + index];'
      );
      return destination.buffer;
    };
    const observedTaps = observe('observe-feature-taps', taps);
    const observedSine = observe('observe-reference-sine', sine);
    const activations = pointwiseNames.map(name => {
      const [inputWidth] = layout.tensors[`${name}.conv.weight`].shape;
      const values = createObjectDetectionProjectorPointwise(
        commands,
        name,
        resources.inputFloat(new Float32Array(inputWidth)).view,
        1,
        topology.hiddenWidth,
        invalid.view
      );
      return observe('observe-projector-silu', values);
    });
    graph.add({getCommandNodes: () => commands.nodes});
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);

    const features = await readFloat32(observedTaps);
    // Each window has a CLS row followed by four row-major patches.
    // (0,1) and (1,0) read token rows 2 and 3. (2,3) reads row 17 in the fourth window.
    expect([features[1 * 8 + 1], features[4 * 8 + 1], features[11 * 8 + 1]]).toEqual([9, 13, 69]);
    expect([features[1 * 8 + 5], features[11 * 8 + 5]]).toEqual([1009, 1069]);

    const positions = await readFloat32(observedSine);
    // Width eight gives each axis two pairs, with divisors 1 and sqrt(10000).
    expect(positions[1]).toBeCloseTo(-1, 6);
    expect(positions[2]).toBeCloseTo(Math.sin(Math.PI / 100), 6);
    expect(positions[4]).toBeCloseTo(1, 6);
    expect(positions[6]).toBeCloseTo(Math.sin(Math.PI / 200), 6);

    for (const activation of activations) {
      const values = await readFloat32(activation);
      expect(values[0]).toBeCloseTo(-1 / (1 + Math.E), 6);
      expect(values[1]).toBeCloseTo(1 / (1 + 1 / Math.E), 6);
      expect(values.slice(2)).toEqual(new Array(topology.hiddenWidth - 2).fill(0));
    }
    expect(await readUint32(invalid.buffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
});

it('matches a float64 complete model, clamps count and rewrites the status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = createTestGraph(device);
  const {graph} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const topology = TEST_DETECTION_TOPOLOGY;
    const classCount = 3;
    const grid: GPURasterMetadata = {
      width: topology.inputSize,
      height: topology.inputSize,
      affine: [2, 1, 10, 1, -2, 20],
      pixelInterpretation: 'point'
    };
    const {layout} = planImageObjectDetectionWeights(
      'rf-fixture',
      topology,
      classCount,
      MAXIMUM_SHARD_BYTES
    );
    const weights = getTestDetectionWeights(layout);
    const image = getTestDetectionImage();
    const {detections: oracle, invalidCount: oracleInvalidCount} = detectObjectsOnCPU({
      topology,
      classCount,
      layout,
      weights,
      image,
      affine: grid.affine,
      pixelInterpretation: grid.pixelInterpretation,
      threshold: 0.5
    });
    expect(oracle).toHaveLength(3);
    expect(oracleInvalidCount).toBe(0);
    const parameters = resources.inputFloat(getGPUImageObjectDetectionParameterValues(grid, 0.5));
    const validity = new Uint32Array(grid.width * grid.height).fill(1);
    const redMask = resources.inputUint(validity);
    const {boxes, scores, classes, queries, output, readStatus} = createDetectionOutputs(
      resources,
      2
    );
    const props: GPUImageObjectDetectionProps = {
      device,
      grid,
      classCount,
      parameters: parameters.view,
      image: [
        band('red', resources.inputFloat(image[0]).view, redMask.view),
        band('green', resources.inputFloat(image[1]).view),
        band('blue', resources.inputFloat(image[2]).view)
      ],
      weights: {
        buffers: weights.map(shard => resources.inputFloat(shard).view),
        maximumBufferBytes: MAXIMUM_SHARD_BYTES
      },
      output
    };
    const plan = createObjectDetectionPlan(props, topology);
    const nodes = getObjectDetectionNodes(graph, plan);
    expect(nodes.length).toBeLessThanOrEqual(plan.estimatedCommandNodeCount);
    graph.add({getCommandNodes: () => nodes});
    compiled = graph.compile();
    const selected = oracle.slice(0, 2);
    const checkRecovered = async () => {
      expect(await readStatus()).toEqual([2, 3, 1, 0, 0]);
      expect(await readUint32(classes.buffer)).toEqual(
        selected.map(detection => detection.classId)
      );
      expect(await readUint32(queries.buffer)).toEqual(
        selected.map(detection => detection.queryId)
      );
    };
    submitGraph(device, compiled, undefined);
    await checkRecovered();
    const actualScores = await readFloat32(scores.buffer);
    const actualBounds = await readFloat32(boxes.buffer);
    actualScores.forEach((actual, index) => expect(actual).toBeCloseTo(selected[index].score, 4));
    selected
      .flatMap(detection => detection.bounds)
      .forEach((expected, index) => expect(actualBounds[index]).toBeCloseTo(expected, 4));

    // A threshold-only edit leaves the old output bytes outside the new live prefix.
    parameters.buffer.write(getGPUImageObjectDetectionParameterValues(grid, 1));
    submitGraph(device, compiled, undefined);
    expect(await readStatus()).toEqual([0, 0, 0, 0, 1]);
    expect(await readFloat32(boxes.buffer)).toEqual(actualBounds);
    expect(await readFloat32(scores.buffer)).toEqual(actualScores);

    parameters.buffer.write(getGPUImageObjectDetectionParameterValues(grid, 0.5));
    validity[0] = 0;
    redMask.buffer.write(validity);
    submitGraph(device, compiled, undefined);
    expect(await readStatus()).toEqual([0, 0, 0, 0, 0]);

    validity[0] = 1;
    redMask.buffer.write(validity);
    submitGraph(device, compiled, undefined);
    await checkRecovered();
    expect(await readFloat32(boxes.buffer)).toEqual(actualBounds);
    expect(await readFloat32(scores.buffer)).toEqual(actualScores);

    parameters.buffer.write(Float32Array.of(NaN, ...grid.affine));
    submitGraph(device, compiled, undefined);
    expect(await readStatus()).toEqual([0, 0, 0, 0, 0]);

    parameters.buffer.write(getGPUImageObjectDetectionParameterValues(grid, 0.5));
    submitGraph(device, compiled, undefined);
    await checkRecovered();
    expect(await readFloat32(boxes.buffer)).toEqual(actualBounds);
    expect(await readFloat32(scores.buffer)).toEqual(actualScores);
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
}, 120_000);

it('matches the independent bilinear oracle with two heads, asymmetric weights and an off-grid tap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = createTestGraph(device);
  const {graph} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const topology = {...TEST_DETECTION_TOPOLOGY, inputSize: 4, hiddenWidth: 4, queryCount: 1};
    const {layout} = planImageObjectDetectionWeights(
      'rf-sampler',
      topology,
      3,
      MAXIMUM_SHARD_BYTES
    );
    const weights = layout.bufferLengths.map(length => new Float32Array(length));
    const prefix = 'transformer.decoder.layers.0.cross_attn';
    const write = (name: string, values: number[]) => {
      const {buffer, offset} = layout.tensors[`${prefix}.${name}`];
      weights[buffer].set(values, offset);
    };
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const {values, references, offsets, logits, expected} = DEFORMABLE_FIXTURE;
    write('value_proj.weight', identity);
    write('output_proj.weight', identity);
    write('sampling_offsets.bias', offsets.flat());
    write('attention_weights.bias', logits.flat());
    const commands = new ObjectDetectionGraph(
      graph,
      'rf-sampler',
      layout,
      weights.map(shard => resources.inputFloat(shard).view)
    );
    const invalid = resources.output('uint32', 1);
    invalid.buffer.write(Uint32Array.of(0));
    const sampled = createDecoderCrossAttention(
      commands,
      {topology},
      prefix,
      resources.inputFloat([0, 0, 0, 0]).view,
      resources.inputFloat(values.flat()).view,
      resources.inputFloat(references.flat()).view,
      invalid.view
    );
    const observed = resources.output('float32', 4);
    commands.dispatch(
      'read-sampler-result',
      4,
      [
        ['source', sampled],
        ['destination', observed.view, 'read_write']
      ],
      'destination[destinationOffset + index] = source[sourceOffset + index];'
    );
    graph.add({getCommandNodes: () => commands.nodes});
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const [reference] = deformableAttentionOnCPU(values, 2, references, offsets, logits, 2);
    const result = await readFloat32(observed.buffer);
    result.forEach((value, index) => {
      expect(value).toBeCloseTo(expected[index], 5);
      expect(value).toBeCloseTo(reference[index], 5);
    });
    expect(await readUint32(invalid.buffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
});

it('keeps saturated ties stable and rejects whole queries with nonfinite logits or centres', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = createTestGraph(device);
  const {graph} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const topology = {...TEST_DETECTION_TOPOLOGY, inputSize: 4, queryCount: 6};
    const classCount = 3;
    const {layout} = planImageObjectDetectionWeights(
      'rf-publish',
      topology,
      classCount,
      MAXIMUM_SHARD_BYTES
    );
    const grid: GPURasterMetadata = {
      width: 4,
      height: 4,
      affine: [2, 1, 10, 1, -2, 20],
      pixelInterpretation: 'point'
    };
    const parameters = resources.inputFloat(getGPUImageObjectDetectionParameterValues(grid, 0.5));
    const {boxes, scores, classes, queries, output, readStatus} = createDetectionOutputs(
      resources,
      4
    );
    const rawBoxes = [
      [0, 0.5, 0.5, 0.5],
      [0, 0.5, 0.5, 0.5],
      [0.5, 0.5, 0.2, 0.2],
      [NaN, 0.5, 0.2, 0.2],
      [2, 0.5, 0.2, 0.2],
      [0.5, 0.5, -0.1, 0.1]
    ];
    const logits = [
      [20, 20, 0],
      [21, 0, -1],
      [NaN, 2, 2],
      [0, 0, 0],
      [4, -1, -1],
      [-10, -10, -10]
    ];
    const {detections: oracle, invalidCount} = selectDetectionsOnCPU(
      rawBoxes,
      logits,
      4,
      grid.affine,
      grid.pixelInterpretation,
      0.5
    );
    expect(oracle.map(({queryId, classId, score}) => [queryId, classId, score])).toEqual([
      [0, 0, 1],
      [0, 1, 1],
      [1, 0, 1]
    ]);
    expect(invalidCount).toBe(3);
    const externalInvalid = resources.inputUint(Uint32Array.of(0));
    const commands = new ObjectDetectionGraph(graph, 'rf-publish', layout, []);
    publishObjectDetections(
      commands,
      {topology, classCount, pointPixels: true, parameters: parameters.view, output},
      resources.inputFloat(rawBoxes.flat()).view,
      resources.inputFloat(logits.flat()).view,
      externalInvalid.view
    );
    graph.add({getCommandNodes: () => commands.nodes});
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readStatus()).toEqual([3, 3, 0, 3, 0]);
    expect(await readUint32(classes.buffer)).toEqual([0, 1, 0, 0x3f000000]);
    expect(await readUint32(queries.buffer)).toEqual([0, 0, 1, 0x3f000000]);
    expect(await readFloat32(scores.buffer)).toEqual([1, 1, 1, 0.5]);
    expect(await readFloat32(boxes.buffer)).toEqual([
      ...oracle.flatMap(detection => detection.bounds),
      0.5,
      0.5,
      0.5,
      0.5
    ]);
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
});

it('clips only the stock top 300 and leaves lower ranks outside the selection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = createTestGraph(device);
  const {graph} = resources;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const topology = resolveImageObjectDetectionModel('rf-top300', 'nano');
    const classCount = 2;
    const grid: GPURasterMetadata = {
      width: 384,
      height: 384,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    };
    const parameters = resources.inputFloat(getGPUImageObjectDetectionParameterValues(grid, 0.4));
    const {classes, queries, output, readStatus} = createDetectionOutputs(resources, 300);
    const rawBoxes = Array.from({length: 300}, () => [0.5, 0.5, 0.125, 0.125]);
    const logits = Array.from({length: 300}, () => [0, 0]);
    const boxInput = resources.inputFloat(rawBoxes.flat());
    const runOracle = () => selectDetectionsOnCPU(rawBoxes, logits, 384, grid.affine, 'area', 0.4);
    const commands = new ObjectDetectionGraph(
      graph,
      'rf-top300',
      getImageObjectDetectionWeightLayout({classCount}),
      []
    );
    publishObjectDetections(
      commands,
      {topology, classCount, pointPixels: false, parameters: parameters.view, output},
      boxInput.view,
      resources.inputFloat(logits.flat()).view,
      resources.inputUint(Uint32Array.of(0)).view
    );
    graph.add({getCommandNodes: () => commands.nodes});
    compiled = graph.compile();

    const check = async (count: number) => {
      const {detections} = runOracle();
      expect(await readStatus()).toEqual([count, count, 0, 0, 1]);
      expect(await readUint32(classes.buffer, count)).toEqual(
        detections.map(result => result.classId)
      );
      expect(await readUint32(queries.buffer, count)).toEqual(
        detections.map(result => result.queryId)
      );
      expect(detections[count - 1]).toMatchObject({queryId: 149, classId: 1});
    };
    submitGraph(device, compiled, undefined);
    await check(300);

    rawBoxes[0][0] = 2;
    boxInput.buffer.write(Float32Array.of(2));
    submitGraph(device, compiled, undefined);
    await check(298);
  } finally {
    compiled?.destroy();
    resources.destroy();
  }
});
