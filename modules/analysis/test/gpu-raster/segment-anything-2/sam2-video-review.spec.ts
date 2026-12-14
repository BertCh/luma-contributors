// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphVectorFormat
} from '@luma.gl/graph/api';
import {createFillNode} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import {GPUImageSegmentAnything2} from '../../../src/raster-analysis/segment-anything-2/gpu-image-segment-anything-2';
import {
  GPUImageSegmentAnything2Operation,
  type GPUImageSegmentAnything2OperationProps
} from '../../../src/raster-analysis/segment-anything-2/gpu-image-segment-anything-2-operation';
import {
  getSAMVideoSpatialPosition,
  rotateSAMVideoSpatialRows
} from '../../../src/raster-analysis/segment-anything-2/sam-video-position';
import {planSAM2Decoder} from '../../../src/raster-analysis/segment-anything-2/sam2-decoder';
import {findSAM2InvalidWords} from '../../../src/raster-analysis/segment-anything-2/sam2-kernels';
import {getSAM2OutputSizes} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {
  getSAM2CommandNodes,
  SAM2Program
} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {
  planSAM2ClickedMemoryLogits,
  planSAM2VideoCommit
} from '../../../src/raster-analysis/segment-anything-2/sam2-video-frame';
import {getSAM2VideoFrameParameterValues} from '../../../src/raster-analysis/segment-anything-2/sam2-video-parameters';
import {getSAM2WeightLayout} from '../../../src/raster-analysis/segment-anything-2/sam2-weights';
import {mobileSAMPort} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {planEfficientTAMMemoryEncoder} from '../../../src/raster-analysis/video-segment-anything/efficienttam-memory';
import {EFFICIENT_TAM_CONFIGURATION} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  getPromptedMaskFixtureWeights,
  packFixtureGroups,
  TEST_GRID,
  TEST_MODEL
} from './sam2-fixture';

function importView<Format extends 'float32' | 'uint32'>(
  graph: GPUCommandGraph,
  id: string,
  buffer: Buffer,
  format: Format
) {
  return graph.createDataView(
    graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
    {format, length: buffer.byteLength / 4}
  );
}

function getKernelView(node: GPUCommandNode, bindingName: string) {
  if (node.type !== 'compute') throw new Error(`Expected a compute node for ${bindingName}`);
  const binding = node.kernel?.bindings.findIndex(({name}) => name === bindingName);
  const resource = node.resources?.[binding ?? -1];
  if (!resource || !('buffer' in resource) || !(resource.buffer instanceof GraphDataView)) {
    throw new Error(`Missing ${bindingName} in ${node.id}`);
  }
  return resource.buffer;
}

it('shares the SAM video position convention across grid planes and leaves pointer rows intact', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const program = new SAM2Program();
    const side = 2;
    const width = 8;
    const sourceRow = [2, 1, 4, 0, 3, -1, 5, 0];
    const pointers = [7, -4, 1, 2, -3, 2, 8, 1, -5, 8, 2, 1, 4, -3, 1, 9];
    const source = [...Array.from({length: 8}, () => sourceRow).flat(), ...pointers];
    const rotated = rotateSAMVideoSpatialRows(
      program,
      'rotate-position-fixture',
      mobileSAMPort('source', source.length, 'float32'),
      side,
      width,
      8
    );
    const result = mobileSAMPort('result', source.length, 'float32');
    program.kernel(
      'observe-rotation',
      {rotated},
      {result},
      source.length,
      /* wgsl */ `
      result[resultOffset + index] = rotated[rotatedOffset + index];
    `
    );
    const positions = mobileSAMPort('positions', 2 * width, 'float32');
    program.kernel(
      'observe-spatial-position',
      {},
      {positions},
      positions.length,
      /* wgsl */ `
      positions[positionsOffset + index] = sinePosition(1u + index / 8u, index % 8u);
    `,
      {declarations: getSAMVideoSpatialPosition(side, width)}
    );
    const bindings = {
      source: harness.floats(source),
      result: harness.output('rotated', 'float32', source.length),
      positions: harness.output('positions', 'float32', positions.length)
    };
    const actual = await harness.run({
      getCommandNodes: graph =>
        getSAM2CommandNodes(graph, 'sam-video-position-fixture', device, program, bindings)
    });

    const rotate = (real: number, imaginary: number, angle: number) => [
      real * Math.cos(angle) - imaginary * Math.sin(angle),
      real * Math.sin(angle) + imaginary * Math.cos(angle)
    ];
    const plane = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1]
    ].flatMap(([column, row]) => [
      ...rotate(2, 1, column),
      ...rotate(4, 0, column / 100),
      ...rotate(3, -1, row),
      ...rotate(5, 0, row / 100)
    ]);
    expect(actual['rotated']).toHaveLength(source.length);
    for (const [index, value] of [...plane, ...plane].entries()) {
      expect(actual['rotated'][index]).toBeCloseTo(value, 5);
    }
    expect(actual['rotated'].slice(2 * plane.length)).toEqual(pointers);

    const first = (2 * Math.PI) / 2.000001;
    const second = 2 * first;
    const encodeAxis = (phase: number) => [
      Math.sin(phase),
      Math.cos(phase),
      Math.sin(phase / 100),
      Math.cos(phase / 100)
    ];
    const expectedPositions = [first, second, second, first].flatMap(encodeAxis);
    expect(actual['positions']).toHaveLength(expectedPositions.length);
    for (const [index, value] of expectedPositions.entries()) {
      expect(actual['positions'][index]).toBeCloseTo(value, 5);
    }
  } finally {
    harness.destroy();
  }
}, 120_000);

it('executes the public encode operation’s embedding kernel with a nonzero no-memory weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sizes = getSAM2OutputSizes(TEST_GRID, false);
  for (const embeddingMode of [undefined, 'video'] as const) {
    const graph = new GPUCommandGraph(device);
    const noMemory = createInputBuffer(
      device,
      Float32Array.from({length: 256}, () => 0.25)
    );
    const output = createOutputBuffer(device, sizes.embedding);
    try {
      const groups = getSAM2WeightLayout('encode').groupLengths;
      const props: Extract<GPUImageSegmentAnything2OperationProps, {stage: 'encode'}> = {
        id: 'operation-mode-test',
        device,
        stage: 'encode',
        embeddingMode,
        grid: TEST_GRID,
        weights: Object.fromEntries(Object.keys(groups).map(name => [name, `model-${name}`])),
        image: [{values: 'red-values'}, {values: 'green-values'}, {values: 'blue-values'}],
        output: {
          embedding: 'model-embedding',
          highResolutionFeatures: ['fine-features', 'middle-features'],
          status: {complete: 'feature-complete'}
        }
      };
      expect(
        () => new GPUImageSegmentAnything2Operation({...props, embeddingMode: 'raw' as never})
      ).toThrow("operation-mode-test embeddingMode must be 'image' or 'video'");
      const operation = new GPUImageSegmentAnything2Operation(props);
      let compiled: CompiledGPUCommandGraph | undefined;
      // Lower the actual operation, but execute just the embedding and its publication.
      // The preceding FPN levels are filled with exact constants to keep this fixture small.
      try {
        const views: Record<string, GraphDataView> = {
          ...Object.fromEntries(
            Object.entries(groups).map(([name, length]) => [
              `weights.${name}`,
              name === 'no_mem_embed'
                ? importView(graph, 'no-memory-vector', noMemory, 'float32')
                : createTransientView(graph, `weight-${name}`, 'float32', length)
            ])
          ),
          red: createTransientView(graph, 'red', 'float32', 6),
          green: createTransientView(graph, 'green', 'float32', 6),
          blue: createTransientView(graph, 'blue', 'float32', 6),
          embedding: importView(graph, 'embedding-output', output, 'float32'),
          fine: createTransientView(graph, 'fine', 'float32', sizes.highResolutionFeatures[0]),
          middle: createTransientView(graph, 'middle', 'float32', sizes.highResolutionFeatures[1]),
          featureComplete: createTransientView(graph, 'complete', 'uint32', 1)
        };
        // A later edit to the caller's descriptor must not change the captured route.
        props.embeddingMode = embeddingMode === 'video' ? 'image' : 'video';
        const contributor = operation.createContributor(
          <Format extends GPUGraphVectorFormat>(name: string) =>
            views[name] as GraphDataView<Format>
        );
        if (!(contributor instanceof GPUImageSegmentAnything2)) throw new Error('Expected encoder');
        const nodes = contributor.getCommandNodes(graph);
        const embedding = nodes.find(node => node.id.endsWith('-encode-initial-image-embedding'))!;
        const publish = nodes.find(node => node.id.endsWith('-publish-initial-image-embedding'))!;
        for (const [name, value] of [
          ['lateral', '1.0'],
          ['coarse', '0.0']
        ] as const) {
          graph.add(
            createFillNode(graph, {
              id: `fixture-${name}`,
              operation: 'sam2-embedding-fixture',
              view: getKernelView(embedding, name),
              type: 'f32',
              value
            })
          );
        }
        graph.add(
          createFillNode(graph, {
            id: 'fixture-certificate',
            operation: 'sam2-embedding-fixture',
            view: getKernelView(publish, 'complete'),
            type: 'u32',
            value: '1u'
          })
        );
        graph.add([embedding, publish]);
        compiled = graph.compile();
        submitGraph(device, compiled);
        expect(await readUint32(output, 4)).toEqual(
          Array(4).fill(embeddingMode === 'video' ? 0x3f800000 : 0x3fa00000)
        );
      } finally {
        try {
          compiled?.destroy();
        } finally {
          operation.destroy();
        }
      }
    } finally {
      output.destroy();
      noMemory.destroy();
    }
  }
}, 120_000);

it('binarizes resized click logits at zero while leaving soft memory encoding available', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const lowLogits = mobileSAMPort('lowLogits', 16, 'float32');
    const vision = mobileSAMPort('vision', 16, 'float32');
    const logits = harness.floats([0, 1, -1, 0, ...Array(12).fill(0)]);
    const features = harness.floats(new Float32Array(16));
    const producers = ['clicked', 'soft'].map(mode => {
      const program = new SAM2Program();
      const clicked =
        mode === 'clicked' ? planSAM2ClickedMemoryLogits(program, lowLogits, 4, 16) : undefined;
      planEfficientTAMMemoryEncoder(
        program,
        {...EFFICIENT_TAM_CONFIGURATION, imageSize: 16, embeddingChannels: 16, memoryChannels: 4},
        vision,
        lowLogits,
        clicked
      );
      const canvas = program.scratch.find(tensor => tensor.name === 'memory-mask-canvas')!;
      const observed = mobileSAMPort('observed', 256, 'float32');
      program.kernel(
        'observe-memory-mask-input',
        {canvas},
        {observed},
        256,
        /* wgsl */ `
        observed[observedOffset + index] = canvas[canvasOffset + index];
      `
      );
      const bindings = {
        ...Object.fromEntries(
          Object.entries(packFixtureGroups(program, {})).map(([name, values]) => [
            name,
            harness.floats(values)
          ])
        ),
        vision: features,
        lowLogits: logits,
        observed: harness.output(mode, 'float32', 256)
      };
      return {
        getCommandNodes: (graph: GPUCommandGraph) =>
          getSAM2CommandNodes(graph, mode, device, program, bindings)
      };
    });
    const result = await harness.run(producers);
    expect([result['clicked'][0], result['clicked'][2], result['clicked'][8]]).toEqual([
      -10, 10, -10
    ]);
    expect(result['soft'][0]).toBe(0);
    expect(result['soft'][2]).toBeCloseTo(20 / (1 + Math.exp(-0.125)) - 10, 5);
  } finally {
    harness.destroy();
  }
}, 120_000);

it('rejects a nonfinite candidate with a valid admission, decoder result and weights, then retries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    readable = false
  ) => {
    const buffer = readable
      ? createOutputBuffer(device, values.length)
      : createInputBuffer(device, values);
    if (readable) buffer.write(values);
    buffers.push(buffer);
    return {buffer, view: importView(graph, name, buffer, format)};
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const original = Uint32Array.of(0x80000000, 0x7fc01234, 3, 4, 5, 6, 7, 8);
    const previous = Uint32Array.of(1, 10, 17);
    const memory = bind('memory', 'float32', original, true);
    const state = bind('state', 'uint32', previous, true);
    const certificate = bind('complete', 'uint32', Uint32Array.of(1), true);
    const admitted = bind('admitted', 'uint32', Uint32Array.of(1));
    const admission = bind('admission', 'uint32', Uint32Array.of(2));
    const parameters = bind('parameters', 'uint32', getSAM2VideoFrameParameterValues(11, 17, 3));
    const decoder = bind('decoder', 'float32', Float32Array.of(0.5, 2));
    const weights = bind('weights', 'float32', Float32Array.of(1, 0.25));
    const spatialCandidate = bind('candidate', 'float32', Float32Array.of(1, Infinity));
    const pointer = bind('pointer', 'float32', Float32Array.of(3, 4));
    const program = new SAM2Program();
    planSAM2VideoCommit(
      program,
      {
        memory: mobileSAMPort('memory', 8, 'float32'),
        memoryState: mobileSAMPort('state', 3, 'uint32'),
        admission: mobileSAMPort('admission', 1, 'uint32'),
        parameters: mobileSAMPort('parameters', 3, 'uint32'),
        candidate: mobileSAMPort('candidate', 2, 'float32'),
        pointer: mobileSAMPort('pointer', 2, 'float32')
      },
      [
        {value: mobileSAMPort('admitted', 1, 'uint32'), expected: 1},
        {
          value: findSAM2InvalidWords(
            program,
            'valid-decoder',
            mobileSAMPort('decoder', 2, 'float32')
          ),
          expected: 0
        },
        {
          value: findSAM2InvalidWords(
            program,
            'finite-weights',
            mobileSAMPort('weights', 2, 'float32')
          ),
          expected: 0
        }
      ]
    );
    graph.add(
      getSAM2CommandNodes(graph, 'isolated-video-commit', device, program, {
        memory: memory.view,
        state: state.view,
        admitted: admitted.view,
        admission: admission.view,
        parameters: parameters.view,
        decoder: decoder.view,
        weights: weights.view,
        candidate: spatialCandidate.view,
        pointer: pointer.view,
        'output.status.complete': certificate.view
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(certificate.buffer)).toEqual([0]);
    expect(await readUint32(memory.buffer)).toEqual([...original]);
    expect(await readUint32(state.buffer)).toEqual([...previous]);
    spatialCandidate.buffer.write(Float32Array.of(1, 2));
    submitGraph(device, compiled);
    expect(await readUint32(certificate.buffer)).toEqual([1]);
    expect(await readUint32(state.buffer)).toEqual([2, 11, 17]);
    expect(await readUint32(memory.buffer)).toEqual([
      ...original.slice(0, 4),
      0x3f800000,
      0x40000000,
      0x40400000,
      0x40800000
    ]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 120_000);

it('matches the exact pre-video single-image decode words for a point prompt', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const grid = {width: 8, height: 8};
    const model = {...TEST_MODEL, decoderDepth: 1};
    const program = planSAM2Decoder(model, grid, {
      pointCount: 1,
      hasBox: false,
      hasMask: false,
      multimask: false,
      dynamicMultimask: true
    });
    // In the pre-video decoder this synthetic token's second channel is between 2 and 3
    // for the left click and between 4 and 5 for the right click. Two ReLU ramps with
    // thresholds 3 and 4 therefore have an exact difference of zero or one, respectively.
    // GELU(16) rounds to 16, so the gain (one plus that difference) gives exact 16 or 32.
    const hypernetwork = 'mask_decoder.output_hypernetworks_mlps.0';
    const weights = packFixtureGroups(program, {
      ...getPromptedMaskFixtureWeights(),
      'mask_decoder.output_upscaling.3.bias': [16, 0],
      [`${hypernetwork}.layers.0.weight`]: [0, 1, ...Array(15).fill(0), 1],
      [`${hypernetwork}.layers.0.bias`]: [-3, -4],
      [`${hypernetwork}.layers.1.weight`]: [1, -1],
      [`${hypernetwork}.layers.2.bias`]: [1, 0],
      'mask_decoder.output_hypernetworks_mlps.2.layers.2.bias': [1, 0],
      'mask_decoder.iou_prediction_head.layers.2.bias': [0, 0, 4, 0],
      'mask_decoder.pred_obj_score_head.layers.2.bias': [-2]
    });
    const inputs = {
      ...Object.fromEntries(
        Object.entries(weights).map(([name, values]) => [name, harness.floats(values)])
      ),
      'features.embedding': harness.floats([1, ...Array(63).fill(0)]),
      'features.highResolutionFeatures[0]': harness.floats(new Float32Array(128)),
      'features.highResolutionFeatures[1]': harness.floats(new Float32Array(64)),
      'features.status.complete': harness.integers([1]),
      'points.labels': harness.integers([1])
    };
    const cases = [
      ['left', 0, 0x41800000],
      ['right', 6, 0x42000000]
    ] as const;
    const producers = cases.map(([name, column]) => {
      const bindings = {
        ...inputs,
        'points.coordinates': harness.floats([column, 0]),
        'output.lowResolutionLogits': harness.output(`${name}-low`, 'float32', 64),
        'output.maskLogits': harness.output(`${name}-grid`, 'float32', 64),
        'output.iou': harness.output(`${name}-iou`, 'float32', 1),
        'output.objectScoreLogit': harness.output(`${name}-object`, 'float32', 1),
        'output.status.complete': harness.output(`${name}-complete`, 'uint32', 1)
      };
      return {
        getCommandNodes: (graph: GPUCommandGraph) =>
          getSAM2CommandNodes(graph, name, device, program, bindings)
      };
    });
    const result = await harness.run(producers);
    const bits = (values: number[]) => [...new Uint32Array(Float32Array.from(values).buffer)];
    for (const [name, , logit] of cases) {
      expect(bits(result[`${name}-low`])).toEqual(Array(64).fill(logit));
      expect(bits(result[`${name}-grid`])).toEqual(Array(64).fill(logit));
      expect(bits(result[`${name}-iou`])).toEqual([0x3f000000]);
      expect(bits(result[`${name}-object`])).toEqual([0xc0000000]);
      expect(result[`${name}-complete`]).toEqual([1]);
    }
  } finally {
    harness.destroy();
  }
}, 120_000);
