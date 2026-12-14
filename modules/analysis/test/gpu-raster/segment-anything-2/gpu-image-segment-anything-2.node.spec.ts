// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import type {GPUGraphVectorFormat, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUImageSegmentAnything2,
  GPUImageSegmentAnything2Operation,
  getSAM2OutputSizes,
  getSAM2WeightLayout,
  prepareSAM2Weights,
  type GPUImageSegmentAnything2DecodeProps,
  type GPUImageSegmentAnything2EncodeOutput,
  type GPUImageSegmentAnything2EncodeProps
} from '../../../src/raster-analysis/segment-anything-2/index';
import {planSAM2Decoder} from '../../../src/raster-analysis/segment-anything-2/sam2-decoder';
import {planSAM2Encoder} from '../../../src/raster-analysis/segment-anything-2/sam2-encoder';
import {SAM2_HIERA_TINY} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import {getSAM2CommandNodes} from '../../../src/raster-analysis/segment-anything-2/sam2-program';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  findReservedIdentifiers,
  findUndeclaredCalls,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {band, TEST_GRID, TEST_MODEL} from './sam2-fixture';
import {
  geluReference,
  interpolateLearnedPosition,
  promptReference,
  resizeChannel,
  resizeLogits,
  selectStableMaskReference,
  windowAttentionReference
} from './sam2-reference';

type Context = ReturnType<typeof createKernelAuditContext>;

function weightViews(context: Context, stage: 'encode' | 'decode') {
  return Object.fromEntries(
    Object.entries(getSAM2WeightLayout(stage).groupLengths).map(([name, length]) => [
      name,
      context.view('float32', length)
    ])
  );
}

function featureViews(context: Context): GPUImageSegmentAnything2EncodeOutput {
  const sizes = getSAM2OutputSizes(TEST_GRID);
  return {
    embedding: context.view('float32', sizes.embedding),
    highResolutionFeatures: [
      context.view('float32', sizes.highResolutionFeatures[0]),
      context.view('float32', sizes.highResolutionFeatures[1])
    ],
    status: {complete: context.view('uint32', 1)}
  };
}

function encodeProps(context: Context): GPUImageSegmentAnything2EncodeProps {
  return {
    stage: 'encode',
    device: context.device,
    grid: {...TEST_GRID},
    image: [
      band('red', context.view('float32', 6)),
      band('green', context.view('float32', 6)),
      band('blue', context.view('float32', 6))
    ],
    weights: weightViews(context, 'encode'),
    output: featureViews(context)
  };
}

function decodeProps(context: Context): GPUImageSegmentAnything2DecodeProps {
  const sizes = getSAM2OutputSizes(TEST_GRID, false);
  return {
    stage: 'decode',
    device: context.device,
    grid: {...TEST_GRID},
    features: featureViews(context),
    weights: weightViews(context, 'decode'),
    multimask: false,
    points: {count: 1, coordinates: context.view('float32', 2), labels: context.view('uint32', 1)},
    output: {
      maskLogits: context.view('float32', sizes.maskLogits),
      lowResolutionLogits: context.view('float32', sizes.lowResolutionLogits),
      iou: context.view('float32', 1),
      objectScoreLogit: context.view('float32', 1),
      status: {complete: context.view('uint32', 1)}
    }
  };
}

it('refuses malformed original-grid, RGB, model-weight and encoder output layouts at construction', () => {
  const context = createKernelAuditContext('sam2-encode-refusals');
  try {
    const props = encodeProps(context);
    const {image, output} = props;
    const masks = [image[1], image[2]] as const;
    const cases: [Partial<GPUImageSegmentAnything2EncodeProps>, RegExp][] = [
      [{stage: 'video' as never}, /stage must be 'encode' or 'decode'/],
      [{grid: {width: 0, height: 2}}, /grid.width must be an integer in \[1, 4096\]/],
      [{grid: {width: 1, height: 4097}}, /grid.height must be an integer in \[1, 4096\]/],
      [{image: [] as never}, /image must contain three planar RGB bands/],
      [{image: [undefined as never, ...masks]}, /image\[0\] must be a float32 buffer band/],
      [
        {image: [{...image[0], storage: {kind: 'texture'} as never}, ...masks]},
        /image\[0\] must be a float32 buffer band/
      ],
      [
        {image: [{...image[0], noDataValue: 255}, ...masks]},
        /image\[0\].noDataValue must be undefined/
      ],
      [
        {image: [{...image[0], scale: 0.5}, ...masks]},
        /image\[0\].scale and offset must be 1 and 0/
      ],
      [
        {image: [band('red', context.view('float32', 3)), ...masks]},
        /image\[0\].storage.values must have 6 rows/
      ],
      [
        {image: [band('red', image[0].storage.values, context.view('uint32', 5)), ...masks]},
        /image\[0\].validity must have 6 rows/
      ],
      [{output: undefined}, /output must supply embedding/],
      [
        {output: {...output, embedding: context.view('float32', 4)}},
        /output.embedding must have 1048576 rows/
      ],
      [
        {output: {...output, highResolutionFeatures: [] as never}},
        /output.highResolutionFeatures must contain exactly two feature maps/
      ],
      [
        {output: {...output, status: {complete: context.view('uint32', 2)}}},
        /output.status.complete must have 1 rows/
      ],
      [{weights: undefined}, /weights must supply the required packed groups/],
      [{weights: {}}, /weights.image_encoder.trunk must be a packed float32 view with [0-9]+ rows/],
      [
        {weights: {...props.weights, 'image_encoder.trunk': context.view('float32', 1)}},
        /weights.image_encoder.trunk must have [0-9]+ rows/
      ]
    ];
    const before = getAuditResourceCounts(context);
    for (const [overrides, error] of cases) {
      expect(() => new GPUImageSegmentAnything2({...props, ...overrides})).toThrow(
        new RegExp(`^image-segment-anything-2 (?:${error.source})`)
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    const contributor = new GPUImageSegmentAnything2(props);
    expect(contributor.estimatedCommandNodeCount).toBeGreaterThan(400);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('refuses unsupported prompt, certificate and writable layouts without allocating graph resources', () => {
  const context = createKernelAuditContext('sam2-decode-refusals');
  try {
    const props = decodeProps(context);
    const {features, output} = props;
    const wrongLabelFormat = context.view('float32', 1) as unknown as GraphDataView<'uint32'>;
    const nonStorage = context.graph.createTransientBuffer({
      id: 'copy-only',
      byteLength: 4,
      usage: Buffer.COPY_SRC
    });
    const nonStorageView = context.graph.createDataView(nonStorage, {format: 'uint32', length: 1});
    const cases: [Partial<GPUImageSegmentAnything2DecodeProps>, RegExp][] = [
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        /does not support longitude-latitude coordinates/
      ],
      [{multimask: 'true' as never}, /multimask must be a boolean/],
      [{dynamicMultimask: 1 as never}, /dynamicMultimask must be a boolean/],
      [{points: null as never}, /points must supply count, coordinates and labels/],
      [{points: undefined}, /points, box or maskPrompt must supply at least one prompt/],
      [{points: {...props.points!, count: 65}}, /points.count must be an integer in \[1, 64\]/],
      [
        {points: {...props.points!, coordinates: context.view('float32', 1)}},
        /points.coordinates must have 2 rows/
      ],
      [
        {points: {...props.points!, labels: wrongLabelFormat}},
        /points.labels must be packed, uint32-aligned uint32 GPU data/
      ],
      [{box: context.view('float32', 3)}, /box must have 4 rows/],
      [{maskPrompt: context.view('float32', 5)}, /maskPrompt must have 65536 rows/],
      [{features: undefined}, /features must supply embedding/],
      [
        {features: {...features, status: undefined as never}},
        /features.status must supply complete/
      ],
      [
        {
          features: {
            ...features,
            status: {...features.status, overflow: context.view('uint32', 1)} as never
          }
        },
        /features.status.overflow has no writer; supported fields: complete/
      ],
      [{output: undefined}, /output must supply logits, iou, objectScoreLogit and status.complete/],
      [
        {output: {...output, status: {complete: nonStorageView}}},
        /output.status.complete buffer must have STORAGE usage/
      ],
      [
        {output: {...output, iou: output.objectScoreLogit}},
        /output.*aligned binding|aligned binding.*output/
      ],
      [
        {output: {...output, status: features.status}},
        /outputs must not share buffers with inputs: output.status.complete conflicts with features.status.complete/
      ],
      [{device: undefined}, /device must support WebGPU compute/],
      [
        {
          device: {
            type: 'webgpu',
            limits: {
              ...context.device.limits,
              maxStorageBufferBindingSize: 1024
            }
          } as Device
        },
        /embedding-flags needs 65536 bytes in one binding \(limit 1024\)/
      ]
    ];
    const before = getAuditResourceCounts(context);
    for (const [overrides, error] of cases) {
      expect(() => new GPUImageSegmentAnything2({...props, ...overrides})).toThrow(
        new RegExp(`^image-segment-anything-2 (?:${error.source})`)
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    const maskWithClicksAndBox = new GPUImageSegmentAnything2({
      ...props,
      box: context.view('float32', 4),
      maskPrompt: context.view('float32', 65536)
    });
    expect(maskWithClicksAndBox.estimatedCommandNodeCount).toBeGreaterThan(40);
  } finally {
    context.device.destroy();
  }
});

it('enumerates the native Hiera-Tiny checkpoint geometry and separates encode and decode groups', () => {
  const encode = getSAM2WeightLayout('encode');
  const decode = getSAM2WeightLayout('decode');
  const encoderShape = (name: string) => encode.tensors.find(tensor => tensor.name === name)?.shape;
  const decoderShape = (name: string) => decode.tensors.find(tensor => tensor.name === name)?.shape;
  expect(encoderShape('image_encoder.trunk.patch_embed.proj.weight')).toEqual([96, 3, 7, 7]);
  expect(encoderShape('image_encoder.trunk.pos_embed')).toEqual([1, 96, 7, 7]);
  expect(encoderShape('image_encoder.trunk.pos_embed_window')).toEqual([1, 96, 8, 8]);
  expect(encoderShape('image_encoder.trunk.blocks.1.attn.qkv.weight')).toEqual([576, 96]);
  expect(encoderShape('image_encoder.trunk.blocks.9.attn.qkv.weight')).toEqual([1152, 384]);
  expect(encoderShape('image_encoder.trunk.blocks.10.proj.weight')).toEqual([768, 384]);
  expect(encoderShape('image_encoder.trunk.blocks.11.mlp.layers.0.weight')).toEqual([3072, 768]);
  expect(encoderShape('image_encoder.neck.convs.0.conv.weight')).toEqual([256, 768, 1, 1]);
  expect(encoderShape('sam_mask_decoder.conv_s0.weight')).toEqual([32, 256, 1, 1]);
  expect(encoderShape('no_mem_embed')).toEqual([1, 1, 256]);
  expect(decoderShape('sam_prompt_encoder.mask_downscaling.3.weight')).toEqual([16, 4, 2, 2]);
  expect(decoderShape('sam_mask_decoder.output_upscaling.0.weight')).toEqual([256, 64, 2, 2]);
  expect(decoderShape('sam_mask_decoder.transformer.layers.0.mlp.layers.0.weight')).toEqual([
    2048, 256
  ]);
  expect(decoderShape('sam_mask_decoder.pred_obj_score_head.layers.2.weight')).toEqual([1, 256]);
  expect(
    Object.keys(encode.groupLengths).filter(name => Object.hasOwn(decode.groupLengths, name))
  ).toEqual([]);
  expect(getSAM2OutputSizes(TEST_GRID)).toEqual({
    embedding: 1048576,
    highResolutionFeatures: [2097152, 1048576],
    lowResolutionLogits: 196608,
    maskLogits: 18,
    iou: 3,
    objectScoreLogit: 1
  });

  const program = planSAM2Encoder(SAM2_HIERA_TINY, TEST_GRID, [false, false, false]);
  const global = [...program.deferred.values()]
    .flat()
    .filter(step => step.kind === 'attention' && step.keyCount === 4096);
  expect(global).toHaveLength(3 * 32);
  expect(program.attentionCompletes).toEqual(
    [...program.deferred.values()]
      .flat()
      .flatMap(step => (step.kind === 'attention' ? [step.complete] : []))
  );
  expect(
    global.every(
      step => step.kind === 'attention' && step.queryCount === 128 && step.headWidth === 96
    )
  ).toBe(true);
  expect(Math.max(...program.scratch.map(tensor => tensor.length * 4))).toBeLessThanOrEqual(
    128 * 1024 ** 2
  );
});

it('transposes OI matrices while retaining IOHW transpose-convolution weights and validates materialized tensors', () => {
  const layout = getSAM2WeightLayout('decode');
  const checkpoint = Object.fromEntries(
    layout.tensors.map(({name, shape, length}) => [name, {shape, values: new Float32Array(length)}])
  );
  const affine = layout.tensors.find(
    ({name}) => name === 'sam_mask_decoder.transformer.layers.0.self_attn.q_proj.weight'
  )!;
  const upscaling = layout.tensors.find(
    ({name}) => name === 'sam_mask_decoder.output_upscaling.0.weight'
  )!;
  checkpoint[affine.name].values[1] = 3;
  checkpoint[affine.name].values[256] = 7;
  checkpoint[upscaling.name].values.set([1, 2, 3, 4]);
  const groups = prepareSAM2Weights(checkpoint, 'decode');
  expect(groups[affine.group][affine.offset + 1]).toBe(7);
  expect(groups[affine.group][affine.offset + 256]).toBe(3);
  expect(Array.from(groups[upscaling.group].slice(upscaling.offset, upscaling.offset + 4))).toEqual(
    [1, 2, 3, 4]
  );
  const first = layout.tensors[0];
  expect(() => prepareSAM2Weights({}, 'decode')).toThrow(/checkpoint .*\.shape must equal/);
  expect(() =>
    prepareSAM2Weights(
      {
        ...checkpoint,
        [first.name]: {shape: first.shape, values: new Float32Array(1)}
      },
      'decode'
    )
  ).toThrow(/checkpoint .*\.values must be Float32Array with/);
  checkpoint[first.name].values[0] = Infinity;
  expect(() => prepareSAM2Weights(checkpoint, 'decode')).toThrow(
    /checkpoint .*\.values must be finite/
  );
});

it('declares bounded SAM passes and stable decoder weight groups across prompts', () => {
  const context = createKernelAuditContext('sam2-wgsl');
  try {
    const {device, graph} = context;
    // The null device leaves these limits unset. Supply WebGPU's portable limits for attention.
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const modes = [
      {pointCount: 0, hasBox: true, hasMask: false, multimask: true, dynamicMultimask: true},
      {pointCount: 2, hasBox: true, hasMask: true, multimask: false, dynamicMultimask: true}
    ];
    const programs = modes.map(mode => planSAM2Decoder(TEST_MODEL, TEST_GRID, mode));
    expect([...programs[1].weights]).toEqual([...programs[0].weights]);
    const props = decodeProps(context);
    const construction = new GPUImageSegmentAnything2(props);
    props.grid.width = 4096;
    props.points!.count = 64;
    const nodes = construction.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(construction.estimatedCommandNodeCount);
    const source = getGPUCommandNodeKernelSources(nodes);
    const resize = source.find(kernel => kernel.id.includes('publish-original-grid-logits'));
    expect(resize?.constants).toMatchObject({OUTPUT_WIDTH: 3, OUTPUT_HEIGHT: 2});
    expect(source.some(kernel => kernel.id.includes('classify-single-mask-stability'))).toBe(true);
    const tiny = planSAM2Encoder(TEST_MODEL, TEST_GRID, [false, false, false]);
    const bindings = {
      red: context.view('float32', 6),
      green: context.view('float32', 6),
      blue: context.view('float32', 6),
      'output.embedding': context.view('float32', 64),
      'output.highResolutionFeatures[0]': context.view('float32', 128),
      'output.highResolutionFeatures[1]': context.view('float32', 64),
      'output.status.complete': context.view('uint32', 1),
      ...Object.fromEntries(
        [...tiny.weightGroups.values()].map(tensor => [
          tensor.name,
          context.view('float32', tensor.length)
        ])
      )
    };
    const tinyNodes = getSAM2CommandNodes(graph, 'small-encoder', device, tiny, bindings);
    expect(tinyNodes.length).toBeLessThanOrEqual(tiny.estimatedCommandNodeCount);
    expect(source.some(kernel => kernel.id.includes('iou-scores'))).toBe(true);
    const kernels = [...source, ...getGPUCommandNodeKernelSources(tinyNodes)];
    for (const {id, source: wgsl} of kernels.filter(
      kernel => kernel.operation === 'image-segment-anything'
    )) {
      const code = stripWGSLComments(wgsl);
      expect(findReservedIdentifiers(code), id).toEqual([]);
      expect(findUndeclaredCalls(code), id).toEqual([]);
      expect(new WgslReflect(wgsl).entry.compute.length, id).toBeGreaterThan(0);
    }
  } finally {
    context.device.destroy();
  }
});

it('derives small asymmetric resize, padded attention, Fourier and stability results on CPU', () => {
  const resized = resizeChannel([0, 7, 14, 21], {width: 4, height: 1}, 2, 0);
  expect(resized.map(value => Math.round((value * 0.229 + 0.485) * 255))).toEqual([5, 16, 5, 16]);
  expect(interpolateLearnedPosition([3, 3, 3, 3], 8, 0, 7)).toBeCloseTo(3, 10);
  const pooled = windowAttentionReference(new Array<number>(8).fill(0), 2);
  expect(pooled[0]).toBeCloseTo(-0.75, 10);
  expect(pooled[1]).toBeCloseTo(0.5, 10);
  expect(promptReference([0, 0], 2, {width: 1, height: 1}, 1)).toEqual([2, 3]);
  expect(geluReference(1)).toBeCloseTo(0.841344746, 7);
  expect(resizeLogits([0, 2, 4, 6], 2, {width: 1, height: 1})).toEqual([3]);
  expect(selectStableMaskReference([-1, -0.05], [0, 3, 2, 1])).toBe(0);
  expect(selectStableMaskReference([0, 0.05, 1], [0, 1, 3, 3])).toBe(2);
});

it('snapshots each grid dimension before applying the model limit and sizing outputs', () => {
  let widthReads = 0;
  let heightReads = 0;
  const grid = {
    get width() {
      return ++widthReads === 1 ? 3 : 4097;
    },
    get height() {
      return ++heightReads === 1 ? 2 : 4097;
    }
  };
  expect(getSAM2OutputSizes(grid, false).maskLogits).toBe(6);
  expect([widthReads, heightReads]).toEqual([1, 1]);
  const context = createKernelAuditContext('sam2-grid-getter');
  try {
    widthReads = 0;
    heightReads = 0;
    const contributor = new GPUImageSegmentAnything2({...decodeProps(context), grid});
    expect([widthReads, heightReads]).toEqual([1, 1]);
    const resize = getGPUCommandNodeKernelSources(contributor.getCommandNodes(context.graph)).find(
      kernel => kernel.id.includes('publish-original-grid-logits')
    );
    expect(resize?.constants).toMatchObject({OUTPUT_WIDTH: 3, OUTPUT_HEIGHT: 2});
  } finally {
    context.device.destroy();
  }
});

it('allows disjoint aligned status and data slices to share one buffer in either stage', () => {
  const context = createKernelAuditContext('sam2-disjoint-output');
  try {
    const decode = decodeProps(context);
    const encode = encodeProps(context);
    const sharedDecode = context.buffer(260);
    const sharedEncode = context.buffer(256 + encode.output.embedding.length * 4);
    const status = (buffer: typeof sharedDecode) => ({
      complete: context.graph.createDataView(buffer, {format: 'uint32', length: 1})
    });
    expect(
      () =>
        new GPUImageSegmentAnything2({
          ...decode,
          output: {
            ...decode.output,
            status: status(sharedDecode),
            iou: context.graph.createDataView(sharedDecode, {
              format: 'float32',
              length: 1,
              byteOffset: 256
            })
          }
        })
    ).not.toThrow();
    expect(
      () =>
        new GPUImageSegmentAnything2({
          ...encode,
          output: {
            ...encode.output,
            status: status(sharedEncode),
            embedding: context.graph.createDataView(sharedEncode, {
              format: 'float32',
              length: encode.output.embedding.length,
              byteOffset: 256
            })
          }
        })
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('declares logical encode and decode ports and keeps the encoder certificate in the graph contract', () => {
  const context = createKernelAuditContext('sam2-operation');
  try {
    const encode = encodeProps(context);
    const encodeOperation = new GPUImageSegmentAnything2Operation({
      id: 'logical-sam2-encode',
      device: context.device,
      stage: 'encode',
      grid: {...TEST_GRID},
      weights: Object.fromEntries(Object.keys(encode.weights).map(name => [name, `model-${name}`])),
      image: [
        {values: 'red-values', validity: 'red-validity'},
        {values: 'green-values'},
        {values: 'blue-values'}
      ],
      output: {
        embedding: 'model-embedding',
        highResolutionFeatures: ['model-fine', 'model-middle'],
        status: {complete: 'encoder-complete'}
      }
    });
    expect(encodeOperation.inputs).toMatchObject({
      red: 'red-values',
      redValidity: 'red-validity',
      green: 'green-values',
      blue: 'blue-values'
    });
    expect(encodeOperation.outputs).toMatchObject({
      embedding: {value: 'model-embedding', format: 'float32', length: 1048576},
      fine: {value: 'model-fine', format: 'float32', length: 2097152},
      middle: {value: 'model-middle', format: 'float32', length: 1048576},
      featureComplete: {value: 'encoder-complete', format: 'uint32', length: 1}
    });
    encodeOperation.destroy();
    const direct = decodeProps(context);
    const operation = new GPUImageSegmentAnything2Operation({
      id: 'logical-sam2',
      device: context.device,
      stage: 'decode',
      grid: {...TEST_GRID},
      weights: Object.fromEntries(Object.keys(direct.weights).map(name => [name, `model-${name}`])),
      features: {
        embedding: 'model-embedding',
        highResolutionFeatures: ['model-fine', 'model-middle'],
        status: {complete: 'encoder-complete'}
      },
      points: {count: 1, coordinates: 'click', labels: 'label'},
      multimask: false,
      output: {
        lowResolutionLogits: 'low',
        maskLogits: 'mask',
        iou: 'quality',
        objectScoreLogit: 'object',
        status: {complete: 'decoder-complete'}
      }
    });
    expect(operation.inputs['featureComplete']).toBe('encoder-complete');
    expect(operation.outputs['lowResolutionLogits']).toEqual({
      value: 'low',
      length: 65536,
      format: 'float32'
    });
    expect(operation.outputs['complete']).toEqual({
      value: 'decoder-complete',
      length: 1,
      format: 'uint32'
    });
    const views: Record<string, GraphDataView> = {
      ...Object.fromEntries(
        Object.entries(direct.weights).map(([name, view]) => [`weights.${name}`, view])
      ),
      embedding: direct.features.embedding,
      fine: direct.features.highResolutionFeatures[0],
      middle: direct.features.highResolutionFeatures[1],
      featureComplete: direct.features.status.complete,
      coordinates: direct.points!.coordinates,
      labels: direct.points!.labels,
      lowResolutionLogits: direct.output.lowResolutionLogits,
      maskLogits: direct.output.maskLogits,
      iou: direct.output.iou,
      objectScoreLogit: direct.output.objectScoreLogit,
      complete: direct.output.status.complete
    };
    const contributor = operation.createContributor(
      <Format extends GPUGraphVectorFormat>(name: string) => views[name] as GraphDataView<Format>
    );
    expect(contributor).toBeInstanceOf(GPUImageSegmentAnything2);
    operation.destroy();
  } finally {
    context.device.destroy();
  }
});
