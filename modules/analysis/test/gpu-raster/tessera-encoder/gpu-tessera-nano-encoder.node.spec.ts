// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes,
  type WGSLKernelNodeRecord
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUTesseraNanoEncoder,
  type GPUTesseraNanoEncoderProps
} from '../../../src/raster-analysis/tessera-encoder/gpu-tessera-nano-encoder';
import {
  GPUTesseraNanoEncoderOperation,
  type TesseraNanoEncoderOperationProps
} from '../../../src/raster-analysis/tessera-encoder/gpu-tessera-nano-encoder-operation';
import {
  getTesseraNanoSequenceCapacity,
  getTesseraNanoWeightLayout,
  TESSERA_NANO_MAXIMUM_OBSERVATIONS,
  TESSERA_NANO_MAXIMUM_PIXEL_COUNT
} from '../../../src/raster-analysis/tessera-encoder/tessera-nano-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes,
  recordShaderModules,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import synthetic from './tessera-nano-synthetic.json';

const CONTRIBUTOR_ID = 'tessera-nano-encoder';

function makeProps(
  context: KernelAuditContext,
  pixelCount = 4,
  opticalCount = 9,
  qkNorm = true,
  radarCount = 5
): GPUTesseraNanoEncoderProps {
  const weightLayout = getTesseraNanoWeightLayout(qkNorm);
  return {
    pixelCount,
    sentinel2: {
      observationCount: opticalCount,
      observations: context.view('float32', pixelCount * opticalCount * 11),
      mask: context.view('uint32', pixelCount * opticalCount)
    },
    sentinel1Ascending: {
      observationCount: radarCount - 2,
      observations: context.view('float32', pixelCount * (radarCount - 2) * 3)
    },
    sentinel1Descending: {
      observationCount: 2,
      observations: context.view('float32', pixelCount * 2 * 3)
    },
    weightLayout,
    weights: context.view('float32', weightLayout.elementCount),
    output: {
      vectors: context.view('float32', pixelCount * 128),
      validity: context.view('uint32', pixelCount),
      status: {invalidCount: context.view('uint32', 1)},
      quantized: {
        words: context.view('uint32', pixelCount * 32),
        scales: context.view('float32', pixelCount)
      }
    }
  };
}

it('validates packed ports, the fixed model layout, bounds and distinct output buffers at construction', () => {
  const context = createKernelAuditContext('tessera-construction');
  try {
    const props = makeProps(context);
    const output = props.output;
    const layout = props.weightLayout;
    const optical = props.sentinel2!;
    const ascending = props.sentinel1Ascending!;
    const descending = props.sentinel1Descending!;
    const quantized = output.quantized!;
    const cases: [Partial<GPUTesseraNanoEncoderProps>, string][] = [
      [{pixelCount: -1}, 'pixelCount must be an integer in [0, 64]'],
      [{pixelCount: 65}, 'pixelCount must be an integer in [0, 64]'],
      [{sentinel2: null as unknown as typeof optical}, 'sentinel2 must be a stream when supplied'],
      [
        {sentinel1Ascending: null as unknown as typeof ascending},
        'sentinel1Ascending must be a stream when supplied'
      ],
      [
        {sentinel1Descending: null as unknown as typeof descending},
        'sentinel1Descending must be a stream when supplied'
      ],
      [
        {output: null as unknown as typeof output},
        'output must supply vectors, validity and status'
      ],
      [
        {output: {...output, status: null as unknown as typeof output.status}},
        'output.status must supply only invalidCount'
      ],
      [
        {output: {...output, quantized: null as unknown as typeof quantized}},
        'output.quantized must supply words and scales when supplied'
      ],
      [{standardize: 1 as unknown as boolean}, 'standardize must be a boolean'],
      [
        {sentinel2: {...optical, observationCount: 513}},
        'sentinel2.observationCount must be an integer in [1, 512]'
      ],
      [
        {sentinel1Ascending: {...ascending, observationCount: 0}},
        'sentinel1Ascending.observationCount must be an integer in [1, 512]'
      ],
      [
        {sentinel1Descending: {...descending, observationCount: 2.5}},
        'sentinel1Descending.observationCount must be an integer in [1, 512]'
      ],
      [
        {
          sentinel1Ascending: {
            observationCount: 511,
            observations: context.view('float32', 4 * 511 * 3)
          }
        },
        'sentinel1Ascending.observationCount + sentinel1Descending.observationCount must be an integer in [0, 512]'
      ],
      [
        {sentinel2: {...optical, observations: context.view('float32', 395)}},
        'sentinel2.observations must have 396 rows'
      ],
      [
        {sentinel2: {...optical, mask: context.view('uint32', 35)}},
        'sentinel2.mask must have 36 rows'
      ],
      [
        {sentinel1Ascending: {...ascending, mask: context.view('uint32', 11)}},
        'sentinel1Ascending.mask must have 12 rows'
      ],
      [
        {
          sentinel2: {
            ...optical,
            observations: context.view('uint32', 396) as unknown as GraphDataView<'float32'>
          }
        },
        'sentinel2.observations must be packed, uint32-aligned float32 GPU data'
      ],
      [{weightLayout: {...layout, version: 2 as 1}}, 'weightLayout.version must equal 1'],
      [
        {weightLayout: {...layout, qkNorm: 'yes' as unknown as boolean}},
        'weightLayout.qkNorm must be a boolean'
      ],
      [
        {weightLayout: {...layout, elementCount: -1}},
        'weightLayout.elementCount must equal 1066690'
      ],
      [
        {weightLayout: {...layout, tensors: {}}},
        'weightLayout.tensors must contain exactly 74 canonical Nano tensors'
      ],
      [
        {
          weightLayout: {
            ...layout,
            tensors: {...layout.tensors, 's2.embedFirst.weight': {offset: 1, shape: [10, 144]}}
          }
        },
        'weightLayout.tensors[s2.embedFirst.weight].offset must equal 0'
      ],
      [
        {
          weightLayout: {
            ...layout,
            tensors: {...layout.tensors, 's2.embedFirst.weight': {offset: 0, shape: [144, 10]}}
          }
        },
        'weightLayout.tensors[s2.embedFirst.weight].shape must equal [10, 144]'
      ],
      [
        {weights: context.view('float32', layout.elementCount - 1)},
        'weights must have 1066690 rows'
      ],
      [
        {output: {...output, vectors: context.view('float32', 511)}},
        'output.vectors must have 512 rows'
      ],
      [
        {output: {...output, validity: context.view('uint32', 5)}},
        'output.validity must have 4 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, overflow: output.validity} as typeof output.status
          }
        },
        'output.status must supply only invalidCount'
      ],
      [
        {output: {...output, status: {invalidCount: context.view('uint32', 2)}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {output: {...output, quantized: {...quantized, words: context.view('uint32', 127)}}},
        'output.quantized.words must have 128 rows'
      ],
      [
        {output: {...output, quantized: {...quantized, scales: context.view('float32', 3)}}},
        'output.quantized.scales must have 4 rows'
      ],
      [
        {
          output: {
            ...output,
            vectors: context.graph.createDataView(props.weights.buffer, {
              format: 'float32',
              length: 512
            })
          }
        },
        'outputs must not share buffers with inputs: output.vectors conflicts with weights'
      ],
      [
        {
          output: {
            ...output,
            quantized: {
              ...quantized,
              scales: context.graph.createDataView(output.vectors.buffer, {
                format: 'float32',
                length: 4
              })
            }
          }
        },
        'output.vectors chunk 0 and output.quantized.scales chunk 0 aligned binding byte ranges must not overlap'
      ]
    ];
    for (const [changes, message] of cases) {
      const construct = () => context.construct(GPUTesseraNanoEncoder, {...props, ...changes});
      expect(construct, message).toThrow(`${CONTRIBUTOR_ID} ${message}`);
      expect(context.rejectionObservation?.after).toEqual(context.rejectionObservation?.before);
    }
  } finally {
    context.device.destroy();
  }
});

it('declares bounded kernels and keeps the caller snapshot, including tensor metadata', () => {
  const context = createKernelAuditContext('tessera-kernels');
  try {
    const props = makeProps(
      context,
      TESSERA_NANO_MAXIMUM_PIXEL_COUNT,
      TESSERA_NANO_MAXIMUM_OBSERVATIONS,
      true,
      TESSERA_NANO_MAXIMUM_OBSERVATIONS
    );
    const originalLayout = props.weightLayout;
    const tensors = {
      ...originalLayout.tensors,
      's2.embedFirst.weight': {offset: 0, shape: [10, 144]}
    };
    props.weightLayout = {...originalLayout, tensors};
    const contributor = new GPUTesseraNanoEncoder(props);
    tensors['s2.embedFirst.weight'].offset = 7;
    props.pixelCount = 500;
    props.sentinel2!.observationCount = 1;
    props.output.quantized = undefined;
    recordWGSLKernelNodes(context.graph);
    context.graph.add(contributor);
    const nodes = getDeclaredNodes(context) as GPUCommandNode[];
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.workload?.operation === 'GPUMatMul')).toHaveLength(24);
    const resolver = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-s2-preprocess`);
    expect(resolver?.source).toContain('const OBSERVATION_COUNT = 512u;');
    expect(nodes.filter(node => node.id.endsWith('-query-key-normalize'))).toHaveLength(4);
    expect(nodes.some(node => node.id.endsWith('-quantize'))).toBe(true);
    const findings: string[] = [];
    recordShaderModules([...nodes], ({nodeId, source, constants, declaredBindings}) => {
      for (const finding of auditWGSLModule(source, constants, declaredBindings)) {
        findings.push(`${nodeId}: ${finding.check}: ${finding.detail}`);
      }
      try {
        new WgslReflect(source);
      } catch (error) {
        findings.push(`${nodeId}: ${String(error)}`);
      }
    });
    expect(findings).toEqual([]);
  } finally {
    context.device.destroy();
  }
});

it('preflights device limits before declaring scratch, and publishes zero invalid pixels for an empty batch', () => {
  const context = createKernelAuditContext('tessera-preflight');
  try {
    const contributor = new GPUTesseraNanoEncoder(makeProps(context, 64, 512));
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 8 * 1024 * 1024}
    });
    const before = getAuditResourceCounts(context);
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      'tessera-nano-encoder hidden scratch needs 9437184 bytes in one binding (limit 8388608)'
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const empty = new GPUTesseraNanoEncoder(makeProps(context, 0));
    recordWGSLKernelNodes(context.graph);
    const nodes = empty.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(1);
    const fill = getWGSLKernelNodeRecord(context.graph, nodes[0].id)!;
    const status = Uint32Array.of(42);
    executeRecordedKernel(fill, {fillTarget: status});
    expect(Array.from(status)).toEqual([0]);
  } finally {
    context.device.destroy();
  }
});

it('uses named graph operation ports and accepts zero-length pixel outputs', () => {
  const operation = new GPUTesseraNanoEncoderOperation({
    pixelCount: 0,
    weights: 'model-weights',
    weightLayout: getTesseraNanoWeightLayout(),
    output: {
      vectors: 'embeddings',
      validity: 'valid',
      status: {invalidCount: 'invalid'},
      quantized: {words: 'codes', scales: 'scales'}
    }
  });
  expect(operation.getOutput('vectors')).toEqual({
    value: 'embeddings',
    format: 'float32',
    length: 0
  });
  expect(operation.getOutput('invalidCount')).toEqual({
    value: 'invalid',
    format: 'uint32',
    length: 1
  });
});

it('selects hand-checked optical midpoint padding and radar cyclic padding in the emitted shader', () => {
  const context = createKernelAuditContext('tessera-padding');
  try {
    const props = makeProps(context);
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const run = (sensor: 's2' | 's1', observations: number) => {
      const kernel = getWGSLKernelNodeRecord(
        context.graph,
        `${CONTRIBUTOR_ID}-${sensor}-preprocess`
      )!;
      const capacity = getTesseraNanoSequenceCapacity(observations);
      const arrays: Record<string, Float32Array | Uint32Array> = {
        opticalFrames: Float32Array.from(synthetic.inputs.optical),
        opticalMask: Uint32Array.from(synthetic.inputs.mask),
        ascendingFrames: Float32Array.from(synthetic.inputs.ascending),
        descendingFrames: Float32Array.from(synthetic.inputs.descending),
        counts: new Uint32Array(4),
        invalidObservations: new Uint32Array(8),
        bands: new Float32Array(4 * capacity * (sensor === 's2' ? 10 : 2)),
        days: new Float32Array(4 * capacity)
      };
      executeRecordedKernel(kernel, arrays);
      return arrays;
    };
    const optical = run('s2', 9);
    expect(Array.from(optical['counts'])).toEqual([8, 0, 16, 0]);
    expect(Array.from(optical['days'].slice(0, 8))).toEqual([43, 82, 160, 238, 316, 82, 238, 316]);
    expect(Array.from(optical['days'].slice(8, 32))).toEqual(Array(24).fill(0));
    expect(optical['bands'][32 * 10]).toBeCloseTo(-1633.0042 / 1999.4603, 6);
    const radar = run('s1', 5);
    expect(Array.from(radar['counts'])).toEqual([8, 8, 0, 0]);
    expect(Array.from(radar['days'].slice(0, 8))).toEqual([13, 173, 109, 13, 173, 109, 13, 173]);
    expect(radar['bands'][4]).toBeCloseTo(-5816.1382 / 1554.6475, 6);
    expect(Array.from(radar['days'].slice(8, 16))).toEqual(Array(8).fill(358));
  } finally {
    context.device.destroy();
  }
});

it('matches NumPy linspace at the two rounded-down interior positions in the 295-observation bin', () => {
  const context = createKernelAuditContext('tessera-subsampling');
  try {
    const props = makeProps(context, 1, 295);
    props.standardize = false;
    props.sentinel2!.mask = undefined;
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const kernel = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-s2-preprocess`)!;
    // Unmasked histories must gather directly. A constant-trip integer table fill can be lost on Metal.
    expect(kernel.source).not.toMatch(/\bvar\s+\w+\s*:\s*array<[ui]32,/);
    const opticalFrames = new Float32Array(295 * 11);
    for (let observation = 0; observation < 295; observation++) {
      opticalFrames[observation * 11 + 10] = observation + 1;
    }
    const counts = new Uint32Array(1);
    const days = new Float32Array(256);
    executeRecordedKernel(kernel, {
      opticalFrames,
      counts,
      days,
      bands: new Float32Array(256 * 10),
      invalidObservations: new Uint32Array(2)
    });
    expect(Array.from(counts)).toEqual([256]);
    expect([days[0], days[85], days[170], days[255]]).toEqual([1, 98, 196, 295]);
  } finally {
    context.device.destroy();
  }
});

it('keeps real zero-valued radar observations when masked in and skips masked-out frames', () => {
  const context = createKernelAuditContext('tessera-radar-masks');
  try {
    const props = makeProps(context, 2, 1, false, 4);
    props.standardize = false;
    props.sentinel2 = undefined;
    props.sentinel1Ascending = {...props.sentinel1Ascending!, mask: context.view('uint32', 4)};
    props.sentinel1Descending = {...props.sentinel1Descending!, mask: context.view('uint32', 4)};
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const kernel = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-s1-preprocess`)!;
    const counts = new Uint32Array(2);
    const days = new Float32Array(16);
    const bands = new Float32Array(32).fill(99);
    const invalidObservations = new Uint32Array(4);
    executeRecordedKernel(kernel, {
      ascendingFrames: Float32Array.of(0, 0, 100, 1, NaN, 0, NaN, 1, 0, 1, 1, 0),
      ascendingMask: Uint32Array.of(1, 0, 0, 0),
      descendingFrames: Float32Array.of(1, 1, 0, 0, 0, 200, NaN, 1, 0, 1, 1, 0),
      descendingMask: Uint32Array.of(0, 2, 0, 0),
      counts,
      days,
      bands,
      invalidObservations
    });
    expect(Array.from(counts)).toEqual([8, 0]);
    expect(Array.from(days)).toEqual([100, 200, 100, 200, 100, 200, 100, 200, ...Array(8).fill(0)]);
    expect(Array.from(bands)).toEqual(Array(32).fill(0));
    expect(Array.from(invalidObservations)).toEqual([0, 0, 0, 0]);
  } finally {
    context.device.destroy();
  }
});

it('packs ties to even, clamps the minimum scale and writes the invalid int8 sentinel', () => {
  const context = createKernelAuditContext('tessera-quantization');
  try {
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(makeProps(context, 3)).getCommandNodes(context.graph);
    const kernel = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-quantize`)!;
    const vectors = new Float32Array(3 * 128);
    vectors.set([127, 1.5, 2.5, -1.5]);
    vectors.fill(NaN, 2 * 128);
    const words = new Uint32Array(3 * 32);
    const scales = new Float32Array(3);
    executeRecordedKernel(kernel, {vectors, validity: Uint32Array.of(1, 1, 0), words, scales});
    expect(words[0]).toBe(0xfe02027f);
    expect(Array.from(words.slice(1, 64))).toEqual(Array(63).fill(0));
    expect(Array.from(words.slice(64))).toEqual(Array(32).fill(0x80808080));
    expect(Array.from(scales)).toEqual([1, Math.fround(Math.fround(1e-12) / 127), 0]);
  } finally {
    context.device.destroy();
  }
});

it('rejects separated views when quantization would read and write the same physical buffer', () => {
  const context = createKernelAuditContext('tessera-quantization-alias');
  try {
    const props = makeProps(context, 1);
    const shared = context.buffer(640);
    const vectors = context.graph.createDataView(shared, {format: 'float32', length: 128});
    const words = context.graph.createDataView(shared, {
      format: 'uint32',
      length: 32,
      byteOffset: 512
    });
    expect(
      () =>
        new GPUTesseraNanoEncoder({
          ...props,
          output: {...props.output, vectors, quantized: {...props.output.quantized!, words}}
        })
    ).toThrow(
      'tessera-nano-encoder outputs must not share buffers with inputs: output.quantized.words conflicts with output.vectors'
    );

    const sharedFlags = context.buffer(260);
    const validity = context.graph.createDataView(sharedFlags, {format: 'uint32', length: 1});
    const scales = context.graph.createDataView(sharedFlags, {
      format: 'float32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUTesseraNanoEncoder({
          ...props,
          output: {...props.output, validity, quantized: {...props.output.quantized!, scales}}
        })
    ).toThrow(
      'tessera-nano-encoder outputs must not share buffers with inputs: output.quantized.scales conflicts with output.validity'
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects invalid named-operation configuration before graph lowering', () => {
  const props = makeOperationProps();
  const cases: [Partial<TesseraNanoEncoderOperationProps>, string][] = [
    [
      {sentinel2: {observations: 'optical', observationCount: 513}},
      'sentinel2.observationCount must be an integer in [1, 512]'
    ],
    [
      {sentinel1Ascending: {observations: 'ascending', observationCount: 513}},
      'sentinel1Ascending.observationCount must be an integer in [1, 512]'
    ],
    [
      {sentinel1Descending: {observations: 'descending', observationCount: 0}},
      'sentinel1Descending.observationCount must be an integer in [1, 512]'
    ],
    [
      {
        sentinel1Ascending: {observations: 'ascending', observationCount: 300},
        sentinel1Descending: {observations: 'descending', observationCount: 300}
      },
      'sentinel1Ascending.observationCount + sentinel1Descending.observationCount must be an integer in [0, 512]'
    ],
    [{standardize: 0 as unknown as boolean}, 'standardize must be a boolean when supplied'],
    [
      {output: undefined as unknown as typeof props.output},
      'output must supply vectors, validity and status'
    ]
  ];
  for (const [changes, message] of cases) {
    expect(() => new GPUTesseraNanoEncoderOperation({...props, ...changes})).toThrow(
      `${CONTRIBUTOR_ID} ${message}`
    );
  }
});

it('rejects non-enumerable and inherited status destinations without evaluating their getters', () => {
  const context = createKernelAuditContext('tessera-status-descriptors');
  try {
    const props = makeProps(context);
    const named = makeOperationProps();
    const viewStatus = Object.defineProperty({...props.output.status}, 'overflow', {
      value: props.output.validity,
      enumerable: false
    });
    const namedStatus = Object.create(
      Object.defineProperty({}, 'overflow', {
        get() {
          throw new Error('unsupported destination getter ran');
        }
      })
    ) as typeof named.output.status;
    Object.defineProperty(namedStatus, 'invalidCount', {value: named.output.status.invalidCount});
    const message = 'tessera-nano-encoder output.status must supply only invalidCount';
    expect(
      () =>
        new GPUTesseraNanoEncoder({
          ...props,
          output: {...props.output, status: viewStatus}
        })
    ).toThrow(message);
    expect(
      () =>
        new GPUTesseraNanoEncoderOperation({
          ...named,
          output: {...named.output, status: namedStatus}
        })
    ).toThrow(message);

    class Status {
      get invalidCount() {
        return props.output.status.invalidCount;
      }
    }
    expect(
      () =>
        new GPUTesseraNanoEncoder({
          ...props,
          output: {...props.output, status: new Status()}
        })
    ).not.toThrow();
    const namedWithHiddenStatus = Object.defineProperty({}, 'invalidCount', {
      value: named.output.status.invalidCount
    }) as typeof named.output.status;
    const operation = new GPUTesseraNanoEncoderOperation({
      ...named,
      output: {...named.output, status: namedWithHiddenStatus}
    });
    expect(operation.getOutput('invalidCount')?.value).toBe('invalid');
  } finally {
    context.device.destroy();
  }
});

function makeOperationProps(): TesseraNanoEncoderOperationProps {
  return {
    pixelCount: 1,
    weights: 'model-weights',
    weightLayout: getTesseraNanoWeightLayout(),
    output: {vectors: 'embeddings', validity: 'valid', status: {invalidCount: 'invalid'}}
  };
}

it('centers large constant rows exactly in the affine and final LayerNorm kernels', () => {
  const context = createKernelAuditContext('tessera-layer-norm');
  try {
    const props = makeProps(context, 1);
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const weights = new Float32Array(props.weightLayout.elementCount);
    for (const [name, count, value] of [
      ['fusion.expand.bias', 576, 1_048_579],
      ['fusion.norm.weight', 576, 1],
      ['fusion.project.bias', 128, 1_048_579]
    ] as const) {
      const {offset} = props.weightLayout.tensors[name];
      weights.fill(value, offset, offset + count);
    }
    const affine = getWGSLKernelNodeRecord(
      context.graph,
      `${CONTRIBUTOR_ID}-fusion.norm-normalize`
    )!;
    const values = new Float32Array(576);
    executeRecordedKernel(affine, {values, weights});
    expect(Array.from(values)).toEqual(Array(576).fill(0));

    const publish = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-publish`)!;
    const vectors = new Float32Array(128).fill(99);
    const validity = new Uint32Array(1);
    const invalid = Uint32Array.of(99);
    executeRecordedKernel(publish, {
      weights,
      vectors,
      validity,
      invalid,
      values: new Float32Array(128),
      opticalCounts: Uint32Array.of(8),
      radarCounts: Uint32Array.of(0),
      invalidObservations: new Uint32Array(2)
    });
    expect(Array.from(vectors)).toEqual(Array(128).fill(0));
    expect(validity[0]).toBe(1);
    expect(invalid[0]).toBe(0);
  } finally {
    context.device.destroy();
  }
});

it('normalizes finite rows whose sum of squares exceeds float32 range', () => {
  const context = createKernelAuditContext('tessera-normalization-overflow');
  try {
    const props = makeProps(context, 1, 1);
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const weights = new Float32Array(props.weightLayout.elementCount);
    const tensors = props.weightLayout.tensors;
    for (const [name, count, magnitude] of [
      ['fusion.expand.bias', 576, 2 ** 61],
      ['fusion.project.bias', 128, 2 ** 61],
      ['s2.layer0.queryKeyValue.bias', 144, 2 ** 62]
    ] as const) {
      const {offset} = tensors[name];
      for (let channel = 0; channel < count; channel++) {
        weights[offset + channel] = channel % 2 === 0 ? magnitude : -magnitude;
      }
    }
    const queryKeyBias = tensors['s2.layer0.queryKeyValue.bias'].offset;
    weights.fill(-(2 ** 63), queryKeyBias + 144, queryKeyBias + 288);
    for (const name of ['fusion.norm.weight', 's2.layer0.queryNorm', 's2.layer0.keyNorm']) {
      const {offset, shape} = tensors[name];
      weights.fill(1, offset, offset + shape[0]);
    }

    const affine = getWGSLKernelNodeRecord(
      context.graph,
      `${CONTRIBUTOR_ID}-fusion.norm-normalize`
    )!;
    const values = new Float32Array(576);
    executeRecordedKernel(affine, {values, weights});
    expect(Array.from(values)).toEqual(
      Array.from({length: 576}, (_, channel) => 1 - (channel % 2))
    );

    const queryKey = getWGSLKernelNodeRecord(
      context.graph,
      `${CONTRIBUTOR_ID}-s2.layer0-query-key-normalize`
    )!;
    const projections = new Float32Array(8 * 432);
    executeRecordedKernel(queryKey, {values: projections, weights});
    expect(Array.from(projections.slice(0, 144))).toEqual(
      Array.from({length: 144}, (_, channel) => (channel % 2 === 0 ? 1 : -1))
    );
    expect(Array.from(projections.slice(144, 288))).toEqual(Array(144).fill(-1));

    const publish = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-publish`)!;
    const vectors = new Float32Array(128);
    const validity = new Uint32Array(1);
    const invalid = Uint32Array.of(99);
    executeRecordedKernel(publish, {
      weights,
      vectors,
      validity,
      invalid,
      values: new Float32Array(128),
      opticalCounts: Uint32Array.of(8),
      radarCounts: Uint32Array.of(0),
      invalidObservations: new Uint32Array(2)
    });
    expect(Array.from(vectors)).toEqual(
      Array.from({length: 128}, (_, channel) => (channel % 2 === 0 ? 1 : -1))
    );
    expect(validity[0]).toBe(1);
    expect(invalid[0]).toBe(0);
  } finally {
    context.device.destroy();
  }
});

it('flags nonfinite bands in selected observations and ignores the same band behind the mask', () => {
  const context = createKernelAuditContext('tessera-nonfinite-observation');
  try {
    const {pixelCount, opticalCount, optical, mask} = synthetic.edge;
    const props = makeProps(context, pixelCount, opticalCount);
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const kernel = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-s2-preprocess`)!;
    const invalidObservations = new Uint32Array(2 * pixelCount);
    const capacity = getTesseraNanoSequenceCapacity(opticalCount);
    executeRecordedKernel(kernel, {
      opticalFrames: Float32Array.from(optical, value => value ?? NaN),
      opticalMask: Uint32Array.from(mask),
      counts: new Uint32Array(pixelCount),
      invalidObservations,
      days: new Float32Array(pixelCount * capacity),
      bands: new Float32Array(pixelCount * capacity * 10)
    });
    expect(Array.from(invalidObservations)).toEqual([0, 0, 1, 0, 0, 0, 0, 0]);
  } finally {
    context.device.destroy();
  }
});

it('flags invalid days in retained optical frames and preserves the empty day-zero token', () => {
  const context = createKernelAuditContext('tessera-observation-days');
  try {
    const props = makeProps(context, 6, 1);
    recordWGSLKernelNodes(context.graph);
    new GPUTesseraNanoEncoder(props).getCommandNodes(context.graph);
    const kernel = getWGSLKernelNodeRecord(context.graph, `${CONTRIBUTOR_ID}-s2-preprocess`)!;
    const opticalFrames = new Float32Array(6 * 11);
    [0, 12.5, 366, 1, 365, NaN].forEach((day, pixel) => {
      opticalFrames[pixel * 11 + 10] = day;
    });
    const counts = new Uint32Array(6);
    const invalidObservations = new Uint32Array(12);
    const days = new Float32Array(48).fill(99);
    executeRecordedKernel(kernel, {
      opticalFrames,
      opticalMask: Uint32Array.of(1, 1, 1, 1, 1, 0),
      counts,
      invalidObservations,
      days,
      bands: new Float32Array(480)
    });
    expect(Array.from(counts)).toEqual([8, 8, 8, 8, 8, 0]);
    expect(Array.from(invalidObservations)).toEqual([1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    expect([days[24], days[32], days[40]]).toEqual([1, 365, 0]);
  } finally {
    context.device.destroy();
  }
});

function executeRecordedKernel(
  kernel: WGSLKernelNodeRecord,
  arrays: Readonly<Record<string, Float32Array | Uint32Array>>
) {
  const bindings = Object.fromEntries(
    new WgslReflect(kernel.source).storage.map(binding => [binding.binding, arrays[binding.name]])
  );
  new WgslExec(new WgslParser().parse(kernel.source)).dispatchWorkgroups(
    kernel.entryPoint,
    [...kernel.workgroups],
    {0: bindings},
    {constants: kernel.constants}
  );
}
