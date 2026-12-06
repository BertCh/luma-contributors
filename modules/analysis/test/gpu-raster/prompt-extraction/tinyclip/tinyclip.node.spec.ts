// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUTinyCLIPDetectionSelection,
  type GPUTinyCLIPDetectionSelectionProps
} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-detection-selection';
import {
  GPUTinyCLIPEncoder,
  type GPUTinyCLIPEncoderProps
} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-encoder';
import {getGPUTinyCLIPSelectionParameterValues} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-parameters';
import {addTinyCLIPPromptExtractionRecipe} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-prompt-extraction-recipe';
import {
  TinyCLIPTokenizer,
  type TinyCLIPTokenizerProps
} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/tinyclip-tokenizer';
import {
  createKernelAuditContext,
  getDeclaredNodes
} from '../../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../../utils/gpu-contributor-test-utils';
import {createInstanceRecipeFixture} from '../../instance-segmentation/instance-segmentation-fixture';
import {makeTinyCLIPEncoderFixture, makeTinyCLIPSelectionOutput} from './tinyclip-fixture';
import {
  encodeTinyCLIPReference,
  makeSeededTinyCLIPBoundaryPrompts,
  projectTinyCLIPImagePatches,
  projectTinyCLIPReference,
  selectTinyCLIPReference,
  TINYCLIP_BYTE_BOUNDARY_CASES,
  TINYCLIP_BYTE_BOUNDARY_MERGES,
  TINYCLIP_BYTE_BOUNDARY_VOCABULARY,
  TINYCLIP_TEST_MERGES,
  TINYCLIP_TEST_BLOCK,
  TINYCLIP_TEST_VOCABULARY
} from './tinyclip-oracle';

const TOKENIZER_PROPS: TinyCLIPTokenizerProps = {
  contextLength: 8,
  vocabularySize: 9,
  vocabulary: TINYCLIP_TEST_VOCABULARY,
  merges: TINYCLIP_TEST_MERGES,
  startTokenId: 1,
  endTokenId: 2,
  paddingTokenId: 0
};

it('tokenizes CLIP byte pieces by merge priority with explicit start, end and padding', () => {
  const tokenizer = new TinyCLIPTokenizer(TOKENIZER_PROPS);
  // bb merges before a+b. E + combining acute normalizes to é, whose UTF-8 bytes
  // C3 A9 map to Ã © in the reversible alphabet. Each decimal digit is a separate word.
  const full = tokenizer.tokenize('  ABBA   E\u0301! 12 RED  ');
  expect(Array.from(full.tokenIds)).toEqual([1, 4, 7, 8, 5, 6, 3, 2]);
  expect(Array.from(full.endTokenPosition)).toEqual([7]);
  expect(full.truncated).toBe(false);
  expect(Array.from(tokenizer.tokenize('red').tokenIds)).toEqual([1, 3, 2, 0, 0, 0, 0, 0]);
  expect(Array.from(tokenizer.tokenize('').tokenIds)).toEqual([1, 2, 0, 0, 0, 0, 0, 0]);
  const small = new TinyCLIPTokenizer({...TOKENIZER_PROPS, contextLength: 3});
  const truncated = small.tokenize('red abba');
  expect(Array.from(truncated.tokenIds)).toEqual([1, 3, 2]);
  expect(Array.from(truncated.endTokenPosition)).toEqual([2]);
  expect(truncated.truncated).toBe(true);
  expect(() => tokenizer.tokenize('?')).toThrow(
    /tinyclip-tokenizer vocabulary must supply a content token ID/
  );
  expect(() => tokenizer.tokenize('x'.repeat(1025))).toThrow(
    /tinyclip-tokenizer text.length.*1024/
  );
});

it('packs the shared byte boundary using CLIP word endings and ranked merges', () => {
  const props = {
    ...TOKENIZER_PROPS,
    vocabulary: TINYCLIP_BYTE_BOUNDARY_VOCABULARY,
    merges: TINYCLIP_BYTE_BOUNDARY_MERGES
  };
  const tokenizer = new TinyCLIPTokenizer({...props, contextLength: 4});
  for (const {text, tokenIds, endTokenPosition} of TINYCLIP_BYTE_BOUNDARY_CASES) {
    expect(tokenizer.tokenize(text)).toEqual({
      tokenIds: Uint32Array.from(tokenIds),
      endTokenPosition: Uint32Array.of(endTokenPosition),
      truncated: false
    });
  }

  const full = new TinyCLIPTokenizer({...props, contextLength: 5});
  // Adjacent punctuation forms one word. Rank zero consumes the second C2 before
  // rank one can join AC and C2. For the AE ending, only rank one can merge.
  expect(full.tokenize('\u00ac\u00ad')).toEqual({
    tokenIds: Uint32Array.of(1, 4, 6, 3, 2),
    endTokenPosition: Uint32Array.of(4),
    truncated: false
  });
  expect(full.tokenize('\u00ac\u00ae')).toEqual({
    tokenIds: Uint32Array.of(1, 4, 8, 7, 2),
    endTokenPosition: Uint32Array.of(4),
    truncated: false
  });
  expect(tokenizer.tokenize('\u00ac\u00ad')).toEqual({
    tokenIds: Uint32Array.of(1, 4, 6, 2),
    endTokenPosition: Uint32Array.of(3),
    truncated: true
  });
});

it('uses the literal boundary alphabet for seeded prompts at minimum, typical and maximum context', () => {
  for (const contextLength of [2, 9, 77]) {
    const tokenizer = new TinyCLIPTokenizer({
      ...TOKENIZER_PROPS,
      contextLength,
      vocabulary: TINYCLIP_BYTE_BOUNDARY_VOCABULARY,
      merges: TINYCLIP_BYTE_BOUNDARY_MERGES
    });
    for (const {text, tokenIds, endTokenPosition, truncated} of makeSeededTinyCLIPBoundaryPrompts(
      contextLength
    )) {
      expect(tokenizer.tokenize(text)).toEqual({
        tokenIds: Uint32Array.from(tokenIds),
        endTokenPosition: Uint32Array.of(endTokenPosition),
        truncated
      });
    }
    expect(tokenizer.tokenize(' '.repeat(1024)).tokenIds.slice(0, 2)).toEqual(Uint32Array.of(1, 2));
  }
  for (const merges of [[['a', '\0b']], [Array<string>(1).concat('b')]]) {
    expect(
      () =>
        new TinyCLIPTokenizer({
          ...TOKENIZER_PROPS,
          merges: merges as [string, string][]
        })
    ).toThrow(/^tinyclip-tokenizer merges\[0\] must contain two nonempty byte pieces without NUL$/);
  }
});

it('refuses malformed tokenizer layouts at construction', () => {
  const refusals: [Partial<TinyCLIPTokenizerProps>, RegExp][] = [
    [{contextLength: 1}, /contextLength.*77/],
    [{vocabularySize: 49409}, /vocabularySize.*49408/],
    [{startTokenId: -1}, /startTokenId.*8/],
    [{endTokenId: 9}, /endTokenId.*8/],
    [{paddingTokenId: -1}, /paddingTokenId.*8/],
    [{paddingTokenId: 2}, /must be distinct/],
    [
      {vocabulary: null as unknown as TinyCLIPTokenizerProps['vocabulary']},
      /vocabulary must be a record/
    ],
    [{vocabulary: {'': 3}}, /vocabulary keys must be nonempty/],
    [{vocabulary: {a: 9}}, /vocabulary\[a\].*8/],
    [{vocabulary: {a: 3, b: 3}}, /vocabulary\[b\].*unique/],
    [
      {merges: null as unknown as TinyCLIPTokenizerProps['merges']},
      /merges must be an ordered array/
    ],
    [{merges: [['a', '']]}, /merges\[0\].*two nonempty/],
    [
      {merges: [new Array<string>(2) as [string, string]]},
      /^tinyclip-tokenizer merges\[0\] must contain two nonempty byte pieces without NUL$/
    ],
    [
      {
        merges: [
          ['a', 'b'],
          ['a', 'b']
        ]
      },
      /merges\[1\].*unique/
    ]
  ];
  for (const [change, message] of refusals) {
    expect(() => new TinyCLIPTokenizer({...TOKENIZER_PROPS, ...change})).toThrow(message);
  }
});

it('distinguishes projection layout, unit normalization, masked pooling, and compact identities', () => {
  // [2, 1] times this square matrix is [3, 4]. Its norm is five.
  expect(
    projectTinyCLIPReference(
      [2, 1],
      [
        [1, 2],
        [1, 0]
      ]
    )
  ).toEqual({
    pooled: [3, 4],
    embedding: [0.6, 0.8]
  });
  const text = encodeTinyCLIPReference('text');
  const unmasked = encodeTinyCLIPReference('text', false);
  const repeatedFirstBlock = encodeTinyCLIPReference(
    'text',
    true,
    undefined,
    undefined,
    TINYCLIP_TEST_BLOCK
  );
  expect(
    Math.max(...text.embedding.map((value, index) => Math.abs(value - unmasked.embedding[index])))
  ).toBeGreaterThan(0.0005);
  expect(
    Math.max(
      ...text.embedding.map((value, index) => Math.abs(value - repeatedFirstBlock.embedding[index]))
    )
  ).toBeGreaterThan(0.0005);
  expect(Math.hypot(...text.embedding)).toBeCloseTo(1, 12);
  expect(Math.hypot(...encodeTinyCLIPReference('image').embedding)).toBeCloseTo(1, 12);
  const patches = projectTinyCLIPImagePatches();
  expect(patches[0]).toEqual([0.625, 2.125, -0.5, -0.125]);
  expect(patches[1][0]).toBe(-1.75);
  const expected = selectTinyCLIPReference(
    [1, 0],
    [
      [-1, 0],
      [0, 1],
      [1, 0],
      [1, 0]
    ],
    [700, 42, 901, 5],
    0,
    3
  );
  expect(expected).toEqual({
    scores: [-1, 0, 1, NaN],
    objectRows: [1, 2],
    objectIds: [42, 901],
    complete: 1
  });
  expect(selectTinyCLIPReference([1, 0], [[1, 0]], [42], 0, 1, [0]).complete).toBe(0);
  expect(() => getGPUTinyCLIPSelectionParameterValues(1.25)).toThrow(
    /tinyclip-detection-selection minimumSimilarity.*\[-1, 1\]/
  );
});

it('thresholds the rounded score at one and leaves infinite raw scores invalid', () => {
  const diagonal = Math.fround(Math.SQRT1_2);
  const roundedScore = 1 - 2 ** -24;
  const unit = [diagonal, diagonal];
  expect(selectTinyCLIPReference(unit, [unit], [42], 1, 1)).toEqual({
    scores: [roundedScore],
    objectRows: [],
    objectIds: [],
    complete: 1
  });
  expect(selectTinyCLIPReference(unit, [unit], [42], roundedScore, 1)).toEqual({
    scores: [roundedScore],
    objectRows: [0],
    objectIds: [42],
    complete: 1
  });
  expect(selectTinyCLIPReference([1, 0], [[Infinity, 0]], [42], 1, 1)).toEqual({
    scores: [NaN],
    objectRows: [],
    objectIds: [],
    complete: 0
  });
});

it('publishes a LayerNorm operand limit that bounds opposite-sign anchor subtraction', () => {
  const limit = GPUTinyCLIPEncoder.limits.maximumLayerNormOperandMagnitude;
  expect(Math.fround(limit - -limit)).toBe((2 - 2 ** -23) * 2 ** 127);
  expect(Math.fround(2e38 - -2e38)).toBe(Infinity);
  expect(limit).toBeLessThan(2e38);
});

it('validates encoder dimensions, formats, destinations and port snapshots at construction', () => {
  const {graph, device, view} = createKernelAuditContext('tinyclip-encoder');
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  try {
    const inputs = {
      floats: (_name: string, values: readonly number[]) => view('float32', values.length),
      integers: (_name: string, values: readonly number[]) => view('uint32', values.length)
    };
    function viewOutput<Format extends 'float32' | 'float32x4' | 'uint32'>(
      _name: string,
      format: Format,
      length: number
    ) {
      return view(format, length);
    }
    const text = makeTinyCLIPEncoderFixture('tinyclip-encoder', 'text', inputs, viewOutput);
    const image = makeTinyCLIPEncoderFixture('image-fixture', 'image', inputs, viewOutput);
    if (text.tower.kind !== 'text' || image.tower.kind !== 'image')
      throw new Error('Wrong fixture towers');
    const refusals: [Partial<GPUTinyCLIPEncoderProps>, RegExp][] = [
      [{modelWidth: 0}, /tinyclip-encoder modelWidth.*512/],
      [{headCount: 17}, /tinyclip-encoder headCount.*16/],
      [{headCount: 3}, /tinyclip-encoder headCount must divide modelWidth/],
      [{hiddenWidth: 2049}, /tinyclip-encoder hiddenWidth.*2048/],
      [{embeddingWidth: 513}, /tinyclip-encoder embeddingWidth.*512/],
      [{tower: {...text.tower, contextLength: 78}}, /tower.contextLength.*77/],
      [{tower: {...text.tower, vocabularySize: 49409}}, /tower.vocabularySize.*49408/],
      [{tower: {...text.tower, startTokenId: 9}}, /tower.startTokenId.*8/],
      [{tower: {...text.tower, endTokenId: 9}}, /tower.endTokenId.*8/],
      [{tower: {...text.tower, endTokenId: 1}}, /tower.endTokenId must differ/],
      [{tower: {...text.tower, tokenIds: view('uint32', 2)}}, /tower.tokenIds must have 4 rows/],
      [
        {tower: {...text.tower, endTokenPosition: view('uint32', 2)}},
        /tower.endTokenPosition must have 1 rows/
      ],
      [
        {tower: {...text.tower, tokenEmbedding: view('float32', 4)}},
        /tower.tokenEmbedding must have 36 rows/
      ],
      [{tower: {...image.tower, imageSize: 225}}, /tower.imageSize.*224/],
      [{tower: {...image.tower, patchSize: 33}}, /tower.patchSize.*32/],
      [{tower: {...image.tower, patchSize: 3}}, /tower.patchSize must divide/],
      [{tower: {...image.tower, imageSize: 30}}, /tower patch count.*196/],
      [{tower: {...image.tower, image: view('float32', 1)}}, /tower.image must have 48 rows/],
      [
        {tower: {...image.tower, patchEmbedding: view('float32', 1)}},
        /tower.patchEmbedding must have 48 rows/
      ],
      [
        {tower: {...image.tower, classEmbedding: view('float32', 1)}},
        /tower.classEmbedding must have 4 rows/
      ],
      [{blocks: []}, /blocks.length.*12/],
      [{blocks: Array.from({length: 13}, () => text.blocks[0])}, /blocks.length.*12/],
      [
        {
          blocks: [
            {
              ...text.blocks[0],
              feedForwardExpansion: {
                ...text.blocks[0].feedForwardExpansion,
                weights: view('float32', 1)
              }
            }
          ]
        },
        /blocks\[0\].feedForwardExpansion.weights must have 12 rows/
      ],
      [
        {outputNorm: {...text.outputNorm, scale: view('float32', 3)}},
        /outputNorm.scale must have 4 rows/
      ],
      [{parameters: view('float32', 2)}, /parameters must have 1 rows/],
      [{positionEmbedding: view('float32', 3)}, /positionEmbedding must have 16 rows/],
      [
        {projection: view('uint32', 12) as unknown as typeof text.projection},
        /projection must be packed.*float32/
      ],
      [
        {output: {...text.output, embedding: text.output.pooledEmbedding}},
        /output.pooledEmbedding conflicts with output.embedding/
      ],
      [
        {
          output: {
            ...text.output,
            status: undefined
          } as unknown as GPUTinyCLIPEncoderProps['output']
        },
        /tinyclip-encoder output.status must supply the complete scalar view/
      ],
      [
        {output: {...text.output, status: {complete: view('uint32', 2)}}},
        /output.status.complete must have 1 rows/
      ]
    ];
    for (const [change, message] of refusals) {
      expect(() => new GPUTinyCLIPEncoder({...text, ...change})).toThrow(message);
    }
    const textEncoder = new GPUTinyCLIPEncoder(text);
    text.modelWidth = 0;
    text.blocks = [];
    text.tower.contextLength = 77;
    const nodes = textEncoder.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(textEncoder.estimatedCommandNodeCount);
    const shaders = getGPUCommandNodeKernelSources(nodes).map(kernel => kernel.source);
    const mask = shaders.find(source => source.includes('let queryRow = index / 4u;'))!;
    expect(mask).toContain('bitcast<f32>(select(0u, 0xff800000u, keyRow > queryRow))');
    expect(mask).not.toContain('bitcast<f32>(0xff800000u)');
    expect(new WgslReflect(mask).entry.compute).toHaveLength(1);
    const pool = shaders.find(source => source.includes('invalidTokens'))!;
    expect(pool).toContain('endPosition * 4u');
    expect(pool).toContain(
      'if (lane == 0u && !valid) { modelComplete[modelCompleteOffset] = 0u; }'
    );
    expect(new WgslReflect(pool).entry.compute).toHaveLength(1);
    const split = shaders.find(source =>
      source.includes('queryHeads[queryHeadsOffset + headIndex]')
    )!;
    expect(split).toContain('(head * 4u + row) * 2u + headChannel');
    const imageEncoder = new GPUTinyCLIPEncoder(image);
    expect(imageEncoder.getCommandNodes(graph).length).toBeLessThanOrEqual(
      imageEncoder.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('validates the detector candidate capacity and each selection port at construction', () => {
  const {graph, device, view} = createKernelAuditContext('tinyclip-selection');
  const props: GPUTinyCLIPDetectionSelectionProps = {
    embeddingWidth: 3,
    detections: {boxes: view('float32x4', 2), status: {count: view('uint32', 1)}},
    text: {embedding: view('float32', 3), status: {complete: view('uint32', 1)}},
    imageEmbeddings: view('float32', 6),
    imageComplete: view('uint32', 2),
    objectIds: view('uint32', 2),
    parameters: view('float32', 1),
    output: makeTinyCLIPSelectionOutput((_name, format, length) => view(format, length), 2)
  };
  try {
    const refusals: [Partial<GPUTinyCLIPDetectionSelectionProps>, RegExp][] = [
      [{embeddingWidth: 0}, /embeddingWidth.*512/],
      [{detections: {boxes: view('float32x4', 9)}}, /detections.boxes.length.*8/],
      [
        {detections: {...props.detections, status: {count: view('uint32', 2)}}},
        /detections.status.count must have 1 rows/
      ],
      [
        {detections: {...props.detections, status: {invalidCount: view('uint32', 2)}}},
        /detections.status.invalidCount must have 1 rows/
      ],
      [
        {detections: {...props.detections, status: {invalidCount: props.output.status.complete}}},
        /output.status.complete conflicts with detections.status.invalidCount/
      ],
      [
        {detections: {...props.detections, queryIds: view('uint32', 2)}},
        /detections.pixelBoxes must supply original tile pixels/
      ],
      [
        {detections: {...props.detections, pixelBoxes: view('float32x4', 1)}},
        /detections.pixelBoxes must have 2 rows/
      ],
      [
        {detections: {...props.detections, pixelBoxes: props.output.boxes}},
        /output.boxes conflicts with detections.pixelBoxes/
      ],
      [{text: {...props.text, embedding: view('float32', 4)}}, /text.embedding must have 3 rows/],
      [
        {text: {...props.text, status: {complete: view('uint32', 2)}}},
        /text.status.complete must have 1 rows/
      ],
      [{imageEmbeddings: view('float32', 5)}, /imageEmbeddings must have 6 rows/],
      [{imageComplete: view('uint32', 1)}, /imageComplete must have 2 rows/],
      [{objectIds: view('uint32', 1)}, /objectIds must have 2 rows/],
      [{parameters: view('float32', 2)}, /parameters must have 1 rows/],
      [{output: {...props.output, boxes: view('float32x4', 1)}}, /output.boxes must have 2 rows/],
      [{output: {...props.output, scores: view('float32', 1)}}, /output.scores must have 2 rows/],
      [
        {output: {...props.output, objectRows: view('uint32', 1)}},
        /output.objectRows must have 2 rows/
      ],
      [
        {output: {...props.output, objectIds: props.objectIds}},
        /output.objectIds conflicts with objectIds/
      ],
      [
        {output: {...props.output, objectIds: props.output.objectRows}},
        /output.objectIds conflicts with output.objectRows/
      ],
      [
        {
          output: {
            ...props.output,
            status: undefined
          } as unknown as GPUTinyCLIPDetectionSelectionProps['output']
        },
        /tinyclip-detection-selection output.status must supply count, requiredCount, overflow and complete scalar views/
      ],
      [
        {output: {...props.output, status: {...props.output.status, overflow: view('uint32', 2)}}},
        /output.status.overflow must have 1 rows/
      ]
    ];
    for (const [change, message] of refusals) {
      expect(() => new GPUTinyCLIPDetectionSelection({...props, ...change})).toThrow(message);
    }
    const selection = new GPUTinyCLIPDetectionSelection(props);
    expect(selection.getCommandNodes(graph).length).toBeLessThanOrEqual(
      selection.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('refuses grounding destinations that alias lazily resolved MobileSAM weights and ignores unused getters', () => {
  const context = createKernelAuditContext('tinyclip-lazy-weights');
  const {graph, device, view} = context;
  const fixture = createInstanceRecipeFixture(device, 2, graph);
  try {
    const {props} = fixture;
    const weightName = 'image_encoder.patch_embed';
    const weight = props.weights[weightName];
    function lazyWeights(target: typeof props.weights) {
      return new Proxy(target, {
        get(source, key) {
          if (typeof key === 'string' && Object.hasOwn(props.weights, key))
            return props.weights[key];
          return Reflect.get(source, key);
        }
      });
    }
    const hidden = lazyWeights({});
    expect(Object.keys(hidden)).toHaveLength(0);
    const output = makeTinyCLIPSelectionOutput((_name, format, length) => view(format, length), 2);
    const grounding = {
      embeddingWidth: 2,
      text: {embedding: view('float32', 2), status: {complete: view('uint32', 1)}},
      imageEmbeddings: view('float32', 4),
      imageComplete: view('uint32', 2),
      objectIds: view('uint32', 2),
      parameters: view('float32', 1),
      output
    };
    const scores = graph.createDataView(weight.buffer, {
      format: 'float32',
      length: 2,
      byteOffset: weight.byteOffset
    });
    expect(() =>
      addTinyCLIPPromptExtractionRecipe(graph, {
        ...props,
        weights: hidden,
        grounding: [undefined, {...grounding, output: {...output, scores}}]
      })
    ).toThrow(
      /grounding\[1\].output.scores conflicts with instance.inputs.weights.image_encoder.patch_embed/
    );
    expect(getDeclaredNodes(context)).toHaveLength(0);

    const [explicit, detected] = props.tiles;
    const detections = detected.detections!;
    expect(() =>
      addTinyCLIPPromptExtractionRecipe(graph, {
        ...props,
        tiles: [
          explicit,
          {
            ...detected,
            detections: {
              ...detections,
              status: {
                ...detections.status,
                invalidCount: props.output.status.labeling.invalidCount
              }
            }
          }
        ],
        grounding: [undefined, grounding]
      })
    ).toThrow(
      /instance.output.status.labeling.invalidCount conflicts with grounding\[1\].detections.status.invalidCount/
    );
    expect(getDeclaredNodes(context)).toHaveLength(0);

    const unrelated = () => {
      throw new Error('Unused metadata getter was read');
    };
    const weights = lazyWeights(
      Object.defineProperty({}, 'metadata', {get: unrelated, enumerable: true})
    );
    const prompts = explicit.prompts!.map(prompt =>
      Object.defineProperty({...prompt}, 'metadata', {get: unrelated, enumerable: true})
    );
    const result = addTinyCLIPPromptExtractionRecipe(graph, {
      ...props,
      weights,
      tiles: [{...explicit, prompts}, detected],
      grounding: [undefined, grounding]
    });
    expect(result.outputs.selections[1]?.scores).toBe(output.scores);
    expect(getDeclaredNodes(context).length).toBeGreaterThan(0);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});
