// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURasterGalileoEncoder,
  type GPURasterGalileoEncoderProps
} from '../../../src/raster-analysis/galileo-encoder/gpu-raster-galileo-encoder';
import {
  GPURasterGalileoEncoderOperation,
  type GPURasterGalileoEncoderOperationProps
} from '../../../src/raster-analysis/galileo-encoder/gpu-raster-galileo-encoder-operation';
import {
  getGalileoEncoderGroupBands,
  getGPURasterGalileoEncoderParameterValues,
  type GalileoEncoderGroup,
  type GalileoEncoderModel
} from '../../../src/raster-analysis/galileo-encoder/galileo-parameters';
import {getGalileoPatchResampling} from '../../../src/raster-analysis/galileo-encoder/galileo-patch-weights';
import {
  getGalileoEncoderWeightLength,
  loadGalileoEncoderSafetensors,
  planGalileoWeights
} from '../../../src/raster-analysis/galileo-encoder/galileo-weights';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  computeGalileoReference,
  createGalileoReferenceCheckpoint,
  createGalileoTinyReferenceInput,
  getUnitPatchProjectionFactor,
  serializeGalileoReferenceCheckpoint
} from './galileo-reference';
import tinyUpstream from './galileo-tiny-upstream.json';

const ID = 'raster-galileo-encoder';

function createGalileoAuditContext(id: string): KernelAuditContext {
  const context = createKernelAuditContext(id);
  // Match the WebGPU limits supplied by the shared neural kernel audit fixtures.
  Object.assign(context.device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  return context;
}

function makeProps(
  context: KernelAuditContext,
  width = 16,
  timeCount = 2
): GPURasterGalileoEncoderProps {
  const pixelCount = width ** 2;
  const patchCount = (width / 8) ** 2;
  return {
    model: 'nano',
    grid: {width, height: width, affine: [10, 2, 100, 3, -10, 200], pixelInterpretation: 'point'},
    patchSize: 8,
    timeCount,
    groups: {
      NDVI: [
        {
          id: 'ndvi',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', pixelCount * timeCount)},
          validity: context.view('uint32', pixelCount * timeCount)
        }
      ]
    },
    months: context.view('uint32', timeCount),
    parameters: context.view('float32', 1),
    weights: context.view('float32', getGalileoEncoderWeightLength('nano', 8)),
    output: {
      patches: {
        vectors: context.view('float32', patchCount * 128),
        validity: context.view('uint32', patchCount)
      },
      pixels: {
        vectors: context.view('float32', pixelCount * 128),
        validity: context.view('uint32', pixelCount)
      },
      status: {complete: context.view('uint32', 1)}
    }
  };
}

it('refuses invalid construction shapes, bands, lengths and writable destinations by name', () => {
  const context = createKernelAuditContext('galileo-construction');
  try {
    const props = makeProps(context);
    const {grid, output} = props;
    const band = props.groups.NDVI![0];
    const cases: [Partial<GPURasterGalileoEncoderProps>, string][] = [
      [{model: 'base' as GalileoEncoderModel}, 'model must be nano or tiny'],
      [{patchSize: 0}, 'patchSize must be an integer in [1, 8]'],
      [{patchSize: 9}, 'patchSize must be an integer in [1, 8]'],
      [{timeCount: 25}, 'timeCount must be an integer in [1, 24]'],
      [{grid: null as unknown as typeof grid}, 'grid must supply raster metadata'],
      [{grid: {...grid, width: 257}}, 'grid.width must be an integer in [8, 256]'],
      [{grid: {...grid, height: 8}}, 'grid.height must equal grid.width'],
      [{grid: {...grid, width: 15, height: 15}}, 'grid.width must be divisible by patchSize'],
      [
        {grid: {...grid, affine: [NaN, 0, 0, 0, 1, 0]}},
        'grid.affine must contain six finite numbers'
      ],
      [{grid: {...grid, affine: [1, 0, 0, 1, 0, 0]}}, 'grid must supply valid raster metadata'],
      [
        {grid: {...grid, pixelInterpretation: 'cell' as unknown as 'point'}},
        'grid.pixelInterpretation must be area or point'
      ],
      [{groups: null as unknown as typeof props.groups}, 'groups must supply Galileo input bands'],
      [
        {groups: {other: []} as typeof props.groups},
        'groups.other must name a Galileo input group'
      ],
      [{groups: {NDVI: null as unknown as [typeof band]}}, 'groups.NDVI must be an array of bands'],
      [{groups: {NDVI: []}}, 'groups.NDVI must have 1 rows'],
      [
        {groups: {NDVI: [null as unknown as typeof band]}},
        'groups.NDVI[0] must supply a normalized float32 buffer band'
      ],
      [
        {groups: {NDVI: [{...band, storage: null as unknown as typeof band.storage}]}},
        'groups.NDVI[0] must supply a normalized float32 buffer band'
      ],
      [{groups: {NDVI: [{...band, scale: 2}]}}, 'groups.NDVI[0].scale must equal 1'],
      [{groups: {NDVI: [{...band, offset: 2}]}}, 'groups.NDVI[0].offset must equal 0'],
      [
        {groups: {NDVI: [{...band, noDataValue: Infinity}]}},
        'groups.NDVI[0].noDataValue must be finite in float32 or NaN'
      ],
      [
        {
          groups: {
            NDVI: [{...band, storage: {kind: 'buffer', values: context.view('float32', 511)}}]
          }
        },
        'groups.NDVI[0].storage.values must have 512 rows'
      ],
      [
        {groups: {NDVI: [{...band, validity: context.view('uint32', 511)}]}},
        'groups.NDVI[0].validity must have 512 rows'
      ],
      [{groups: {}}, 'groups token count must be an integer in [1, 1536]'],
      [
        {
          grid: {...grid, width: 256, height: 256},
          timeCount: 2,
          groups: {
            NDVI: [
              {
                ...band,
                storage: {kind: 'buffer', values: context.view('float32', 131072)},
                validity: undefined
              }
            ]
          }
        },
        'groups token count must be an integer in [1, 1536]'
      ],
      [{months: undefined}, 'months must contain one calendar month per timeCount'],
      [{months: context.view('uint32', 1)}, 'months must have 2 rows'],
      [
        {months: context.view('float32', 2) as unknown as GraphDataView<'uint32'>},
        'months must be packed'
      ],
      [{parameters: context.view('float32', 2)}, 'parameters must have 1 rows'],
      [{weights: context.view('float32', 1)}, `weights must have ${props.weights.length} rows`],
      [
        {output: null as unknown as typeof output},
        'output must supply patches and status.complete'
      ],
      [
        {output: {...output, patches: null as unknown as typeof output.patches}},
        'output.patches must supply vectors and validity'
      ],
      [
        {output: {...output, patches: {...output.patches, validity: context.view('uint32', 3)}}},
        'output.patches.validity must have 4 rows'
      ],
      [
        {output: {...output, pixels: {...output.pixels!, vectors: context.view('float32', 1)}}},
        'output.pixels.vectors must have 32768 rows'
      ],
      [
        {output: {...output, status: null as unknown as typeof output.status}},
        'output.status must supply complete'
      ],
      [
        {output: {...output, status: {...output.status, complete: context.view('uint32', 2)}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {
              ...output.status,
              invalidCount: context.view('uint32', 1)
            } as typeof output.status
          }
        },
        'output.status.invalidCount has no writer'
      ],
      [
        {output: {...output, patches: {...output.patches, vectors: band.storage.values}}},
        'outputs must not share buffers with inputs'
      ]
    ];
    for (const [fields, message] of cases) {
      expect(() => new GPURasterGalileoEncoder({...props, ...fields})).toThrow(`${ID} ${message}`);
    }
    const sameBuffer = context.graph.createDataView(output.patches.vectors.buffer, {
      format: 'uint32',
      length: 4
    });
    expect(
      () =>
        new GPURasterGalileoEncoder({
          ...props,
          output: {...output, patches: {...output.patches, validity: sameBuffer}}
        })
    ).toThrow(`${ID} output.patches.vectors`);
  } finally {
    context.device.destroy();
  }
});

it('snapshots the geometry and nested ports and declares a bounded four-block Nano graph', () => {
  const context = createGalileoAuditContext('galileo-declaration');
  try {
    const props = makeProps(context);
    const projectionJson = {id: {authority: 'EPSG', code: 32632}};
    props.grid.coordinateReferenceSystem = {projectionJson};
    const contributor = new GPURasterGalileoEncoder(props);
    projectionJson.id.code = 32633;
    props.grid.width = 8;
    props.patchSize = 1;
    props.output.pixels = undefined;
    props.groups = {};
    recordWGSLKernelNodes(context.graph);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(contributor.dimensions).toBe(128);
    expect(contributor.patchGrid).toMatchObject({
      width: 2,
      height: 2,
      affine: [80, 16, 142, 24, -80, 175.5]
    });
    expect(contributor.pixelGrid.width).toBe(16);
    for (const grid of [contributor.pixelGrid, contributor.patchGrid]) {
      expect(grid.coordinateReferenceSystem?.projectionJson).toEqual({
        id: {authority: 'EPSG', code: 32632}
      });
    }
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.workload?.operation === 'GPUMatMul')).toHaveLength(17);
    expect(nodes.some(node => node.id === `${ID}-pixel-vectors`)).toBe(true);
    const gather = getWGSLKernelNodeRecord(context.graph, `${ID}-NDVI-gather-0`)?.source;
    expect(gather).toContain('(row * 16u + column) * 2u + token % 2u');
    const mask = getWGSLKernelNodeRecord(context.graph, `${ID}-NDVI-mask`)?.source;
    expect(mask).toContain('0xff800000u');
    const norm = getWGSLKernelNodeRecord(context.graph, `${ID}-final-norm`)?.source;
    expect(norm).toContain('sqrt(1e-5)');
    const pool = getWGSLKernelNodeRecord(context.graph, `${ID}-pool`)?.source;
    expect(pool).toContain('count > 0u && finite(total)');
    const initializer = nodes.findIndex(node => node.id === `${ID}-initialize-complete`);
    expect(initializer).toBeGreaterThanOrEqual(0);
    for (let block = 0; block < 4; block++) {
      const name = `${ID}-block-${block}-attention-output`;
      expect(nodes.findIndex(node => node.id === name)).toBeGreaterThan(initializer);
      const publication = getWGSLKernelNodeRecord(context.graph, name)?.source;
      expect(publication).toContain('attentionMaskOffset + token');
      expect(publication).toContain(
        'attentionComplete[attentionCompleteOffset] == 0u && !finite(value)'
      );
      expect(publication).toContain('atomicAnd(&complete[completeOffset], 0u)');
    }
  } finally {
    context.device.destroy();
  }
});

it('checks device binding limits before creating nodes or contributor scratch', () => {
  const context = createGalileoAuditContext('galileo-limits');
  try {
    const contributor = new GPURasterGalileoEncoder(makeProps(context));
    const largeTile = new GPURasterGalileoEncoder(makeProps(context, 128, 4));
    const limits = context.device.limits;
    Object.defineProperty(context.device, 'limits', {
      configurable: true,
      value: {...limits, maxStorageBuffersPerShaderStage: 7}
    });
    const before = getAuditResourceCounts(context);
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(`${ID} storage buffer count`);
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device, 'limits', {
      configurable: true,
      value: {...limits, maxBindingsPerBindGroup: 7}
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      `${ID} bindings per bind group must be at most 7`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device, 'limits', {
      configurable: true,
      value: {...limits, maxStorageBufferBindingSize: 32 * 1024 ** 2}
    });
    expect(() => context.graph.add(largeTile)).toThrow(
      `${ID} attention summary scratch needs 39845888 bytes in one binding`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    context.graph.add(contributor);
    expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before.nodes);
  } finally {
    context.device.destroy();
  }
});

it('allows disjoint output ranges for separate dispatches and refuses read/write aliases', () => {
  const context = createGalileoAuditContext('galileo-output-ranges');
  try {
    const props = makeProps(context);
    const {output} = props;
    const byteLength = output.patches.vectors.length * 4;
    const buffer = context.buffer(byteLength + 256);
    const vectors = context.graph.createDataView(buffer, {
      format: 'float32',
      length: byteLength / 4
    });
    const complete = context.graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: byteLength,
      length: 1
    });
    const aliased = {...output, patches: {...output.patches, vectors}, status: {complete}};
    expect(
      new GPURasterGalileoEncoder({...props, output: aliased}).getCommandNodes(context.graph).length
    ).toBeGreaterThan(0);
    const overlapping = context.graph.createDataView(buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPURasterGalileoEncoder({
          ...props,
          output: {...aliased, status: {complete: overlapping}}
        })
    ).toThrow('logical byte ranges must not overlap');
    const validity = context.graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: byteLength,
      length: 4
    });
    expect(
      () =>
        new GPURasterGalileoEncoder({
          ...props,
          output: {...output, patches: {vectors, validity}}
        })
    ).toThrow(
      `${ID} output.patches.vectors must not share a buffer with read-only output.patches.validity`
    );
  } finally {
    context.device.destroy();
  }
});

it('preflights named operation ports and exposes the full Tiny patch width', () => {
  const props: GPURasterGalileoEncoderOperationProps = {
    model: 'tiny',
    patchSize: 1,
    timeCount: 2,
    grid: {width: 2, height: 2, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    groups: {S1: [{values: 'vv'}, {values: 'vh', validity: 'vh-validity'}]},
    weights: 'weights',
    months: 'months',
    parameters: 'parameters',
    output: {patches: {vectors: 'embeddings', validity: 'validity'}, status: {complete: 'complete'}}
  };
  const operation = new GPURasterGalileoEncoderOperation(props);
  expect(operation.outputs['patches.vectors']).toEqual({
    format: 'float32',
    value: 'embeddings',
    length: 768
  });
  expect(() => new GPURasterGalileoEncoderOperation({...props, months: undefined})).toThrow(
    `${ID} months must name a graph value`
  );
  expect(() => new GPURasterGalileoEncoderOperation({...props, weights: 'embeddings'})).toThrow(
    `${ID} outputs.patches.vectors must name a graph value`
  );
});

it('packs the original filter, fused QKV and independently derived 8-to-1 filter', () => {
  const {tensors, width} = createGalileoReferenceCheckpoint('nano');
  const checkpoint = serializeGalileoReferenceCheckpoint(tensors);
  const baseWeights = loadGalileoEncoderSafetensors(checkpoint, 'nano', 8);
  const baseLayout = planGalileoWeights(ID, 'nano', 8);
  expect(baseWeights.length).toBe(getGalileoEncoderWeightLength('nano', 8));
  const projection = 'space_time_embed.NDVI.proj.weight';
  const base = baseLayout.tensors.get(projection)!.offset;
  expect(baseWeights[base + width]).toBe(Math.fround(0.45));
  expect(baseWeights[base + 56 * width + 1]).toBe(Math.fround(-0.35));
  expect(baseWeights[base + 8 * width]).toBe(0);
  const queryKeyValue = baseLayout.tensors.get('blocks.0.attn.qkv.weight')!.offset;
  // Block zero uses strength 1/4 and query factor 5/8.
  expect(baseWeights[queryKeyValue]).toBe(Math.fround(0.425));
  expect(baseWeights[queryKeyValue + 4 * width]).toBe(Math.fround(-0.52));
  expect(baseWeights[queryKeyValue + 8 * width]).toBe(Math.fround(0.335));

  const unitWeights = loadGalileoEncoderSafetensors(checkpoint, 'nano', 1);
  const unit = planGalileoWeights(ID, 'nano', 1).tensors.get(projection)!.offset;
  expect(unitWeights[unit]).toBeCloseTo(
    0.45 * getUnitPatchProjectionFactor(0) * getUnitPatchProjectionFactor(1),
    6
  );
  expect(unitWeights[unit + 1]).toBeCloseTo(
    -0.35 * getUnitPatchProjectionFactor(7) * getUnitPatchProjectionFactor(0),
    6
  );
  expect(() => loadGalileoEncoderSafetensors(checkpoint, 'tiny', 8)).toThrow(
    `${ID} weights.pos_embed must have shape [24, 48]`
  );
  expect(() => loadGalileoEncoderSafetensors(new Uint8Array(7), 'nano', 8)).toThrow(
    `${ID} weights must be a valid safetensors file`
  );
  const position = tensors.get('pos_embed')!;
  tensors.set('pos_embed', {...position, terms: [[0, Infinity]]});
  expect(() =>
    loadGalileoEncoderSafetensors(serializeGalileoReferenceCheckpoint(tensors), 'nano', 8)
  ).toThrow(`${ID} weights.pos_embed must contain finite values`);
  expect(getGalileoEncoderGroupBands('S2_RGB')).toEqual(['B2', 'B3', 'B4']);
  expect(() => getGalileoEncoderGroupBands('radar' as GalileoEncoderGroup)).toThrow(
    `${ID} groups.radar must name a Galileo input group`
  );
  expect(Array.from(getGPURasterGalileoEncoderParameterValues())).toEqual([10]);
  expect(() => getGPURasterGalileoEncoderParameterValues(0)).toThrow(
    `${ID} inputResolutionMeters must be in [0.001, 1000000] meters`
  );
});

it('uses the pseudoinverse of the antialiased resize for both output coordinates', () => {
  // Keys cubic sampled at distances 1/8, 3/8, 5/8, 7/8, 9/8 and 11/8 from
  // the first centre. Both resize rows sum to 3832 before normalization.
  const first = [745, 987, 987, 745, 399, 93, -49, -75];
  const second = [...first].reverse();
  const squaredNorm = first.reduce((sum, value) => sum + value ** 2, 0);
  const cross = first.reduce((sum, value, index) => sum + value * second[index], 0);
  const determinant = squaredNorm ** 2 - cross ** 2;
  const actual = getGalileoPatchResampling(2);
  // Closed-form inversion of the symmetric 2×2 Gram matrix, independent of the loader's QR.
  for (let index = 0; index < 8; index++) {
    expect(actual[0][index]).toBeCloseTo(
      (3832 * (squaredNorm * first[index] - cross * second[index])) / determinant,
      12
    );
    expect(actual[1][index]).toBeCloseTo(
      (3832 * (squaredNorm * second[index] - cross * first[index])) / determinant,
      12
    );
  }
});

it('has a closed-form single-token normalization and reports all-missing patches', () => {
  const model = createGalileoReferenceCheckpoint('nano');
  for (const [name, tensor] of model.tensors) {
    if (
      name.startsWith('blocks.') ||
      name === 'static_embed.LS.bias' ||
      name === 'st_channel_embed' ||
      name === 'norm.bias'
    ) {
      model.tensors.set(name, {...tensor, terms: []});
    }
  }
  const gain = model.tensors.get('norm.weight')!;
  model.tensors.set('norm.weight', {...gain, terms: []});
  const values = Float32Array.of(1);
  const input = {
    width: 8,
    patchSize: 8 as const,
    resolution: 10,
    months: [],
    groups: {LS: [{values}]}
  };
  const {vectors, validity, complete} = computeGalileoReference(model, input);
  const slope = Math.fround(-0.6);
  const mean = slope / 128;
  const variance = (slope ** 2 * 127) / 128 ** 2;
  const scale = Math.sqrt(variance + 1e-5);
  expect(vectors[0]).toBeCloseTo((slope - mean) / scale, 5);
  expect(vectors[127]).toBeCloseTo(-mean / scale, 6);
  expect(Array.from(validity)).toEqual([1]);
  expect(complete).toBe(1);
  values[0] = NaN;
  const missing = computeGalileoReference(model, input);
  expect(missing.vectors.every(Number.isNaN)).toBe(true);
  expect(Array.from(missing.validity)).toEqual([0]);
  expect(missing.complete).toBe(0);
});

it('excludes a no-data marker after rounding it to the stored float32 precision', () => {
  const result = computeGalileoReference(createGalileoReferenceCheckpoint('nano'), {
    width: 8,
    patchSize: 8,
    resolution: 10,
    months: [],
    groups: {LS: [{values: Float32Array.of(0.1), noDataValue: 0.1}]}
  });
  expect(Array.from(result.validity)).toEqual([0]);
  expect(result.vectors.every(Number.isNaN)).toBe(true);
  expect(result.complete).toBe(0);
});

it('agrees with the pinned Tiny encoder and distinguishes omission of each transformer block', () => {
  const model = createGalileoReferenceCheckpoint('tiny');
  const input = createGalileoTinyReferenceInput();
  const distanceFromUpstream = (vectors: Float32Array) => {
    let maximum = 0;
    for (const [patch, expected] of tinyUpstream.vectors.entries()) {
      const row = vectors.subarray(patch * model.width, (patch + 1) * model.width);
      if (expected === null) {
        expect(row.every(Number.isNaN)).toBe(true);
        continue;
      }
      for (const [channel, value] of expected.entries()) {
        maximum = Math.max(maximum, Math.abs(row[channel] - value));
      }
    }
    return maximum;
  };
  expect(distanceFromUpstream(computeGalileoReference(model, input).vectors)).toBeLessThan(4e-4);
  for (let block = 0; block < model.depth; block++) {
    expect(
      distanceFromUpstream(computeGalileoReference(model, input, block).vectors)
    ).toBeGreaterThan(1e-2);
  }
  const substituted = {...model, tensors: new Map(model.tensors)};
  for (const [name, tensor] of model.tensors) {
    if (name.startsWith('blocks.3.')) {
      substituted.tensors.set(name.replace('blocks.3.', 'blocks.4.'), tensor);
    }
  }
  expect(distanceFromUpstream(computeGalileoReference(substituted, input).vectors)).toBeGreaterThan(
    1e-2
  );
});
