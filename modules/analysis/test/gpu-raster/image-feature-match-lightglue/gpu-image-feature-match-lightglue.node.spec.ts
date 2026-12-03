// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUImageFeatureMatchLightGlue,
  GPUImageFeatureMatchLightGlueOperation,
  type GPUImageFeatureMatchLightGlueProps,
  type ImageFeatureMatchLightGlueOperationProps,
  getGPUImageFeatureMatchLightGlueParameterValues,
  readGPUImageFeatureMatchLightGlueSafetensors
} from '../../../src/raster-analysis/image-feature-match-lightglue/index';
import {
  ALIKED_WEIGHTS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS,
  type WeightLayout
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {extractAlikedOnCPU, refineAlikedKeypoint, sample} from './aliked-reference';
import {
  filterLightGlueAssignments,
  lightGlueDepthConverged,
  matchLightGlueOnCPU,
  rotateLightGluePair
} from './lightglue-reference';
import {
  band,
  getAdaptiveFixture,
  getFlatScoreFixtureWeights,
  getReplayFixtureWeights,
  homographyImage,
  outputViews,
  randomWeights,
  texturedPlane,
  zeroWeights
} from './lightglue-test-data';

function fixture(
  maximumIterations = 2,
  context = createKernelAuditContext('lightglue'),
  grid = {width: 15, height: 11},
  id?: string
) {
  const {view} = context;
  const pixels = grid.width * grid.height;
  const capacity = 7;
  const props: GPUImageFeatureMatchLightGlueProps = {
    id,
    first: {grid, bands: [band(view('float32', pixels))]},
    second: {grid: {...grid}, bands: [band(view('float32', pixels), view('uint32', pixels))]},
    maximumIterations,
    keypointCount: capacity,
    parameters: view('float32', 4),
    weights: {
      aliked: view('float32', ALIKED_WEIGHTS.length),
      projection: view('float32', LIGHTGLUE_PROJECTION_WEIGHTS.length),
      layers: LIGHTGLUE_LAYER_WEIGHTS.slice(0, maximumIterations).map(layout =>
        view('float32', layout.length)
      ),
      assignment: view('float32', maximumIterations * LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH)
    },
    output: outputViews(
      (name, format, length) => view(format, length, id ? `${id}-${name}` : name),
      capacity,
      4
    )
  };
  return {...context, props};
}

it('checks construction topology, budget, readable and writable lengths, access and device limits', () => {
  const context = fixture();
  const other = fixture();
  const {props, view, graph, device} = context;
  const reject = (overrides: Partial<GPUImageFeatureMatchLightGlueProps>, message: RegExp) =>
    expect(() => new GPUImageFeatureMatchLightGlue({...props, ...overrides})).toThrow(message);
  try {
    reject({maximumIterations: 10}, /^image-feature-match-lightglue.*maximumIterations.*1.*9/);
    reject({keypointCount: 0}, /^image-feature-match-lightglue.*keypointCount.*1/);
    reject(
      {first: {...props.first, grid: {width: 4, height: 11}}},
      /^image-feature-match-lightglue.*first.grid.width.*5/
    );
    reject(
      {first: {...props.first, grid: {width: 15, height: 4}}},
      /^image-feature-match-lightglue.*first.grid.height.*5/
    );
    reject(
      {first: {...props.first, bands: [] as unknown as typeof props.first.bands}},
      /^image-feature-match-lightglue.*first.bands.*one grayscale or three RGB/
    );
    reject(
      {first: {...props.first, bands: [{...props.first.bands[0], scale: 2}]}},
      /^image-feature-match-lightglue.*bands\[0\].scale.*identity/
    );
    reject(
      {first: {...props.first, bands: [{...props.first.bands[0], noDataValue: 0}]}},
      /^image-feature-match-lightglue.*noDataValue.*validity/
    );
    reject(
      {first: {...props.first, bands: [band(view('float32', 164))]}},
      /^image-feature-match-lightglue.*values.*165/
    );
    reject(
      {second: {...props.second, bands: [band(view('float32', 165), view('uint32', 164))]}},
      /^image-feature-match-lightglue.*validity.*165/
    );
    reject({parameters: view('float32', 3)}, /^image-feature-match-lightglue.*parameters.*4/);
    reject(
      {weights: {...props.weights, layers: []}},
      /^image-feature-match-lightglue.*weights.layers.*exactly maximumIterations/
    );
    reject(
      {weights: {...props.weights, layers: [view('float32', 1), props.weights.layers[1]]}},
      /^image-feature-match-lightglue.*weights.layers\[0\].*rows/
    );
    reject(
      {weights: {...props.weights, aliked: view('float32', 1)}},
      /^image-feature-match-lightglue.*weights.aliked.*rows/
    );
    reject(
      {weights: {...props.weights, projection: view('float32', 1)}},
      /^image-feature-match-lightglue.*weights.projection.*rows/
    );
    reject(
      {weights: {...props.weights, assignment: view('float32', 1)}},
      /^image-feature-match-lightglue.*weights.assignment.*rows/
    );
    reject(
      {weights: {...props.weights, projection: other.props.weights.projection}},
      /^image-feature-match-lightglue.*weights.projection.*parameters graph/
    );
    const copyHandle = graph.createTransientBuffer({
      id: 'without-storage',
      byteLength: 16,
      usage: Buffer.COPY_DST
    });
    reject(
      {parameters: graph.createDataView(copyHandle, {format: 'float32', length: 4})},
      /^image-feature-match-lightglue.*parameters.*Buffer.STORAGE/
    );
    reject(
      {
        output: {...props.output, first: {...props.output.first, descriptors: view('float32', 448)}}
      },
      /^image-feature-match-lightglue.*output.first.descriptors.*896/
    );
    reject(
      {
        output: {
          ...props.output,
          first: {
            ...props.output.first,
            status: {...props.output.first.status, unknownField: view('uint32', 1)}
          }
        } as typeof props.output
      },
      /^image-feature-match-lightglue.*unknownField.*must be one of/
    );
    reject(
      {output: {...props.output, matches: {...props.output.matches, leftRows: view('uint32', 8)}}},
      /^image-feature-match-lightglue.*leftRows length.*1.*7/
    );
    reject(
      {
        output: {
          ...props.output,
          matches: {...props.output.matches, rightRows: props.output.matches.leftRows}
        }
      },
      /^image-feature-match-lightglue.*(leftRows|rightRows).*(overlap|disjoint)/
    );
    reject(
      {output: {...props.output, matches: {...props.output.matches, scores: props.parameters}}},
      /^image-feature-match-lightglue.*matches.scores conflicts with parameters/
    );
    reject(
      {keypointCount: 4097},
      /^image-feature-match-lightglue.*keypointCount attention tiles.*one binding/
    );
    expect(new GPUImageFeatureMatchLightGlue(props).estimatedCommandNodeCount).toBeGreaterThan(100);
  } finally {
    other.device.destroy();
    device.destroy();
  }
});

it('packs per-frame thresholds and rejects malformed safetensors headers before decoding', () => {
  expect(
    Array.from(
      getGPUImageFeatureMatchLightGlueParameterValues({
        detectionThreshold: 0,
        matchThreshold: 0.25,
        depthConfidence: 0.5,
        widthConfidence: 1
      })
    )
  ).toEqual([0, 0.25, 0.5, 1]);
  for (const name of [
    'detectionThreshold',
    'matchThreshold',
    'depthConfidence',
    'widthConfidence'
  ]) {
    expect(() => getGPUImageFeatureMatchLightGlueParameterValues({[name]: NaN})).toThrow(
      new RegExp(`^image-feature-match-lightglue.*${name}.*0.*1`)
    );
  }
  const archive = (header: string, payloadBytes = 0) =>
    safetensorsArchive(header, payloadBytes).bytes;
  const tagged = archive('{"__metadata__":{"qkv":"grouped"}}');
  expect(() => readGPUImageFeatureMatchLightGlueSafetensors(new Uint8Array(2), tagged)).toThrow(
    /^image-feature-match-lightglue.*aliked.*source byteLength/
  );
  const invalidLength = archive('{}');
  new DataView(invalidLength.buffer).setBigUint64(0, 3n, true);
  expect(() => readGPUImageFeatureMatchLightGlueSafetensors(invalidLength, tagged)).toThrow(
    /^image-feature-match-lightglue.*aliked.*header byteLength/
  );
  expect(() => readGPUImageFeatureMatchLightGlueSafetensors(archive('{"bad"'), tagged)).toThrow(
    /^image-feature-match-lightglue.*aliked.*valid JSON/
  );
  expect(() => readGPUImageFeatureMatchLightGlueSafetensors(archive('{}'), tagged)).toThrow(
    /^image-feature-match-lightglue.*aliked.block1.conv1.w.*shape/
  );
  expect(() =>
    readGPUImageFeatureMatchLightGlueSafetensors(
      archive('{}'),
      archive('{"__metadata__":{"qkv":"interleaved"}}')
    )
  ).toThrow(/^image-feature-match-lightglue.*qkv.*grouped/);
  const {tensors, payloadBytes} = makeHalfPrecisionHeader([ALIKED_WEIGHTS]);
  expect(() =>
    readGPUImageFeatureMatchLightGlueSafetensors(
      archive(JSON.stringify(tensors), payloadBytes),
      tagged
    )
  ).toThrow(/lightGlue.input_proj.weight.*shape/);
  tensors['block1.conv2.b'] = {
    ...tensors['block1.conv2.b'],
    data_offsets: tensors['block1.conv1.b'].data_offsets
  };
  expect(() =>
    readGPUImageFeatureMatchLightGlueSafetensors(
      archive(JSON.stringify(tensors), payloadBytes),
      tagged
    )
  ).toThrow(/aliked.*data_offsets.*without overlap or gaps/);
});

function safetensorsArchive(header: string, payloadBytes = 0) {
  const content = new TextEncoder().encode(header);
  const bytes = new Uint8Array(content.length + 8 + payloadBytes);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(content.length), true);
  bytes.set(content, 8);
  return {bytes, payload: new DataView(bytes.buffer, content.length + 8)};
}

function makeHalfPrecisionHeader(layouts: readonly WeightLayout[]) {
  let payloadBytes = 0;
  const tensors = Object.fromEntries(
    layouts.flatMap(layout =>
      [...layout.entries.values()].map(tensor => {
        const start = payloadBytes;
        payloadBytes += tensor.length * 2;
        return [
          tensor.name,
          {
            dtype: 'F16',
            shape: tensor.shape,
            data_offsets: [start, payloadBytes]
          }
        ] as const;
      })
    )
  );
  return {tensors, payloadBytes};
}

it('requires grouped QKV metadata and rejects duplicate layout declarations in a complete checkpoint', () => {
  const extractor = makeHalfPrecisionHeader([ALIKED_WEIGHTS]);
  const aliked = safetensorsArchive(JSON.stringify(extractor.tensors), extractor.payloadBytes);
  const {tensors, payloadBytes} = makeHalfPrecisionHeader([
    LIGHTGLUE_PROJECTION_WEIGHTS,
    LIGHTGLUE_LAYER_WEIGHTS[0],
    LIGHTGLUE_ASSIGNMENT_WEIGHTS
  ]);
  const tensorName = 'transformers.0.self_attn.Wqkv.bias';
  const biasStart = tensors[tensorName].data_offsets[0];
  const tensorHeader = JSON.stringify(tensors);
  function matcherArchive(header: string, rows: number[]) {
    const archive = safetensorsArchive(header, payloadBytes);
    const halfPrecisionBiases = [0x3c00, 0x4000, 0x4200]; // 1, 2, 3
    rows.forEach((row, index) =>
      archive.payload.setUint16(biasStart + row * 2, halfPrecisionBiases[index], true)
    );
    return archive.bytes;
  }
  const interleaved = matcherArchive(tensorHeader, [0, 1, 2]);
  expect(() => readGPUImageFeatureMatchLightGlueSafetensors(aliked.bytes, interleaved, 1)).toThrow(
    /lightGlue safetensors metadata qkv must be grouped/
  );
  const groupedHeader = (metadata: string) =>
    `{"__metadata__":{${metadata}},${tensorHeader.slice(1)}`;
  const groupedRows = [0, 256, 512];
  const grouped = matcherArchive(groupedHeader('"qkv":"grouped"'), groupedRows);
  const weights = readGPUImageFeatureMatchLightGlueSafetensors(aliked.bytes, grouped, 1);
  const biasOffset = LIGHTGLUE_LAYER_WEIGHTS[0].get(tensorName).offset;
  expect(groupedRows.map(row => weights.layers[0][biasOffset + row])).toEqual([1, 2, 3]);

  for (const key of ['qkv', String.raw`q\u006bv`]) {
    const metadata = `"${key}":"interleaved","qkv":"grouped"`;
    const contradictory = matcherArchive(groupedHeader(metadata), groupedRows);
    expect(() =>
      readGPUImageFeatureMatchLightGlueSafetensors(aliked.bytes, contradictory, 1)
    ).toThrow(/lightGlue.*duplicate "qkv"/);
  }
});

it('checks edge sampling, DKD direction, rotary pair sign, and assignment mutuality by hand', () => {
  const image = {width: 2, height: 2, channels: 1, values: Float32Array.of(1, 3, 5, 7)};
  expect(sample(image, -0.5, 0, 0)).toBe(0.5);
  expect(sample(image, 0.5, 0.5, 0)).toBe(4);
  const score = {width: 5, height: 5, channels: 1, values: new Float32Array(25)};
  score.values[2 * 5 + 3] = 1;
  const refined = refineAlikedKeypoint(score, 2, 2);
  expect(refined.column).toBeCloseTo(2 + (1 - Math.exp(-10)) / (1 + 24 * Math.exp(-10)), 10);
  expect(refined.row).toBeCloseTo(2, 12);
  expect(refined.score).toBeCloseTo(refined.column - 2, 10);
  const [even, odd] = rotateLightGluePair(2, 3, Math.PI / 2);
  expect(even).toBeCloseTo(-3, 12);
  expect(odd).toBeCloseTo(2, 12);
  const pairs = filterLightGlueAssignments(
    Float32Array.of(4, 0, 2, -2),
    Float32Array.of(0, 0),
    Float32Array.of(0, 0),
    [3, 8],
    [11, 7],
    0.01
  );
  expect(pairs).toHaveLength(1);
  expect(pairs[0]).toMatchObject({leftRow: 3, rightRow: 11});
  expect(pairs[0].score).toBeCloseTo(0.25 / (1 + Math.exp(-4)) / (1 + Math.exp(-2)), 6);
  expect(
    filterLightGlueAssignments(
      Float32Array.of(0),
      Float32Array.of(0),
      Float32Array.of(0),
      [0],
      [0],
      0.25
    )
  ).toEqual([]);
});

it('produces unit descriptors and counts the eligible peaks beyond the storage capacity', () => {
  const width = 21;
  const height = 19;
  const weights = randomWeights(1);
  const result = extractAlikedOnCPU(
    [texturedPlane(width, height, 0.8)],
    width,
    height,
    weights.aliked,
    2,
    0.01
  );
  expect(result.requiredCount).toBeGreaterThan(2);
  expect(Array.from(result.validity)).toEqual([1, 1]);
  for (let row = 0; row < 2; row++) {
    const descriptor = result.descriptors.subarray(row * 128, (row + 1) * 128);
    expect(descriptor.reduce((sum, value) => sum + value ** 2, 0)).toBeCloseTo(1, 6);
    expect(result.coordinates[row * 2]).toBeGreaterThanOrEqual(0);
    expect(result.coordinates[row * 2 + 1]).toBeLessThan(height);
  }
  expect(result.descriptors.subarray(0, 128)).not.toEqual(result.descriptors.subarray(128));
});

it('distinguishes early depth exit from width pruning and publishes original row indices', () => {
  for (const early of [false, true]) {
    const {first, second, weights} = getAdaptiveFixture(early);
    const result = matchLightGlueOnCPU(
      [first, second],
      weights,
      getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0})
    );
    expect(result.iterationCount).toBe(early ? 1 : 2);
    expect(result.converged).toBe(early);
    expect(result.iterationLimitReached).toBe(!early);
    expect(result.activeRows).toEqual(
      early
        ? [
            [0, 1, 2],
            [0, 1, 2]
          ]
        : [
            [1, 2],
            [0, 2]
          ]
    );
    expect(result.pairs).toContainEqual(expect.objectContaining({leftRow: 2, rightRow: 0}));
  }
});

it('reports the same confident first-layer result at both budgets on the CPU', () => {
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.1});
  const [single, double] = [1, 2].map(maximumIterations => {
    const {first, second, weights} = getAdaptiveFixture(true, maximumIterations);
    return matchLightGlueOnCPU([first, second], weights, parameters);
  });
  expect(single).toMatchObject({iterationCount: 1, converged: true, iterationLimitReached: false});
  expect(single.pairs).toEqual(double.pairs);
  expect(single.pairs).toEqual([{leftRow: 2, rightRow: 0, score: expect.closeTo(0.9999754, 6)}]);
  expect(double).toMatchObject({iterationCount: 1, converged: true, iterationLimitReached: false});
});

it('produces a non-dyadic flat score map and a valid tiny transformed descriptor on the CPU', () => {
  const {aliked} = getFlatScoreFixtureWeights();
  const plane = new Float32Array(49);
  const flat = extractAlikedOnCPU([plane], 7, 7, aliked, 1, 1);
  expect(flat.trace['score']).toEqual(new Float32Array(49).fill(0.7310585975646973));
  expect(flat.requiredCount).toBe(0);
  const detected = extractAlikedOnCPU([plane], 7, 7, aliked, 1, 0.5);
  expect(detected.requiredCount).toBe(9);
  expect(detected.validity).toEqual(Uint32Array.of(1));
  expect(detected.descriptors).toEqual(
    Float32Array.from({length: 128}, (_, index) => (index === 0 ? -1 : 0))
  );
});

it('emits budgeted, parseable WGSL with native graph multiply and GPU-indirect rounds', () => {
  const {props, graph, device} = fixture(9);
  try {
    const contributor = new GPUImageFeatureMatchLightGlue(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.condition?.source === 'gpu').length).toBeGreaterThan(250);
    expect(nodes.filter(node => node.workload?.operation === 'GPUMatMul')).toHaveLength(4);
    const lateLayerNodes = nodes.filter(node => /-layer-[1-8]-/.test(node.id));
    expect(lateLayerNodes.length).toBeGreaterThan(200);
    expect(lateLayerNodes.every(node => node.condition?.source === 'gpu')).toBe(true);
    expect(new Set(lateLayerNodes.map(node => node.condition?.id)).size).toBeLessThan(
      lateLayerNodes.length / 2
    );
    const kernels = nodes.flatMap(node =>
      node.type === 'compute' && node.kernel?.source
        ? [{id: node.id, source: node.kernel.source}]
        : []
    );
    const sources = new Map(kernels.map(({id, source}) => [id, source]));
    for (const {id, source} of kernels) {
      expect(new WgslReflect(source).entry.compute, id).toHaveLength(1);
    }
    expect(sources.get('image-feature-match-lightglue-first-block3.conv1')).toContain(
      'sample_source(warped'
    );
    expect(sources.get('image-feature-match-lightglue-layer-0-rotary-0')).toContain('cos(phase)');
    expect(sources.get('image-feature-match-lightglue-layer-0-adapt')).toContain(
      '1.0 - f32(counters'
    );
    expect(sources.get('image-feature-match-lightglue-assignment-argmax-0')).toContain(
      'bitcast<u32>(value - firstNorm[first]) ^ roundingZero'
    );
    expect(sources.get('image-feature-match-lightglue-assignment-score-best-0')).toContain(
      'bitcast<u32>(value - secondNorm[second]) ^ roundingZero'
    );
    for (const stage of ['sddh-patches', 'sddh-corners', 'normalize-descriptors']) {
      expect(sources.get(`image-feature-match-lightglue-first-${stage}`)).toContain(
        'normMagnitudeBits[lane] = bitcast<u32>(value) & 0x7fffffffu'
      );
    }
    // NullDevice can allocate the graph arena and validate resource contracts without a shader compiler.
    graph.add(
      nodes.map(node =>
        node.type === 'compute'
          ? {...node, compile: () => ({encode() {}}), compileAsync: undefined}
          : node
      )
    );
    const compiled = graph.compile({kernelMetadata: 'layout'});
    try {
      expect(compiled.preflight.fitsDeviceLimits).toBe(true);
      expect(compiled.preflight.conditionalNodeCount).toBeGreaterThan(250);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

const localModels = process.env['RIGI_LIGHTGLUE_MODELS_DIR'];
it.skipIf(!localModels)(
  'checks checkpoint decoding and projective correspondence with the CPU port',
  () => {
    const weights = readGPUImageFeatureMatchLightGlueSafetensors(
      readFileSync(join(localModels as string, 'aliked-n16.dc5fb7d3.safetensors')),
      readFileSync(join(localModels as string, 'lightglue-aliked.f35aee62.safetensors'))
    );
    const size = 96;
    const capacity = 64;
    const {image, warped, project} = homographyImage(size);
    const thresholds = getGPUImageFeatureMatchLightGlueParameterValues();
    const extract = (plane: Float32Array) => ({
      width: size,
      height: size,
      ...extractAlikedOnCPU([plane], size, size, weights.aliked, capacity, thresholds[0])
    });
    const first = extract(image);
    const second = extract(warped);
    const matches = matchLightGlueOnCPU([first, second], weights, thresholds);
    expect(matches.pairs.length).toBeGreaterThanOrEqual(6);
    const errors = matches.pairs.map(({leftRow, rightRow}) => {
      const [x, y] = project(first.coordinates[leftRow * 2], first.coordinates[leftRow * 2 + 1]);
      return Math.hypot(
        x - second.coordinates[rightRow * 2],
        y - second.coordinates[rightRow * 2 + 1]
      );
    });
    expect(errors.filter(value => value <= 2).length / errors.length).toBeGreaterThanOrEqual(0.75);
  },
  60_000
);

it('declares the operation input and output names and preserves the captured capacities', () => {
  function keypoints(side: string) {
    return {
      coordinates: `${side}Coordinates`,
      scores: `${side}Scores`,
      descriptors: `${side}Descriptors`,
      validity: `${side}Validity`,
      status: {
        count: `${side}Count`,
        requiredCount: `${side}Required`,
        overflow: `${side}Overflow`,
        invalidCount: `${side}Invalid`
      }
    };
  }
  const props = {
    parameters: 'parameters',
    keypointCount: 7,
    matchCapacity: 4,
    maximumIterations: 2,
    weights: {
      aliked: 'aliked',
      projection: 'projection',
      layers: ['layer0', 'layer1'],
      assignment: 'assignment'
    },
    first: {grid: {width: 15, height: 11}, bands: [{values: 'firstBand', validity: 'firstMask'}]},
    second: {grid: {width: 11, height: 15}, bands: [{values: 'secondBand'}]},
    output: {
      first: keypoints('first'),
      second: keypoints('second'),
      matches: {
        leftRows: 'left',
        rightRows: 'right',
        scores: 'confidence',
        status: {
          count: 'count',
          requiredCount: 'required',
          overflow: 'overflow',
          iterationCount: 'iterationCount',
          iterationLimitReached: 'iterationLimitReached',
          converged: 'converged'
        }
      }
    }
  } satisfies ImageFeatureMatchLightGlueOperationProps;
  const operation = new GPUImageFeatureMatchLightGlueOperation(props);
  try {
    expect(operation.inputs['first.bands[0].validity']).toBe('firstMask');
    expect(operation.inputs['weights.layers[1]']).toBe('layer1');
    expect(operation.outputs['first.descriptors']).toEqual({
      value: 'firstDescriptors',
      length: 896,
      format: 'float32'
    });
    expect(operation.outputs['matches.leftRows']).toEqual({
      value: 'left',
      length: 4,
      format: 'uint32'
    });
    expect(operation.outputs['matches.status.complete']).toBeUndefined();
    expect(() => new GPUImageFeatureMatchLightGlueOperation({...props, matchCapacity: 8})).toThrow(
      /^image-feature-match-lightglue.*matchCapacity.*1.*7/
    );
    expect(() => new GPUImageFeatureMatchLightGlueOperation({...props, parameters: ''})).toThrow(
      /^image-feature-match-lightglue.*inputs.parameters.*non-empty graph value name/
    );
    expect(
      () =>
        new GPUImageFeatureMatchLightGlueOperation({
          ...props,
          output: {...props.output, matches: {...props.output.matches, scores: 'firstBand'}}
        })
    ).toThrow(/^image-feature-match-lightglue.*outputs.matches.scores.*no other port uses/);
  } finally {
    operation.destroy();
  }
});

it('compiles two named matchers together and accepts adjacent output status words', () => {
  const context = createKernelAuditContext('lightglue-shared-graph');
  const {device, graph} = context;
  try {
    const size = {width: 32, height: 32};
    const {props: first} = fixture(1, context, size, 'left-pair');
    const {props: second} = fixture(1, context, size, 'right-pair');
    const buffer = context.buffer(12, 'packed-feature-status');
    const status = (byteOffset: number) =>
      graph.createDataView(buffer, {format: 'uint32', length: 1, byteOffset});
    Object.assign(first.output.first.status, {
      count: status(0),
      requiredCount: status(4),
      overflow: status(8)
    });
    const overlapping = {
      ...first,
      output: {
        ...first.output,
        first: {...first.output.first, status: {...first.output.first.status, overflow: status(4)}}
      }
    };
    expect(() => new GPUImageFeatureMatchLightGlue(overlapping)).toThrow(
      /left-pair.*(overflow|requiredCount).*(overlap|disjoint)/
    );
    for (const props of [first, second]) {
      graph.add({
        getCommandNodes(target) {
          return new GPUImageFeatureMatchLightGlue(props)
            .getCommandNodes(target)
            .map(node =>
              node.type === 'compute'
                ? {...node, compile: () => ({encode() {}}), compileAsync: undefined}
                : node
            );
        }
      });
    }
    const compiled = graph.compile({kernelMetadata: 'layout'});
    try {
      expect(compiled.preflight.fitsDeviceLimits).toBe(true);
      const ids = compiled.preflight.nodes.map(node => node.id);
      for (const name of ['left-pair', 'right-pair']) {
        expect(ids.some(id => id.startsWith(`${name}-first-sort-`))).toBe(true);
        expect(ids).toContain(`${name}-first-sddh-aggregate-0`);
      }
      expect(new Set(ids).size).toBe(ids.length);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('uses strict float32 depth confidence and shifted dual-softmax for large constant logits', () => {
  const threshold = getGPUImageFeatureMatchLightGlueParameterValues()[2];
  expect(lightGlueDepthConverged(1, 20, threshold)).toBe(false);
  expect(lightGlueDepthConverged(0, 20, threshold)).toBe(true);
  const similarity = new Float32Array(4).fill(2 ** 60);
  const matchability = new Float32Array(2);
  const pairs = filterLightGlueAssignments(
    similarity,
    matchability,
    matchability,
    [0, 1],
    [0, 1],
    0
  );
  expect(pairs).toHaveLength(1);
  expect(pairs[0]).toMatchObject({leftRow: 0, rightRow: 0});
  expect(pairs[0].score).toBeCloseTo(0.0625, 8);
  expect(
    filterLightGlueAssignments(similarity, matchability, matchability, [0, 1], [0, 1], 0.1)
  ).toEqual([]);
});

it.each([
  1, 9
])('distinguishes a %i-layer budget from the trained terminal layer on the CPU', iterations => {
  const descriptor = new Float32Array(128);
  descriptor[0] = 1;
  const feature = {
    descriptors: descriptor,
    coordinates: Float32Array.of(2, 2),
    validity: Uint32Array.of(1),
    width: 5,
    height: 5
  };
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues({
    depthConfidence: 1,
    widthConfidence: 1
  });
  const result = matchLightGlueOnCPU([feature, feature], zeroWeights(iterations), parameters);
  expect(result).toMatchObject({
    iterationCount: iterations,
    converged: iterations === 9,
    iterationLimitReached: iterations === 1
  });
  expect(result.pairs).toHaveLength(1);
  expect(result.pairs[0].score).toBeCloseTo(0.25, 7);
});

it('establishes the positive match used by the masked-image replay fixture', () => {
  const weights = getReplayFixtureWeights();
  const parameters = getGPUImageFeatureMatchLightGlueParameterValues();
  const width = 7;
  const height = 7;
  const plane = texturedPlane(width, height, 0.8);
  const features = {
    width,
    height,
    ...extractAlikedOnCPU([plane], width, height, weights.aliked, 1, parameters[0])
  };
  expect(features.requiredCount).toBe(9);
  expect(features.validity).toEqual(Uint32Array.of(1));
  const result = matchLightGlueOnCPU([features, features], weights, parameters);
  expect(result.iterationCount).toBe(1);
  expect(result.converged).toBe(true);
  expect(result.pairs).toHaveLength(1);
  expect(result.pairs[0].score).toBeCloseTo(0.25, 7);
});
