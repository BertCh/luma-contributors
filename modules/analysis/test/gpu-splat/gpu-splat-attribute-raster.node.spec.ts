// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatAttributeRaster,
  getGPUSplatAttributeRasterParameterValues,
  GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatAttributeRasterProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeRaster() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const vectorView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32x3', length);
  const props = {
    frame: {
      cameraKind: 'perspective',
      width: 3,
      height: 2,
      tileSize: 2,
      rowCount: 2,
      cameraParameters: floatView('camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      records: floatView('records', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: integerView('tile-offsets', 3),
      sceneRows: integerView('scene-rows', 2),
      status: {
        count: integerView('pair-count', 1),
        requiredCount: integerView('required-count', 1),
        precisionCullCount: integerView('frame-precision-culls', 1),
        overflow: integerView('frame-overflow', 1)
      }
    },
    scene: {semanticIds: integerView('classes', 2)},
    attribute: vectorView('attribute', 2),
    components: 3 as NonNullable<GPUSplatAttributeRasterProps['components']>,
    normalization: 'opacity' as NonNullable<GPUSplatAttributeRasterProps['normalization']>,
    parameters: floatView('parameters', GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      values: vectorView('values', 6),
      dominantRows: integerView('rows', 6),
      dominantSemanticIds: integerView('dominant-semantics', 6),
      semanticWeight: floatView('semantic-weight', 6),
      validity: integerView('validity', 6),
      status: {candidateOverflow: integerView('candidate-overflow', 1)}
    }
  } satisfies GPUSplatAttributeRasterProps;
  return {graph, props, floatView, integerView, vectorView};
}

it('preserves weighted attribute products under reassociation and flush to zero', () => {
  const {graph, props} = makeRaster();
  try {
    recordWGSLKernelNodes(graph);
    const raster = new GPUSplatAttributeRaster({...props, normalization: 'none'});
    raster.getCommandNodes(graph);
    const record = getWGSLKernelNodeRecord(graph, 'gpu-splat-attribute-raster-composite')!;
    // Observe the actual generated terms before adding them to the accumulators. Model the old
    // shader's legal regrouping with a subnormal flush at the intermediate product.
    const generated = record.declarations!.match(
      /fn addSplatAttributeValue\([^]*?\) \{([^]*?)  \(\*accumulator\)\.minimum/
    )![1];
    const product = generated.replaceAll(
      /addSplatCompensated\(&\(\*accumulator\)\.(scaled|regular), ([^;]+)\);/g,
      (_call, range: string, expression: string) => {
        const weighted = expression.replace(
          '(value * 0x1p-16f) * weight',
          'value * select(weight * 0x1p-16f, 0.0, abs(weight * 0x1p-16f) < 0x1p-126f)'
        );
        return range === 'scaled' ? `return (${weighted}) * 65536.0;` : `return ${weighted};`;
      }
    );
    const samples = [
      [2 ** 127, 2 ** -120],
      [-(2 ** 127), 2 ** -120]
    ];
    for (let sample = 1; sample <= 16; sample++) {
      samples.push([(sample - 8.25) * 2 ** (sample - 8), sample / 32]);
    }
    const makeColumn = (name: string) =>
      createTransientView(graph, `weighted-attribute-${name}`, 'float32', samples.length);
    const values = makeColumn('values');
    const weights = makeColumn('weights');
    const contributions = makeColumn('contributions');
    const node = createWGSLKernelNode(graph, {
      id: 'weighted-attribute-probe',
      operation: 'GPUSplatAttributeRaster',
      invocationCount: samples.length,
      bindings: [
        getWGSLKernelBinding('values', values),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('contributions', contributions, 'read_write')
      ],
      declarations: `fn getContribution(value: f32, weight: f32) -> f32 {\n${product}\n}`,
      body: 'contributions[index] = getContribution(values[index], weights[index]);'
    });
    const memory = createCPUGraphMemory();
    memory.write(
      values,
      samples.map(([value]) => value)
    );
    memory.write(
      weights,
      samples.map(([, weight]) => weight)
    );
    executeCommandNodesOnCPU([node], memory);
    expect(Array.from(memory.readFloat32(contributions, 2))).toEqual([128, -128]);
    const ordinary = Float32Array.from(samples.slice(2), ([value, weight]) => value * weight);
    expect(memory.readUint32(contributions).slice(2)).toEqual(new Uint32Array(ordinary.buffer));
  } finally {
    graph.device.destroy();
  }
});

it('refuses each cap one above its limit', () => {
  const {props} = makeRaster();
  expect(() => new GPUSplatAttributeRaster({...props, components: 5 as 4})).toThrow(
    /^gpu-splat-attribute-raster components must be an integer in \[1, 4\]/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({...props, maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  ).toThrow(/^gpu-splat-attribute-raster maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-attribute-raster frame\.tileSize must be an integer in \[1, 64\]/);
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatAttributeRaster({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(
      new RegExp(`^gpu-splat-attribute-raster ${axis} must be an integer in \\[1, 8192\\]`)
    );
  }
});

it('checks packed formats, lengths and optional output dependencies', () => {
  const {props, floatView, integerView, vectorView} = makeRaster();
  expect(() => new GPUSplatAttributeRaster({...props, attribute: floatView('scalar', 2)})).toThrow(
    /^gpu-splat-attribute-raster attribute.*float32x3/
  );
  expect(() => new GPUSplatAttributeRaster({...props, attribute: vectorView('short', 1)})).toThrow(
    /^gpu-splat-attribute-raster attribute must have 2 rows/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, values: floatView('wrong-values', 6)}
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.values.*float32x3/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, values: vectorView('short-values', 5)}
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.values must have 6 rows/);
  const valueValidity = integerView('value-validity', 6);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        attribute: undefined,
        output: {...props.output, values: undefined, valueValidity}
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.valueValidity requires output\.values/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {
          ...props.output,
          valueValidity: floatView('wrong-value-validity', 6) as unknown as typeof valueValidity
        }
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.valueValidity.*uint32/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, valueValidity: integerView('short-value-validity', 5)}
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.valueValidity must have 6 rows/);
  expect(
    () =>
      new GPUSplatAttributeRaster({...props, scene: {semanticIds: integerView('short-classes', 1)}})
  ).toThrow(/^gpu-splat-attribute-raster scene\.semanticIds must have 2 rows/);
  expect(() => new GPUSplatAttributeRaster({...props, scene: undefined})).toThrow(
    /^gpu-splat-attribute-raster scene\.semanticIds must be given/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, dominantSemanticIds: undefined}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster output\.semanticWeight requires output\.dominantSemanticIds/
  );
  expect(() => new GPUSplatAttributeRaster({...props, attribute: undefined})).toThrow(
    /^gpu-splat-attribute-raster attribute and output\.values must be supplied together/
  );
  expect(
    () => new GPUSplatAttributeRaster({...props, parameters: floatView('short-parameters', 1)})
  ).toThrow(/^gpu-splat-attribute-raster parameters must have 2 rows/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, status: {candidateOverflow: integerView('long-status', 2)}}
      })
  ).toThrow(/^gpu-splat-attribute-raster output\.status\.candidateOverflow must have 1 rows/);
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {
          ...props.output,
          status: Object.assign({complete: props.frame.status.count}, props.output.status)
        }
      })
  ).toThrow(
    /^gpu-splat-attribute-raster output\.status\.complete is unsupported; accepted fields are candidateOverflow$/
  );
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
])('rejects own and inherited frame.status.%s before narrowing the status map', name => {
  const {props, floatView, integerView} = makeRaster();
  const unsupportedStatus = integerView('unsupported-frame-status', 1);
  const frame = {
    ...props.frame,
    width: 1,
    height: 1,
    rowCount: 1,
    records: floatView('single-record', GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: integerView('single-tile-offsets', 2),
    sceneRows: integerView('one-pair', 1),
    status: props.frame.status
  };
  const output = {
    dominantRows: integerView('single-dominant-row', 1),
    validity: integerView('single-validity', 1),
    status: props.output.status
  };
  const statuses = [
    {...frame.status, [name]: unsupportedStatus},
    Object.setPrototypeOf({...frame.status}, {[name]: unsupportedStatus})
  ];
  for (const status of statuses) {
    expect(() => new GPUSplatAttributeRaster({frame: {...frame, status}, output})).toThrow(
      `gpu-splat-attribute-raster frame.status.${name} is unsupported; use frame.status.overflow for capacity and frame.status.precisionCullCount for projection precision`
    );
  }
});

it.each([
  'complete',
  'iterationCount'
])('rejects requested status.%s from a prototype or non-enumerable own property', name => {
  const {props, integerView} = makeRaster();
  const unsupported = integerView('unwritten-status', 1);
  const inherited = Object.setPrototypeOf(
    {...props.output.status},
    {
      get [name]() {
        return unsupported;
      }
    }
  );
  const own = Object.defineProperty({...props.output.status}, name, {value: unsupported});
  for (const status of [inherited, own]) {
    expect(
      () => new GPUSplatAttributeRaster({...props, output: {...props.output, status}})
    ).toThrow(
      `gpu-splat-attribute-raster output.status.${name} is unsupported; accepted fields are candidateOverflow`
    );
  }
});

it('rejects buffers shared with an input, an output or the frame', () => {
  const {graph, props} = makeRaster();
  const sameAttributeBuffer = graph.createDataView(props.attribute.buffer, {
    format: 'float32x3',
    length: 2
  });
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, values: sameAttributeBuffer}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster outputs must not share buffers with inputs: output\.values conflicts with attribute/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, dominantSemanticIds: props.scene.semanticIds}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster outputs must not share buffers with inputs: output\.dominantSemanticIds conflicts with scene\.semanticIds/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, validity: props.frame.sceneRows}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster outputs must not share buffers with inputs: output\.validity conflicts with frame\.sceneRows/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, dominantSemanticIds: props.output.dominantRows}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster output\.dominantSemanticIds must use a different buffer from output\.dominantRows/
  );
  expect(
    () =>
      new GPUSplatAttributeRaster({
        ...props,
        output: {...props.output, valueValidity: props.output.validity}
      })
  ).toThrow(
    /^gpu-splat-attribute-raster output\.valueValidity must use a different buffer from output\.validity/
  );
});

it('checks graph ownership of attribute and class inputs with zero pair capacity', () => {
  const {graph, props, integerView} = makeRaster();
  const {props: foreign} = makeRaster();
  const frame = {...props.frame, sceneRows: integerView('no-pairs', 0)};
  expect(() => new GPUSplatAttributeRaster({...props, frame}).getCommandNodes(graph)).not.toThrow();
  for (const inputs of [{attribute: foreign.attribute}, {scene: foreign.scene}]) {
    expect(() =>
      new GPUSplatAttributeRaster({...props, frame, ...inputs}).getCommandNodes(graph)
    ).toThrow(/^gpu-splat-attribute-raster views must belong to the target graph$/);
  }
});

it('packs per-frame thresholds and rejects values outside the unit interval', () => {
  expect(
    getGPUSplatAttributeRasterParameterValues({minimumAlpha: 0.125, minimumOpacity: 0.75})
  ).toEqual(new Float32Array([0.125, 0.75]));
  expect(() => getGPUSplatAttributeRasterParameterValues({minimumAlpha: 1.01})).toThrow(
    /^gpu-splat-attribute-raster minimumAlpha must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatAttributeRasterParameterValues({minimumOpacity: Number.NaN})).toThrow(
    /^gpu-splat-attribute-raster minimumOpacity must be a finite number in \[0, 1\]/
  );
  const {props} = makeRaster();
  expect(
    () => new GPUSplatAttributeRaster({...props, parameters: undefined, minimumOpacity: -0.01})
  ).toThrow(/^gpu-splat-attribute-raster minimumOpacity must be a finite number in \[0, 1\]/);
});

it('snapshots nested props and emits two bounded, eight-binding walks when confidence is requested', () => {
  const {graph, props: fixtureProps, integerView, vectorView} = makeRaster();
  const valueValidity = integerView('value-validity', 6);
  const props = {...fixtureProps, output: {...fixtureProps.output, valueValidity}};
  const producer = new GPUSplatAttributeRaster(props);
  const original = getParsedKernelSources(producer.getCommandNodes(graph));
  const buffers = [
    props.attribute.buffer,
    props.scene.semanticIds.buffer,
    props.output.values.buffer,
    props.output.valueValidity.buffer,
    props.output.status.candidateOverflow.buffer,
    props.frame.status.overflow.buffer
  ];
  props.components = 4;
  props.normalization = 'none';
  props.maximumTileSplats = 200;
  props.frame.width = 20;
  props.frame.status.overflow = integerView('other-frame-overflow', 1);
  props.scene.semanticIds = integerView('other-classes', 2);
  props.attribute = vectorView('other-attribute', 2);
  props.output.values = vectorView('other-values', 6);
  props.output.valueValidity = integerView('other-value-validity', 6);
  props.output.status.candidateOverflow = integerView('other-status', 1);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(7);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations).toEqual(original.configurations);
  const composite = sources.get('gpu-splat-attribute-raster-composite');
  expect(composite).toContain('min(listedCount, 1u)');
  expect(composite).toMatch(/attributeValuesOffset\s*\+\s*\w+\s*\*\s*3u/);
  expect(composite).toMatch(/valuesOffset\s*\+\s*\w+\s*\*\s*3u/);
  expect(composite).toContain('readParameters(1u)');
  expect(composite).toMatch(
    /let valid = hasPositiveWeight &&\s*splatReachesOpacity\(remainingTransparency, minimumOpacity, roundingMask\);/
  );
  expect(composite).toContain('isSplatWeightGreater(visitWeight, bestWeight)');
  expect(composite).toContain('getSplatAttributeResult(attributeSum0, attributeWeight, true)');
  expect(composite).toContain('addSplatCompensated(&attributeWeights, weight)');
  const confidence = sources.get('gpu-splat-attribute-raster-semantic-weight-composite');
  expect(confidence).toContain('readDominantRows(index)');
  expect(confidence).toContain('getSplatCompensated(classWeights) / totalWeight');
  expect(sources.get('gpu-splat-attribute-raster-value-validity')).toContain(
    '(validityWord & 13u) == 1u'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const resources = nodes
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resources).toEqual(expect.arrayContaining(buffers));
  for (const changed of [
    props.attribute,
    props.scene.semanticIds,
    props.output.values,
    props.output.valueValidity,
    props.output.status.candidateOverflow,
    props.frame.status.overflow
  ]) {
    expect(resources).not.toContain(changed.buffer);
  }
});

it('stores fallback thresholds without specializing either walk', () => {
  const makeSources = (threshold?: number) => {
    const {graph, props} = makeRaster();
    const producer = new GPUSplatAttributeRaster({
      ...props,
      parameters: threshold === undefined ? props.parameters : undefined,
      minimumAlpha: threshold,
      minimumOpacity: threshold
    });
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
    const uploads = nodes.filter(node => node.type === 'copy');
    expect(uploads).toHaveLength(threshold === undefined ? 0 : 2);
    for (const node of uploads) {
      expect(node.resources).toEqual([
        expect.objectContaining({
          usage: 'copy-destination',
          buffer: expect.objectContaining({format: 'float32', length: 2})
        })
      ]);
    }
    return getParsedKernelSources(nodes);
  };
  const runtime = makeSources();
  const first = makeSources(0.25);
  const second = makeSources(0.5);
  for (const walk of ['composite', 'semantic-weight-composite']) {
    const id = `gpu-splat-attribute-raster-${walk}`;
    expect(first.getConfigurations(id)).toEqual(runtime.getConfigurations(id));
    expect(second.getConfigurations(id)).toEqual(runtime.getConfigurations(id));
    expect(first.get(id)).toContain('let minimumAlpha = readParameters(0u);');
    expect(first.get(id)).not.toContain('SPLAT_MINIMUM_ALPHA_BITS');
  }
  expect(first.get('gpu-splat-attribute-raster-composite')).toContain(
    'let minimumOpacity = readParameters(1u);'
  );
});

it('gathers classes in place without repeating the walk when confidence is omitted', () => {
  const {graph, props} = makeRaster();
  const producer = new GPUSplatAttributeRaster({
    ...props,
    attribute: undefined,
    output: {...props.output, values: undefined, dominantRows: undefined, semanticWeight: undefined}
  });
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(4);
  const sources = getParsedKernelSources(nodes);
  const lookup = sources.get('gpu-splat-attribute-raster-semantic-lookup');
  expect(lookup).toContain('let winner = classRaster[classRasterOffset + index]');
  expect(lookup).toContain('classRaster[classRasterOffset + index] = semanticId');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});
