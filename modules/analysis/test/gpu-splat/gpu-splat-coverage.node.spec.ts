// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatCoverage,
  getGPUSplatCoverageParameterValues,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatCoverageProps
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatCompositeNodes,
  prepareSplatComposite
} from '../../src/splat-analysis/operations/splat-composite-nodes';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeCoverage() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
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
    parameters: floatView('parameters', 2),
    maximumTileSplats: 1,
    output: {
      opacity: floatView('opacity', 6),
      transmittance: floatView('transmittance', 6),
      alphaSum: floatView('alphaSum', 6),
      count: integerView('count', 6),
      validity: integerView('validity', 6),
      status: {candidateOverflow: integerView('candidate-overflow', 1)}
    }
  } satisfies GPUSplatCoverageProps;
  return {graph, props, floatView, integerView};
}

it('validates every splat frame and compositor cap at construction', () => {
  const {props} = makeCoverage();
  expect(
    () => new GPUSplatCoverage({...props, maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  ).toThrow(/^gpu-splat-coverage maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(() => new GPUSplatCoverage({...props, maximumTileSplats: 0})).toThrow(
    /^gpu-splat-coverage maximumTileSplats must be an integer in \[1, 65536\]/
  );
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-coverage frame\.tileSize must be an integer in \[1, 64\]/);
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatCoverage({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-coverage ${axis} must be an integer in \\[1, 8192\\]`));
  }
});

it('checks formats, lengths, writable status and output buffer separation', () => {
  const {props, floatView, integerView} = makeCoverage();
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        output: {
          ...props.output,
          opacity: props.output.count as unknown as typeof props.output.opacity
        }
      })
  ).toThrow(/^gpu-splat-coverage output\.opacity.*float32/);
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        frame: {...props.frame, tileOffsets: integerView('short-offsets', 2)}
      })
  ).toThrow(/^gpu-splat-coverage frame\.tileOffsets must have 3 rows/);
  expect(
    () => new GPUSplatCoverage({...props, parameters: floatView('short-parameters', 1)})
  ).toThrow(/^gpu-splat-coverage parameters must have 2 rows/);
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        output: {...props.output, alphaSum: floatView('short-alphaSum', 5)}
      })
  ).toThrow(/^gpu-splat-coverage output\.alphaSum must have 6 rows/);
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        output: {...props.output, status: {candidateOverflow: integerView('long-status', 2)}}
      })
  ).toThrow(/^gpu-splat-coverage output\.status\.candidateOverflow must have 1 rows/);
  expect(
    () =>
      new GPUSplatCoverage({
        ...props,
        output: {
          ...props.output,
          status: Object.assign({complete: props.frame.status.count}, props.output.status)
        }
      })
  ).toThrow(
    /^gpu-splat-coverage output\.status\.complete is unsupported; accepted fields are candidateOverflow/
  );
  expect(
    () => new GPUSplatCoverage({...props, output: {...props.output, opacity: props.frame.records}})
  ).toThrow(
    /^gpu-splat-coverage outputs must not share buffers with inputs: output\.opacity conflicts with frame\.records/
  );
  expect(
    () => new GPUSplatCoverage({...props, output: {...props.output, validity: props.output.count}})
  ).toThrow(/^gpu-splat-coverage output\.validity must use a different buffer from output\.count/);
});

it('packs runtime thresholds and checks their unit interval', () => {
  expect(getGPUSplatCoverageParameterValues({minimumAlpha: 0.25, minimumOpacity: 0.5})).toEqual(
    new Float32Array([0.25, 0.5])
  );
  expect(() => getGPUSplatCoverageParameterValues({minimumAlpha: 1.01})).toThrow(
    /^gpu-splat-coverage minimumAlpha must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatCoverageParameterValues({minimumOpacity: -0.01})).toThrow(
    /^gpu-splat-coverage minimumOpacity must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatCoverageParameterValues({minimumAlpha: Number.NaN})).toThrow(
    /^gpu-splat-coverage minimumAlpha must be a finite number in \[0, 1\]/
  );
});

it('snapshots the frame, bindings and cap and audits each declared node', () => {
  const {graph, props, floatView, integerView} = makeCoverage();
  const originalRecords = props.frame.records.buffer;
  const originalOverflow = props.frame.status.overflow.buffer;
  const originalStatus = props.output.status.candidateOverflow.buffer;
  const producer = new GPUSplatCoverage(props);
  const kernelsBeforeMutation = getParsedKernelSources(producer.getCommandNodes(graph));
  props.maximumTileSplats = GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1;
  props.frame.width = 7;
  props.frame.tileSize = 4;
  props.frame.records = floatView('moved-records', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  props.frame.status.overflow = integerView('moved-frame-overflow', 1);
  props.output.status.candidateOverflow = integerView('moved-status', 1);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(4);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations.map(kernel => kernel.source)).toEqual(
    kernelsBeforeMutation.configurations.map(kernel => kernel.source)
  );
  expect(sources.get('gpu-splat-coverage-composite')).toContain('min(listedCount, 1u)');
  expect(sources.get('gpu-splat-coverage-composite')).toContain('readParameters(0u)');
  for (const node of nodes) {
    for (const {source, constants} of sources.getConfigurations(node.id)) {
      expect(auditWGSLModule(source, constants), node.id).toEqual([]);
    }
  }
  const resources = nodes
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resources).toEqual(
    expect.arrayContaining([originalRecords, originalOverflow, originalStatus])
  );
  expect(resources).not.toContain(props.frame.records.buffer);
  expect(resources).not.toContain(props.frame.status.overflow.buffer);
  expect(resources).not.toContain(props.output.status.candidateOverflow.buffer);
});

it('audits exact query dispatch and preserves a status writer for zero queries', () => {
  const {graph, props} = makeCoverage();
  const positions = createTransientView(graph, 'query-pos', 'float32x2', 2);
  const samples = createTransientView(graph, 'query-sample', 'float32x3', 2);
  const plan = prepareSplatComposite({
    id: 'query-audit',
    frame: props.frame,
    dispatch: {kind: 'positions', positions},
    walk: 'unordered',
    parameters: props.parameters,
    minimumAlphaIndex: 1,
    maximumTileSplats: 1,
    outputs: {samples},
    candidateOverflow: props.output.status.candidateOverflow,
    initialize: 'var sum = 0.0;',
    visit: 'sum += weight;',
    finish: 'writeSamples(index, vec3f(position, sum));'
  });
  const nodes = getSplatCompositeNodes(graph, plan);
  expect(nodes).toHaveLength(2);
  const sources = getParsedKernelSources(nodes);
  const compute = sources.get('query-audit-composite');
  expect(compute).toContain('readQueryPositions(index)');
  expect(compute).toContain('readParameters(1u)');
  expect(compute).toContain('let transmittance = 1.0;');
  expect(compute).not.toMatch(
    /visitWeight|transparencyAfterVisit|walkWouldContinue|splatReachesOpacity/
  );
  expect(compute).toContain('atomicOr(&candidateOverflow[candidateOverflowOffset], 1u)');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const emptyPlan = prepareSplatComposite({
    id: 'empty-query-audit',
    maximumTileSplats: 1,
    frame: props.frame,
    dispatch: {
      kind: 'positions',
      positions: createTransientView(graph, 'empty-positions', 'float32x2', 0)
    },
    candidateOverflow: props.output.status.candidateOverflow,
    finish: ''
  });
  expect(getSplatCompositeNodes(graph, emptyPlan).map(node => node.id)).toEqual([
    'empty-query-audit-reset-overflow',
    'empty-query-audit-tile-overflow'
  ]);
});

it('uses the frame port diagnostic for inherited and non-enumerable loss words', () => {
  const {props, integerView} = makeCoverage();
  for (const name of ['complete', 'candidateOverflow', 'unresolvedCount'] as const) {
    const loss = integerView(name, 1);
    for (const status of [
      Object.assign(Object.create({[name]: loss}), props.frame.status),
      Object.defineProperty({...props.frame.status}, name, {get: () => loss})
    ]) {
      expect(() => new GPUSplatCoverage({...props, frame: {...props.frame, status}})).toThrow(
        `gpu-splat-coverage frame.status.${name} is unsupported; use frame.status.overflow for capacity and frame.status.precisionCullCount for projection precision`
      );
    }
  }
});

it('reads a frame diagnostic getter once and rejects its alias with an output', () => {
  const {props} = makeCoverage();
  let reads = 0;
  const status = Object.defineProperty({...props.frame.status}, 'validCount', {
    get() {
      reads++;
      return props.output.status.candidateOverflow;
    }
  });
  expect(() => new GPUSplatCoverage({...props, frame: {...props.frame, status}})).toThrow(
    /output\.status\.candidateOverflow conflicts with frame\.status\.validCount/
  );
  expect(reads).toBe(1);
});

it('checks ownership but does not bind empty frame views at the end of their buffers', () => {
  const {graph, props, floatView, integerView} = makeCoverage();
  const records = graph.createDataView(floatView('empty-records-buffer', 1).buffer, {
    format: 'float32',
    length: 0,
    byteOffset: 4
  });
  const sceneRows = graph.createDataView(integerView('empty-pairs-buffer', 1).buffer, {
    format: 'uint32',
    length: 0,
    byteOffset: 4
  });
  const frame = {...props.frame, rowCount: 0, records, sceneRows};
  expect(() => new GPUSplatCoverage({...props, frame}).getCommandNodes(graph)).not.toThrow();

  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const foreignRecords = createTransientView(otherGraph, 'foreign-empty-records', 'float32', 0);
  expect(() =>
    new GPUSplatCoverage({...props, frame: {...frame, records: foreignRecords}}).getCommandNodes(
      graph
    )
  ).toThrow(/^gpu-splat-coverage views must belong to the target graph/);
});

it('opts into precise decisions and publishes the carried validity bit', () => {
  const {graph, props} = makeCoverage();
  const kernels = getParsedKernelSources(new GPUSplatCoverage(props).getCommandNodes(graph));
  const composite = kernels.get('gpu-splat-coverage-composite');
  const publish = kernels.get('gpu-splat-coverage-validity');
  expect(composite).toContain('let visitWeight = multiplySplatTransparency');
  expect(composite).toContain(
    'let weight = getSplatRounded(visitWeight.x + visitWeight.y, roundingMask);'
  );
  expect(composite).toContain('addSplatCompensated(&summedAlpha, alphaWords.y);');
  expect(composite).toContain('let transparencyAfterVisit = multiplySplatTransparency');
  expect(composite).toContain('walkWouldContinue = candidate == walkCount');
  expect(composite).toContain(
    'hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)'
  );
  expect(publish).toContain('validityOut[validityOutOffset + index] = packed >> 31u;');
  expect(publish).not.toMatch(/parameters|minimumOpacity/);
});

it('emits the first omitted depth only for ordered walks that opt in', () => {
  const {graph, props} = makeCoverage();
  const composite = {
    id: 'omitted-depth-audit',
    frame: props.frame,
    maximumTileSplats: props.maximumTileSplats,
    parameters: props.parameters,
    candidateOverflow: props.output.status.candidateOverflow,
    finish: ''
  };
  const defaults = prepareSplatComposite(composite);
  const disabled = prepareSplatComposite({...composite, includeFirstOmittedDepth: false});
  const enabled = prepareSplatComposite({
    ...composite,
    includeFirstOmittedDepth: true,
    finish: 'if (truncated) { _ = firstOmittedDepth; }'
  });
  const kernelId = 'omitted-depth-audit-composite';
  const defaultSource = getParsedKernelSources(getSplatCompositeNodes(graph, defaults)).get(
    kernelId
  );
  const disabledSource = getParsedKernelSources(getSplatCompositeNodes(graph, disabled)).get(
    kernelId
  );
  expect(disabledSource).toBe(defaultSource);
  expect(defaultSource).not.toMatch(/firstOmittedDepth|nextSplatPair/);

  expect(enabled.estimatedCommandNodeCount).toBe(defaults.estimatedCommandNodeCount);
  expect(enabled.walk?.bindings).toEqual(defaults.walk?.bindings);
  const sources = getParsedKernelSources(getSplatCompositeNodes(graph, enabled));
  const source = sources.get(kernelId);
  expect(source).toContain('nextSplatPair = firstPair + candidate + 1u;');
  expect(source).toMatch(/if \(truncated\) \{\s+let omittedRow = readSceneRows\(nextSplatPair\);/);
  expect(source).toContain('firstOmittedDepth = readRecords(omittedRow * 8u + 2u);');
  for (const {source, constants} of sources.getConfigurations(kernelId)) {
    expect(auditWGSLModule(source, constants)).toEqual([]);
  }
  expect(() =>
    prepareSplatComposite({...composite, walk: 'unordered', includeFirstOmittedDepth: true})
  ).toThrow(/^omitted-depth-audit includeFirstOmittedDepth requires walk 'ordered'/);
});

it('rejects inherited and non-enumerable output certificates with no writer', () => {
  const {props, integerView} = makeCoverage();
  for (const field of ['complete', 'iterationCount'] as const) {
    const marker = integerView(field, 1);
    const get = () => marker;
    const prototype = Object.defineProperty({}, field, {get});
    for (const status of [
      Object.assign(Object.create(prototype), props.output.status),
      Object.defineProperty({...props.output.status}, field, {get})
    ]) {
      expect(() => new GPUSplatCoverage({...props, output: {...props.output, status}})).toThrow(
        new RegExp(
          `^gpu-splat-coverage output\\.status\\.${field} is unsupported; accepted fields are candidateOverflow`
        )
      );
    }
  }
});

it('keeps pipeline configurations identical for literal settings and runtime views', () => {
  function getCoverageConfigurations(threshold?: number) {
    const {graph, props} = makeCoverage();
    const coverage = new GPUSplatCoverage({
      ...props,
      parameters: threshold === undefined ? props.parameters : undefined,
      minimumAlpha: threshold,
      minimumOpacity: threshold
    });
    const nodes = coverage.getCommandNodes(graph);
    expect(nodes).toHaveLength(coverage.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.type === 'copy')).toHaveLength(
      Number(threshold !== undefined)
    );
    return getParsedKernelSources(nodes).configurations.map(kernel => kernel.configurationKey);
  }

  const runtime = getCoverageConfigurations();
  expect(getCoverageConfigurations(0.25)).toEqual(runtime);
  expect(getCoverageConfigurations(0.5)).toEqual(runtime);

  function getBuilderConfigurations(minimumAlpha: number) {
    const {graph, props} = makeCoverage();
    const plan = prepareSplatComposite({
      id: 'builder-literal',
      frame: props.frame,
      maximumTileSplats: props.maximumTileSplats,
      minimumAlpha,
      outputs: {opacity: props.output.opacity},
      finish: 'writeOpacity(index, opacity);',
      candidateOverflow: props.output.status.candidateOverflow
    });
    const nodes = getSplatCompositeNodes(graph, plan);
    expect(nodes).toHaveLength(plan.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.type === 'copy')).toHaveLength(1);
    return getParsedKernelSources(nodes).configurations.map(kernel => kernel.configurationKey);
  }
  expect(getBuilderConfigurations(0.25)).toEqual(getBuilderConfigurations(0.5));
});

it('rejects collisions with generated accessors and binding offsets at construction', () => {
  const {graph, props, floatView} = makeCoverage();
  const composite = {
    id: 'query-audit',
    frame: props.frame,
    candidateOverflow: props.output.status.candidateOverflow,
    finish: ''
  };
  const colors = createTransientView(graph, 'colors', 'float32x4', 2);
  const collision = floatView('collision', 2);
  for (const [inputs, name] of [
    [{colors, readColors: collision}, 'readColors'],
    [{readRecords: colors}, 'readRecords'],
    [{isSplatFinite: collision}, 'isSplatFinite'],
    [{colors, colorsOffset: collision}, 'colorsOffset']
  ] as const) {
    expect(() => prepareSplatComposite({...composite, inputs})).toThrow(
      new RegExp(`^query-audit kernel names .* collide at ${name}`)
    );
  }
  expect(() =>
    prepareSplatComposite({...composite, inputs: {writeColors: collision}, outputs: {colors}})
  ).toThrow(/^query-audit kernel names .* collide at writeColors/);
  const inputs = {splatReachesOpacity: collision};
  expect(() => prepareSplatComposite({...composite, inputs})).not.toThrow();
  expect(() =>
    prepareSplatComposite({...composite, inputs, includePreciseCompositing: true})
  ).toThrow(/^query-audit kernel names .* collide at splatReachesOpacity/);
});

it('publishes the precision count separately while other composites keep the combined loss', () => {
  const {graph, props, integerView} = makeCoverage();
  const framePrecision = integerView('frame-precision', 1);
  const frame = {
    ...props.frame,
    status: {...props.frame.status, precisionCullCount: framePrecision}
  };
  const create = (id: string, precisionCullCount?: GraphDataView<'uint32'>) =>
    new GPUSplatCoverage({
      ...props,
      id,
      frame,
      output: {...props.output, status: {...props.output.status, precisionCullCount}}
    });
  expect(() => create('wide', integerView('wide-precision', 2))).toThrow(
    /output\.status\.precisionCullCount must have 1 rows/
  );
  expect(() => create('alias', framePrecision)).toThrow(
    /output\.status\.precisionCullCount conflicts with frame\.status\.precisionCullCount/
  );
  const supplied = integerView('coverage-precision', 1);
  for (const [id, destination] of [
    ['default-precision', undefined],
    ['supplied-precision', supplied]
  ] as const) {
    const coverage = create(id, destination);
    const precision = coverage.status.precisionCullCount;
    expect(precision).toMatchObject({
      format: 'uint32',
      length: 1,
      buffer: {graph, transient: true}
    });
    if (destination) expect(precision).toBe(destination);
    const nodes = coverage.getCommandNodes(graph);
    expect(nodes).toHaveLength(coverage.estimatedCommandNodeCount);
    const reset = getParsedKernelSources(nodes).configurations.find(
      ({id: nodeId}) => nodeId === `${id}-reset-overflow`
    );
    expect(reset?.source).toContain(
      'precisionCullCount[precisionCullCountOffset] = framePrecisionCullCount[framePrecisionCullCountOffset]'
    );
    expect(reset?.source).toContain('1u, frameOverflow[frameOverflowOffset] != 0u);');
  }
  const combined = prepareSplatComposite({
    id: 'combined-cause',
    frame,
    candidateOverflow: props.output.status.candidateOverflow,
    finish: ''
  });
  expect(combined.reset.body).toContain(
    'frameOverflow[frameOverflowOffset] != 0u || framePrecisionCullCount[framePrecisionCullCountOffset] != 0u'
  );
});
