// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  GPUSplatContribution,
  GPUSplatFrame,
  getGPUSplatContributionParameterValues,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT,
  GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatContributionOutput,
  type GPUSplatContributionProps,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeContribution(rowCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const makeFrame = (name: string, width = 3, height = 2, tileSize = 2): GPUSplatFramePort => ({
    cameraKind: 'orthographic',
    width,
    height,
    tileSize,
    rowCount,
    cameraParameters: floatView(`${name}-camera`, GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    records: floatView(`${name}-records`, rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: integerView(
      `${name}-offsets`,
      getSplatTileLayout(width, height, tileSize).tileCount + 1
    ),
    sceneRows: integerView(`${name}-pairs`, rowCount),
    status: {
      count: integerView(`${name}-pair-count`, 1),
      requiredCount: integerView(`${name}-required-count`, 1),
      precisionCullCount: integerView(`${name}-precision-culls`, 1),
      overflow: integerView(`${name}-overflow`, 1)
    }
  });
  const props = {
    frame: makeFrame('first'),
    scene: {
      positions: createTransientView(graph, 'positions', 'float32x3', rowCount),
      scales: createTransientView(graph, 'scales', 'float32x3', rowCount),
      rotations: createTransientView(graph, 'rotations', 'float32x4', rowCount),
      opacities: floatView('opacities', rowCount),
      mask: integerView('mask', rowCount)
    },
    accumulate: true as boolean,
    additionalFrames: [makeFrame('second', 4)],
    parameters: floatView('parameters', GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      weights: floatView('weights', rowCount),
      pixelCounts: integerView('pixel-counts', rowCount),
      maximumWeights: floatView('maximum-weights', rowCount),
      mask: integerView('prune-mask', rowCount),
      status: {
        keptCount: integerView('kept-count', 1),
        candidateOverflow: integerView('candidate-loss', 1)
      }
    }
  } satisfies GPUSplatContributionProps;
  return {graph, props, floatView, integerView, makeFrame};
}

function getResourceBuffers(nodes: readonly GPUCommandNode[]) {
  return nodes
    .flatMap(node => node.resources ?? [])
    .flatMap(resource =>
      'buffer' in resource
        ? ['rowByteLength' in resource.buffer ? resource.buffer.buffer : resource.buffer]
        : []
    );
}

it('checks image, tile, frame count and fixed-point term caps before declaring nodes', () => {
  const {props, makeFrame} = makeContribution();
  expect(
    () => new GPUSplatContribution({...props, maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  ).toThrow(/^gpu-splat-contribution maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: {...props.frame, width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
      })
  ).toThrow(/^gpu-splat-contribution width must be an integer in \[1, 8192\]/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: {...props.frame, height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
      })
  ).toThrow(/^gpu-splat-contribution height must be an integer in \[1, 8192\]/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-contribution frame.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        additionalFrames: Array(GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT).fill(props.frame)
      })
  ).toThrow(/^gpu-splat-contribution frame count must be an integer in \[1, 64\]/);
  const largest = makeFrame('largest', 8192, 8192, 64);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: largest,
        additionalFrames: Array(GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT - 1).fill(largest)
      })
  ).toThrow(
    /^gpu-splat-contribution sum of frame width \* height must be an integer in \[1, 4294967295\]/
  );
  expect(() => new GPUSplatContribution({...props, accumulate: false})).toThrow(
    /^gpu-splat-contribution additionalFrames requires accumulate: true/
  );
});

it('checks output, frame and parameter shapes, formats and aliases', () => {
  const {props, floatView, integerView, makeFrame} = makeContribution();
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {
          ...props.output,
          weights: integerView('wrong-format', 2) as unknown as typeof props.output.weights
        }
      })
  ).toThrow(/^gpu-splat-contribution output.weights.*float32/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {...props.output, weights: floatView('short', 1)}
      })
  ).toThrow(/^gpu-splat-contribution output.weights.*2/);
  expect(
    () => new GPUSplatContribution({...props, parameters: floatView('short-parameters', 2)})
  ).toThrow(/^gpu-splat-contribution parameters.*3/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, keptCount: integerView('extra-count', 2)}
        }
      })
  ).toThrow(/^gpu-splat-contribution output.status.keptCount.*1/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: {...props.frame, records: floatView('short-records', 2)}
      })
  ).toThrow(/^gpu-splat-contribution frame.records.*16/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        frame: {...makeFrame('wrong-rows'), rowCount: 1, records: floatView('other-records', 8)}
      })
  ).toThrow(/^gpu-splat-contribution frames\[0\]\.rowCount must match scene row count \(2\)/);
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {...props.output, pixelCounts: props.additionalFrames[0].sceneRows}
      })
  ).toThrow(
    /^gpu-splat-contribution outputs must not share buffers with inputs: output.pixelCounts conflicts with frames\[1\].sceneRows/
  );
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {...props.output, weights: props.scene.opacities}
      })
  ).toThrow(
    /^gpu-splat-contribution outputs must not share buffers with inputs: output.weights conflicts with scene.opacities/
  );
  expect(
    () =>
      new GPUSplatContribution({
        ...props,
        output: {...props.output, mask: props.output.pixelCounts}
      })
  ).toThrow(
    /^gpu-splat-contribution output.mask must use a different buffer from output.pixelCounts/
  );
});

it('packs validated thresholds in shader order', () => {
  expect(Array.from(getGPUSplatContributionParameterValues())).toEqual([
    Math.fround(1 / 255),
    Math.fround(1 / 255),
    0
  ]);
  expect(
    Array.from(
      getGPUSplatContributionParameterValues({
        minimumAlpha: 0,
        minimumWeight: 17,
        minimumMaximumWeight: 0.125
      })
    )
  ).toEqual([0, 17, 0.125]);
  expect(() => getGPUSplatContributionParameterValues({minimumAlpha: 1.01})).toThrow(
    /^gpu-splat-contribution minimumAlpha/
  );
  expect(() => getGPUSplatContributionParameterValues({minimumWeight: Number.MAX_VALUE})).toThrow(
    /^gpu-splat-contribution minimumWeight/
  );
  expect(() => getGPUSplatContributionParameterValues({minimumMaximumWeight: -1})).toThrow(
    /^gpu-splat-contribution minimumMaximumWeight/
  );
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
] as const)('rejects own and inherited frame.status.%s on primary and additional frames', name => {
  const {props, integerView, makeFrame} = makeContribution(1);
  const frame = makeFrame('one-pixel', 1, 1, 1);
  const evidence = integerView(name, 1);
  const inheritedStatus = Object.assign(
    new (class {
      get [name]() {
        return evidence;
      }
    })(),
    frame.status
  );
  const expected = `gpu-splat-contribution frame.status.${name} is unsupported; use frame.status.overflow for capacity and frame.status.precisionCullCount for projection precision`;
  for (const status of [{...frame.status, [name]: evidence}, inheritedStatus]) {
    const supplied = {...frame, status};
    expect(() => new GPUSplatContribution({...props, frame: supplied})).toThrow(expected);
    expect(() => new GPUSplatContribution({...props, frame, additionalFrames: [supplied]})).toThrow(
      expected
    );
  }
});

it('rejects non-enumerable and inherited output completeness certificates', () => {
  const {props, integerView} = makeContribution(1);
  const complete = integerView('unsupported-complete', 1);
  const hiddenStatus = Object.defineProperty({...props.output.status}, 'complete', {
    value: complete
  });
  const inheritedStatus = Object.assign(
    new (class {
      get complete() {
        return complete;
      }
    })(),
    props.output.status
  );
  for (const status of [hiddenStatus, inheritedStatus]) {
    expect(() => new GPUSplatContribution({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-contribution output\.status\.complete is unsupported; accepted fields are keptCount, candidateOverflow/
    );
  }
});

it('exposes keptCount as the mask tally and rejects the generic cardinality fields', () => {
  const {props, integerView} = makeContribution(1);
  const output: GPUSplatContributionOutput = {
    ...props.output,
    status: {
      ...props.output.status,
      // @ts-expect-error The public status shape must not promise a requiredCount writer.
      requiredCount: integerView('unsupported-required-count', 1)
    }
  };
  expect(() => new GPUSplatContribution({...props, output})).toThrow(
    /^gpu-splat-contribution output\.status\.requiredCount is unsupported; accepted fields are keptCount, candidateOverflow/
  );
  const legacyStatus = {...props.output.status, count: integerView('unsupported-count', 1)};
  expect(
    () => new GPUSplatContribution({...props, output: {...props.output, status: legacyStatus}})
  ).toThrow(
    /^gpu-splat-contribution output\.status\.count is unsupported; accepted fields are keptCount, candidateOverflow/
  );
});

it('loads literal thresholds through one shared settings view with stable product shaders', () => {
  function declare(minimumWeight: number) {
    const {graph, props, makeFrame} = makeContribution(1);
    const contributor = new GPUSplatContribution({
      ...props,
      frame: makeFrame('one-pixel', 1, 1, 1),
      accumulate: false,
      additionalFrames: [],
      parameters: undefined,
      minimumWeight
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.type === 'copy').map(node => node.id)).toEqual([
      'gpu-splat-contribution-settings-upload'
    ]);
    return getParsedKernelSources(nodes);
  }
  const low = declare(0.125);
  const high = declare(0.25);
  const walk = 'gpu-splat-contribution-composite';
  const publish = 'gpu-splat-contribution-publish-rows';
  expect(low.get(walk)).toContain('readParameters(0u)');
  expect(low.get(publish)).toContain('parameters[parametersOffset + 1u]');
  expect(low.get(publish)).toContain('parameters[parametersOffset + 2u]');
  expect(low.configurations.map(kernel => kernel.configurationKey)).toEqual(
    high.configurations.map(kernel => kernel.configurationKey)
  );
  for (const sources of [low, high]) {
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  }
});

it('uses the compositor-rounded weight directly for the sum and maximum', () => {
  const {graph, props} = makeContribution(1);
  const contributor = new GPUSplatContribution({...props, accumulate: false, additionalFrames: []});
  const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
  const walk = sources.get('gpu-splat-contribution-composite');
  expect(walk).toContain('getSplatTransparencyRoundingError(1.0, -alpha, high)');
  expect(walk).toContain('getSplatTransparencyRoundingError(product, correction, high)');
  expect(walk).toContain(
    'let weight = getSplatRounded(weightWords.x + weightWords.y, roundingMask)'
  );
  expect(walk).toContain('quantizeFixedPoint(weight,');
  expect(walk).toContain('bitcast<u32>(weight)');
});

it('snapshots both frame ports, nested statuses, scene and output maps', () => {
  const {graph, props, floatView, integerView, makeFrame} = makeContribution();
  const contributor = new GPUSplatContribution(props);
  const originals = [
    props.frame.status.overflow,
    props.scene.opacities,
    props.output.mask,
    props.output.status.keptCount
  ];
  props.maximumTileSplats = 2;
  props.accumulate = false;
  props.frame.width = 99;
  props.frame.status.overflow = integerView('replacement-overflow', 1);
  props.additionalFrames[0].width = 98;
  props.additionalFrames.push(makeFrame('third', 8));
  props.scene.opacities = floatView('replacement-opacity', 2);
  props.output.mask = integerView('replacement-mask', 2);
  props.output.status.keptCount = integerView('replacement-kept-count', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(12);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('gpu-splat-contribution-frame-0-composite')).toContain('index % 3u');
  expect(sources.get('gpu-splat-contribution-frame-1-composite')).toContain('index % 4u');
  expect(sources.get('gpu-splat-contribution-frame-1-composite')).toContain('min(listedCount, 1u)');
  expect(sources.get('gpu-splat-contribution-frame-1-composite')).toContain('readParameters(0u)');
  expect(sources.get('gpu-splat-contribution-publish-rows')).toContain('parametersOffset + 2u');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const resources = getResourceBuffers(nodes);
  expect(resources).toEqual(expect.arrayContaining(originals.map(view => view.buffer)));
  for (const replacement of [
    props.frame.status.overflow,
    props.scene.opacities,
    props.output.mask,
    props.output.status.keptCount
  ]) {
    expect(resources).not.toContain(replacement.buffer);
  }
});

it('only publishes status for an empty 8192 by 8192 single frame', () => {
  const {graph, props, makeFrame} = makeContribution(0);
  const frame = makeFrame('empty-maximum-image', 8192, 8192, 64);
  const contributor = new GPUSplatContribution({
    ...props,
    frame,
    parameters: undefined,
    accumulate: false,
    additionalFrames: []
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(2);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('gpu-splat-contribution-reset-overflow')).toContain('frameOverflowOffset');
  expect(sources.has('gpu-splat-contribution-composite')).toBe(false);
  const resources = getResourceBuffers(nodes);
  expect(resources).toContain(frame.status.overflow.buffer);
  expect(resources).toContain(props.output.status.keptCount.buffer);
  expect(resources).toContain(props.output.status.candidateOverflow.buffer);
});

it('accepts the Frame producer’s zero-capacity pair view at the end of its buffer', () => {
  const {graph, props, integerView, makeFrame} = makeContribution(1);
  const frame = makeFrame('no-pair-capacity', 1, 1, 1);
  const sceneRows = graph.createDataView(integerView('pair-storage', 1).buffer, {
    format: 'uint32',
    length: 0,
    byteOffset: 4
  });
  const producer = new GPUSplatFrame({
    id: 'no-pair-capacity',
    width: frame.width,
    height: frame.height,
    tileSize: frame.tileSize,
    cameraKind: frame.cameraKind,
    cameraParameters: frame.cameraParameters,
    scene: props.scene,
    output: {...frame, sceneRows}
  });
  graph.add(producer);
  expect(producer.port.sceneRows).toBe(sceneRows);
  const contributor = new GPUSplatContribution({
    ...props,
    frame: producer.port,
    parameters: undefined,
    accumulate: false,
    additionalFrames: [],
    minimumWeight: 0,
    minimumMaximumWeight: 0
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(6);
  const sources = getParsedKernelSources(nodes);
  expect(sources.has('gpu-splat-contribution-composite')).toBe(false);
  expect(sources.get('gpu-splat-contribution-reset-overflow')).toContain('frameOverflowOffset');
  expect(sources.get('gpu-splat-contribution-publish-rows')).toContain('mask[maskOffset');
  expect(getResourceBuffers(nodes)).not.toContain(sceneRows.buffer);

  const foreignPairs = createTransientView(
    new GPUCommandGraph(graph.device),
    'foreign-pairs',
    'uint32',
    0
  );
  const foreign = new GPUSplatContribution({
    ...props,
    frame: {...producer.port, sceneRows: foreignPairs},
    accumulate: false,
    additionalFrames: []
  });
  expect(() => foreign.getCommandNodes(graph)).toThrow(
    /^gpu-splat-contribution views must belong to the target graph/
  );
});
