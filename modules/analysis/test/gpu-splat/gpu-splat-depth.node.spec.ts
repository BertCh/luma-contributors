// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatDepth,
  GPUSplatFrame,
  getGPUSplatDepthParameterValues,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEPTH_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatDepthProps,
  type GPUSplatDepthRasterPort,
  type GPUSplatDepthStatistic
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeDepth(rowCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const raster = (name: string) => ({
    depth: view(name, 'float32', 6),
    validity: view(`${name}-validity`, 'uint32', 6)
  });
  const props = {
    frame: {
      cameraKind: 'perspective' as const,
      width: 3,
      height: 2,
      tileSize: 2,
      rowCount,
      records: view('records', 'float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('offsets', 'uint32', 3),
      sceneRows: view('scene-rows', 'uint32', rowCount),
      cameraParameters: view('camera', 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      status: {
        count: view('pair-count', 'uint32', 1),
        requiredCount: view('required-count', 'uint32', 1),
        precisionCullCount: view('frame-precision-culls', 'uint32', 1),
        overflow: view('frame-overflow', 'uint32', 1),
        invalidCount: view('frame-invalid', 'uint32', 1)
      }
    },
    splatDepth: 'ray-maximum' as const,
    depthKind: 'range' as const,
    scene: {
      positions: view('positions', 'float32x3', rowCount),
      scales: view('scales', 'float32x3', rowCount),
      rotations: view('rotations', 'float32x4', rowCount),
      opacities: view('opacities', 'float32', rowCount)
    },
    parameters: view('parameters', 'float32', GPU_SPLAT_DEPTH_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      expected: raster('expected'),
      median: raster('median'),
      firstSurface: raster('first-surface'),
      maximumWeight: raster('maximum-weight'),
      status: {
        candidateOverflow: view('candidate-overflow', 'uint32', 1),
        invalidCount: view('invalid-count', 'uint32', 1)
      }
    }
  } satisfies GPUSplatDepthProps;
  return {graph, view, props};
}

it('rejects replacing a produced frame port status with the caller destination map', () => {
  const {graph, props} = makeDepth();
  try {
    const {records, tileOffsets, sceneRows, status} = props.frame;
    const output = {
      records,
      tileOffsets,
      sceneRows,
      status: {
        count: status.count,
        requiredCount: status.requiredCount,
        overflow: status.overflow,
        invalidCount: status.invalidCount
      }
    };
    const frame = new GPUSplatFrame({...props.frame, scene: props.scene, output});
    expect(() => new GPUSplatDepth({...props, frame: frame.port})).not.toThrow();
    expect(
      () =>
        new GPUSplatDepth({
          ...props,
          // @ts-expect-error Caller destinations do not include the graph-owned precision count.
          frame: {...frame.port, status: output.status}
        })
    ).toThrow('gpu-splat-depth frame.status.precisionCullCount must be given');
  } finally {
    graph.device.destroy();
  }
});

it('checks the image, tile edge, and list capacities at construction', () => {
  const {props} = makeDepth();
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatDepth({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-depth ${axis} must be an integer in \\[1, 8192\\]`));
  }
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-depth frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1
      })
  ).toThrow(/^gpu-splat-depth maximumTileSplats must be an integer in \[1, 65536\]/);
});

it('checks depth and scene semantics for slice, orthographic, and ray-maximum modes', () => {
  const {props, view} = makeDepth();
  expect(() => new GPUSplatDepth({...props, frame: {...props.frame, cameraKind: 'slice'}})).toThrow(
    /^gpu-splat-depth frame\.cameraKind cannot be slice.*section has no depth/
  );
  expect(
    () => new GPUSplatDepth({...props, frame: {...props.frame, cameraKind: 'orthographic'}})
  ).toThrow(/^gpu-splat-depth depthKind 'range' requires a perspective frame/);
  expect(
    () => new GPUSplatDepth({...props, scene: undefined} as unknown as GPUSplatDepthProps)
  ).toThrow(/^gpu-splat-depth scene must be supplied exactly when splatDepth is 'ray-maximum'/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        scene: {...props.scene, scales: view('short-scales', 'float32x3', 1)}
      })
  ).toThrow(/^gpu-splat-depth scene\.scales must have 2 rows/);
  const scene = {
    positions: view('other-position', 'float32x3', 1),
    scales: view('other-scale', 'float32x3', 1),
    rotations: view('other-rotation', 'float32x4', 1),
    opacities: view('other-opacity', 'float32', 1)
  };
  expect(() => new GPUSplatDepth({...props, scene})).toThrow(
    /^gpu-splat-depth scene must have 2 rows to match frame\.rowCount/
  );
});

it('validates packed views, lengths, output selection, and every status writer', () => {
  const {props, view} = makeDepth();
  const {expected, status} = props.output;
  expect(() => {
    // @ts-expect-error A status view does not satisfy the raster requirement.
    new GPUSplatDepth({...props, output: {status}});
  }).toThrow(/^gpu-splat-depth output must request at least one depth raster/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        output: {
          expected: {...expected, depth: expected.validity as unknown as typeof expected.depth},
          status
        }
      })
  ).toThrow(/^gpu-splat-depth output\.expected\.depth.*float32/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        output: {expected: {...expected, validity: view('short-flags', 'uint32', 5)}, status}
      })
  ).toThrow(/^gpu-splat-depth output\.expected\.validity must have 6 rows/);
  expect(
    () => new GPUSplatDepth({...props, parameters: view('short-settings', 'float32', 2)})
  ).toThrow(/^gpu-splat-depth parameters must have 3 rows/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        output: {expected, status: {candidateOverflow: view('long-status', 'uint32', 2)}}
      })
  ).toThrow(/^gpu-splat-depth output\.status\.candidateOverflow must have 1 rows/);
  expect(() => {
    new GPUSplatDepth({
      ...props,
      output: {
        expected,
        status: {
          // @ts-expect-error Depth does not write a completeness certificate.
          complete: status.invalidCount,
          ...status
        }
      }
    });
  }).toThrow(/^gpu-splat-depth output\.status\.complete is unsupported/);
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        frame: {...props.frame, status: {...props.frame.status, invalidCount: undefined}}
      })
  ).toThrow(/^gpu-splat-depth output\.status\.invalidCount requires frame\.status\.invalidCount/);
});

it('preserves known depth products and leaves dynamically selected products optional', () => {
  const {props} = makeDepth();
  const {expected, median, firstSurface, status} = props.output;
  const producer = new GPUSplatDepth({...props, output: {expected, status}});
  expectTypeOf(producer.port.expected).toEqualTypeOf<GPUSplatDepthRasterPort<'expected'>>();
  expect(producer.port.expected.depth).toBe(expected.depth);
  expect(producer.port.median).toBeUndefined();

  const omitted = new GPUSplatDepth({...props, output: {expected, median: undefined, status}});
  expectTypeOf(omitted.port.median).toEqualTypeOf<GPUSplatDepthRasterPort<'median'> | undefined>();
  expect(omitted.port.median).toBeUndefined();

  function getFirstSurface(depth: GPUSplatDepth) {
    return depth.port.firstSurface;
  }
  const surfaceProducer = new GPUSplatDepth({...props, output: {firstSurface, status}});
  const widened: GPUSplatDepth = surfaceProducer;
  expect(widened.port.firstSurface?.depth).toBe(firstSurface.depth);
  expect(getFirstSurface(surfaceProducer)?.depth).toBe(firstSurface.depth);

  expectTypeOf(() => {
    // @ts-expect-error The raster product is spelled median.
    new GPUSplatDepth({...props, output: {expected, medain: median, status}});
  }).toBeFunction();

  for (const selectExpected of [true, false]) {
    const output = selectExpected ? {expected, status} : {median, status};
    const selected = new GPUSplatDepth({...props, output});
    expectTypeOf(selected.port.expected).toEqualTypeOf<
      GPUSplatDepthRasterPort<'expected'> | undefined
    >();
    expect(selected.port.expected?.depth).toBe(selectExpected ? expected.depth : undefined);
    expect(selected.port.median?.depth).toBe(selectExpected ? undefined : median.depth);
  }
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
] as const)('rejects supplied frame.status.%s before snapshotting', name => {
  const {props, view} = makeDepth();
  const evidence = {[name]: view('frame-loss-evidence', 'uint32', 1)};
  const ownStatus = {...props.frame.status, ...evidence};
  const inheritedStatus = Object.assign(Object.create(evidence), props.frame.status);
  const message = new RegExp(
    `^gpu-splat-depth frame\\.status\\.${name} is unsupported; use frame\\.status\\.overflow for capacity and frame\\.status\\.precisionCullCount for projection precision$`
  );
  for (const status of [ownStatus, inheritedStatus]) {
    expect(() => new GPUSplatDepth({...props, frame: {...props.frame, status}})).toThrow(message);
  }
});

it('rejects hidden and inherited completeness certificates without a writer', () => {
  const {props} = makeDepth();
  const original = props.output.status;
  const prototype = Object.defineProperty({}, 'complete', {
    get: () => {
      throw new Error('Unsupported status getter was invoked');
    }
  });
  const hidden = Object.defineProperty({...original}, 'complete', {value: undefined});
  const inherited = Object.assign(Object.create(prototype), original);
  for (const status of [hidden, inherited]) {
    expect(() => new GPUSplatDepth({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-depth output\.status\.complete is unsupported; accepted fields are candidateOverflow, invalidCount, precisionCullCount$/
    );
  }
});

it('rejects a frame diagnostic that aliases an output and reads its getter once', () => {
  const {props} = makeDepth();
  let reads = 0;
  const status = Object.defineProperty({...props.frame.status}, 'validCount', {
    get() {
      reads++;
      return props.output.status.candidateOverflow;
    }
  });
  expect(() => new GPUSplatDepth({...props, frame: {...props.frame, status}})).toThrow(
    /output\.status\.candidateOverflow conflicts with frame\.status\.validCount/
  );
  expect(reads).toBe(1);
});

it('refuses input and output aliasing even when aliased views are disjoint', () => {
  const {props, graph, view} = makeDepth();
  const combined = view('shared-record-and-depth', 'float32', 22);
  const records = graph.createDataView(combined.buffer, {format: 'float32', length: 16});
  const depth = graph.createDataView(combined.buffer, {
    format: 'float32',
    byteOffset: 64,
    length: 6
  });
  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        frame: {...props.frame, records},
        output: {...props.output, expected: {...props.output.expected, depth}}
      })
  ).toThrow(
    /^gpu-splat-depth outputs must not share buffers with inputs: output\.expected\.depth conflicts with frame\.records/
  );

  expect(
    () =>
      new GPUSplatDepth({
        ...props,
        output: {
          ...props.output,
          median: {...props.output.median, validity: props.output.expected.validity}
        }
      })
  ).toThrow(
    /^gpu-splat-depth output\.median\.validity must use a separate output buffer from output\.expected\.validity/
  );
});

it('packs and bounds the three opacity inputs', () => {
  expect(getGPUSplatDepthParameterValues()).toEqual(Float32Array.of(1 / 255, 1 / 255, 0.5));
  expect(
    getGPUSplatDepthParameterValues({
      minimumAlpha: 0.25,
      minimumOpacity: 0.75,
      firstSurfaceOpacity: 0.9
    })
  ).toEqual(new Float32Array([0.25, 0.75, 0.9]));
  for (const name of ['minimumAlpha', 'minimumOpacity', 'firstSurfaceOpacity'] as const) {
    for (const value of [1.01, -0.01, NaN]) {
      expect(() => getGPUSplatDepthParameterValues({[name]: value})).toThrow(
        new RegExp(`^gpu-splat-depth ${name} must be a finite number in \\[0, 1\\]`)
      );
    }
  }
});

it.each([
  'center',
  'ray-maximum'
] as const)('uses one %s walk configuration for literal and external thresholds', splatDepth => {
  const configurations = [0.2, 0.4, undefined].map(threshold => {
    const {graph, props} = makeDepth();
    const {scene, ...base} = props;
    const settings = {
      ...base,
      parameters: threshold === undefined ? props.parameters : undefined,
      minimumAlpha: threshold,
      minimumOpacity: threshold,
      firstSurfaceOpacity: threshold
    };
    const producer = new GPUSplatDepth(
      splatDepth === 'center' ? {...settings, splatDepth} : {...settings, splatDepth, scene}
    );
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
    const [kernel] = getParsedKernelSources(nodes).getConfigurations('gpu-splat-depth-composite');
    for (const index of [0, 1, 2]) expect(kernel.source).toContain(`readParameters(${index}u)`);
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
    return kernel.configurationKey;
  });
  expect(new Set(configurations).size).toBe(1);
});

it('snapshots nested views, options and the walk cap and audits every generated kernel', () => {
  const {props, graph, view} = makeDepth();
  const control = makeDepth();
  const controlSources = getParsedKernelSources(
    new GPUSplatDepth(control.props).getCommandNodes(control.graph)
  );
  const producer = new GPUSplatDepth(props);
  const records = props.frame.records.buffer;
  const frameOverflow = props.frame.status.overflow.buffer;
  const positions = props.scene.positions.buffer;
  const outputDepth = props.output.expected.depth.buffer;
  const cameraParameters = props.frame.cameraParameters;
  const validity = props.output.expected.validity;
  const candidateOverflow = props.output.status.candidateOverflow;
  props.frame.width = 35;
  props.frame.records = view('moved-records', 'float32', 16);
  props.frame.status.overflow = view('moved-overflow', 'uint32', 1);
  props.scene.positions = view('moved-positions', 'float32x3', 2);
  props.output.expected.depth = view('moved-expected', 'float32', 6);
  props.maximumTileSplats = GPU_SPLAT_MAXIMUM_TILE_SPLATS;
  expect(producer.port.expected).toMatchObject({
    width: 3,
    height: 2,
    cameraKind: 'perspective',
    depthKind: 'range',
    splatDepth: 'ray-maximum'
  });
  expect(producer.port.expected.statistic).toBe('expected');
  expect(producer.port.median.statistic).toBe('median');
  expect(producer.port.firstSurface.statistic).toBe('first-surface');
  expect(producer.port.maximumWeight.statistic).toBe('maximum-weight');
  expectTypeOf(producer.port.firstSurface.statistic).toEqualTypeOf<'first-surface'>();
  expectTypeOf(producer.port.maximumWeight.statistic).toEqualTypeOf<'maximum-weight'>();
  expectTypeOf<GPUSplatDepthRasterPort['statistic']>().toEqualTypeOf<GPUSplatDepthStatistic>();
  expect(producer.port.expected.cameraParameters).toBe(cameraParameters);
  expect(producer.port.expected.depth.buffer).toBe(outputDepth);
  expect(producer.port.expected.validity).toBe(validity);
  expect(producer.port.expected.status).toBe(producer.port.status);
  expect(producer.port.status.candidateOverflow).toBe(candidateOverflow);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(7);
  const resourceIds = nodes.flatMap(node =>
    (node.resources ?? []).flatMap(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer ? [resource.buffer.buffer.id] : []
    )
  );
  expect(resourceIds).toEqual(
    expect.arrayContaining([records.id, frameOverflow.id, positions.id, outputDepth.id])
  );
  expect(resourceIds.filter(id => id.startsWith('moved-'))).toEqual([]);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations.map(kernel => kernel.source)).toEqual(
    controlSources.configurations.map(kernel => kernel.source)
  );
  const composite = sources.get('gpu-splat-depth-composite');
  expect(composite).toContain('min(listedCount, 1u)');
  for (const index of [0, 1, 2]) expect(composite).toContain(`readParameters(${index}u)`);
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('declares an empty-scene replay that rewrites validity without binding empty scene columns', () => {
  const {props, graph} = makeDepth(0);
  const producer = new GPUSplatDepth({
    ...props,
    output: {maximumWeight: props.output.maximumWeight, status: props.output.status}
  });
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(4);
  const sources = getParsedKernelSources(nodes);
  const composite = sources.get('gpu-splat-depth-composite');
  expect(composite).not.toMatch(/getRayMaximumDepth|readSceneRows|readPositions/);
  expect(producer.port.expected).toBeUndefined();
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('checks ownership and format of inactive views without binding them', () => {
  const {graph, props, view} = makeDepth(0);
  const unrelated = makeDepth(0);
  expect(() =>
    new GPUSplatDepth({...props, parameters: unrelated.props.parameters}).getCommandNodes(graph)
  ).toThrow(/^gpu-splat-depth views must belong to the target graph/);
  expect(
    () => new GPUSplatDepth({...props, parameters: view('short-inactive-settings', 'float32', 2)})
  ).toThrow(/^gpu-splat-depth parameters must have 3 rows/);
  const copyOnlyBuffer = graph.createTransientBuffer({
    id: 'inactive-copy-only-settings',
    byteLength: GPU_SPLAT_DEPTH_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT,
    usage: Buffer.COPY_DST
  });
  const parameters = graph.createDataView(copyOnlyBuffer, {
    format: 'float32',
    length: GPU_SPLAT_DEPTH_PARAMETER_LENGTH
  });
  const empty = new GPUSplatDepth({...props, parameters});
  expect(empty.getCommandNodes(graph)).toHaveLength(empty.estimatedCommandNodeCount);
});

it('always publishes the frame precision count on depth ports', () => {
  const {graph, view, props} = makeDepth();
  const framePrecision = view('frame-precision', 'uint32', 1);
  const frame = {
    ...props.frame,
    status: {...props.frame.status, precisionCullCount: framePrecision}
  };
  const create = (id: string, precisionCullCount?: GraphDataView<'uint32'>) =>
    new GPUSplatDepth({
      ...props,
      id,
      frame,
      output: {...props.output, status: {...props.output.status, precisionCullCount}}
    });
  expect(() => create('wide', view('wide-precision', 'uint32', 2))).toThrow(
    /output\.status\.precisionCullCount must have 1 rows/
  );
  expect(() => create('alias', framePrecision)).toThrow(
    /output\.status\.precisionCullCount conflicts with frame\.status\.precisionCullCount/
  );
  const supplied = view('depth-precision', 'uint32', 1);
  for (const [id, destination] of [
    ['default-precision', undefined],
    ['supplied-precision', supplied]
  ] as const) {
    const depth = create(id, destination);
    const precision = depth.port.status.precisionCullCount;
    expect(precision).toMatchObject({
      format: 'uint32',
      length: 1,
      buffer: {graph, transient: true}
    });
    expect(depth.port.expected.status.precisionCullCount).toBe(precision);
    if (destination) expect(precision).toBe(destination);
    const nodes = depth.getCommandNodes(graph);
    expect(nodes).toHaveLength(depth.estimatedCommandNodeCount);
    const reset = getParsedKernelSources(nodes).configurations.find(
      ({id: nodeId}) => nodeId === `${id}-reset-overflow`
    );
    expect(reset?.source).toContain(
      'precisionCullCount[precisionCullCountOffset] = framePrecisionCullCount[framePrecisionCullCountOffset]'
    );
    expect(reset?.source).toContain('1u, frameOverflow[frameOverflowOffset] != 0u);');
  }
});
