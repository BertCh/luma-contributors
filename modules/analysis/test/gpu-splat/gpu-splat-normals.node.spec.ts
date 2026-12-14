// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getGPUSplatNormalsParameterValues,
  GPUSplatDepth,
  GPUSplatNormals,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatNormalsProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeInputs() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const cameraParameters = view('camera', 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  const parameters = view('parameters', 'float32', 4);
  const output = {
    normals: view('normals', 'float32x3', 9),
    validity: view('validity', 'uint32', 9),
    status: {candidateOverflow: view('candidate-overflow', 'uint32', 1)}
  };
  const covariance = {
    method: 'covariance',
    space: 'scene',
    frame: {
      cameraKind: 'perspective',
      width: 3,
      height: 3,
      tileSize: 2,
      rowCount: 2,
      cameraParameters,
      records: view('records', 'float32', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('tile-offsets', 'uint32', 5),
      sceneRows: view('scene-rows', 'uint32', 2),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required-count', 'uint32', 1),
        precisionCullCount: view('frame-precision-culls', 'uint32', 1),
        overflow: view('frame-overflow', 'uint32', 1)
      }
    },
    scene: {
      positions: view('positions', 'float32x3', 2),
      scales: view('scales', 'float32x3', 2),
      rotations: view('rotations', 'float32x4', 2),
      opacities: view('opacities', 'float32', 2)
    },
    maximumTileSplats: 1,
    parameters,
    output
  } satisfies GPUSplatNormalsProps;

  const depth = {
    method: 'depth',
    depthKind: 'z',
    space: 'scene',
    cameraKind: 'perspective',
    width: 3,
    height: 3,
    cameraParameters,
    depth: view('depth', 'float32', 9),
    validity: view('depth-validity', 'uint32', 9),
    depthStatus: {candidateOverflow: view('depth-overflow', 'uint32', 1)},
    parameters,
    output
  } satisfies GPUSplatNormalsProps;
  return {graph, view, covariance, depth};
}

it('refuses dimensions, tile edge and walk capacity above their named maxima', () => {
  const {covariance, depth} = makeInputs();
  for (const axis of ['width', 'height'] as const) {
    const value = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1;
    const message = new RegExp(`^gpu-splat-normals ${axis} must be an integer in \\[1, 8192\\]`);
    expect(
      () => new GPUSplatNormals({...covariance, frame: {...covariance.frame, [axis]: value}})
    ).toThrow(message);
    expect(() => new GPUSplatNormals({...depth, [axis]: value})).toThrow(message);
  }
  expect(
    () =>
      new GPUSplatNormals({
        ...covariance,
        frame: {...covariance.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-normals frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () => new GPUSplatNormals({...covariance, maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  ).toThrow(/^gpu-splat-normals maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(() => new GPUSplatNormals({...covariance, maximumTileSplats: 0})).toThrow(
    /^gpu-splat-normals maximumTileSplats must be an integer in \[1, 65536\]/
  );
  expect(
    () => new GPUSplatNormals({...covariance, frame: {...covariance.frame, cameraKind: 'slice'}})
  ).toThrow(/^gpu-splat-normals frame\.cameraKind must be perspective or orthographic/);
});

it('validates format, lengths, candidate status and distinct input and output buffers', () => {
  const {covariance, depth, view} = makeInputs();
  expect(
    () =>
      new GPUSplatNormals({
        ...depth,
        output: {
          ...depth.output,
          normals: depth.depth as unknown as GraphDataView<'float32x3'>
        }
      })
  ).toThrow(/^gpu-splat-normals outputs must not share buffers with inputs/);
  expect(
    () =>
      new GPUSplatNormals({
        ...covariance,
        output: {
          ...covariance.output,
          normals: covariance.scene.scales
        }
      })
  ).toThrow(
    /^gpu-splat-normals outputs must not share buffers with inputs: output\.normals conflicts with scene\.scales/
  );
  expect(
    () => new GPUSplatNormals({...depth, output: {...depth.output, validity: depth.validity}})
  ).toThrow(
    /^gpu-splat-normals outputs must not share buffers with inputs: output\.validity conflicts with validity/
  );
  const {graph} = makeInputs();
  // Different logical ranges of the same buffer still alias at the dispatch level.
  const shared = graph.createTransientBuffer({
    id: 'shared-output',
    byteLength: 256,
    usage: depth.output.validity.buffer.usage
  });
  const sharedValidity = graph.createDataView(shared, {format: 'uint32', length: 9});
  const sharedStatus = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 64});
  expect(
    () =>
      new GPUSplatNormals({
        ...depth,
        output: {
          ...depth.output,
          validity: sharedValidity,
          status: {candidateOverflow: sharedStatus}
        }
      })
  ).toThrow(
    /^gpu-splat-normals output\.status\.candidateOverflow must use a different buffer from output\.validity/
  );
  expect(() => new GPUSplatNormals({...depth, depth: view('short-depth', 'float32', 8)})).toThrow(
    /^gpu-splat-normals depth must have 9 rows/
  );
  expect(
    () =>
      new GPUSplatNormals({
        ...depth,
        validity: view('wrong-mask', 'float32', 9) as unknown as GraphDataView<'uint32'>
      })
  ).toThrow(/^gpu-splat-normals validity.*uint32/);
  expect(
    () =>
      new GPUSplatNormals({
        ...depth,
        depthStatus: {candidateOverflow: view('long-input-status', 'uint32', 2)}
      })
  ).toThrow(/^gpu-splat-normals depthStatus\.candidateOverflow must have 1 rows/);
  expect(
    () => new GPUSplatNormals({...depth, output: {...depth.output, status: undefined}})
  ).toThrow(/^gpu-splat-normals output\.status\.candidateOverflow is required/);
  expect(
    () => new GPUSplatNormals({...depth, parameters: view('short-settings', 'float32', 3)})
  ).toThrow(/^gpu-splat-normals parameters must have 4 rows/);
  expect(
    () =>
      new GPUSplatNormals({
        ...covariance,
        scene: {
          ...covariance.scene,
          positions: view('long-positions', 'float32x3', 3)
        }
      })
  ).toThrow(/^gpu-splat-normals scene\.positions must have 2 rows/);
  expect(
    () =>
      new GPUSplatNormals({
        ...covariance,
        output: {
          ...covariance.output,
          status: {
            ...covariance.output.status,
            complete: depth.depthStatus.candidateOverflow
          }
        } as typeof covariance.output
      })
  ).toThrow(
    /^gpu-splat-normals output\.status\.complete is unsupported; accepted fields are candidateOverflow$/
  );
});

it('rejects inherited and non-enumerable output status before a getter can run', () => {
  const {covariance, view} = makeInputs();
  const complete = view('unwritten-complete', 'uint32', 1);
  const inheritedStatus = Object.setPrototypeOf({...covariance.output.status}, {complete});
  const hiddenStatus = Object.defineProperty({...covariance.output.status}, 'iterationCount', {
    get() {
      throw new Error('unsupported status getter was invoked');
    }
  });
  for (const [status, field] of [
    [inheritedStatus, 'complete'],
    [hiddenStatus, 'iterationCount']
  ] as const) {
    expect(
      () => new GPUSplatNormals({...covariance, output: {...covariance.output, status}})
    ).toThrow(
      new RegExp(
        `^gpu-splat-normals output\\.status\\.${field} is unsupported; accepted fields are candidateOverflow$`
      )
    );
  }
});

it.each(['own', 'inherited'])('rejects an unsupported %s precision-cull destination', placement => {
  const {covariance, view} = makeInputs();
  const precisionCullCount = view('unwritten-precision-culls', 'uint32', 1);
  let reads = 0;
  const unsupported = {
    get precisionCullCount() {
      reads++;
      return precisionCullCount;
    }
  };
  const status =
    placement === 'inherited'
      ? Object.setPrototypeOf({...covariance.output.status}, unsupported)
      : Object.defineProperty(
          {...covariance.output.status},
          'precisionCullCount',
          Object.getOwnPropertyDescriptor(unsupported, 'precisionCullCount')!
        );
  expect(
    () => new GPUSplatNormals({...covariance, output: {...covariance.output, status}})
  ).toThrow('output.status.precisionCullCount is unsupported');
  expect(reads).toBe(0);
});

it('requires explicit camera-z units for raw depth views', () => {
  const {depth} = makeInputs();
  const {depthKind: _depthKind, ...missingKind} = depth;
  for (const input of [{...depth, depthKind: 'range'}, missingKind]) {
    expect(() => new GPUSplatNormals(input as GPUSplatNormalsProps)).toThrow(
      /^gpu-splat-normals depthKind must be 'z' for depth normals$/
    );
  }
});

it('captures the real depth port status once and binds every accepted loss view', () => {
  const {graph, view, covariance, depth} = makeInputs();
  const candidateOverflow = depth.depthStatus.candidateOverflow;
  const producer = new GPUSplatDepth({
    frame: covariance.frame,
    output: {expected: {depth: depth.depth, validity: depth.validity}, status: {candidateOverflow}}
  });
  const raster = producer.port.expected;
  const overflow = view('depth-hard-overflow', 'uint32', 1);
  const complete = view('depth-complete', 'uint32', 1);
  const invalidCount = view('depth-invalid-count', 'uint32', 1);
  let completeReads = 0;
  const status = Object.defineProperties(Object.create({overflow}), {
    candidateOverflow: {value: raster.status.candidateOverflow},
    precisionCullCount: {value: raster.status.precisionCullCount},
    complete: {get: () => (++completeReads === 1 ? complete : invalidCount)},
    invalidCount: {value: invalidCount}
  });
  const normals = new GPUSplatNormals({
    method: 'depth',
    space: depth.space,
    parameters: depth.parameters,
    depthRaster: {...raster, status},
    output: depth.output
  });
  const nodes = normals.getCommandNodes(graph);
  expect(completeReads).toBe(1);
  expect(nodes.map(node => node.id)).toEqual([
    'gpu-splat-normals-depth-status',
    'gpu-splat-normals-depth'
  ]);
  expect(nodes).toHaveLength(normals.estimatedCommandNodeCount);
  const statusBuffers = (nodes[0].resources ?? []).flatMap(resource =>
    'buffer' in resource ? [resource.buffer] : []
  );
  expect(statusBuffers).toHaveLength(5);
  expect(statusBuffers).toEqual(
    expect.arrayContaining([
      overflow,
      candidateOverflow,
      raster.status.precisionCullCount,
      complete,
      depth.output.status.candidateOverflow
    ])
  );
  expect(statusBuffers).not.toContain(invalidCount);
});

it('refuses unsupported input loss and output aliasing with an inactive tally', () => {
  const {graph, depth, view} = makeInputs();
  const status = Object.defineProperty({...depth.depthStatus}, 'unresolvedCount', {
    value: view('unresolved', 'uint32', 1)
  });
  expect(() => new GPUSplatNormals({...depth, depthStatus: status})).toThrow(
    /^gpu-splat-normals depthStatus\.unresolvedCount is unsupported$/
  );
  const invalidCount = graph.createDataView(depth.output.validity.buffer, {
    format: 'uint32',
    length: 1
  });
  const aliasStatus = Object.create({invalidCount});
  expect(() => new GPUSplatNormals({...depth, depthStatus: aliasStatus})).toThrow(
    /^gpu-splat-normals outputs must not share buffers with inputs: output\.validity conflicts with depthStatus\.invalidCount$/
  );
});

it('packs and validates all per-frame settings', () => {
  expect(getGPUSplatNormalsParameterValues()).toEqual(new Float32Array([1 / 255, 1 / 255, 1, -1]));
  expect(
    getGPUSplatNormalsParameterValues({
      minimumAlpha: 0.125,
      minimumOpacity: 0.5,
      maximumSphericity: 0.25,
      discontinuityThreshold: 2
    })
  ).toEqual(new Float32Array([0.125, 0.5, 0.25, 2]));
  for (const setting of ['minimumAlpha', 'minimumOpacity', 'maximumSphericity'] as const) {
    expect(() => getGPUSplatNormalsParameterValues({[setting]: 1.25})).toThrow(
      new RegExp(`^gpu-splat-normals ${setting} must be a finite number in \\[0, 1\\]`)
    );
  }
  expect(() => getGPUSplatNormalsParameterValues({discontinuityThreshold: -0.5})).toThrow(
    /^gpu-splat-normals discontinuityThreshold must be a finite number in \[0, Infinity\]/
  );
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
] as const)('rejects unsupported input frame loss evidence in %s', field => {
  const {covariance, view} = makeInputs();
  const extraStatus = {[field]: view('extra-input-status', 'uint32', 1)};
  const ownStatus = {...covariance.frame.status, ...extraStatus};
  const inheritedStatus = Object.setPrototypeOf({...covariance.frame.status}, extraStatus);
  for (const status of [ownStatus, inheritedStatus]) {
    expect(
      () => new GPUSplatNormals({...covariance, frame: {...covariance.frame, status}})
    ).toThrow(
      new RegExp(
        `^gpu-splat-normals frame\\.status\\.${field} is unsupported; use frame\\.status\\.overflow for capacity and frame\\.status\\.precisionCullCount for projection precision$`
      )
    );
  }
});

it('uses the same analysis shaders and pipeline constants for different literal settings', () => {
  function declare(threshold: number) {
    const covarianceFixture = makeInputs();
    const depthFixture = makeInputs();
    const covariance = new GPUSplatNormals({
      ...covarianceFixture.covariance,
      parameters: undefined,
      minimumAlpha: threshold,
      minimumOpacity: threshold,
      maximumSphericity: threshold
    });
    const depth = new GPUSplatNormals({
      ...depthFixture.depth,
      parameters: undefined,
      discontinuityThreshold: threshold
    });
    const covarianceNodes = covariance.getCommandNodes(covarianceFixture.graph);
    const depthNodes = depth.getCommandNodes(depthFixture.graph);
    expect(covarianceNodes).toHaveLength(covariance.estimatedCommandNodeCount);
    expect(depthNodes).toHaveLength(depth.estimatedCommandNodeCount);
    for (const nodes of [covarianceNodes, depthNodes]) {
      expect(nodes[0].id).toBe('gpu-splat-normals-settings-upload');
    }
    return getParsedKernelSources([...covarianceNodes, ...depthNodes]).configurations.map(
      ({source, constants}) => ({source, constants})
    );
  }
  expect(declare(0.125)).toEqual(declare(0.25));
});

it('snapshots compile-time props and nested view identities for both methods', () => {
  const original = makeInputs();
  const mutated = makeInputs();
  const covariance = new GPUSplatNormals(mutated.covariance);
  const depth = new GPUSplatNormals(mutated.depth);
  const originalFrameOverflow = mutated.covariance.frame.status.overflow.buffer;
  const originalSceneScales = mutated.covariance.scene.scales.buffer;
  const originalOutputNormals = mutated.depth.output.normals.buffer;
  mutated.covariance.frame.width = 8;
  mutated.covariance.frame.status.overflow = mutated.view('new-frame-overflow', 'uint32', 1);
  mutated.covariance.scene.scales = mutated.view('new-scales', 'float32x3', 2);
  mutated.covariance.maximumTileSplats = 2;
  mutated.depth.width = 8;
  mutated.depth.output.normals = mutated.view('new-normals', 'float32x3', 9);

  const covarianceNodes = covariance.getCommandNodes(mutated.graph);
  const depthNodes = depth.getCommandNodes(mutated.graph);
  expect(covarianceNodes).toHaveLength(covariance.estimatedCommandNodeCount);
  expect(depthNodes).toHaveLength(depth.estimatedCommandNodeCount);
  expect(covarianceNodes).toHaveLength(4);
  expect(depthNodes).toHaveLength(1);
  const sources = getParsedKernelSources([...covarianceNodes, ...depthNodes]);
  const expected = getParsedKernelSources([
    ...new GPUSplatNormals(original.covariance).getCommandNodes(original.graph),
    ...new GPUSplatNormals(original.depth).getCommandNodes(original.graph)
  ]);
  expect(sources.configurations.map(kernel => kernel.source)).toEqual(
    expected.configurations.map(kernel => kernel.source)
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const resourceBuffers = [...covarianceNodes, ...depthNodes]
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resourceBuffers).toEqual(
    expect.arrayContaining([originalFrameOverflow, originalSceneScales, originalOutputNormals])
  );
  expect(resourceBuffers).not.toContain(mutated.covariance.frame.status.overflow.buffer);
  expect(resourceBuffers).not.toContain(mutated.covariance.scene.scales.buffer);
  expect(resourceBuffers).not.toContain(mutated.depth.output.normals.buffer);
});

it('uses an initialized settings view and omits row preparation without candidate capacity', () => {
  const {graph, covariance, view} = makeInputs();
  const producer = new GPUSplatNormals({
    ...covariance,
    parameters: undefined,
    frame: {...covariance.frame, sceneRows: view('empty-pairs', 'uint32', 0)}
  });
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toEqual([
    'gpu-splat-normals-settings-upload',
    'gpu-splat-normals-reset-overflow',
    'gpu-splat-normals-composite'
  ]);
  for (const {id, source, constants} of getParsedKernelSources(nodes).configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
    expect(source).not.toContain('readRowNormals');
  }
});

it('checks ownership of inactive scene views without requiring storage usage', () => {
  const {graph, covariance, view} = makeInputs();
  const foreign = makeInputs();
  const frame = {...covariance.frame, sceneRows: view('no-pairs', 'uint32', 0)};
  const copyOnly = graph.createTransientBuffer({
    id: 'unused-positions',
    byteLength: 24,
    usage: Buffer.COPY_DST
  });
  const positions = graph.createDataView(copyOnly, {format: 'float32x3', length: 2});
  const foreignProducer = new GPUSplatNormals({
    ...covariance,
    frame,
    scene: {...covariance.scene, positions: foreign.covariance.scene.positions}
  });
  expect(() => foreignProducer.getCommandNodes(graph)).toThrow(
    /^gpu-splat-normals views must belong to the target graph$/
  );
  const localProducer = new GPUSplatNormals({
    ...covariance,
    frame,
    scene: {...covariance.scene, positions}
  });
  expect(localProducer.getCommandNodes(graph)).toHaveLength(
    localProducer.estimatedCommandNodeCount
  );
});
