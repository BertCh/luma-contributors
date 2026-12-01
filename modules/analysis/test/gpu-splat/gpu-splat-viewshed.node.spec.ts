// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatFrame,
  GPUSplatViewshed,
  getGPUSplatCameraParameterValues,
  getSplatCubeFaceCameras,
  getGPUSplatViewshedParameterValues,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT,
  GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH,
  type GPUSplatViewshedProps
} from '@luma-contributors/analysis/splat-analysis';
import {createSplatFrameAuditProps} from '../analysis-core/kernel-audit/cases-splat-frame';
import {createKernelAuditContext} from '../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeViewshed(targetCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const targetView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32x3', length);
  const props = {
    frame: {
      cameraKind: 'orthographic',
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
        overflow: integerView('frame-overflow', 1),
        precisionCullCount: integerView('frame-precision-culls', 1)
      }
    },
    targets: targetView('targets', targetCount),
    parameters: floatView('parameters', GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      transmittance: floatView('transmittance', targetCount),
      targetStatus: integerView('target-status', targetCount),
      occluderRows: integerView('occluder-rows', targetCount),
      occluderDepths: floatView('occluder-depths', targetCount),
      status: {
        visibleCount: integerView('visible-count', 1),
        candidateOverflow: integerView('candidate-overflow', 1)
      }
    }
  } satisfies GPUSplatViewshedProps;
  return {graph, props, floatView, integerView, targetView};
}

it('refuses bad frames, target shapes, unsafe aliases and unwritten scalar status fields', () => {
  const {props, floatView, integerView, targetView} = makeViewshed();
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        targets: targetView('over-cap', GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT + 1)
      })
  ).toThrow(/^gpu-splat-viewshed targets\.length must be an integer in \[0, 8388608\]/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        maximumTileSplats: 65537
      })
  ).toThrow(/^gpu-splat-viewshed maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        frame: {...props.frame, cameraKind: 'slice'}
      })
  ).toThrow(/^gpu-splat-viewshed frame\.cameraKind must be 'perspective' or 'orthographic'/);
  for (const name of [
    'complete',
    'candidateOverflow',
    'unresolvedCount',
    'converged',
    'iterationLimitReached',
    'approximation'
  ] as const) {
    const status = {...props.frame.status, [name]: integerView(name, 1)};
    expect(() => new GPUSplatViewshed({...props, frame: {...props.frame, status}})).toThrow(
      new RegExp(`^gpu-splat-viewshed frame\\.status\\.${name} is unsupported`)
    );
  }
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^gpu-splat-viewshed .*coordinateSpace|^gpu-splat-viewshed .*longitude-latitude/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        targets: floatView('scalar-targets', 2) as unknown as typeof props.targets
      })
  ).toThrow(/^gpu-splat-viewshed targets.*float32x3/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        parameters: floatView('short-parameters', 2)
      })
  ).toThrow(/^gpu-splat-viewshed parameters must have 3 rows/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        output: {...props.output, occluderRows: integerView('short-occluders', 1)}
      })
  ).toThrow(/^gpu-splat-viewshed output\.occluderRows must have 2 rows/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, visibleCount: integerView('long-scalar', 2)}
        }
      })
  ).toThrow(/^gpu-splat-viewshed output\.status\.visibleCount must have 1 rows/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        output: {
          ...props.output,
          status: Object.assign({complete: props.frame.status.count}, props.output.status)
        }
      })
  ).toThrow(/^gpu-splat-viewshed output\.status\.complete is unsupported/);
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        output: {...props.output, targetStatus: props.frame.sceneRows}
      })
  ).toThrow(
    /^gpu-splat-viewshed outputs must not share buffers with inputs: output\.targetStatus conflicts with frame\.sceneRows/
  );
  expect(
    () =>
      new GPUSplatViewshed({
        ...props,
        output: {...props.output, occluderDepths: props.output.transmittance}
      })
  ).toThrow(
    /^gpu-splat-viewshed output\.occluderDepths must use a different buffer from output\.transmittance/
  );
});

it('rejects inherited and non-enumerable completeness before reading the status map', () => {
  const {props, integerView} = makeViewshed();
  const complete = integerView('caller-complete-certificate', 1);
  const inherited = Object.assign(Object.create({complete}), props.output.status);
  let getterCalled = false;
  const hidden = Object.defineProperty({...props.output.status}, 'complete', {
    get: () => {
      getterCalled = true;
      return complete;
    }
  });
  for (const status of [inherited, hidden]) {
    expect(() => new GPUSplatViewshed({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-viewshed output\.status\.complete is unsupported/
    );
  }
  expect(getterCalled).toBe(false);
});

it('declares a real frame with zero pair capacity at the end of a buffer', () => {
  const context = createKernelAuditContext('viewshed-zero-pair-capacity');
  const {device, graph, view} = context;
  try {
    const inputs = createSplatFrameAuditProps(context, {
      width: 1,
      height: 1,
      tileSize: 1,
      rowCount: 1,
      pairCapacity: 0
    });
    const sceneRows = graph.createDataView(view('uint32', 1).buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 0
    });
    const frame = new GPUSplatFrame({...inputs, output: {...inputs.output, sceneRows}});
    graph.add(frame);
    const props: GPUSplatViewshedProps = {
      frame: frame.port,
      targets: view('float32x3', 1),
      output: {
        transmittance: view('float32', 1),
        targetStatus: view('uint32', 1),
        status: {visibleCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
      }
    };
    const viewshed = new GPUSplatViewshed(props);
    const nodes = viewshed.getCommandNodes(graph);
    expect(nodes).toHaveLength(viewshed.estimatedCommandNodeCount);
    expect(
      nodes
        .flatMap(node => node.resources ?? [])
        .some(resource => 'buffer' in resource && resource.buffer === sceneRows)
    ).toBe(false);

    const foreignSceneRows = createTransientView(
      new GPUCommandGraph(device),
      'foreign-pairs',
      'uint32',
      0
    );
    const foreign = new GPUSplatViewshed({
      ...props,
      frame: {...frame.port, sceneRows: foreignSceneRows}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      /^gpu-splat-viewshed views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('validates optional target views and authored grid bounds at construction', () => {
  const {props, integerView, floatView} = makeViewshed();
  expect(
    () => new GPUSplatViewshed({...props, targetValidity: integerView('short-validity', 1)})
  ).toThrow(/^gpu-splat-viewshed targetValidity must have 2 rows/);
  expect(
    () => new GPUSplatViewshed({...props, targetCount: integerView('long-target-count', 2)})
  ).toThrow(/^gpu-splat-viewshed targetCount must have 1 rows/);
  expect(
    () =>
      new GPUSplatViewshed({...props, targetStatus: {complete: integerView('long-complete', 2)}})
  ).toThrow(/^gpu-splat-viewshed targetStatus\.complete must have 1 rows/);
  expect(() => new GPUSplatViewshed({...props, gridBounds: floatView('short-bounds', 3)})).toThrow(
    /^gpu-splat-viewshed gridBounds must have 4 rows/
  );
});

it('reads target loss once, refuses unsupported certificates and checks inactive tally aliases', () => {
  const {graph, props, integerView} = makeViewshed();
  const approximation = integerView('target-approximation', 1);
  let readCount = 0;
  const targetStatus = Object.create(
    Object.defineProperty({}, 'approximation', {
      get: () => {
        readCount++;
        return approximation;
      }
    })
  );
  const viewshed = new GPUSplatViewshed({...props, targetStatus});
  const nodes = viewshed.getCommandNodes(graph);
  expect(readCount).toBe(1);
  expect(nodes).toHaveLength(viewshed.estimatedCommandNodeCount);
  const loss = nodes.find(node => node.id.endsWith('-target-loss'));
  expect(
    loss?.resources?.some(resource => 'buffer' in resource && resource.buffer === approximation)
  ).toBe(true);

  const unsupported = Object.create(Object.defineProperty({}, 'converged', {value: undefined}));
  expect(() => new GPUSplatViewshed({...props, targetStatus: unsupported})).toThrow(
    /^gpu-splat-viewshed targetStatus\.converged is unsupported/
  );
  const aliased = Object.defineProperty({}, 'invalidCount', {
    value: props.output.status.visibleCount
  });
  expect(() => new GPUSplatViewshed({...props, targetStatus: aliased})).toThrow(
    /^gpu-splat-viewshed .*output\.status\.visibleCount conflicts with targetStatus\.invalidCount/
  );
  const frameDiagnostics = {
    ...props.frame.status,
    uncertainCount: integerView('frame-uncertain-count', 1),
    iterationCount: props.output.status.visibleCount
  };
  expect(
    () => new GPUSplatViewshed({...props, frame: {...props.frame, status: frameDiagnostics}})
  ).toThrow(
    /^gpu-splat-viewshed .*output\.status\.visibleCount conflicts with frame\.status\.iterationCount/
  );
});

it('packs the inclusive threshold and signed depth bias', () => {
  expect(getGPUSplatViewshedParameterValues()).toEqual(new Float32Array([1 / 255, 0.5, 0]));
  expect(
    getGPUSplatViewshedParameterValues({
      minimumAlpha: 0,
      visibilityThreshold: 1,
      depthBias: -0.25
    })
  ).toEqual(new Float32Array([0, 1, -0.25]));
  for (const settings of [
    {minimumAlpha: -1},
    {visibilityThreshold: 2},
    {depthBias: Number.POSITIVE_INFINITY}
  ]) {
    expect(() => getGPUSplatViewshedParameterValues(settings)).toThrow(
      new RegExp(`^gpu-splat-viewshed ${Object.keys(settings)[0]} must be a finite number`)
    );
  }
});

it('snapshots view identities and the walk capacity and audits every emitted WGSL module', () => {
  const baseline = makeViewshed();
  const originalKernels = getParsedKernelSources(
    new GPUSplatViewshed(baseline.props).getCommandNodes(baseline.graph)
  );
  const {graph, props, floatView, targetView, integerView} = makeViewshed();
  const original = [
    props.targets,
    props.frame.cameraParameters,
    props.frame.status.overflow,
    props.output.targetStatus
  ];
  const viewshed = new GPUSplatViewshed(props);
  props.targets = targetView('new-targets', 5);
  props.frame.width = 7;
  props.frame.cameraParameters = floatView('new-camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  props.frame.status.overflow = integerView('new-frame-overflow', 1);
  props.output.targetStatus = integerView('new-target-status', 5);
  props.maximumTileSplats = 65537;
  const updatedNodes = viewshed.getCommandNodes(graph);
  expect(updatedNodes).toHaveLength(viewshed.estimatedCommandNodeCount);
  const updatedKernels = getParsedKernelSources(updatedNodes);
  expect(updatedKernels.configurations).toEqual(originalKernels.configurations);
  const composite = updatedKernels.get('gpu-splat-viewshed-composite');
  expect(composite).toContain('min(listedCount, 1u)');
  expect(composite).toContain(
    'if (!precedesViewshedTarget(depth, targetDepth, depthBias, roundingMask))'
  );
  expect(composite).toContain('truncated && walkWouldContinue');
  expect(composite).toContain('isSplatWeightGreater(visitWeight, greatestDrop)');
  expect(composite).toContain(
    'precedesViewshedTarget(firstOmittedDepth, targetDepth, depthBias, roundingMask)'
  );
  expect(composite).toContain('readParameters(2u)');
  expect(updatedKernels.get('gpu-splat-viewshed-project-targets')).toContain(
    'getSplatCameraSpacePoint(scenePosition, cameraRotation, translation)'
  );
  for (const {id, source, constants} of updatedKernels.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const bound = updatedNodes
    .flatMap(node => node.resources ?? [])
    .map(resource => ('buffer' in resource ? resource.buffer : undefined));
  expect(bound).toEqual(expect.arrayContaining(original));
  expect(bound).not.toContain(props.targets);
  expect(bound).not.toContain(props.frame.cameraParameters);
  expect(bound).not.toContain(props.frame.status.overflow);
  expect(bound).not.toContain(props.output.targetStatus);
});

it('uploads one block for literal settings without specializing the projection or walk', () => {
  const getNodes = (depthBias: number, packed: boolean) => {
    const {graph, props, integerView} = makeViewshed(1);
    const frame = {...props.frame, sceneRows: integerView('one-pair', 1)};
    const viewshed = new GPUSplatViewshed({
      ...props,
      frame,
      depthBias,
      parameters: packed ? props.parameters : undefined
    });
    const nodes = viewshed.getCommandNodes(graph);
    expect(nodes).toHaveLength(viewshed.estimatedCommandNodeCount);
    return {ids: nodes.map(node => node.id), kernels: getParsedKernelSources(nodes)};
  };
  const first = getNodes(0, false);
  const second = getNodes(0.125, false);
  const packed = getNodes(0, true);
  expect(first.ids.filter(id => id.endsWith('-settings-upload'))).toHaveLength(1);
  expect(packed.ids.some(id => id.endsWith('-settings-upload'))).toBe(false);
  for (const suffix of ['-project-targets', '-composite']) {
    const id = `gpu-splat-viewshed${suffix}`;
    expect(first.kernels.get(id)).toEqual(second.kernels.get(id));
    expect(first.kernels.get(id)).toEqual(packed.kernels.get(id));
  }
});

it.each([
  1, 2
])('declares overflow checks for an empty batch with walk cap %i', maximumTileSplats => {
  const {graph, props} = makeViewshed(0);
  const viewshed = new GPUSplatViewshed({...props, maximumTileSplats});
  const nodes = viewshed.getCommandNodes(graph);
  expect(nodes).toHaveLength(viewshed.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toEqual([
    'gpu-splat-viewshed-reset-overflow',
    ...(maximumTileSplats === 1 ? ['gpu-splat-viewshed-tile-overflow'] : []),
    'gpu-splat-viewshed-visible-count'
  ]);
});

it('builds six square cube faces with consistent handedness around a translated eye', () => {
  const eye = [5, -2, 3] as const;
  const cameras = getSplatCubeFaceCameras(eye, {width: 16, near: 0.25, far: 20});
  const forward = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1]
  ];
  const up = [
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 0],
    [0, -1, 0]
  ];
  expect(cameras).toHaveLength(6);
  for (const [face, camera] of cameras.entries()) {
    const cameraPoint = (position: readonly number[], axis: number) =>
      camera.viewMatrix[axis] * position[0] +
      camera.viewMatrix[4 + axis] * position[1] +
      camera.viewMatrix[8 + axis] * position[2] +
      camera.viewMatrix[12 + axis];
    const onAxis = eye.map((value, index) => value + forward[face][index]);
    const aboveEye = eye.map((value, index) => value + up[face][index]);
    expect(
      [0, 1, 2].map(axis => cameraPoint(eye, axis)),
      `face ${face} eye`
    ).toEqual([0, 0, 0]);
    expect(
      [0, 1, 2].map(axis => cameraPoint(onAxis, axis)),
      `face ${face} axis`
    ).toEqual([0, 0, 1]);
    expect(cameraPoint(aboveEye, 1), `face ${face} up`).toBe(-1);
    expect(camera.focalLength.map(Math.fround)).toEqual([8, 8]);
    expect(camera.principalPoint).toEqual([8, 8]);
    expect([camera.near, camera.far]).toEqual([0.25, 20]);
  }
});

it.each([1, 8, 8192])('covers all signed cube edges and corners after packing width %i', width => {
  const directions = [-1, 0, 1];
  const faces = getSplatCubeFaceCameras([0, 0, 0], {
    width,
    near: 0.125,
    far: 12,
    overlapSeams: true
  }).map(camera => getGPUSplatCameraParameterValues(camera));
  for (const x of directions) {
    for (const y of directions) {
      for (const z of directions) {
        if (Math.abs(x) + Math.abs(y) + Math.abs(z) < 2) continue;
        const inside = faces.some(camera => {
          const component = (axis: number) =>
            camera[axis] * x + camera[axis + 4] * y + camera[axis + 8] * z;
          const depth = component(2);
          if (depth <= 0) return false;
          const column = Math.fround(Math.fround((component(0) / depth) * camera[16]) + camera[18]);
          const row = Math.fround(Math.fround((component(1) / depth) * camera[17]) + camera[19]);
          return column >= 0 && column < width && row >= 0 && row < width;
        });
        expect(inside, `direction ${[x, y, z]} on a width-${width} cube face`).toBe(true);
      }
    }
  }
});
