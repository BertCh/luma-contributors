// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {gpuLocalFrameRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPULocalFrameProjection} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-local-frame-projection';
import {
  addLocalFrameRecipe,
  type GPULocalFrameRecipeProps
} from '../../../src/gpu-spatial-analysis/geometry-measures/local-frame-recipe/local-frame-recipe';
import {selectGPULocalFrame} from '../../../src/gpu-spatial-analysis/geometry-measures/local-frame-recipe/local-frame-selection';
import {createInputBuffer, createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {LOCAL_FRAME_ORACLES, PLANAR_SCALE, PLANAR_TRANSLATION} from './local-frame-recipe-oracle';

for (const scene of LOCAL_FRAME_ORACLES) {
  it(`selects the local frame and matches the binary64 PROJ oracle at ${scene.name}`, () => {
    const {frame, scaleBound, maximumCentralAngleRadians} = selectGPULocalFrame(
      scene.extent,
      scene.objective
    );
    expect(frame.kind).toBe(
      scene.objective === 'distance' ? 'azimuthal-equidistant' : 'lambert-equal-area'
    );
    expect(frame.origin[0]).toBeCloseTo(scene.origin[0], 12);
    expect(frame.origin[1]).toBeCloseTo(scene.origin[1], 12);
    expect(frame.spatialContext.units).toBe('meters');
    expect(frame.spatialContext.datum).toBe('EPSG:4326');
    for (const row of scene.rows) {
      if (!row.forwardValid) continue;
      const [x, y] = frame.project(...row.input);
      expect(Math.abs(x - row.projected[0])).toBeLessThan(0.001);
      expect(Math.abs(y - row.projected[1])).toBeLessThan(0.001);
      if (!row.inverse) continue;
      const [longitude, latitude] = frame.unproject(
        x * PLANAR_SCALE[0] + PLANAR_TRANSLATION[0],
        y * PLANAR_SCALE[1] + PLANAR_TRANSLATION[1]
      );
      const longitudeDelta = longitude - row.inverse[0];
      expect(Math.abs(longitudeDelta - 360 * Math.round(longitudeDelta / 360))).toBeLessThan(1e-7);
      expect(Math.abs(latitude - row.inverse[1])).toBeLessThan(1e-7);
    }

    const [firstX, firstY] = frame.project(...scene.rows[0].input);
    const [secondX, secondY] = frame.project(...scene.rows[1].input);
    const planarDistance = Math.hypot(secondX - firstX, secondY - firstY);
    if (scaleBound.objective === 'distance') {
      const sphericalScale = planarDistance / scene.sphericalDistance;
      const wgs84Scale = planarDistance / scene.wgs84Distance;
      expect(sphericalScale).toBeGreaterThanOrEqual(scaleBound.sphere.minimum);
      expect(sphericalScale).toBeLessThanOrEqual(scaleBound.sphere.maximum);
      expect(wgs84Scale).toBeGreaterThanOrEqual(scaleBound.wgs84.minimum);
      expect(wgs84Scale).toBeLessThanOrEqual(scaleBound.wgs84.maximum);
      const semiMajor = 6378137;
      const semiMinor = 6356752.314245179;
      const sphereRadius = 6371008.8;
      const transverseScale = maximumCentralAngleRadians / Math.sin(maximumCentralAngleRadians);
      expect(scaleBound.wgs84.minimum).toBeCloseTo((sphereRadius * semiMinor) / semiMajor ** 2, 13);
      expect(scaleBound.wgs84.maximum).toBeCloseTo(
        (transverseScale * sphereRadius * semiMajor) / semiMinor ** 2,
        13
      );
    } else {
      expect(scaleBound.wgs84).toEqual({minimum: 1, maximum: 1});
      const [longitude, latitude] = scene.rows[0].input;
      const stepDegrees = 1e-4;
      const stepRadians = (stepDegrees * Math.PI) / 180;
      const [eastX, eastY] = frame.project(longitude + stepDegrees, latitude);
      const [westX, westY] = frame.project(longitude - stepDegrees, latitude);
      const [northX, northY] = frame.project(longitude, latitude + stepDegrees);
      const [southX, southY] = frame.project(longitude, latitude - stepDegrees);
      const determinant =
        ((eastX - westX) * (northY - southY) - (eastY - westY) * (northX - southX)) /
        (2 * stepRadians) ** 2;
      const semiMajor = 6378137;
      const semiMinor = 6356752.314245179;
      const eccentricitySquared = 1 - (semiMinor / semiMajor) ** 2;
      const latitudeRadians = (latitude * Math.PI) / 180;
      const areaElement =
        (semiMajor ** 2 * (1 - eccentricitySquared) * Math.cos(latitudeRadians)) /
        (1 - eccentricitySquared * Math.sin(latitudeRadians) ** 2) ** 2;
      const measuredAreaScale = determinant / areaElement;
      expect(measuredAreaScale).toBeCloseTo(scaleBound.wgs84.maximum, 7);
      if (scene.arealScale === undefined) throw new Error('Missing pyproj area scale');
      expect(measuredAreaScale).toBeCloseTo(scene.arealScale, 7);
    }
  });
}

it('uses a short eastward wrap and the far corner in the analytic distance bound', () => {
  const selection = selectGPULocalFrame([177, -2, -177, 2], 'distance');
  expect(selection.continuousBounds).toEqual([177, -2, 183, 2]);
  expect(selection.frame.origin).toEqual([180, 0]);
  const angle = Math.acos(Math.cos((2 * Math.PI) / 180) * Math.cos((3 * Math.PI) / 180));
  expect(selection.maximumCentralAngleRadians).toBeCloseTo(angle, 13);
  expect(selection.scaleBound).toMatchObject({
    sphere: {minimum: 1, maximum: expect.closeTo(angle / Math.sin(angle), 13)}
  });
});

it('rounds a nonzero sub-ulp spherical transverse scale outward', () => {
  const {scaleBound, maximumCentralAngleRadians} = selectGPULocalFrame(
    [-1e-7, -1e-7, 1e-7, 1e-7],
    'distance'
  );
  expect(maximumCentralAngleRadians).toBeGreaterThan(0);
  expect(scaleBound).toMatchObject({sphere: {minimum: 1}});
  if (scaleBound.objective !== 'distance') throw new Error('Expected a distance bound');
  expect(scaleBound.sphere.maximum).toBeGreaterThan(1);
  expect(scaleBound.sphere.maximum).toBeLessThanOrEqual(1 + 8 * Number.EPSILON);
});

it('keeps a continuous input branch when the wrapped midpoint is east of +180', () => {
  const selection = selectGPULocalFrame([179, 10, -177, 11], 'area');
  expect(selection.continuousBounds).toEqual([179, 10, 183, 11]);
  expect(selection.frame.origin).toEqual([-179, 10.5]);
});

it('refuses unknown objectives and unsupported geographic extents', () => {
  const extent = [179, 19, -179, 21] as const;
  expect(() => selectGPULocalFrame(extent, 'angle' as 'distance')).toThrow(
    "local-frame-recipe objective must be 'distance' or 'area'"
  );
  expect(() => selectGPULocalFrame([] as unknown as typeof extent, 'distance')).toThrow(
    /local-frame-recipe extent must contain four degree coordinates/
  );
  for (const invalidExtent of [
    [181, 19, -179, 21],
    [NaN, 19, -179, 21]
  ] as const) {
    expect(() => selectGPULocalFrame(invalidExtent, 'distance')).toThrow(
      /local-frame-recipe extent west and east must be finite degrees/
    );
  }
  for (const invalidExtent of [
    [-1, 89, 1, 90],
    [-1, 10, 1, 9]
  ] as const) {
    expect(() => selectGPULocalFrame(invalidExtent, 'distance')).toThrow(
      /local-frame-recipe extent latitudes must satisfy/
    );
  }
  for (const invalidExtent of [
    [0, -1, 0, 1],
    [-120, -1, 120, 1],
    [179, -1, -180, 1]
  ] as const) {
    expect(() => selectGPULocalFrame(invalidExtent, 'distance')).toThrow(
      /local-frame-recipe extent longitude span must be in/
    );
  }
  expect(() => selectGPULocalFrame([26, 89.991, 44, 89.999], 'distance')).toThrow(
    /local-frame-recipe extent midpoint latitude must be within/
  );
  expect(() => selectGPULocalFrame([-10, -2, 10, 2], 'area')).toThrow(
    /local-frame-recipe extent must fit within 5 degrees/
  );
});

it('preflights packed views, context, inverse limits, and the planar handoff', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const positions = createTransientView(graph, 'positions', 'uint32x4', 3);
    const output = {
      positions: createTransientView(graph, 'geographic', 'float32x4', 3),
      validity: createTransientView(graph, 'validity', 'uint32', 3)
    };
    const initialProps: GPULocalFrameRecipeProps = {
      id: 'frame-check',
      objective: 'distance',
      extent: [-1, -1, 1, 1],
      positions,
      planarBounds: [-1000, -1000, 1000, 1000],
      output,
      createPlanarStage: () => ({contributor: {getCommandNodes: () => []}})
    };
    const declare = (changes: Partial<GPULocalFrameRecipeProps>) =>
      addLocalFrameRecipe(graph, {...initialProps, ...changes});

    expect(() => declare({spatialContext: {coordinateSpace: 'planar', metric: 'native'}})).toThrow(
      /frame-check spatialContext must use longitude-latitude/
    );
    expect(() =>
      declare({
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'NAD83'}
      })
    ).toThrow(/frame-check spatialContext.datum must be WGS84/);
    expect(() => declare({longitudeConvention: 'other' as 'canonical'})).toThrow(
      /frame-check longitudeConvention must be/
    );
    expect(() =>
      declare({createPlanarStage: 0 as unknown as GPULocalFrameRecipeProps['createPlanarStage']})
    ).toThrow(/frame-check createPlanarStage must be a function/);
    expect(() => declare({positions: output.validity as unknown as typeof positions})).toThrow(
      /frame-check positions must be packed.*float32x2 or uint32x4/
    );
    const misaligned = graph.createDataView(positions.buffer, {
      format: 'float32x2',
      length: 3,
      byteOffset: 4
    });
    expect(() => declare({positions: misaligned})).toThrow(
      /frame-check positions float32x2 byteOffset must be a multiple of 8 bytes/
    );
    expect(() => declare({positions: createTransientView(graph, 'empty', 'uint32x4', 0)})).toThrow(
      /frame-check positions.length must be an integer in/
    );
    expect(() => declare({mask: positions as unknown as typeof output.validity})).toThrow(
      /frame-check mask must be packed.*uint32/
    );
    expect(() =>
      declare({mask: createTransientView(graph, 'short-source-mask', 'uint32', 2)})
    ).toThrow(/frame-check mask must have 3 rows/);
    expect(() => declare({mask: output.validity})).toThrow(
      /frame-check outputs must not share buffers with inputs/
    );
    expect(() =>
      declare({output: {...output, positions: positions as unknown as typeof output.positions}})
    ).toThrow(/frame-check output.positions must be packed.*float32x4/);
    expect(() =>
      declare({
        output: {...output, validity: output.positions as unknown as typeof output.validity}
      })
    ).toThrow(/frame-check output.validity must be packed.*uint32/);
    expect(() =>
      declare({output: {...output, positions: createTransientView(graph, 'long', 'float32x4', 4)}})
    ).toThrow(/frame-check output.positions must have 3 rows/);
    expect(() =>
      declare({output: {...output, validity: createTransientView(graph, 'short', 'uint32', 2)}})
    ).toThrow(/frame-check output.validity must have 3 rows/);
    expect(() =>
      declare({output: {...output, status: {forward: {invalidCount: output.validity}}}})
    ).toThrow(/frame-check output.status.forward.invalidCount must have 1 rows/);
    const sharedStatuses = createTransientView(graph, 'shared-statuses', 'uint32', 1);
    expect(() =>
      declare({
        output: {
          ...output,
          status: {
            forward: {invalidCount: sharedStatuses},
            inverse: {invalidCount: sharedStatuses}
          }
        }
      })
    ).toThrow(/frame-check outputs must not share a buffer/);
    const shared = graph.createDataView(positions.buffer, {format: 'float32x4', length: 3});
    expect(() => declare({output: {...output, positions: shared}})).toThrow(
      /frame-check outputs must not share buffers with inputs/
    );
    expect(() =>
      declare({planarBounds: [] as unknown as GPULocalFrameRecipeProps['planarBounds']})
    ).toThrow(/frame-check planarBounds must contain four/);
    expect(() => declare({planarBounds: [0, 1, 0, 2]})).toThrow(
      /frame-check planarBounds must be finite and strictly increasing/
    );
    expect(() => declare({planarBounds: [-800000, -800000, 800000, 800000]})).toThrow(
      /frame-check planarBounds corner radius must be at most/
    );
    expect(() =>
      declare({extent: [26, 88.5, 44, 89.5], planarBounds: [-40000, -110000, 40000, 10000]})
    ).toThrow(/frame-check planarBounds corner radius must be at most.*nearer pole/);
    const tooSmall = [0, 0, Number.MIN_VALUE, Number.MIN_VALUE] as const;
    expect(() => declare({planarBounds: tooSmall})).toThrow(
      /frame-check planarBounds must admit an inverse projection plan/
    );
    expect(() => declare({extent: tooSmall})).toThrow(
      /frame-check extent must admit a forward projection plan/
    );
    expect(() =>
      declare({
        createPlanarStage: () => ({}) as ReturnType<GPULocalFrameRecipeProps['createPlanarStage']>
      })
    ).toThrow(/frame-check createPlanarStage must return a contributor with getCommandNodes/);
    expect(() =>
      declare({
        createPlanarStage: (_ports, target) => ({
          contributor: {getCommandNodes: () => []},
          validity: createTransientView(target, 'short-mask', 'uint32', 2)
        })
      })
    ).toThrow(/frame-check createPlanarStage validity must have 3 rows/);
  } finally {
    device.destroy();
  }
});

function oneRowRecipeProps(graph: GPUCommandGraph): GPULocalFrameRecipeProps {
  return {
    objective: 'distance',
    extent: [-0.01, -0.01, 0.01, 0.01],
    positions: createTransientView(graph, 'one-row-input', 'float32x2', 1),
    planarBounds: [-1000, -1000, 1000, 1000],
    output: {
      positions: createTransientView(graph, 'one-row-result', 'float32x4', 1),
      validity: createTransientView(graph, 'one-row-validity', 'uint32', 1)
    },
    createPlanarStage: ({id, output}) => ({
      contributor: {
        getCommandNodes: target => [
          createFillNode(target, {
            id,
            operation: 'LocalFrameRecipeTest',
            view: output.positions,
            type: 'f32',
            value: '0.0'
          })
        ]
      }
    })
  };
}

it('transfers local frame cleanup to the command graph when declared by definition', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = oneRowRecipeProps(graph);
    const destroy = vi.fn();
    const options: GPULocalFrameRecipeProps & {id: string} = {
      ...props,
      id: 'local',
      createPlanarStage: (ports, target) => {
        const stage = props.createPlanarStage(ports, target);
        return {contributor: {...stage.contributor, destroy}};
      }
    };
    graph.add(gpuLocalFrameRecipe, options);
    expect(graph.getContribution('local', gpuLocalFrameRecipe).outputs.positions).toBe(
      props.output.positions
    );
    expect(destroy).toHaveBeenCalledTimes(1);
    graph.destroy();
    graph.destroy();
    expect(destroy).toHaveBeenCalledTimes(2);
  } finally {
    graph.destroy();
    device.destroy();
  }
});

it('refuses a planar stage that can resurrect a rejected row by overwriting the input mask', () => {
  const device = createNullWebGPUDevice();
  const input = createInputBuffer(device, new Float32Array([0.1, 0]));
  try {
    const graph = new GPUCommandGraph(device);
    const props = oneRowRecipeProps(graph);
    expect(() =>
      addLocalFrameRecipe(graph, {
        ...props,
        positions: importGraphBuffer(graph, 'out-of-extent', input, 'float32x2'),
        createPlanarStage: ({id, mask, output}) => ({
          validity: mask,
          contributor: {
            getCommandNodes: target => [
              createWGSLKernelNode(target, {
                id,
                operation: 'LocalFrameRecipeTest',
                invocationCount: 1,
                bindings: [
                  {name: 'validity', view: mask, type: 'u32', access: 'read_write'},
                  {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'}
                ],
                body: `positions[positionsOffset] = 120.0;
positions[positionsOffset + 1u] = -80.0;
validity[validityOffset] = 1u;`
              })
            ]
          }
        })
      })
    ).toThrow(/local-frame-recipe.*createPlanarStage validity conflicts with planar input mask/);
  } finally {
    input.destroy();
    device.destroy();
  }
});

it('cleans up both declarations after a committed inverse node ID collision', () => {
  const device = createNullWebGPUDevice();
  const createBuffer = device.createBuffer.bind(device);
  const planDestructions: {id: string; destroy: () => void}[] = [];
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id.endsWith('-projection-plan')) {
      const originalDestroy = buffer.destroy.bind(buffer);
      const destroy = vi.fn(originalDestroy);
      Object.defineProperty(buffer, 'destroy', {value: destroy});
      planDestructions.push({id: buffer.id, destroy});
    }
    return buffer;
  });
  try {
    const graph = new GPUCommandGraph(device);
    const props = oneRowRecipeProps(graph);
    const existing = createTransientView(graph, 'existing-scalar', 'uint32', 1);
    const collisionId = 'local-frame-recipe-internal-inverse';
    graph.add(
      createFillNode(graph, {
        id: collisionId,
        operation: 'LocalFrameRecipeTest',
        view: existing,
        type: 'u32',
        value: '0u'
      })
    );
    const planarDestructions: (() => void)[] = [];
    expect(() =>
      addLocalFrameRecipe(graph, {
        ...props,
        createPlanarStage: (ports, target) => {
          const stage = props.createPlanarStage(ports, target);
          const destroy = vi.fn();
          planarDestructions.push(destroy);
          return {...stage, contributor: {...stage.contributor, destroy}};
        }
      })
    ).toThrow(/local-frame-recipe-internal-inverse.*already in use/);
    expect(planarDestructions).toHaveLength(2);
    for (const destroy of planarDestructions) expect(destroy).toHaveBeenCalledTimes(1);
    expect(planDestructions.map(({id}) => id)).toEqual([
      'local-frame-recipe-internal-forward-projection-plan',
      'local-frame-recipe-internal-inverse-projection-plan',
      'local-frame-recipe-internal-forward-projection-plan',
      'local-frame-recipe-internal-inverse-projection-plan'
    ]);
    for (const {destroy} of planDestructions) expect(destroy).toHaveBeenCalledTimes(1);
  } finally {
    allocate.mockRestore();
    device.destroy();
  }
});

it('fits an ordinary wide extent above the centimetre float32 quantization floor', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const recipe = addLocalFrameRecipe(graph, {
      ...oneRowRecipeProps(graph),
      extent: [-3.3, -0.1, 3.3, 0.1]
    });
    try {
      const edgeMetres = (6371008.8 * 3.3 * Math.PI) / 180;
      const quantizationFloor = Math.abs(Math.fround(edgeMetres) - edgeMetres);
      expect(quantizationFloor).toBeGreaterThan(0.01);
      expect(recipe.forwardToleranceMeters).toBeGreaterThan(quantizationFloor);
      const projection = recipe.contributors.find(
        stage => stage instanceof GPULocalFrameProjection
      );
      if (!(projection instanceof GPULocalFrameProjection))
        throw new Error('Missing forward stage');
      expect(projection.plan.tolerance).toBe(recipe.forwardToleranceMeters);
      expect(projection.plan.float32MaxError).toBeLessThanOrEqual(recipe.forwardToleranceMeters);
    } finally {
      recipe.destroy();
    }
  } finally {
    device.destroy();
  }
});
