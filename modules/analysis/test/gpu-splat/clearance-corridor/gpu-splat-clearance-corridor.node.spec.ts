// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getShapeReaders} from '../../../src/splat-analysis/collision-query/splat-collision-query-kernels';
import {
  getGPUSplatClearanceCorridorParameterValues,
  GPUSplatClearanceCorridor,
  type GPUSplatClearanceCorridorProps
} from '../../../src/splat-analysis/walkable-surface/clearance-corridor/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {ellipsoid} from '../collision-query/splat-collision-reference';
import {
  COINCIDENT_PATH,
  MISSING_ROW,
  OBLIQUE_PATH,
  QUARTER_METER_SETTINGS,
  RATIO_OBSTACLE,
  RATIO_SETTINGS,
  referenceCorridor,
  referenceSphere,
  ROTATED_OBSTACLE,
  SCORE_OBSTACLE,
  SCORE_SETTINGS,
  STRAIGHT_PATH,
  STRAIGHT_SCENE,
  STRAIGHT_SETTINGS,
  TURNING_PATH,
  TURNING_SCENE,
  TURNING_SETTINGS,
  UNCERTAIN_OBSTACLE
} from './splat-clearance-corridor-oracle';

const IDENTIFIER = 'corridor-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `${IDENTIFIER}-view-${viewCount++}`, format, length);
  }
  function props(sceneCount: number, waypointCount: number): GPUSplatClearanceCorridorProps {
    const sectionCount = Math.max(0, waypointCount - 1);
    return {
      id: IDENTIFIER,
      search: 'exhaustive',
      scene: {
        positions: view('float32x3', sceneCount),
        scales: view('float32x3', sceneCount),
        rotations: view('float32x4', sceneCount),
        opacities: view('float32', sceneCount),
        mask: view('uint32', sceneCount)
      },
      path: view('float32x3', waypointCount),
      parameters: view('float32', 3),
      output: {
        positions: view('float32x3', sectionCount),
        radii: view('float32', sectionCount),
        clearance: view('float32', sectionCount),
        validity: view('uint32', sectionCount),
        obstacleIds: view('uint32', sectionCount),
        rowStatus: view('uint32', sectionCount),
        firstBlockedOrUnresolvedSection: view('uint32', 1),
        status: {
          count: view('uint32', 1),
          complete: view('uint32', 1),
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1)
        }
      }
    };
  }
  return {device, graph, view, props};
}

it('requires an exhaustive search, meter coordinates, packed inputs and bounded pair work', () => {
  const {device, view, props} = makeFixture();
  try {
    const base = props(2, 3);
    const cases: [Partial<GPUSplatClearanceCorridorProps>, RegExp][] = [
      [{search: undefined}, /search must be 'exhaustive'/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /does not support longitude-latitude/
      ],
      [{spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}}, /units/],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
        /spatialContext\.units must be meters/
      ],
      [{scene: undefined}, /scene must be given/],
      [{scene: {...base.scene, scales: view('float32x3', 3)}}, /scene\.scales must have 2 rows/],
      [{scene: {...base.scene, mask: view('uint32', 1)}}, /scene\.mask must have 2 rows/],
      [{path: undefined!}, /path must be one packed view/],
      [
        {path: view('float32x4', 3) as unknown as GPUSplatClearanceCorridorProps['path']},
        /path must be packed.*float32x3/
      ],
      [{path: view('float32x3', 1)}, /path\.length.*\[2, 4097\]/],
      [{path: view('float32x3', 4098)}, /path\.length.*\[2, 4097\]/],
      [{sigmaLevel: 0}, /sigmaLevel must be a finite number in/],
      [{minimumClearance: NaN}, /minimumClearance must be a finite number in/],
      [
        {minimumClearance: 0.5, maximumClearance: 0.25},
        /maximumClearance must be a finite number in \[0.5, 65536\]/
      ],
      [{parameters: view('float32', 2)}, /parameters must have 3 rows/],
      [
        {parameters: view('uint32', 3) as unknown as GPUSplatClearanceCorridorProps['parameters']},
        /parameters must be packed.*float32/
      ]
    ];
    for (const [patch, message] of cases) {
      expect(() => new GPUSplatClearanceCorridor({...base, ...patch})).toThrow(
        new RegExp(`^${IDENTIFIER} ${message.source}`)
      );
    }
    expect(() => new GPUSplatClearanceCorridor(props(13, 4097))).toThrow(
      /^corridor-test \(path\.length - 1\).*\[0, 262144\]/
    );
    expect(() => new GPUSplatClearanceCorridor(props(12, 4097))).not.toThrow();
    expect(getGPUSplatClearanceCorridorParameterValues()).toEqual(new Float32Array([3, 0.25, 1]));
    expect(getGPUSplatClearanceCorridorParameterValues({minimumClearance: 2})).toEqual(
      new Float32Array([3, 2, 2])
    );
    expect(
      getGPUSplatClearanceCorridorParameterValues({
        sigmaLevel: 16,
        minimumClearance: 2 ** -14,
        maximumClearance: 65536
      })
    ).toEqual(new Float32Array([16, 2 ** -14, 65536]));
  } finally {
    device.destroy();
  }
});

it('requires all declared caller destinations and rejects aliases before graph declaration', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const base = props(2, 3);
    const {output} = base;
    expect(() => new GPUSplatClearanceCorridor({...base, output: undefined!})).toThrow(
      /^corridor-test output must be given/
    );
    for (const [name, format] of [
      ['positions', 'float32x3'],
      ['radii', 'float32'],
      ['clearance', 'float32'],
      ['validity', 'uint32'],
      ['obstacleIds', 'uint32'],
      ['rowStatus', 'uint32'],
      ['firstBlockedOrUnresolvedSection', 'uint32']
    ] as const) {
      expect(
        () => new GPUSplatClearanceCorridor({...base, output: {...output, [name]: view(format, 4)}})
      ).toThrow(
        new RegExp(
          `^${IDENTIFIER} output\\.${name} must have ${name === 'firstBlockedOrUnresolvedSection' ? 1 : 2} rows`
        )
      );
      const wrongFormat = view(
        format === 'uint32' ? 'float32' : 'uint32',
        name === 'firstBlockedOrUnresolvedSection' ? 1 : 2
      );
      expect(
        () =>
          new GPUSplatClearanceCorridor({
            ...base,
            output: {...output, [name]: wrongFormat}
          })
      ).toThrow(new RegExp(`^${IDENTIFIER} output\\.${name} must be packed.*${format}`));
    }
    for (const name of ['count', 'complete', 'invalidCount', 'unresolvedCount'] as const) {
      expect(
        () =>
          new GPUSplatClearanceCorridor({
            ...base,
            output: {...output, status: {...output.status, [name]: view('uint32', 2)}}
          })
      ).toThrow(new RegExp(`^${IDENTIFIER} output\\.status\\.${name} must have 1 rows`));
      const status = {
        ...output.status,
        [name]: view('float32', 1) as unknown as (typeof output.status)[typeof name]
      };
      expect(() => new GPUSplatClearanceCorridor({...base, output: {...output, status}})).toThrow(
        new RegExp(`^${IDENTIFIER} output\\.status\\.${name} must be packed.*uint32`)
      );
    }
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...output, status: undefined!}})
    ).toThrow(/^corridor-test output\.status must be given as an object/);
    const unsupportedStatus = {...output.status, overflow: view('uint32', 1)};
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...output, status: unsupportedStatus}})
    ).toThrow(/^corridor-test output\.status\.overflow is unsupported/);
    const unsupportedStatusName = {...output.status, overflow: undefined};
    expect(
      () =>
        new GPUSplatClearanceCorridor({...base, output: {...output, status: unsupportedStatusName}})
    ).toThrow(/^corridor-test output\.status\.overflow is unsupported/);
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...output, radii: output.clearance}})
    ).toThrow(
      /^corridor-test output\.radii.*output\.clearance.*logical byte ranges must not overlap/
    );
    const inputAlias = graph.createDataView(base.path.buffer, {format: 'float32x3', length: 2});
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...output, positions: inputAlias}})
    ).toThrow(
      /^corridor-test outputs must not share buffers with inputs: output\.positions conflicts with path/
    );
    const shared = view('uint32', 4);
    const rowStatus = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 8
    });
    // Use enough backing rows for both columns, with logically disjoint yet aligned-overlapping bindings.
    const obstacleIds = graph.createDataView(shared.buffer, {format: 'uint32', length: 2});
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...output, obstacleIds, rowStatus}})
    ).toThrow(
      /^corridor-test output\.obstacleIds.*output\.rowStatus.*aligned binding byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('refuses an unsupported destination installed by a supported status getter', () => {
  const {device, view, props} = makeFixture();
  try {
    const base = props(2, 3);
    const originalStatus = base.output.status;
    const overflow = view('uint32', 1);
    let countReads = 0;
    const status = {
      ...originalStatus,
      get count() {
        countReads++;
        Object.defineProperty(this, 'overflow', {value: overflow});
        return originalStatus.count;
      }
    };
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: {...base.output, status}})
    ).toThrow(
      /^corridor-test output\.status\.overflow was added or removed while output\.status was being read/
    );
    expect(countReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('reports contributor errors for malformed untyped scene, output and clearance values', () => {
  const {device, props} = makeFixture();
  try {
    const base = props(2, 3);
    expect(
      () => new GPUSplatClearanceCorridor({...base, scene: 7 as unknown as typeof base.scene})
    ).toThrow(/^corridor-test scene must be given as an object/);
    expect(
      () => new GPUSplatClearanceCorridor({...base, output: 7 as unknown as typeof base.output})
    ).toThrow(/^corridor-test output must be given as an object/);
    const invalidSettings = {minimumClearance: 1n as unknown as number};
    expect(() => new GPUSplatClearanceCorridor({...base, ...invalidSettings})).toThrow(
      /^corridor-test minimumClearance must be a finite number in/
    );
    expect(() => getGPUSplatClearanceCorridorParameterValues(invalidSettings)).toThrow(
      /^gpu-splat-clearance-corridor minimumClearance must be a finite number in/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots port maps, shares the collision test and bounds declarations on pair and empty-scene routes', () => {
  for (const [sceneCount, waypointCount] of [
    [0, 2],
    [3, 4],
    [12, 4097]
  ]) {
    const {device, graph, view, props} = makeFixture();
    try {
      const base = props(sceneCount, waypointCount);
      base.parameters = undefined;
      const originalPath = base.path;
      const originalCount = base.output.status.count;
      const corridor = new GPUSplatClearanceCorridor(base);
      base.path = view('float32x3', 1);
      base.output.status.count = view('uint32', 2);
      base.scene.positions = view('float32x3', 1);
      const nodes = corridor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(corridor.estimatedCommandNodeCount);
      expect(nodes.find(node => node.id === `${IDENTIFIER}-validate-path`)?.resources).toEqual(
        expect.arrayContaining([expect.objectContaining({buffer: originalPath})])
      );
      expect(nodes.find(node => node.id === `${IDENTIFIER}-publish-count`)?.resources).toEqual(
        expect.arrayContaining([expect.objectContaining({buffer: originalCount})])
      );
      const kernels = getParsedKernelSources(nodes);
      const pairKernel = kernels.get(`${IDENTIFIER}-test-pairs`);
      if (sceneCount > 0) {
        expect(pairKernel).toContain(getShapeReaders('Splat', 'preparedScene'));
        expect(pairKernel).toContain('let ellipsoid = readSplatShape(sceneBase);');
        expect(pairKernel).toContain('getCollisionContactScore(sphere, ellipsoid');
        expect(pairKernel).toContain('index / SCENE_COUNT');
        expect(pairKernel).toContain('index % SCENE_COUNT');
        expect(kernels.constantsById.get(`${IDENTIFIER}-test-pairs`)?.['SCENE_COUNT']).toBe(
          sceneCount
        );
        expect(
          nodes.filter(node => node.workload?.operation === 'GPUSegmentedReduction')
        ).toHaveLength(1);
      } else {
        expect(pairKernel).toBeUndefined();
      }
      for (const {id, source, constants} of kernels.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
    } finally {
      device.destroy();
    }
  }
});

it('allows empty scene views at the end of a buffer and still checks their graph ownership', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props(0, 2);
    const buffer = fixture.view('float32x3', 1).buffer;
    const endView = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
      format: Format
    ) => fixture.graph.createDataView(buffer, {format, length: 0, byteOffset: 12});
    const scene = {
      positions: endView('float32x3'),
      scales: endView('float32x3'),
      rotations: endView('float32x4'),
      opacities: endView('float32'),
      mask: endView('uint32')
    };
    expect(buffer.byteLength).toBe(12);
    const nodes = new GPUSplatClearanceCorridor({...base, scene}).getCommandNodes(fixture.graph);
    expect(nodes.some(node => node.id === `${IDENTIFIER}-publish-geometry`)).toBe(true);
    expect(nodes.some(node => node.id === `${IDENTIFIER}-prepare-scene`)).toBe(false);
    const foreignScene = {...scene, opacities: other.view('float32', 0)};
    expect(() =>
      new GPUSplatClearanceCorridor({...base, scene: foreignScene}).getCommandNodes(fixture.graph)
    ).toThrow(/^corridor-test views must belong to the target graph/);
  } finally {
    fixture.device.destroy();
    other.device.destroy();
  }
});

it('preflights foreign views and derived scratch against the device limit', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props(100, 101);
    expect(() =>
      new GPUSplatClearanceCorridor({
        ...base,
        parameters: other.view('float32', 3)
      }).getCommandNodes(fixture.graph)
    ).toThrow(/^corridor-test views must belong to the target graph/);
    Object.defineProperty(fixture.device, 'limits', {
      value: {...fixture.device.limits, maxStorageBufferBindingSize: 12_000}
    });
    expect(() => new GPUSplatClearanceCorridor(base).getCommandNodes(fixture.graph)).toThrow(
      /^corridor-test.*pair evidence.*12000/
    );
  } finally {
    fixture.device.destroy();
    other.device.destroy();
  }
});

it('anchors the exhaustive oracle to straight, turning and coincident-waypoint geometry', () => {
  const straight = referenceCorridor(STRAIGHT_PATH, STRAIGHT_SCENE, STRAIGHT_SETTINGS);
  expect(straight.sections.map(section => section.code)).toEqual([4, 4, 2]);
  expect(straight.sections.map(section => section.obstacleId)).toEqual([1, 2, 2]);
  expect(straight.sections.map(section => section.clearance)).toEqual([0.5, 1, NaN]);
  expect(straight.sections.map(section => section.radius)).toEqual([1.5, 2, NaN]);
  expect(straight.count).toBe(2);

  const turn = referenceCorridor(TURNING_PATH, TURNING_SCENE, TURNING_SETTINGS);
  expect(turn.sections.map(section => section.center)).toEqual([
    [1, 0, 0],
    [2, 1, 0],
    [2, 2, 1]
  ]);
  expect(turn.sections.map(section => section.code)).toEqual([4, 2, 4]);
  expect(turn.sections.map(section => section.obstacleId)).toEqual([1, 1, 1]);
  expect(turn.count).toBe(1);
  expect(turn.firstStop).toBe(1);
  expect(turn.unresolvedCount).toBe(0);

  const repeated = referenceCorridor(
    [
      [1, 2, 3],
      [1, 2, 3]
    ],
    [],
    TURNING_SETTINGS
  );
  expect(repeated.sections[0]).toMatchObject({center: [1, 2, 3], clearance: 0.5, radius: 0.5});
  expect(repeated.firstStop).toBe(MISSING_ROW);
  expect(repeated.complete).toBe(1);

  const unsupported = ellipsoid([30, 10, 0], [1, 2 ** -20, 1]);
  const withUnknown = referenceCorridor(
    TURNING_PATH,
    [unsupported, TURNING_SCENE[1]],
    TURNING_SETTINGS
  );
  expect(withUnknown.sections.map(section => section.code)).toEqual([3, 2, 3]);
  expect(withUnknown.sections.map(section => section.obstacleId)).toEqual([0, 1, 0]);
  expect(withUnknown.unresolvedCount).toBe(2);
});

it('anchors radius-ratio, contact-uncertainty and float32 score-range status at row zero', () => {
  // The exact ratio at 256 m is supported. The outward guard makes it strictly greater than 2^16.
  expect(referenceSphere([0, 0, 0], 256, [RATIO_OBSTACLE], 1)).toEqual({
    code: 1,
    obstacleId: MISSING_ROW
  });
  expect(referenceSphere([0, 0, 0], 256 * (1 + 2 ** -18), [RATIO_OBSTACLE], 1)).toEqual({
    code: 3,
    obstacleId: 0
  });
  // For the wide pair, the radius sum is less than 3 and the squared contact distance exceeds 2^136.
  for (const [obstacle, settings] of [
    [RATIO_OBSTACLE, RATIO_SETTINGS],
    [SCORE_OBSTACLE, SCORE_SETTINGS]
  ] as const) {
    expect(referenceCorridor(COINCIDENT_PATH, [obstacle], settings)).toMatchObject({
      count: 0,
      complete: 0,
      firstStop: 0,
      invalidCount: 0,
      unresolvedCount: 1,
      sections: [{code: 3, obstacleId: 0, clearance: NaN}]
    });
  }
  // The tolerance boundary sits at the padded maximum. The previous level is 0.4375 m.
  const splats = [UNCERTAIN_OBSTACLE];
  expect(referenceSphere([0, 0, 0], 0.5 + 2 ** -19, splats, 1)).toEqual({code: 3, obstacleId: 0});
  expect(referenceCorridor(COINCIDENT_PATH, splats, TURNING_SETTINGS)).toMatchObject({
    count: 1,
    complete: 1,
    firstStop: MISSING_ROW,
    invalidCount: 0,
    unresolvedCount: 0,
    sections: [{code: 5, obstacleId: 0, clearance: 0.4375}]
  });
});

it('anchors the oblique radius and a resolved blocker whose rotation sign changes the answer', () => {
  // A nearest-float32 length-plus-clearance can round down. The ideal lower bound is irrational.
  const oblique = referenceCorridor(OBLIQUE_PATH, [], QUARTER_METER_SETTINGS);
  expect(oblique.sections[0]).toMatchObject({
    code: 1,
    center: [1, 1, 0],
    clearance: 0.25,
    radius: Math.SQRT2 + 0.25
  });
  expect(Math.fround(Math.fround(Math.SQRT2) + 0.25)).toBeLessThan(oblique.sections[0].radius);

  // The displacement follows the long axis at +45 degrees. Transposing the rotation puts
  // the short axis along the same displacement. sqrt(2) is between the two radius sums.
  expect(
    referenceCorridor(COINCIDENT_PATH, [ROTATED_OBSTACLE], QUARTER_METER_SETTINGS)
  ).toMatchObject({
    count: 0,
    complete: 0,
    firstStop: 0,
    invalidCount: 0,
    unresolvedCount: 0,
    sections: [{code: 2, obstacleId: 0}]
  });
  const [scalar, east, north, up] = ROTATED_OBSTACLE.rotation;
  const transposed = {...ROTATED_OBSTACLE, rotation: [scalar, -east, -north, -up] as const};
  expect(referenceCorridor(COINCIDENT_PATH, [transposed], QUARTER_METER_SETTINGS)).toMatchObject({
    count: 1,
    complete: 1,
    firstStop: MISSING_ROW,
    sections: [{code: 1, obstacleId: MISSING_ROW}]
  });
});
