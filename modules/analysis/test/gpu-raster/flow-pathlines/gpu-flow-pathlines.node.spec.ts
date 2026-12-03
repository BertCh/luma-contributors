// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUFlowPathlinesParameterValues,
  GPUFlowPathlines,
  GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS,
  GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT,
  GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT,
  type GPUFlowPathlinesMode,
  type GPUFlowPathlinesProps
} from '../../../src/raster-analysis/flow-pathlines/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getRotationReference, integrateUniformVelocity} from './flow-pathlines-reference';

function makeProps(mode: GPUFlowPathlinesMode = 'pathline') {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'pathlines-test'});
  const view = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x4'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUFlowPathlinesProps = {
    grid: {width: 4, height: 2, pixelInterpretation: 'area', affine: [1, 0, 0, 0, -1, 2]},
    temporalContext: {
      axis: {kind: 'irregular'},
      encoding: 'float32-relative',
      unit: 'second',
      epoch: 0n
    },
    maximumIterations: 2,
    snapshotCount: 2,
    mode,
    releaseCount: mode === 'streakline' ? 3 : undefined,
    seeds: view('seeds', 'float32x2', 1),
    ribbonSeeds: mode === 'ribbon' ? view('partner', 'float32x2', 1) : undefined,
    parameters: view('parameters', 'float32', 6),
    velocityX: {
      id: 'velocity-x',
      format: 'float32',
      storage: {kind: 'buffer', values: view('velocity-x', 'float32', 16)},
      validity: view('velocity-validity', 'uint32', 16)
    },
    velocityY: {
      id: 'velocity-y',
      format: 'float32',
      storage: {kind: 'buffer', values: view('velocity-y', 'float32', 16)}
    },
    output: {
      positions:
        mode === 'ribbon' ? view('positions', 'float32x4', 3) : view('positions', 'float32x2', 3),
      validity: view('validity', 'uint32', 3),
      times: view('times', 'float32x2', 3),
      traceDiagnostics: view('trace-diagnostics', 'uint32x4', mode === 'streakline' ? 3 : 1),
      lastAcceptedState: mode === 'streakline' ? view('last-accepted', 'float32x4', 3) : undefined,
      ribbonGeometry: mode === 'ribbon' ? view('ribbon-geometry', 'float32x2', 3) : undefined,
      status: {approximation: view('approximation', 'uint32', 1)}
    }
  };
  return {graph, view, props};
}

it('checks the temporal integral and ribbon measure against hand-computed cases', () => {
  const snapshots = [0, 1, 3];
  const velocities = [
    [0, 0],
    [2, 0],
    [2, 2]
  ] as const;
  expect(integrateUniformVelocity([1, 1], snapshots, velocities, 0, 3)).toEqual([6, 3]);
  expect(integrateUniformVelocity([1, 1], snapshots, velocities, 1, 3)).toEqual([5, 3]);
  expect(integrateUniformVelocity([1, 1], snapshots, velocities, 2, 3)).toEqual([3, 2.5]);
  const rotation = getRotationReference([0, 0], [1, 0], 0.5, 1);
  expect(rotation.position[0]).toBeCloseTo(0.875, 12);
  expect(rotation.position[1]).toBeCloseTo(0.5, 12);
  expect(rotation.widthScale).toBeCloseTo(Math.sqrt(65) / 8, 12);
  expect(rotation.twist).toBeCloseTo(Math.atan(4 / 7), 12);
});

it('packs irregular timestamps and refuses unrepresentable timing before upload', () => {
  const settings = {snapshotTimes: [-1, 0, 2], startTime: -0, endTime: 2, timeStep: 0.5};
  expect(Array.from(getGPUFlowPathlinesParameterValues(settings))).toEqual([
    0, 2, 0.5, 2, -1, 0, 2
  ]);
  expect(() => getGPUFlowPathlinesParameterValues(settings, new Float32Array(6))).toThrow(
    /^GPUFlowPathlines destination must have exactly 7 rows/
  );
  expect(() => getGPUFlowPathlinesParameterValues({...settings, snapshotTimes: [2]})).toThrow(
    /^GPUFlowPathlines snapshotTimes.length must be an integer in/
  );
  expect(() =>
    getGPUFlowPathlinesParameterValues({...settings, snapshotTimes: [1, 1 + 1e-9]})
  ).toThrow(
    /^GPUFlowPathlines snapshotTimes\[1\] minus snapshotTimes\[0\] must be a finite number in/
  );
  expect(() => getGPUFlowPathlinesParameterValues({...settings, startTime: -2})).toThrow(
    /^GPUFlowPathlines startTime and endTime must be ordered and within snapshotTimes/
  );
  expect(() => getGPUFlowPathlinesParameterValues({...settings, releaseEndTime: 3})).toThrow(
    /^GPUFlowPathlines releaseEndTime must be within startTime and endTime/
  );
  expect(() => getGPUFlowPathlinesParameterValues({...settings, timeStep: Infinity})).toThrow(
    /^GPUFlowPathlines timeStep must be a finite number in/
  );
});

it('packs independently finite snapshot intervals even when the unused release span overflows', () => {
  const bound = Math.fround(3e38);
  const values = getGPUFlowPathlinesParameterValues({
    snapshotTimes: [-bound, 0, bound],
    startTime: -bound,
    endTime: bound,
    timeStep: bound
  });
  expect(Array.from(values)).toEqual([-bound, bound, bound, bound, -bound, 0, bound]);
});

it('validates band and result layouts, graph topology, and numeric bounds at construction', () => {
  const {graph, props, view} = makeProps();
  const {grid, output, velocityX, temporalContext} = props;
  const scoped = (change: Partial<GPUFlowPathlinesProps>, message: RegExp) => {
    expect(() => new GPUFlowPathlines({...props, ...change})).toThrow(message);
  };
  try {
    scoped({mode: 'streamline' as GPUFlowPathlinesMode}, /^GPUFlowPathlines mode must be/);
    scoped({mode: 'streakline'}, /^GPUFlowPathlines releaseCount is required/);
    scoped({releaseCount: 2}, /^GPUFlowPathlines releaseCount is only supported/);
    scoped(
      {mode: 'streakline', releaseCount: GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT + 1},
      /^GPUFlowPathlines releaseCount must be an integer in/
    );
    scoped(
      {maximumIterations: GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS + 1},
      /^GPUFlowPathlines maximumIterations must be an integer in/
    );
    scoped(
      {snapshotCount: GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT + 1},
      /^GPUFlowPathlines snapshotCount must be an integer in/
    );
    scoped(
      {grid: {...grid, pixelInterpretation: 'point'}},
      /^GPUFlowPathlines grid.pixelInterpretation must be 'area'/
    );
    scoped({grid: {...grid, width: 0}}, /^GPUFlowPathlines grid.width must be an integer in/);
    scoped({grid: {...grid, height: 65536}}, /^GPUFlowPathlines grid.height must be an integer in/);
    scoped(
      {grid: {...grid, width: 4096, height: 4096}},
      /^GPUFlowPathlines grid cell count times snapshotCount must be at most/
    );
    scoped(
      {grid: {...grid, affine: [1, 1, 0, 1, 1, 0]}},
      /^GPUFlowPathlines grid.affine must have a finite nonzero determinant/
    );
    scoped(
      {grid: {...grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}},
      /^GPUFlowPathlines grid.coordinateReferenceSystem must identify planar linear coordinates/
    );
    scoped(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^GPUFlowPathlines spatialContext .*longitude-latitude/
    );
    scoped(
      {temporalContext: {...temporalContext, axis: {kind: 'regular', step: 1}}},
      /^GPUFlowPathlines temporalContext does not support a regular temporal axis/
    );
    scoped(
      {temporalContext: {...temporalContext, encoding: 'double-single'}},
      /^GPUFlowPathlines temporalContext does not support double-single times/
    );
    scoped(
      {velocityX: {...velocityX, scale: Infinity}},
      /^GPUFlowPathlines velocityX.scale must be a finite number in/
    );
    scoped(
      {velocityX: {...velocityX, id: ''}},
      /^GPUFlowPathlines velocityX.id must be a nonempty string/
    );
    scoped(
      {velocityX: {...velocityX, offset: Infinity}},
      /^GPUFlowPathlines velocityX.offset must be a finite number in/
    );
    scoped(
      {velocityX: {...velocityX, noDataValue: Infinity}},
      /^GPUFlowPathlines velocityX.noDataValue must be a finite number in/
    );
    scoped(
      {velocityX: {...velocityX, validity: view('short-mask', 'uint32', 15)}},
      /^GPUFlowPathlines velocityX.validity must have 16 rows/
    );
    scoped(
      {
        velocityX: {
          ...velocityX,
          storage: {kind: 'buffer', values: view('short-velocity', 'float32', 15)}
        }
      },
      /^GPUFlowPathlines velocityX.storage.values must have 16 rows/
    );
    scoped(
      {parameters: view('short-params', 'float32', 5)},
      /^GPUFlowPathlines parameters must have 6 rows/
    );
    scoped({mode: 'ribbon'}, /^GPUFlowPathlines ribbonSeeds is required/);
    scoped(
      {ribbonSeeds: props.seeds},
      /^GPUFlowPathlines ribbonSeeds is required in ribbon mode and only supported there/
    );
    scoped(
      {output: {...output, positions: view('wrong-position-format', 'float32x4', 3)}},
      /^GPUFlowPathlines output.positions must be packed/
    );
    scoped(
      {output: {...output, times: view('short-times', 'float32x2', 2)}},
      /^GPUFlowPathlines output.times must have 3 rows/
    );
    scoped(
      {output: {...output, validity: view('short-validity', 'uint32', 2)}},
      /^GPUFlowPathlines output.validity must have 3 rows/
    );
    scoped(
      {mode: 'streakline', releaseCount: 3},
      /^GPUFlowPathlines output.traceDiagnostics must have 3 rows/
    );
    scoped(
      {output: {...output, status: {approximation: view('long-status', 'uint32', 2)}}},
      /^GPUFlowPathlines output.status.approximation must have 1 rows/
    );
    const unsupportedStatus = {...output.status, complete: output.status.approximation};
    scoped(
      {output: {...output, status: unsupportedStatus}},
      /^GPUFlowPathlines output.status.complete has no writer/
    );
    scoped(
      {output: {...output, times: output.positions as typeof output.times}},
      /^GPUFlowPathlines output\[1\] .*logical byte ranges must not overlap/
    );
  } finally {
    graph.device.destroy();
  }
});

it('requires a matched second seed and geometry destination for ribbons', () => {
  const {graph, props, view} = makeProps('ribbon');
  try {
    expect(
      () => new GPUFlowPathlines({...props, ribbonSeeds: view('extra-partner', 'float32x2', 2)})
    ).toThrow(/^GPUFlowPathlines ribbonSeeds must have 1 rows/);
    expect(
      () => new GPUFlowPathlines({...props, output: {...props.output, ribbonGeometry: undefined}})
    ).toThrow(/^GPUFlowPathlines output.ribbonGeometry is required/);
    const nullSeeds = null as unknown as GPUFlowPathlinesProps['ribbonSeeds'];
    expect(() => new GPUFlowPathlines({...props, ribbonSeeds: nullSeeds})).toThrow(
      /^GPUFlowPathlines ribbonSeeds is required/
    );
    const nullGeometry = null as unknown as GPUFlowPathlinesProps['output']['ribbonGeometry'];
    expect(
      () =>
        new GPUFlowPathlines({...props, output: {...props.output, ribbonGeometry: nullGeometry}})
    ).toThrow(/^GPUFlowPathlines output.ribbonGeometry is required/);
    expect(new GPUFlowPathlines(props).slotsPerSeed).toBe(3);
  } finally {
    graph.device.destroy();
  }
});

it('requires a caller-owned last state row for each streakline release', () => {
  const {graph, props, view} = makeProps('streakline');
  try {
    expect(
      () =>
        new GPUFlowPathlines({...props, output: {...props.output, lastAcceptedState: undefined}})
    ).toThrow(/^GPUFlowPathlines output.lastAcceptedState is required in streakline mode/);
    expect(
      () =>
        new GPUFlowPathlines({
          ...props,
          output: {...props.output, lastAcceptedState: view('short-last-state', 'float32x4', 2)}
        })
    ).toThrow(/^GPUFlowPathlines output.lastAcceptedState must have 3 rows/);
  } finally {
    graph.device.destroy();
  }
});

it('rejects conflicting projected CRS identities and accepts the normalized matching identity', () => {
  const {graph, props} = makeProps();
  const frame = {id: 'utm-32', kind: 'crs', crs: 'epsg:32632'} as const;
  const spatialContext = {coordinateSpace: 'planar', metric: 'native', frame} as const;
  try {
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:32631'},
      {projectionJson: {id: {authority: 'EPSG', code: 32631}}}
    ]) {
      expect(
        () =>
          new GPUFlowPathlines({
            ...props,
            grid: {...props.grid, coordinateReferenceSystem},
            spatialContext
          })
      ).toThrow(
        /^GPUFlowPathlines grid.coordinateReferenceSystem \(EPSG:32631\) must match spatialContext.frame.crs/i
      );
    }
    expect(
      () =>
        new GPUFlowPathlines({
          ...props,
          grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:32632'}},
          spatialContext
        })
    ).not.toThrow();
  } finally {
    graph.device.destroy();
  }
});

it('rejects a status getter that installs a destination and allows undefined metadata', () => {
  const {graph, props, view} = makeProps();
  const {approximation} = props.output.status;
  const complete = view('complete', 'uint32', 1);
  let getterReads = 0;
  const mutatingStatus = {
    get approximation() {
      getterReads++;
      Object.defineProperty(this, 'complete', {value: complete});
      return approximation;
    }
  };
  try {
    expect(
      () => new GPUFlowPathlines({...props, output: {...props.output, status: mutatingStatus}})
    ).toThrow(/^GPUFlowPathlines output.status.complete was added or removed/);
    expect(getterReads).toBe(1);
    const metadataStatus = {approximation, complete: undefined};
    expect(
      () => new GPUFlowPathlines({...props, output: {...props.output, status: metadataStatus}})
    ).not.toThrow();
  } finally {
    graph.device.destroy();
  }
});

it.each([
  'pathline',
  'streakline',
  'ribbon'
] as const)('declares bounded %s kernels and retains the captured ports', mode => {
  const {graph, props} = makeProps(mode);
  try {
    const capturedPositions = props.output.positions;
    const contributor = new GPUFlowPathlines(props);
    props.maximumIterations = 8;
    props.output.positions = props.output.times;
    props.velocityX.validity = undefined;
    const nodes = contributor.getCommandNodes(graph);
    const trace = nodes.find(node => node.id === `${contributor.id}-trace`);
    const positionUse = trace?.resources?.find(use => use.usage === 'storage-read-write');
    expect(positionUse && 'buffer' in positionUse ? positionUse.buffer : undefined).toBe(
      capturedPositions
    );
    const sources = getGPUCommandNodeKernelSources(nodes);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(sources.every(({source}) => getStorageBindingCount(source) <= 8)).toBe(true);
    expect(sources.find(({source}) => source.includes('MAXIMUM_ITERATIONS'))?.source).toContain(
      'const MAXIMUM_ITERATIONS: u32 = 2u'
    );
    expect(
      sources.some(({source}) => source.includes('fieldOffset + snapshotWordOffset + 2u'))
    ).toBe(true);
    const planSource = sources.find(({source}) => source.includes('planInvalid'))?.source;
    expect(planSource).toContain('workgroupBarrier();');
    if (mode === 'streakline') expect(planSource).toContain('storageBarrier();');
    expect(sources.some(({source}) => source.includes('validityX[validityXOffset + index]'))).toBe(
      true
    );
    if (mode === 'ribbon') {
      expect(sources.some(({source}) => source.includes('guardedAtan2(cross'))).toBe(true);
    }
  } finally {
    graph.device.destroy();
  }
});
