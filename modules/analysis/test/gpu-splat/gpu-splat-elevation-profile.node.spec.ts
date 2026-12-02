// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatElevationProfileGridBounds,
  getGPUSplatElevationProfileParameterValues,
  getSplatNadirCamera,
  getSplatProfileStations,
  GPUSplatElevationProfile,
  GPUSplatFrame,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT,
  GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatElevationProfileProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from '../../src/splat-analysis/operations/splat-frame-nodes';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeProfile(stationCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    name: string,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    frame: {
      cameraKind: 'orthographic',
      width: 8,
      height: 8,
      tileSize: 8,
      rowCount: 2,
      records: view('float32', 'records', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
      cameraParameters: view('float32', 'camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      tileOffsets: view('uint32', 'offsets', 2),
      sceneRows: view('uint32', 'pairs', 2),
      status: {
        count: view('uint32', 'pair-count', 1),
        requiredCount: view('uint32', 'required', 1),
        overflow: view('uint32', 'frame-overflow', 1),
        precisionCullCount: view('uint32', 'frame-precision-culls', 1)
      }
    },
    scene: {
      positions: view('float32x3', 'positions', 2),
      scales: view('float32x3', 'scales', 2),
      rotations: view('float32x4', 'rotations', 2),
      opacities: view('float32', 'opacities', 2)
    },
    stations: view('float32x2', 'stations', stationCount),
    parameters: view('float32', 'parameters', GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      elevations: view('float32', 'elevations', stationCount),
      opacity: view('float32', 'opacity', stationCount),
      dispersion: view('float32', 'dispersion', stationCount),
      rowStatus: view('uint32', 'station-status', stationCount),
      status: {
        validCount: view('uint32', 'count', 1),
        candidateOverflow: view('uint32', 'candidate-overflow', 1)
      }
    }
  } satisfies GPUSplatElevationProfileProps;
  return {graph, props, view};
}

it('places equal distances around a corner and keeps the remainder as a shorter interval', () => {
  const path = [0, 0, 3, 0, 3, 4];
  expect(getSplatProfileStations(path, {spacing: 1})).toEqual({
    positions: new Float32Array([0, 0, 1, 0, 2, 0, 3, 0, 3, 1, 3, 2, 3, 3, 3, 4]),
    distances: new Float32Array([0, 1, 2, 3, 4, 5, 6, 7]),
    segmentIndices: new Uint32Array([0, 0, 0, 1, 1, 1, 1, 1])
  });
  expect(getSplatProfileStations(path, {spacing: 2})).toEqual({
    positions: new Float32Array([0, 0, 2, 0, 3, 1, 3, 3, 3, 4]),
    distances: new Float32Array([0, 2, 4, 6, 7]),
    segmentIndices: new Uint32Array([0, 0, 1, 1, 1])
  });
  expect(getSplatProfileStations(path, {stationCount: 3})).toEqual({
    positions: new Float32Array([0, 0, 3, 0.5, 3, 4]),
    distances: new Float32Array([0, 3.5, 7]),
    segmentIndices: new Uint32Array([0, 1, 1])
  });
});

it('skips zero-length segments, preserves endpoints and measures before rounding', () => {
  expect(
    getSplatProfileStations([0, 0, 0, 0, 3, 0, 3, 0, 3, 4, 3, 4], {stationCount: 8}).segmentIndices
  ).toEqual(new Uint32Array([1, 1, 1, 3, 3, 3, 3, 3]));
  const coincident = [1, 2, 1, 2, 1, 2];
  expect(getSplatProfileStations(coincident, {spacing: 1})).toEqual({
    positions: new Float32Array([1, 2]),
    distances: new Float32Array([0]),
    segmentIndices: new Uint32Array([0])
  });
  expect(getSplatProfileStations(coincident, {stationCount: 3})).toEqual({
    positions: new Float32Array([1, 2, 1, 2, 1, 2]),
    distances: new Float32Array([0, 0, 0]),
    segmentIndices: new Uint32Array([0, 0, 0])
  });
  expect(
    getSplatProfileStations(new Float64Array([16_777_216, 0, 16_777_217, 0]), {spacing: 0.5})
      .distances
  ).toEqual(new Float32Array([0, 0.5, 1]));
  expect(getSplatProfileStations([0, 0, 0.3, 0], {spacing: 0.1}).distances).toEqual(
    new Float32Array([0, 0.1, 0.2, 0.3])
  );
});

it('emits one endpoint at an exact Pythagorean spacing multiple', () => {
  expect(getSplatProfileStations([0, 0, 399, 40], {spacing: 401})).toEqual({
    positions: new Float32Array([0, 0, 399, 40]),
    distances: new Float32Array([0, 401]),
    segmentIndices: new Uint32Array([0, 0])
  });
});

it('assigns an exact count-mode corner to its outgoing segment', () => {
  const result = getSplatProfileStations([0, 0, 15, 0, 15, 7], {stationCount: 23});
  expect(result.positions.slice(30, 32)).toEqual(new Float32Array([15, 0]));
  expect(result.distances[15]).toBe(15);
  expect(result.segmentIndices.slice(14, 17)).toEqual(new Uint32Array([0, 1, 1]));
});

it('packs the half-open authored grid bounds with directional rounding', () => {
  const bounds = getGPUSplatElevationProfileGridBounds({
    westEdge: 0,
    northEdge: 3.9,
    cellSize: 3.9,
    width: 1,
    height: 1
  });
  expect(bounds).toEqual(new Float32Array([0, 3.8999998569488525, 3.9000000953674316, 0]));

  const includesOrigin = ([west, north, east, south]: Float32Array) =>
    0 >= west && 0 <= north && 0 < east && 0 > south;
  const cellSize = 10 / 3;
  expect(3 * cellSize).toBe(10);
  const eastGrid = {westEdge: -10, northEdge: 1, cellSize, width: 3, height: 1};
  const southGrid = {westEdge: -1, northEdge: 10, cellSize, width: 1, height: 3};
  const eastCancellation = getGPUSplatElevationProfileGridBounds(eastGrid);
  const southCancellation = getGPUSplatElevationProfileGridBounds(southGrid);
  expect(eastCancellation[2]).toBe(2 ** -51);
  expect(southCancellation[3]).toBe(-(2 ** -51));
  expect(includesOrigin(eastCancellation)).toBe(true);
  expect(includesOrigin(southCancellation)).toBe(true);
  // Substitute a binary-exact span to put the origin exactly on each exclusive edge.
  expect(
    includesOrigin(getGPUSplatElevationProfileGridBounds({...eastGrid, westEdge: -9, cellSize: 3}))
  ).toBe(false);
  expect(
    includesOrigin(getGPUSplatElevationProfileGridBounds({...southGrid, northEdge: 9, cellSize: 3}))
  ).toBe(false);
  // A residual from addition alone can straddle a float32 word as well.
  const addition = getGPUSplatElevationProfileGridBounds({
    westEdge: 1,
    northEdge: -1,
    cellSize: 2 ** -55,
    width: 1,
    height: 1
  });
  expect(addition).toEqual(Float32Array.of(1, -1, 1 + 2 ** -23, -1 - 2 ** -23));
  const {props, view} = makeProfile();
  expect(
    () => new GPUSplatElevationProfile({...props, gridBounds: view('float32', 'bad-bounds', 3)})
  ).toThrow(/^gpu-splat-elevation-profile gridBounds must have 4 rows/);
});

it('checks path shape, coordinate range, station options and both ways of exceeding the cap', () => {
  const identifier = /^gpu-splat-elevation-profile/;
  for (const path of [
    [0, 1],
    [0, 0, 1, 2, 3],
    [0, NaN, 1, 2],
    [0, 0, Infinity, 2]
  ]) {
    expect(() => getSplatProfileStations(path, {stationCount: 2})).toThrow(identifier);
  }
  expect(() => getSplatProfileStations([-3e38, 0, 3e38, 0], {stationCount: 2})).toThrow(
    /^gpu-splat-elevation-profile path length/
  );
  for (const spacing of [0, -1, Infinity, NaN]) {
    expect(() => getSplatProfileStations([0, 0, 1, 0], {spacing})).toThrow(
      /^gpu-splat-elevation-profile spacing must be finite and positive/
    );
  }
  const count = GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT;
  expect(() => getSplatProfileStations([0, 0, 1, 0], {stationCount: count + 1})).toThrow(
    /^gpu-splat-elevation-profile stationCount must be an integer in \[2, 1048576\]/
  );
  expect(() => getSplatProfileStations([0, 0, count, 0], {spacing: 1})).toThrow(
    /^gpu-splat-elevation-profile stationCount from spacing must be an integer in \[2, 1048576\]/
  );
  expect(() => getSplatProfileStations([0, 0, 1, 0], {stationCount: 1})).toThrow(
    /^gpu-splat-elevation-profile stationCount must be an integer in \[2, 1048576\]/
  );
});

it('asserts camera word 14 stores top elevation and validates runtime thresholds', () => {
  const grid = {width: 8, height: 8, westEdge: -9, northEdge: 12, cellSize: 0.25};
  const camera = getSplatNadirCamera(grid, {topElevation: 37.5, bottomElevation: 3});
  const packed = getGPUSplatCameraParameterValues(camera);
  expect(packed.slice(12, 20)).toEqual(new Float32Array([9, 12, 37.5, 1, 4, 4, 0, 0]));
  expect(packed[10] * 4.5 + packed[14]).toBe(33);
  expect(getGPUSplatElevationProfileParameterValues()).toEqual(
    new Float32Array([1 / 255, 1 / 255, 0.5])
  );
  expect(
    getGPUSplatElevationProfileParameterValues({
      minimumAlpha: 0.25,
      minimumOpacity: 0.125,
      firstSurfaceOpacity: 0.75
    })
  ).toEqual(new Float32Array([0.25, 0.125, 0.75]));
  for (const setting of ['minimumAlpha', 'minimumOpacity', 'firstSurfaceOpacity'] as const) {
    expect(() => getGPUSplatElevationProfileParameterValues({[setting]: 1.01})).toThrow(
      new RegExp(`^gpu-splat-elevation-profile ${setting} must be a finite number in \\[0, 1\\]`)
    );
  }
});

it('refuses perspective, slices, mismatched scenes and inputs one above every construction cap', () => {
  const {props, view} = makeProfile();
  expectTypeOf<Omit<typeof props, 'scene'>>().not.toExtend<GPUSplatElevationProfileProps>();
  expectTypeOf<
    Omit<typeof props, 'scene'> & {splatDepth: 'center'}
  >().toExtend<GPUSplatElevationProfileProps>();
  expectTypeOf<
    typeof props & {splatDepth: 'center'}
  >().not.toExtend<GPUSplatElevationProfileProps>();
  for (const cameraKind of ['perspective', 'slice'] as const) {
    expect(
      () => new GPUSplatElevationProfile({...props, frame: {...props.frame, cameraKind}})
    ).toThrow(/^gpu-splat-elevation-profile frame\.cameraKind must be 'orthographic'/);
  }
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        scene: undefined
      } as unknown as GPUSplatElevationProfileProps)
  ).toThrow(/^gpu-splat-elevation-profile scene must be supplied for splatDepth 'ray-maximum'/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        splatDepth: 'center'
      } as unknown as GPUSplatElevationProfileProps)
  ).toThrow(/omitted for 'center'/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        scene: {...props.scene, scales: view('float32x3', 'short-scales', 1)}
      })
  ).toThrow(/^gpu-splat-elevation-profile scene\.scales must have 2 rows/);
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatElevationProfile({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(
      new RegExp(`^gpu-splat-elevation-profile ${axis} must be an integer in \\[1, 8192\\]`)
    );
  }
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-elevation-profile frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        frame: {...props.frame, rowCount: GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT + 1}
      })
  ).toThrow(/^gpu-splat-elevation-profile frame\.rowCount must be an integer in \[0, 4194304\]/);
  expect(
    () =>
      new GPUSplatElevationProfile({...props, maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  ).toThrow(/^gpu-splat-elevation-profile maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        stations: view(
          'float32x2',
          'too-many-stations',
          GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT + 1
        )
      })
  ).toThrow(/^gpu-splat-elevation-profile stations\.length must be an integer in \[0, 1048576\]/);
});

it('declares a real frame-to-profile graph with zero pair capacity at the end of the buffer', () => {
  const {graph, props, view} = makeProfile(1);
  const sceneRows = graph.createDataView(view('uint32', 'zero-pair-buffer', 1).buffer, {
    format: 'uint32',
    byteOffset: 4,
    length: 0
  });
  const scene = {
    positions: view('float32x3', 'zero-pair-positions', 1),
    scales: view('float32x3', 'zero-pair-scales', 1),
    rotations: view('float32x4', 'zero-pair-rotations', 1),
    opacities: view('float32', 'zero-pair-opacities', 1)
  };
  const frame = new GPUSplatFrame({
    scene,
    width: 1,
    height: 1,
    tileSize: 1,
    cameraKind: 'orthographic',
    cameraParameters: props.frame.cameraParameters,
    output: {
      records: view('float32', 'zero-pair-record', GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: props.frame.tileOffsets,
      sceneRows,
      status: props.frame.status
    }
  });
  graph.add(frame);
  const profile = new GPUSplatElevationProfile({...props, frame: frame.port, scene});
  const nodes = profile.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(nodes.length).toBeLessThanOrEqual(profile.estimatedCommandNodeCount);
  expect(sources.get('gpu-splat-elevation-profile-reset-overflow')).toContain('frameOverflow[');
  expect(sources.get('gpu-splat-elevation-profile-composite')).not.toContain('readSceneRows');
  expect(nodes.some(node => node.id.endsWith('-ray-slopes'))).toBe(false);

  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const foreignSceneRows = createTransientView(foreignGraph, 'foreign-zero-pairs', 'uint32', 0);
  const foreignProfile = new GPUSplatElevationProfile({
    ...props,
    scene,
    frame: {...frame.port, sceneRows: foreignSceneRows}
  });
  expect(() => foreignProfile.getCommandNodes(graph)).toThrow(
    /^gpu-splat-elevation-profile views must belong to the target graph/
  );
});

it('validates packed formats and lengths and rejects aliased inputs or outputs', () => {
  const {graph, props, view} = makeProfile();
  const wrongStations = view('float32', 'wrong-stations', 2) as unknown as typeof props.stations;
  expect(() => new GPUSplatElevationProfile({...props, stations: wrongStations})).toThrow(
    /^gpu-splat-elevation-profile stations .*float32x2/
  );
  expect(
    () =>
      new GPUSplatElevationProfile({...props, parameters: view('float32', 'wrong-parameters', 2)})
  ).toThrow(/^gpu-splat-elevation-profile parameters must have 3 rows/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {...props.output, dispersion: view('float32', 'short-output', 1)}
      })
  ).toThrow(/^gpu-splat-elevation-profile output\.dispersion must have 2 rows/);
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {...props.output, opacity: props.scene.opacities}
      })
  ).toThrow(
    /^gpu-splat-elevation-profile outputs must not share buffers with inputs: output\.opacity conflicts with scene\.opacities/
  );
  const countInStations = graph.createDataView(props.stations.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {...props.output, status: {...props.output.status, validCount: countInStations}}
      })
  ).toThrow(
    /^gpu-splat-elevation-profile outputs must not share buffers with inputs: output\.status\.validCount conflicts with stations/
  );
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {...props.output, dispersion: props.output.opacity}
      })
  ).toThrow(
    /^gpu-splat-elevation-profile output\.dispersion must use a separate output buffer from output\.opacity/
  );
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, validCount: view('uint32', 'long-count', 2)}
        }
      })
  ).toThrow(/^gpu-splat-elevation-profile output\.status\.validCount must have 1 rows/);
  const unsupportedStatus = {...props.output.status, complete: view('uint32', 'complete', 1)};
  expect(
    () =>
      new GPUSplatElevationProfile({
        ...props,
        output: {...props.output, status: unsupportedStatus}
      })
  ).toThrow(/^gpu-splat-elevation-profile output\.status\.complete is unsupported/);
});

it('snapshots all input and output ports and emits an audited walk within the node estimate', () => {
  const {graph, props, view} = makeProfile();
  const control = makeProfile();
  const before = getParsedKernelSources(
    new GPUSplatElevationProfile(control.props).getCommandNodes(control.graph)
  );
  const profile = new GPUSplatElevationProfile(props);
  const originalBuffers = [
    props.frame.status.overflow.buffer,
    props.scene.scales.buffer,
    props.stations.buffer,
    props.output.status.candidateOverflow.buffer
  ];
  props.maximumTileSplats = GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1;
  props.frame.width = 19;
  props.frame.status.overflow = view('uint32', 'moved-frame-overflow', 1);
  props.scene.scales = view('float32x3', 'moved-scales', 1);
  props.stations = view('float32x2', 'moved-stations', 1);
  props.output.status.candidateOverflow = view('uint32', 'moved-output-overflow', 1);
  const nodes = profile.getCommandNodes(graph);
  const after = getParsedKernelSources(nodes);
  expect(nodes.length).toBeLessThanOrEqual(profile.estimatedCommandNodeCount);
  expect(after.configurations.map(kernel => kernel.source)).toEqual(
    before.configurations.map(kernel => kernel.source)
  );
  const walk = after.get('gpu-splat-elevation-profile-composite');
  expect(walk).toContain('min(listedCount, 1u)');
  expect(walk).toContain('readQueryPositions(index)');
  expect(walk).toContain('readParameters(2u)');
  expect(walk).toContain('atomicOr(&candidateOverflow');
  for (const {id, source, constants} of after.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const resources = nodes
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resources).toEqual(expect.arrayContaining(originalBuffers));
  for (const moved of [
    props.frame.status.overflow,
    props.scene.scales,
    props.stations,
    props.output.status.candidateOverflow
  ]) {
    expect(resources).not.toContain(moved.buffer);
  }
});

it('rejects inherited and non-enumerable completeness words with no writer', () => {
  const {props, view} = makeProfile();
  const complete = view('uint32', 'hidden-complete', 1);
  for (const status of [
    Object.assign(Object.create({complete}), props.output.status),
    Object.defineProperty({...props.output.status}, 'complete', {value: complete})
  ]) {
    expect(
      () => new GPUSplatElevationProfile({...props, output: {...props.output, status}})
    ).toThrow(/^gpu-splat-elevation-profile output\.status\.complete is unsupported/);
  }
});

it('reads the original station and frame maps once and binds a complete-only station status', () => {
  const {graph, props, view} = makeProfile();
  const complete = view('uint32', 'station-complete', 1);
  const overflow = props.frame.status.overflow;
  let completeReads = 0;
  let overflowReads = 0;
  const stationStatus = {
    get complete() {
      completeReads++;
      return complete;
    }
  };
  const frameStatus = {
    ...props.frame.status,
    get overflow() {
      overflowReads++;
      return overflow;
    }
  };
  const profile = new GPUSplatElevationProfile({
    ...props,
    frame: {...props.frame, status: frameStatus},
    stationStatus
  });
  const nodes = profile.getCommandNodes(graph);
  const lossNode = nodes.find(node => node.id.endsWith('-station-loss'));
  expect(lossNode?.resources).toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: complete})])
  );
  const sources = getParsedKernelSources(nodes);
  const loss = sources.get('gpu-splat-elevation-profile-station-loss');
  expect(loss).toContain('stationProducerComplete[stationProducerCompleteOffset] == 0u');
  expect(loss).not.toContain('stationProducerOverflow');
  expect([completeReads, overflowReads]).toEqual([1, 1]);
});

it('refuses unsupported station loss and detects aliases with inactive diagnostics', () => {
  const {props, view} = makeProfile();
  const complete = view('uint32', 'complete-with-diagnostics', 1);
  const stationStatus = Object.assign(Object.create({approximation: undefined}), {complete});
  expect(() => new GPUSplatElevationProfile({...props, stationStatus})).toThrow(
    /stationStatus\.approximation is unsupported/
  );
  const aliasedStationStatus = {complete, invalidCount: props.output.status.validCount};
  expect(
    () => new GPUSplatElevationProfile({...props, stationStatus: aliasedStationStatus})
  ).toThrow(/output\.status\.validCount conflicts with stationStatus\.invalidCount/);
  const frame = {
    ...props.frame,
    status: {...props.frame.status, validCount: props.output.status.validCount}
  };
  expect(() => new GPUSplatElevationProfile({...props, frame})).toThrow(
    /output\.status\.validCount conflicts with frame\.status\.validCount/
  );
});

it('uses a common walk shader for literal and live threshold values', () => {
  function getSources(threshold?: number) {
    const {graph, props} = makeProfile();
    const profile = new GPUSplatElevationProfile({
      ...props,
      parameters: threshold === undefined ? props.parameters : undefined,
      minimumAlpha: threshold,
      minimumOpacity: threshold,
      firstSurfaceOpacity: threshold
    });
    const nodes = profile.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(profile.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.type === 'copy').map(node => node.id)).toEqual(
      threshold === undefined ? [] : ['gpu-splat-elevation-profile-settings-upload']
    );
    return getParsedKernelSources(nodes);
  }
  const first = getSources(0.25);
  const second = getSources(0.75);
  const live = getSources();
  expect([...first]).toEqual([...second]);
  const composite = 'gpu-splat-elevation-profile-composite';
  expect(first.get(composite)).toBe(live.get(composite));
  expect(first.configurations.map(kernel => kernel.configurationKey)).toEqual(
    live.configurations.map(kernel => kernel.configurationKey)
  );
  for (const word of [0, 1, 2]) {
    expect(first.get(composite)).toContain(`readParameters(${word}u)`);
  }
});

it('keeps frame and tile overflow checks for an empty station batch', () => {
  const {graph, props} = makeProfile(0);
  const profile = new GPUSplatElevationProfile({...props, splatDepth: 'center', scene: undefined});
  const nodes = profile.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([
    'gpu-splat-elevation-profile-reset-overflow',
    'gpu-splat-elevation-profile-tile-overflow',
    'gpu-splat-elevation-profile-valid-count'
  ]);
  expect(nodes).toHaveLength(profile.estimatedCommandNodeCount);
});
