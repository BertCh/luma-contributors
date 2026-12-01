// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatToDSM,
  getGPUSplatToDSMParameterValues,
  getRasterGridAffineFromSplatGrid,
  getGPUSplatCameraParameterValues,
  getSplatNadirCamera,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_TO_DSM_PARAMETER_LENGTH,
  type GPUSplatToDSMProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeDSM() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const scene = {
    positions: createTransientView(graph, 'positions', 'float32x3', 2),
    scales: createTransientView(graph, 'scales', 'float32x3', 2),
    rotations: createTransientView(graph, 'rotations', 'float32x4', 2),
    opacities: floatView('scene-opacities', 2)
  };
  const props = {
    scene,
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
    parameters: floatView('parameters', GPU_SPLAT_TO_DSM_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      elevations: floatView('elevations', 6),
      validity: integerView('validity', 6),
      opacity: floatView('opacity', 6),
      heightRange: floatView('height-range', 6),
      status: {
        validCount: integerView('valid-count', 1),
        candidateOverflow: integerView('candidate-overflow', 1)
      }
    }
  } satisfies GPUSplatToDSMProps;
  return {device, graph, props, floatView, integerView};
}

it('rejects a raster grid with dimensions different from the frame', () => {
  const {device, props} = makeDSM();
  try {
    expect(
      () =>
        new GPUSplatToDSM({
          ...props,
          elevationRaster: {grid: {width: 4, height: 2, cellSize: 1, westEdge: 0, northEdge: 2}}
        })
    ).toThrow(/^gpu-splat-to-dsm elevationRaster.grid dimensions must match/);
  } finally {
    device.destroy();
  }
});

it('rejects an empty elevation raster band identifier', () => {
  const {device, props} = makeDSM();
  try {
    expect(
      () =>
        new GPUSplatToDSM({
          ...props,
          elevationRaster: {
            grid: {width: 3, height: 2, cellSize: 1, westEdge: 0, northEdge: 2},
            bandId: ''
          }
        })
    ).toThrow(/^gpu-splat-to-dsm elevationRaster\.bandId must be a non-empty string/);
  } finally {
    device.destroy();
  }
});

it('validates the named frame and walk capacities and refuses other projections', () => {
  const {props} = makeDSM();
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatToDSM({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-to-dsm ${axis} must be an integer in \\[1, 8192\\]`));
  }
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-to-dsm frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1
      })
  ).toThrow(/^gpu-splat-to-dsm maximumTileSplats must be an integer in \[1, 65536\]/);
  for (const cameraKind of ['perspective', 'slice'] as const) {
    expect(() => new GPUSplatToDSM({...props, frame: {...props.frame, cameraKind}})).toThrow(
      /^gpu-splat-to-dsm frame\.cameraKind must be 'orthographic'/
    );
  }
});

it('validates formats, lengths, scene participation and buffer separation', () => {
  const {props, floatView, integerView} = makeDSM();
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        output: {
          ...props.output,
          elevations: props.output.validity as unknown as typeof props.output.elevations
        }
      })
  ).toThrow(/^gpu-splat-to-dsm output\.elevations.*float32/);
  expect(() => new GPUSplatToDSM({...props, parameters: floatView('short-parameters', 3)})).toThrow(
    /^gpu-splat-to-dsm parameters must have 4 rows/
  );
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        output: {...props.output, heightRange: floatView('short-range', 5)}
      })
  ).toThrow(/^gpu-splat-to-dsm output\.heightRange must have 6 rows/);
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, validCount: integerView('long-count', 2)}
        }
      })
  ).toThrow(/^gpu-splat-to-dsm output\.status\.validCount must have 1 rows/);
  expect(() => {
    // @ts-expect-error The default ray-maximum mode requires scene.
    new GPUSplatToDSM({...props, scene: undefined});
  }).toThrow(/^gpu-splat-to-dsm scene must be supplied/);
  expect(() => {
    // @ts-expect-error Centre mode omits scene.
    new GPUSplatToDSM({...props, splatDepth: 'center'});
  }).toThrow(/^gpu-splat-to-dsm scene must be supplied/);
  expect(() => new GPUSplatToDSM({...props, splatDepth: 'center', scene: undefined})).not.toThrow();
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, validCount: props.frame.status.count}
        }
      })
  ).toThrow(
    /^gpu-splat-to-dsm outputs must not share buffers with inputs: output\.status\.validCount/
  );
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        output: {...props.output, opacity: props.output.elevations}
      })
  ).toThrow(
    /^gpu-splat-to-dsm output\.opacity must use a different buffer from output\.elevations/
  );
});

it('snapshots nested views and settings and emits bounded, auditable kernels', () => {
  const {graph, props, floatView, integerView} = makeDSM();
  const mutableProps: typeof props & {
    surface?: GPUSplatToDSMProps['surface'];
    splatDepth?: GPUSplatToDSMProps['splatDepth'];
  } = props;
  const contributor = new GPUSplatToDSM(props);
  const originalCamera = props.frame.cameraParameters.buffer;
  const originalStatus = props.output.status.candidateOverflow.buffer;
  const originalScales = props.scene.scales.buffer;
  const originalParameters = props.parameters.buffer;
  props.frame.width = 9;
  props.frame.cameraParameters = floatView('changed-camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  props.output.status.candidateOverflow = integerView('changed-overflow', 1);
  props.scene.scales = createTransientView(graph, 'changed-scales', 'float32x3', 2);
  props.parameters = floatView('changed-parameters', GPU_SPLAT_TO_DSM_PARAMETER_LENGTH);
  props.maximumTileSplats = 2;
  mutableProps.surface = 'expected';
  mutableProps.splatDepth = 'center';

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toContain('gpu-splat-to-dsm-tile-overflow');
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get('gpu-splat-to-dsm-composite');
  expect(walk).toContain('min(listedCount, 1u)');
  expect(walk).toContain('index % 3u');
  expect(walk).toContain('readParameters(2u)');
  expect(walk).toContain('dot(readRaySlopes(row), position - sampleMean)');
  expect(walk).not.toContain('halfResidualSum');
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
  expect(resources).toEqual(
    expect.arrayContaining([originalCamera, originalStatus, originalScales, originalParameters])
  );
  for (const replacement of [
    props.frame.cameraParameters,
    props.output.status.candidateOverflow,
    props.scene.scales,
    props.parameters
  ]) {
    expect(resources).not.toContain(replacement.buffer);
  }
});

it('rejects inherited and non-enumerable completeness outputs', () => {
  const {props, integerView} = makeDSM();
  const complete = integerView('complete', 1);
  const getComplete = vi.fn(() => complete);
  const prototype = {
    get complete() {
      return getComplete();
    }
  };
  const inherited = Object.assign(Object.create(prototype), props.output.status);
  const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
  for (const status of [inherited, hidden]) {
    expect(() => new GPUSplatToDSM({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-to-dsm output\.status\.complete is unsupported/
    );
  }
  expect(getComplete).not.toHaveBeenCalled();
});

it('refuses the old output count and checks captured frame diagnostic aliases', () => {
  const {props, integerView} = makeDSM();
  const status = {...props.output.status, count: integerView('old-count', 1)};
  expect(() => new GPUSplatToDSM({...props, output: {...props.output, status}})).toThrow(
    /^gpu-splat-to-dsm output\.status\.count is unsupported/
  );

  const readValidCount = vi.fn(() => props.output.status.validCount);
  const frameStatus = Object.defineProperty({...props.frame.status}, 'validCount', {
    get: readValidCount
  });
  expect(() => new GPUSplatToDSM({...props, frame: {...props.frame, status: frameStatus}})).toThrow(
    /^gpu-splat-to-dsm outputs must not share buffers with inputs: output\.status\.validCount.*frame\.status\.validCount/
  );
  expect(readValidCount).toHaveBeenCalledTimes(1);
});

it('refuses unsupported frame completeness and checks ownership at zero pair capacity', () => {
  const {props, graph, integerView} = makeDSM();
  const complete = integerView('frame-complete', 1);
  const status = Object.assign(Object.create({complete}), props.frame.status);
  expect(() => new GPUSplatToDSM({...props, frame: {...props.frame, status}})).toThrow(
    /^gpu-splat-to-dsm frame\.status\.complete is unsupported/
  );
  const inactiveProps = {...props, frame: {...props.frame, sceneRows: integerView('no-pairs', 0)}};
  const inactiveNodes = new GPUSplatToDSM(inactiveProps).getCommandNodes(graph);
  expect(inactiveNodes.map(node => node.id)).not.toContain('gpu-splat-to-dsm-ray-slopes');
  const foreign = makeDSM();
  try {
    const inactive = new GPUSplatToDSM({...inactiveProps, scene: foreign.props.scene});
    expect(() => inactive.getCommandNodes(graph)).toThrow(
      /^gpu-splat-to-dsm views must belong to the target graph/
    );
  } finally {
    foreign.device.destroy();
  }
});

it('snapshots a planar native context and rejects geographic coordinates', () => {
  const {props} = makeDSM();
  const spatialContext = {coordinateSpace: 'planar', metric: 'native', units: 'meters'} as const;
  const mutableContext: NonNullable<GPUSplatToDSMProps['spatialContext']> = {...spatialContext};
  const contributor = new GPUSplatToDSM({...props, spatialContext: mutableContext});
  mutableContext.coordinateSpace = 'longitude-latitude';
  expect(contributor.spatialContext).toMatchObject(spatialContext);
  expect(
    () =>
      new GPUSplatToDSM({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^gpu-splat-to-dsm does not support longitude-latitude coordinates/);
});

it('binds different literal opacity thresholds to the same compositing source', async () => {
  function declare(firstSurfaceOpacity: number, useLiveView = false) {
    const {device, graph, props} = makeDSM();
    const contributor = new GPUSplatToDSM({
      ...props,
      parameters: useLiveView ? props.parameters : undefined,
      firstSurfaceOpacity
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    return {device, nodes, sources: getParsedKernelSources(nodes)};
  }
  const lower = declare(0.3);
  const higher = declare(0.4);
  const live = declare(0.4, true);
  const walk = 'gpu-splat-to-dsm-composite';
  try {
    expect(lower.sources.get(walk)).toContain('readParameters(2u)');
    expect(lower.sources.get(walk)).toBe(higher.sources.get(walk));
    expect(higher.sources.get(walk)).toBe(live.sources.get(walk));
    for (const [{device, nodes}, threshold] of [
      [lower, 0.3],
      [higher, 0.4]
    ] as const) {
      const upload = nodes.find(node => node.id === 'gpu-splat-to-dsm-settings-upload');
      if (upload?.type !== 'copy') throw new Error('Missing literal DSM settings upload');
      const createBuffer = vi.spyOn(device, 'createBuffer');
      const executable = upload.compile({device});
      try {
        expect(createBuffer).toHaveBeenCalledTimes(1);
        const bytes = await createBuffer.mock.results[0].value.readAsync();
        expect(Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, 4))).toEqual(
          Array.from(getGPUSplatToDSMParameterValues({firstSurfaceOpacity: threshold}))
        );
      } finally {
        executable.destroy?.();
        createBuffer.mockRestore();
      }
    }
  } finally {
    for (const {device} of [lower, higher, live]) device.destroy();
  }
});

it('derives camera-space depth from packed word 14 and publishes a north-up area affine', () => {
  const grid = {width: 3, height: 2, westEdge: -5, northEdge: 11, cellSize: 2};
  const topElevation = 37;
  const camera = getSplatNadirCamera(grid, {topElevation, bottomElevation: -2});
  const packed = getGPUSplatCameraParameterValues(camera);
  const sceneElevation = 12;
  expect(packed[10]).toBe(-1);
  expect(packed[14]).toBe(topElevation);
  expect(packed[10] * sceneElevation + packed[14]).toBe(25);
  expect(getRasterGridAffineFromSplatGrid(grid)).toEqual({
    width: 3,
    height: 2,
    affine: [2, 0, -5, 0, -2, 11],
    pixelInterpretation: 'area'
  });
  expect(getGPUSplatToDSMParameterValues()).toEqual(
    new Float32Array([1 / 255, 1 / 255, 0.5, 1 / 255])
  );
  for (const name of [
    'minimumAlpha',
    'minimumOpacity',
    'firstSurfaceOpacity',
    'lastSurfaceMinimumWeight'
  ] as const) {
    expect(() => getGPUSplatToDSMParameterValues({[name]: 1.01})).toThrow(
      new RegExp(`^gpu-splat-to-dsm ${name}.*1`)
    );
  }
});

it('exports the shared north-up affine helper without a second DSM name', async () => {
  const splatAnalysis = await import('@luma-contributors/analysis/splat-analysis');
  const grid = {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1};
  expect(splatAnalysis.getRasterGridAffineFromSplatGrid(grid)).toEqual({
    width: 1,
    height: 1,
    affine: [1, 0, 0, 0, -1, 1],
    pixelInterpretation: 'area'
  });
  expect(splatAnalysis).not.toHaveProperty('getGPUSplatToDSMRasterGrid');
});
