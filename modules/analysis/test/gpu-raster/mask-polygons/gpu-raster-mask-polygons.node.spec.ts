// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPURasterMaskPolygons,
  getGPURasterMaskPolygonsParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  type GPURasterMaskPolygonsProps
} from '../../../src/raster-analysis/mask-polygons/index';
import {
  recordComputePipelines,
  createNullWebGPUDevice
} from '../../utils/gpu-contributor-test-utils';
import {
  createMaskPolygonScene,
  getRingSignedArea,
  type MaskPolygonScene,
  NESTED_MASK_SCENE,
  polygonizeMaskOnCPU,
  TOUCHING_HOLE_SCENES
} from './mask-polygons-oracle';

import {useCPUExecutorTestHooks} from '../../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {MASK_POLYGON_NODATA_WORD} from '../../../src/raster-analysis/mask-polygons/mask-polygons-parameters';

function createFixture(width = 3, height = 2) {
  const cells = width * height;
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextId = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextId++}`, format, length);
  const statusBuffer = view('uint32', MASK_POLYGON_STATUS_FIELDS.length).buffer;
  const status = Object.fromEntries(
    MASK_POLYGON_STATUS_FIELDS.map((name, word) => [
      name,
      graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset: word * 4})
    ])
  ) as GPURasterMaskPolygonsProps['output']['status'];
  const props: GPURasterMaskPolygonsProps = {
    id: 'mask-test',
    grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    input: {
      id: 'classes',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', width * height)},
      validity: view('uint32', width * height)
    },
    parameters: view('float32', GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH),
    output: {
      positions: view('float32x2', 5 * cells),
      ringOffsets: view('uint32', cells + 1),
      polygonOffsets: view('uint32', cells + 1),
      polygonClassValue: view('uint32', cells),
      polygonArea: view('float32', cells),
      sourceFeatureRows: view('uint32', cells),
      status
    }
  };
  return {graph, props, view};
}

function enableNullCompilation(graph: GPUCommandGraph) {
  Object.defineProperty(graph.device, 'props', {
    value: {...graph.device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(graph.device, 'createComputePipeline', {
    value: () => ({hash: '', destroy: () => {}})
  });
}

it('refuses invalid grid, band, parameters, and connectivity at construction', () => {
  const {props, view} = createFixture();
  const {input, grid} = props;
  const refusals = [
    [{...props, connectivity: 6}, /connectivity must be 4 or 8/],
    [{...props, cellSizeMode: 'geographic'}, /cellSizeMode must be uniform/],
    [{...props, grid: undefined}, /grid must be a raster metadata object/],
    [{...props, grid: {...grid, affine: undefined}}, /grid.affine must be six finite values/],
    [{...props, grid: {...grid, width: 0}}, /grid dimensions must be positive integers/],
    [
      {...props, input: {...input, storage: undefined}},
      /input.storage must be a packed uint32 buffer descriptor/
    ],
    [{...props, input: undefined}, /input must be a packed uint32 buffer band/],
    [{...props, output: undefined}, /output must be a caller-owned polygon port/],
    [{...props, grid: {...grid, width: 131073}}, /grid cell count must be at most 262144/],
    [
      {...props, grid: {...grid, pixelInterpretation: 'unknown'}},
      /grid.pixelInterpretation must be area or point/
    ],
    [{...props, grid: {...grid, affine: [1, 1, 0, 1, 1, 0]}}, /grid.affine must be invertible/],
    [
      {...props, grid: {...grid, affine: [1e20, 0, 0, 0, 1e20, 0]}},
      /grid.affine must produce a normal float32 cell area/
    ],
    [{...props, input: {...input, id: ''}}, /input.id must be a nonempty string/],
    [{...props, input: {...input, format: 'sint32'}}, /input must be a packed uint32 buffer band/],
    [{...props, input: {...input, scale: 2}}, /input.scale must be 1 and input.offset must be 0/],
    [
      {...props, input: {...input, noDataValue: 17}},
      /input.noDataValue must be supplied through getGPURasterMaskPolygonsParameterValues/
    ],
    [
      {...props, input: {...input, storage: {...input.storage, values: view('float32', 6)}}},
      /input.storage.values must be packed/
    ],
    [
      {...props, input: {...input, storage: {...input.storage, values: view('uint32', 5)}}},
      /input.storage.values must have 6 rows/
    ],
    [{...props, input: {...input, validity: view('uint32', 5)}}, /input.validity must have 6 rows/],
    [
      {...props, parameters: view('uint32', GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH)},
      /parameters must be packed/
    ],
    [
      {...props, parameters: view('float32', 1)},
      new RegExp(`parameters must have ${GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH} rows`)
    ]
  ] as const;
  for (const [invalid, message] of refusals) {
    expect(() => new GPURasterMaskPolygons(invalid as GPURasterMaskPolygonsProps)).toThrow(
      new RegExp(`^mask-test ${message.source}`)
    );
  }
});

it('refuses incompatible output shapes, status views and aliases', () => {
  const {props, view} = createFixture();
  const {output, input} = props;
  const refusals = [
    [{status: undefined}, /output.status must provide the eight named uint32 scalar views/],
    [{positions: view('float32', 30)}, /output.positions must be packed/],
    [{positions: view('float32x2', 1310721)}, /output.positions length must be at most 1310720/],
    [
      {ringOffsets: view('uint32', 0)},
      /output.ringOffsets length must be an integer in \[1, 262145\]/
    ],
    [
      {polygonOffsets: view('uint32', 0)},
      /output.polygonOffsets length must be an integer in \[1, 262145\]/
    ],
    [{polygonClassValue: view('uint32', 5)}, /output.polygonClassValue must have at least 6 rows/],
    [{polygonArea: view('float32', 5)}, /output.polygonArea must have at least 6 rows/],
    [{sourceFeatureRows: view('uint32', 5)}, /output.sourceFeatureRows must have at least 6 rows/],
    [
      {status: {...output.status, overflow: view('uint32', 2)}},
      /output.status.overflow must contain one uint32 row/
    ],
    [
      {status: {...output.status, iterationCount: view('uint32', 1)}},
      /output.status.iterationCount has no writer/
    ],
    [
      {polygonClassValue: input.storage.values},
      /outputs must not share buffers with inputs.*polygonClassValue/
    ],
    [
      {polygonClassValue: output.sourceFeatureRows},
      /output.polygonClassValue.*output.sourceFeatureRows/
    ]
  ] as const;
  for (const [invalid, message] of refusals) {
    expect(
      () =>
        new GPURasterMaskPolygons({
          ...props,
          output: {...output, ...invalid}
        } as GPURasterMaskPolygonsProps)
    ).toThrow(new RegExp(`^mask-test .*${message.source}`));
  }
});

it('refuses non-enumerable and inherited status destinations with no writer', () => {
  const {props, view} = createFixture();
  const iterationCount = view('uint32', 1);
  const own = Object.defineProperty({...props.output.status}, 'iterationCount', {
    value: iterationCount
  });
  const inherited = Object.assign(Object.create({iterationCount}), props.output.status);
  for (const status of [own, inherited]) {
    expect(() => new GPURasterMaskPolygons({...props, output: {...props.output, status}})).toThrow(
      /^mask-test output.status.iterationCount has no writer/
    );
  }
});

it('allows packed status while checking logical overlap and co-bound polygon columns', () => {
  const {props, graph, view} = createFixture();
  const {status} = props.output;
  expect(() => new GPURasterMaskPolygons(props)).not.toThrow();
  const overlappingStatus = {...status, overflow: status.count};
  expect(
    () =>
      new GPURasterMaskPolygons({...props, output: {...props.output, status: overlappingStatus}})
  ).toThrow(
    /^mask-test output.status.count.*output.status.overflow.*logical byte ranges must not overlap/
  );
  const polygonBuffer = view('uint32', 70).buffer;
  const classValues = graph.createDataView(polygonBuffer, {format: 'uint32', length: 6});
  const adjacentAreas = graph.createDataView(polygonBuffer, {
    format: 'float32',
    length: 6,
    byteOffset: 24
  });
  const alignedAreas = graph.createDataView(polygonBuffer, {
    format: 'float32',
    length: 6,
    byteOffset: 256
  });
  const withArea = (polygonArea: typeof alignedAreas) => ({
    ...props,
    output: {
      ...props.output,
      polygonClassValue: classValues,
      polygonArea
    }
  });
  expect(() => new GPURasterMaskPolygons(withArea(adjacentAreas))).toThrow(
    /^mask-test output.polygonClassValue.*output.polygonArea.*aligned binding byte ranges must not overlap/
  );
  expect(() => new GPURasterMaskPolygons(withArea(alignedAreas))).not.toThrow();
});

it('packs affine reflection, pixel shift and cell area, and refuses lossy world placement', () => {
  const scene = createMaskPolygonScene([[1, 1]], [0, 2, 20, 3, 0, 30]);
  const settings = {localOrigin: [20, 30] as const};
  const packed = getGPURasterMaskPolygonsParameterValues(settings, scene.grid);
  expect([...packed.subarray(0, MASK_POLYGON_NODATA_WORD)]).toEqual([
    0, 0, 0, 2, 3, 0, 0, 0, 0.5, 1, 6
  ]);
  expect(new Uint32Array(packed.buffer)[MASK_POLYGON_NODATA_WORD]).toBe(0xffffffff);
  const translated = {...scene.grid, affine: [1, 0, 2 ** 26, 0, 1, 2 ** 26] as const};
  expect(() => getGPURasterMaskPolygonsParameterValues({}, translated)).toThrow(
    /resolve cell edges within 1\/16 cell/
  );
  expect(() =>
    getGPURasterMaskPolygonsParameterValues({localOrigin: [2 ** 26, 2 ** 26]}, translated)
  ).not.toThrow();
  expect(() =>
    getGPURasterMaskPolygonsParameterValues(settings, scene.grid, new Float32Array(1))
  ).toThrow(`target must hold ${GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH} values`);
});

it('packs a raw nodata word at the destination offset and rejects values outside uint32', () => {
  const {props} = createFixture();
  const backing = new Uint32Array(GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH + 2).fill(42);
  const destination = new Float32Array(backing.buffer, 4, backing.length - 2);
  const noDataValue = 0x7fc00001; // A NaN payload if treated as float32.
  expect(getGPURasterMaskPolygonsParameterValues({noDataValue}, props.grid, destination)).toBe(
    destination
  );
  expect(backing[MASK_POLYGON_NODATA_WORD + 1]).toBe(noDataValue);
  expect(backing[0]).toBe(42);
  expect(backing[backing.length - 1]).toBe(42);
  for (const invalid of [-1, 1.5, 2 ** 32]) {
    expect(() =>
      getGPURasterMaskPolygonsParameterValues({noDataValue: invalid}, props.grid, destination)
    ).toThrow(/^getGPURasterMaskPolygonsParameterValues noDataValue must be an integer/);
  }
});

it('replays the classifier with a different exact raw nodata word each frame', () => {
  const values = Uint32Array.of(17, 18, 2 ** 24, 2 ** 24 + 1, 0x7fc00001, 0xffffffff);
  const {props, graph} = createFixture(values.length, 1);
  const nodes = new GPURasterMaskPolygons(props).getCommandNodes(graph);
  const classifier = nodes.find(node => node.id === 'mask-test-classify');
  const destination = classifier?.resources?.at(-1);
  const classes = destination && 'buffer' in destination ? destination.buffer : undefined;
  if (!classifier || !(classes instanceof GraphDataView)) {
    throw new Error('Expected the classifier and its classes output');
  }
  const memory = createCPUGraphMemory();
  memory.write(props.input.storage.values, values);
  memory.write(
    props.input.validity!,
    values.map(() => 1)
  );
  for (const noDataValue of [17, 18, 2 ** 24 + 1, 0x7fc00001, undefined, 17]) {
    memory.write(
      props.parameters,
      getGPURasterMaskPolygonsParameterValues({noDataValue}, props.grid)
    );
    executeCommandNodesOnCPU([classifier], memory);
    expect(memory.readUint32(classes)).toEqual(
      values.map(value => (value === noDataValue ? 0xffffffff : value))
    );
  }
});

it('records bounded shader passes from snapshotted inputs and ports', () => {
  const {props, graph, view} = createFixture();
  const polygonizer = new GPURasterMaskPolygons(props);
  const originalPositions = props.output.positions;
  const originalCount = props.output.status.count;
  props.grid.width = 15;
  props.connectivity = 8;
  props.output.positions = view('float32x2', 0);
  props.output.status.count = view('uint32', 4);
  const nodes = polygonizer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(polygonizer.estimatedCommandNodeCount);
  expect(nodes.filter(node => /identify-cycle-\d+$/.test(node.id))).toHaveLength(5);
  expect(nodes.filter(node => /rank-cycle-\d+$/.test(node.id))).toHaveLength(5);
  expect(nodes.filter(node => /identify-cycle-split-\d+$/.test(node.id))).toHaveLength(5);
  expect(nodes.filter(node => /rank-cycle-split-\d+$/.test(node.id))).toHaveLength(5);
  expect(nodes.find(node => node.id === 'mask-test-publish-positions')?.resources).toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: originalPositions})])
  );
  expect(nodes.find(node => node.id === 'mask-test-publish-status-count')?.resources).toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: originalCount})])
  );
  const pipelines = recordComputePipelines(nodes);
  const authored = pipelines.filter(
    pipeline =>
      !['-sort-rings-', '-run-lengths-', '-scan-'].some(primitive =>
        pipeline.id.includes(primitive)
      )
  );
  for (const kernel of authored) {
    expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
  }
  const trace = pipelines.find(pipeline => pipeline.id === 'mask-test-trace-edges');
  expect(trace?.constants).toMatchObject({GRID_WIDTH: 3, GRID_HEIGHT: 2, CORNER_CONNECTED: 0});
  expect(trace?.source).toContain('choice < 3u');
  expect(pipelines.find(pipeline => pipeline.id === 'mask-test-rank-cycle-0')?.source).toContain(
    'areaIntegral += prior'
  );
  expect(
    pipelines.find(pipeline => pipeline.id === 'mask-test-publish-positions')?.source
  ).toContain('isContourReflected()');
});

it('fits the node budget at the grid limit and compiles zero-capacity ports', () => {
  const largest = createFixture(512, 512);
  const polygonizer = new GPURasterMaskPolygons(largest.props);
  expect(polygonizer.getCommandNodes(largest.graph).length).toBeLessThanOrEqual(
    polygonizer.estimatedCommandNodeCount
  );
  expect(() => polygonizer.getCommandNodes(createFixture().graph)).toThrow(
    /^mask-test views must belong to the target graph/
  );

  const {graph, props, view} = createFixture();
  props.output.positions = view('float32x2', 0);
  props.output.polygonOffsets = view('uint32', 1);
  props.output.ringOffsets = view('uint32', 1);
  props.output.polygonClassValue = view('uint32', 0);
  props.output.polygonArea = view('float32', 0);
  props.output.sourceFeatureRows = view('uint32', 0);
  enableNullCompilation(graph);
  graph.add(new GPURasterMaskPolygons(props));
  graph.compile().destroy();
});

it('reports a dispatch for each radix histogram and scatter in compiled preflight', () => {
  const {graph, props} = createFixture(129, 1);
  enableNullCompilation(graph);
  graph.add(new GPURasterMaskPolygons(props));
  const compiled = graph.compile();
  try {
    const radixStages = compiled.preflight.nodes.filter(node =>
      /-radix-digit-\d+-(histogram|scatter)$/.test(node.id)
    );
    expect(radixStages).toHaveLength(6);
    for (const bitOffset of [0, 4, 8]) {
      for (const stage of ['histogram', 'scatter']) {
        const id = `mask-test-sort-rings-radix-digit-${bitOffset}-${stage}`;
        // The luma.gl 10.0.4 sort passes declare workgroups and leave the invocation count unset.
        expect(radixStages.find(node => node.id === id)).toMatchObject({
          commandCount: 1,
          maximumWorkgroupCount: 3
        });
      }
    }
  } finally {
    compiled.destroy();
  }
});

it.each([
  'positions',
  'polygon columns'
])('leaves the graph reusable when the device cannot publish %s', outputPath => {
  const {graph, props, view} = createFixture(2, 1);
  enableNullCompilation(graph);
  Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
  const countOnly = {
    ...props.output,
    positions: view('float32x2', 0),
    ringOffsets: view('uint32', 1),
    polygonOffsets: view('uint32', 1),
    polygonClassValue: view('uint32', 0),
    polygonArea: view('float32', 0),
    sourceFeatureRows: view('uint32', 0)
  };
  const output =
    outputPath === 'positions'
      ? {...countOnly, positions: props.output.positions}
      : {...props.output, positions: countOnly.positions};
  expect(() => graph.add(new GPURasterMaskPolygons({...props, output}))).toThrow(/storage buffers/);
  graph.add(new GPURasterMaskPolygons({...props, output: countOnly}));
  graph.compile().destroy();
});

it('counts nested islands and holes and conserves class area exactly', () => {
  const polygons = polygonizeMaskOnCPU(NESTED_MASK_SCENE);
  expect(
    polygons.map(({classValue, sourceRow, area, rings}) => [
      classValue,
      sourceRow,
      area,
      rings.length
    ])
  ).toEqual([
    [1, 0, 23, 3],
    [2, 8, 8, 2],
    [3, 12, 3, 1],
    [1, 16, 1, 1]
  ]);
  const totals = new Map<number, number>();
  for (const polygon of polygons) {
    expect(polygon.rings.map(ring => Math.sign(getRingSignedArea(ring.positions)))).toEqual([
      1,
      ...polygon.rings.slice(1).map(() => -1)
    ]);
    for (const ring of polygon.rings) expect(ring.positions[0]).toEqual(ring.positions.at(-1));
    const area = polygon.rings.reduce((sum, ring) => sum + getRingSignedArea(ring.positions), 0);
    expect(area).toBe(polygon.area);
    totals.set(polygon.classValue, (totals.get(polygon.classValue) ?? 0) + area);
  }
  expect([...totals]).toEqual([
    [1, 24],
    [2, 8],
    [3, 3]
  ]);
  expect(polygons.reduce((euler, polygon) => euler + 2 - polygon.rings.length, 0)).toBe(1);
});

it('distinguishes diagonal adjacency, affine winding and collinear coverage junctions', () => {
  const diagonal = {
    ...createMaskPolygonScene([
      [1, 0],
      [0, 1]
    ]),
    noDataValue: 0
  };
  expect(polygonizeMaskOnCPU(diagonal).map(row => row.area)).toEqual([1, 1]);
  const corner = polygonizeMaskOnCPU({...diagonal, connectivity: 8});
  expect(corner.map(row => row.area)).toEqual([2]);
  expect(corner[0].rings[0].positions.filter(([x, y]) => x === 1 && y === 1)).toHaveLength(2);

  const rotated = polygonizeMaskOnCPU(createMaskPolygonScene([[9, 9]], [0, 2, 10, 3, 0, 20]));
  expect(rotated[0].rings[0].positions).toEqual([
    [10, 20],
    [12, 20],
    [12, 26],
    [10, 26],
    [10, 20]
  ]);
  expect(getRingSignedArea(rotated[0].rings[0].positions)).toBe(12);

  const junction = polygonizeMaskOnCPU(
    createMaskPolygonScene([
      [1, 2],
      [1, 3]
    ])
  );
  expect(junction[0].rings[0].positions).toEqual([
    [0, 0],
    [1, 0],
    [1, 1],
    [1, 2],
    [0, 2],
    [0, 0]
  ]);
  expect(junction.slice(1).map(polygon => polygon.rings[0].positions)).toEqual([
    [
      [1, 0],
      [2, 0],
      [2, 1],
      [1, 1],
      [1, 0]
    ],
    [
      [1, 1],
      [2, 1],
      [2, 2],
      [1, 2],
      [1, 1]
    ]
  ]);
});

it.each(TOUCHING_HOLE_SCENES)('splits touching holes in one 4-connected region', scene => {
  const polygons = polygonizeMaskOnCPU(scene);
  expect(polygons.map(polygon => polygon.rings.length)).toEqual([3, 1, 1]);
  expect(polygons.map(polygon => polygon.area)).toEqual([14, 1, 1]);
  expect(polygons.flatMap(polygon => polygon.rings.map(ring => ring.positions.length))).toEqual([
    5, 5, 5, 5, 5
  ]);
});

it('rejects a sheared affine with a subnormal packed axis', () => {
  expect(() =>
    getGPURasterMaskPolygonsParameterValues(
      {},
      {
        width: 1,
        height: 8192,
        pixelInterpretation: 'area',
        affine: [2 ** -117, 2 ** -127, 0, 0, 1, 0]
      }
    )
  ).toThrow(/^getGPURasterMaskPolygonsParameterValues grid.affine.*normal float32/);
});

describe('mask polygon WGSL executed on the CPU', () => {
  useCPUExecutorTestHooks();

  const cases: {scene: MaskPolygonScene; ringCapacity?: number}[] = [
    {scene: NESTED_MASK_SCENE},
    ...TOUCHING_HOLE_SCENES.map(scene => ({scene})),
    ...TOUCHING_HOLE_SCENES.map(scene => ({scene, ringCapacity: 4})),
    {
      scene: {
        ...createMaskPolygonScene(
          [
            [1, 2],
            [2, 1]
          ],
          [0, 2, 10, 3, 0, -20]
        ),
        connectivity: 8 as const
      }
    }
  ];
  it.each(cases)('matches flood-fill polygons and capacity limits in the topology kernels', ({
    scene,
    ringCapacity
  }) => {
    const {width, height} = scene.grid;
    const {props, graph, view} = createFixture(width, height);
    if (ringCapacity !== undefined) props.output.ringOffsets = view('uint32', ringCapacity + 1);
    props.grid = scene.grid;
    props.connectivity = 'connectivity' in scene ? scene.connectivity : undefined;
    const contributor = new GPURasterMaskPolygons(props);
    const nodes = contributor.getCommandNodes(graph);
    const segmentedScan = nodes.find(node => node.id === 'mask-test-run-lengths-cpu');
    const scanDestination = segmentedScan?.resources?.[1];
    const lengths =
      scanDestination && 'buffer' in scanDestination ? scanDestination.buffer : undefined;
    if (!(lengths instanceof GraphDataView)) throw new Error('Expected the run-length scan output');
    // The shared CPU scan stand-in handles unsegmented scans. Supply this segmented prefix
    // directly, then interpret the contributor's WGSL, including the hole-parent and area passes.
    const runs = new Uint32Array(scene.values.length);
    for (let cell = 0; cell < runs.length; cell++) {
      runs[cell] =
        cell % width === 0 || scene.values[cell - 1] !== scene.values[cell]
          ? 1
          : runs[cell - 1] + 1;
    }
    const memory = createCPUGraphMemory();
    memory.write(props.input.storage.values, Uint32Array.from(scene.values));
    memory.write(
      props.input.validity!,
      Uint32Array.from(scene.values, () => 1)
    );
    memory.write(props.parameters, getGPURasterMaskPolygonsParameterValues({}, scene.grid));
    memory.write(lengths, runs);
    executeCommandNodesOnCPU(
      nodes.filter(node => node !== segmentedScan),
      memory
    );
    const reference = polygonizeMaskOnCPU(scene);
    const retained = ringCapacity === undefined ? reference : reference.slice(0, 2);
    const requiredRings = reference.flatMap(polygon => polygon.rings);
    const requiredVertices = requiredRings.reduce(
      (total, ring) => total + ring.positions.length,
      0
    );
    const rings = retained.flatMap(polygon => polygon.rings);
    const positions = rings.flatMap(ring => ring.positions.flat());
    const complete = Number(retained.length === reference.length);
    const {output} = props;
    expect(
      MASK_POLYGON_STATUS_FIELDS.map(name => memory.readUint32(output.status[name])[0])
    ).toEqual([
      retained.length,
      reference.length,
      rings.length,
      requiredRings.length,
      positions.length / 2,
      requiredVertices,
      1 - complete,
      complete
    ]);
    expect([...memory.readFloat32(output.positions, positions.length)]).toEqual(positions);
    expect([...memory.readUint32(output.sourceFeatureRows, retained.length)]).toEqual(
      retained.map(polygon => polygon.sourceRow)
    );
    expect([...memory.readFloat32(output.polygonArea, retained.length)]).toEqual(
      retained.map(polygon => polygon.area)
    );
  });
});
