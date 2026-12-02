// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUResidenceTimeParameterValues,
  GPUResidenceTime,
  GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH,
  type GPUResidenceTimeProps
} from '../../../src/raster-analysis/residence-time/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  makeBackwardAttribution,
  makeCornerCrossing,
  makeDecimalHorizon,
  makeExhaustedAfterExit,
  makeExitBeforeMissingStencil,
  makeGapCrossing,
  makeGrid,
  makeLinearStrain,
  makeLargeReversingFlow,
  makeMissingStencilCorner,
  makeMixedCorner,
  makeNearCornerCrossing,
  makeReversingFlow,
  makeRotation,
  makeSliceKink,
  makeSlowUniformFlow,
  makeUniformFlow,
  makeVisitLimit,
  TEMPORAL_CONTEXT
} from './residence-time-fixtures';
import {
  computeResidenceTimeReference,
  type ResidenceTimeReferenceInput
} from './residence-time-reference';

function makeProps(width = 3, height = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'residence-test'});
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    id: string,
    format: Format,
    length = width * height
  ) => createTransientView(graph, id, format, length);
  const props: GPUResidenceTimeProps = {
    id: 'test-residence',
    grid: makeGrid(width, height),
    temporalContext: TEMPORAL_CONTEXT,
    mask: {id: 'mask', format: 'uint32', storage: {kind: 'buffer', values: view('mask', 'uint32')}},
    velocitiesStart: {values: view('start', 'float32x2')},
    maximumIterations: 4,
    parameters: view('parameters', 'float32', GPU_RESIDENCE_TIME_PARAMETER_LENGTH),
    output: {
      residenceTime: view('residence', 'float32'),
      exposureTime: view('exposure', 'float32'),
      validity: view('validity', 'uint32'),
      censored: view('censored', 'uint32'),
      status: {
        iterationCount: view('iterations', 'uint32'),
        iterationLimitReached: view('limit', 'uint32')
      },
      traversalLimitReached: view('traversal-limit', 'uint32')
    }
  };
  return {graph, view, props};
}

function executeResidenceTime(input: ResidenceTimeReferenceInput, seed: number) {
  const {graph, props, view} = makeProps(input.grid.width, input.grid.height);
  try {
    const memory = createCPUGraphMemory();
    const makeSlice = (id: string, values: Float32Array, validity?: Uint32Array) => {
      const valueView = view(id, 'float32x2');
      const validityView = validity && view(`${id}-validity`, 'uint32');
      memory.write(valueView, values);
      if (validityView && validity) memory.write(validityView, validity);
      return {values: valueView, validity: validityView};
    };
    const velocitiesStart = makeSlice('first', input.velocitiesStart, input.startValidity);
    const velocitiesEnd = input.velocitiesEnd && makeSlice('last', input.velocitiesEnd);
    memory.write(props.mask.storage.values, input.mask);
    memory.write(props.parameters, getGPUResidenceTimeParameterValues(input));
    const contributor = new GPUResidenceTime({
      ...props,
      grid: input.grid,
      maximumIterations: input.maximumIterations,
      velocitiesStart,
      velocitiesEnd
    });
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    const {output} = props;
    return {
      residenceTime: memory.readFloat32(output.residenceTime)[seed],
      exposureTime: memory.readFloat32(output.exposureTime)[seed],
      validity: memory.readUint32(output.validity)[seed],
      censored: memory.readUint32(output.censored)[seed],
      iterationCount: memory.readUint32(output.status.iterationCount)[seed],
      iterationLimitReached: memory.readUint32(output.status.iterationLimitReached)[seed],
      traversalLimitReached: memory.readUint32(output.traversalLimitReached)[seed]
    };
  } finally {
    graph.device.destroy();
  }
}

it('orders distinct linear crossings whose float32 times coincide', () => {
  const input = makeNearCornerCrossing();
  const rowTime = 0.5 / input.velocitiesStart[1];
  const columnTime = 0.5 / input.velocitiesStart[0];
  expect(rowTime).toBeLessThan(columnTime);
  expect(Math.fround(rowTime)).toBe(Math.fround(columnTime));
  expect(computeResidenceTimeReference(input)[0].residenceTime).toBe(rowTime);
  const result = executeResidenceTime(input, 0);
  expect(result.residenceTime).toBeCloseTo(rowTime, 7);
  expect(result.exposureTime).toBeCloseTo(1, 6);
  expect(result).toMatchObject({validity: 1, censored: 0, traversalLimitReached: 0});
  expect(executeResidenceTime(makeCornerCrossing(), 0)).toMatchObject({
    residenceTime: 1,
    exposureTime: 1,
    validity: 1,
    censored: 1,
    traversalLimitReached: 0
  });
});

it('measures an absorbing field exit before an unusable exterior stage', () => {
  const input = makeExitBeforeMissingStencil();
  const expected = {
    residenceTime: 1 / 8,
    exposureTime: 1 / 8,
    validity: 1,
    censored: 0,
    iterationCount: 1,
    iterationLimitReached: 0,
    traversalLimitReached: 0
  };
  expect(executeResidenceTime(input, 5)).toMatchObject(expected);
  expect(computeResidenceTimeReference(input)[5]).toMatchObject(expected);
});

it('finishes a decimal horizon within the requested nominal budget', () => {
  const input = makeDecimalHorizon();
  expect(executeResidenceTime(input, 0)).toMatchObject({
    residenceTime: Math.fround(input.timeHorizon),
    exposureTime: Math.fround(input.timeHorizon),
    iterationCount: 15,
    iterationLimitReached: 0,
    validity: 1,
    censored: 1
  });
});

it('measures exit and re-entry with large reversing stage velocities', () => {
  const input = makeLargeReversingFlow();
  // The path displacement is 128 * fraction * (1 - fraction), peaking at 32 cells.
  const firstExit = (1 - Math.sqrt(1 - 1 / 64)) / 2;
  const result = executeResidenceTime(input, 0);
  expect(result).toMatchObject({
    validity: 1,
    censored: 0,
    iterationCount: 1,
    traversalLimitReached: 0
  });
  expect(result.residenceTime / input.timeHorizon).toBeCloseTo(firstExit, 6);
  expect(result.exposureTime / input.timeHorizon).toBeCloseTo(2 * firstExit, 6);
});

it('rejects unsupported grid shapes, affine, contexts and iteration limits', () => {
  const {props} = makeProps();
  const grid = props.grid;
  const cases: [Partial<GPUResidenceTimeProps>, string][] = [
    [{grid: {...grid, width: 0}}, 'grid.width must be an integer in [1, 65535]'],
    [{grid: {...grid, height: 65536}}, 'grid.height must be an integer in [1, 65535]'],
    [{grid: {...grid, width: 65535, height: 65535}}, 'grid cell count'],
    [{grid: {...grid, pixelInterpretation: 'point'}}, "grid.pixelInterpretation must be 'area'"],
    [
      {grid: {...grid, affine: [1, 0, Infinity, 0, 1, 0]}},
      'grid.affine must contain six finite values'
    ],
    [
      {grid: {...grid, affine: [1, 2, 0, 1, 2, 0]}},
      'grid.affine must have a finite nonzero determinant'
    ],
    [{grid: {...grid, affine: [1e40, 0, 0, 0, 1, 0]}}, 'grid.affine inverse must be nonsingular'],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', units: 'native'}},
      'spatialContext does not support longitude-latitude coordinates'
    ],
    [{temporalContext: undefined}, 'temporalContext is required'],
    [
      {temporalContext: {...TEMPORAL_CONTEXT, encoding: 'double-single'}},
      'temporalContext does not support double-single times'
    ],
    [{maximumIterations: -1}, 'maximumIterations must be an integer in [0, 2048]'],
    [
      {maximumIterations: GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS + 1},
      'maximumIterations must be an integer in [0, 2048]'
    ]
  ];
  for (const [changes, message] of cases) {
    expect(() => new GPUResidenceTime({...props, ...changes})).toThrow(`test-residence ${message}`);
  }
});

it('rejects angular raster metadata and explicit angular frames in a planar context', () => {
  const {props, graph} = makeProps();
  try {
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:4326'},
      {projectionJson: {type: 'GeographicCRS'}},
      {wellKnownText: 'GEOGCS["Geographic"]'}
    ]) {
      expect(
        () => new GPUResidenceTime({...props, grid: {...props.grid, coordinateReferenceSystem}})
      ).toThrow('grid.coordinateReferenceSystem must identify planar linear coordinates');
    }
    expect(
      () =>
        new GPUResidenceTime({
          ...props,
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'none',
            frame: {kind: 'crs', id: 'geographic', crs: 'EPSG:4258'}
          }
        })
    ).toThrow('spatialContext.frame must identify planar linear coordinates');
    expect(
      () =>
        new GPUResidenceTime({
          ...props,
          grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:32633'}}
        })
    ).not.toThrow();
  } finally {
    graph.device.destroy();
  }
});

it('rejects inconsistent packed ports, categorical metadata and aliases', () => {
  const {props, view} = makeProps();
  const {mask, output} = props;
  const origin = view('origin', 'uint32');
  const labels = {
    ...mask,
    id: 'labels',
    storage: {kind: 'buffer' as const, values: view('labels', 'uint32')}
  };
  const cases: [Partial<GPUResidenceTimeProps>, string][] = [
    [
      {velocitiesStart: {values: view('wrong-vector', 'uint32') as never}},
      'velocitiesStart.values must be packed, uint32-aligned float32x2 GPU data'
    ],
    [
      {velocitiesEnd: {values: view('short-end', 'float32x2', 5)}},
      'velocitiesEnd.values must have 6 rows'
    ],
    [
      {velocitiesStart: {...props.velocitiesStart, validity: view('short-validity', 'uint32', 5)}},
      'velocitiesStart.validity must have 6 rows'
    ],
    [{mask: {...mask, format: 'float32' as never}}, 'mask must be a uint32 buffer band'],
    [{mask: {...mask, scale: 2}}, 'mask.scale and mask.offset must be 1 and 0'],
    [{mask: {...mask, noDataValue: -1}}, 'mask.noDataValue must be an integer in [0, 4294967295]'],
    [
      {mask: {...mask, validity: view('wrong-mask-validity', 'float32') as never}},
      'mask.validity must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {mask: {...mask, storage: {...mask.storage, values: view('short-mask', 'uint32', 5)}}},
      'mask.storage.values must have 6 rows'
    ],
    [
      {parameters: view('short-parameters', 'float32', 4)},
      'parameters must contain at least 5 float32 rows'
    ],
    [
      {
        parameters: view('wrong-parameters', 'uint32', GPU_RESIDENCE_TIME_PARAMETER_LENGTH) as never
      },
      'parameters must be packed, uint32-aligned float32 GPU data'
    ],
    [
      {
        output: {
          ...output,
          status: {...output.status, iterationLimitReached: view('short-output', 'uint32', 5)}
        }
      },
      'output.status.iterationLimitReached must contain at least 6 rows'
    ],
    [
      {output: {...output, exposureTime: view('wrong-output', 'uint32') as never}},
      'output.exposureTime must be packed, uint32-aligned float32 GPU data'
    ],
    [
      {
        output: {
          ...output,
          status: {...output.status, complete: view('no-writer', 'uint32', 1)} as never
        }
      },
      'output.status.complete has no writer; supported fields are iterationCount, iterationLimitReached, approximation'
    ],
    [
      {
        output: {
          ...output,
          status: {...output.status, approximation: view('long-status', 'uint32', 2)}
        }
      },
      'output.status.approximation must have 1 rows'
    ],
    [
      {output: {...output, originRegionId: origin}},
      'sourceRegions and output.originRegionId must be supplied together'
    ],
    [{sourceRegions: labels}, 'sourceRegions and output.originRegionId must be supplied together'],
    [
      {
        sourceRegions: {...labels, noDataValue: 0x100000000},
        output: {...output, originRegionId: origin}
      },
      'sourceRegions.noDataValue must be an integer in [0, 4294967295]'
    ]
  ];
  for (const [changes, message] of cases) {
    expect(() => new GPUResidenceTime({...props, ...changes})).toThrow(`test-residence ${message}`);
  }
  expect(
    () => new GPUResidenceTime({...props, output: {...output, exposureTime: output.residenceTime}})
  ).toThrow(/^test-residence .*logical byte ranges must not overlap/);
  expect(
    () => new GPUResidenceTime({...props, output: {...output, validity: mask.storage.values}})
  ).toThrow(/^test-residence .*logical byte ranges must not overlap/);
  const other = makeProps();
  expect(() =>
    new GPUResidenceTime({...props, parameters: other.props.parameters}).getCommandNodes(
      other.graph
    )
  ).toThrow(/^test-residence .*target graph/);
});

it('packs signed, epoch-relative timing and rejects unusable records', () => {
  const settings = {
    timeStep: -0.25,
    timeHorizon: 3.125,
    startTime: 1e12 + 10,
    sliceTimes: [1e12 + 8, 1e12 + 11] as const
  };
  const target = new Float32Array(6).fill(67);
  const packed = getGPUResidenceTimeParameterValues(settings, target);
  expect(packed).toBe(target);
  expect(Array.from(packed)).toEqual([-0.25, 3.125, -2, 1, 13, 67]);
  expect(
    Array.from(
      getGPUResidenceTimeParameterValues({
        startTime: 1_700_000_000,
        timeStep: 1,
        timeHorizon: 10
      })
    )
  ).toEqual([1, 10, 0, 1, 10]);
  expect(getGPUResidenceTimeParameterValues({timeStep: 0.01, timeHorizon: 0.15})[4]).toBe(15);
  expect(getGPUResidenceTimeParameterValues({timeStep: -0.1, timeHorizon: 0.14})[4]).toBe(2);
  expect(() => getGPUResidenceTimeParameterValues(settings, new Float32Array(4))).toThrow(
    'GPUResidenceTime target must contain at least 5 float32 rows'
  );
  for (const [changes, reason] of [
    [{timeStep: Infinity}, 'timeStep must be a finite number'],
    [{timeStep: 0}, 'timeStep magnitude must be a positive normal float32 value'],
    [{timeStep: 1e-40}, 'timeStep magnitude must be a positive normal float32 value'],
    [{timeHorizon: Infinity}, 'timeHorizon must be a finite number'],
    [{timeHorizon: -1}, 'timeHorizon must be zero or a positive normal float32 value'],
    [{startTime: NaN}, 'startTime must be finite'],
    [{sliceTimes: [3, 2] as const}, 'sliceTimes must have a positive normal finite float32 span'],
    [{sliceTimes: [1, 2] as const}, 'sliceTimes must have a positive normal finite float32 span']
  ] as const) {
    expect(() => getGPUResidenceTimeParameterValues({...settings, ...changes})).toThrow(
      `GPUResidenceTime ${reason}`
    );
  }
});

it('allows disjoint output subviews written by separate dispatches', () => {
  const {graph, props} = makeProps(1, 1);
  const device = graph.device;
  const buffer = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const handle = graph.importBuffer(
      {id: 'shared', byteLength: 260, usage: Buffer.STORAGE},
      buffer
    );
    const residenceTime = graph.createDataView(handle, {
      format: 'float32',
      length: 1,
      byteOffset: 0
    });
    const approximation = graph.createDataView(handle, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const output = {
      ...props.output,
      residenceTime,
      status: {...props.output.status, approximation}
    };
    expect(
      new GPUResidenceTime({...props, output}).getCommandNodes(graph).map(node => node.id)
    ).toContain('test-residence-publish-approximation');
    const overlap = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 0});
    expect(
      () =>
        new GPUResidenceTime({
          ...props,
          output: {...output, status: {...output.status, approximation: overlap}}
        })
    ).toThrow(/^test-residence .*logical byte ranges must not overlap/);
  } finally {
    buffer.destroy();
  }
});

it('emits bounded kernels within eight bindings and captures nested caller layouts', () => {
  const {graph, props, view} = makeProps();
  const steadyNodes = new GPUResidenceTime(props).getCommandNodes(graph);
  const steady = getGPUCommandNodeKernelSources(steadyNodes);
  expect(steadyNodes.map(node => node.id)).toEqual([
    'test-residence-inverse-affine-upload',
    'test-residence-pack-frame',
    'test-residence-integrate',
    'test-residence-publish'
  ]);
  expect(steady[0].source).toContain('inverseAffine[inverseAffineOffset + index]');
  expect(steady[1].source).not.toContain('sampleFieldEnd');
  const {graph: fullGraph, props: fullProps, view: fullView} = makeProps();
  fullProps.velocitiesStart.validity = fullView('start-validity', 'uint32');
  fullProps.velocitiesEnd = {
    values: fullView('end', 'float32x2'),
    validity: fullView('end-validity', 'uint32')
  };
  fullProps.mask.validity = fullView('mask-validity', 'uint32');
  fullProps.mask.noDataValue = 11;
  fullProps.sourceRegions = {
    ...fullProps.mask,
    id: 'source',
    storage: {kind: 'buffer', values: fullView('source', 'uint32')},
    noDataValue: 99
  };
  fullProps.output.originRegionId = fullView('origin', 'uint32');
  fullProps.output.status.approximation = fullView('approximation', 'uint32', 1);
  const fullContributor = new GPUResidenceTime(fullProps);
  fullProps.maximumIterations = 1;
  fullProps.grid.width = 99;
  fullProps.velocitiesEnd.validity = view('foreign-validity', 'uint32');
  fullProps.mask.noDataValue = 66;
  fullProps.output.originRegionId = undefined;
  fullProps.output.status.approximation = undefined;
  const fullNodes = fullContributor.getCommandNodes(fullGraph);
  expect(fullNodes).toHaveLength(fullContributor.estimatedCommandNodeCount);
  expect(fullNodes.map(node => node.id)).toEqual([
    'test-residence-inverse-affine-upload',
    'test-residence-pack-frame',
    'test-residence-start-prepare-velocity',
    'test-residence-end-prepare-velocity',
    'test-residence-integrate',
    'test-residence-publish',
    'test-residence-publish-origin',
    'test-residence-publish-approximation'
  ]);
  const full = getGPUCommandNodeKernelSources(fullNodes);
  const integration = full[3].source;
  expect(integration).toContain('const MAXIMUM_ITERATIONS = 4u;');
  expect(integration).toContain('const MAXIMUM_CELL_VISITS_PER_ITERATION = 128u;');
  expect(integration).toContain('const FIELD_WIDTH: u32 = 3u;');
  expect(integration).toContain('if (value == 11u)');
  expect(integration).toContain('if (value == 99u)');
  expect(integration).toContain('sampleFieldEnd');
  expect(integration).toContain('localGrid - localCorner');
  expect(integration).toContain('let fourth = sampleVelocity');
  expect(full.map(kernel => getStorageBindingCount(kernel.source))).toEqual([3, 3, 3, 8, 8, 2, 1]);
  for (const kernel of [...steady, ...full]) {
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  }
});

it('computes distance divided by speed and censors at a shortened horizon on a sheared affine', () => {
  const rows = computeResidenceTimeReference(makeUniformFlow());
  for (let column = 0; column < 5; column++) {
    const result = rows[5 + column];
    const time = Math.min(4.25, 4.5 - column);
    expect(result).toMatchObject({
      residenceTime: time,
      exposureTime: time,
      validity: 1,
      censored: Number(column === 0),
      iterationLimitReached: 0
    });
  }
  expect(rows[5].iterationCount).toBe(6);
  expect(rows[0]).toMatchObject({validity: 0, residenceTime: NaN, exposureTime: NaN});
});

it('measures the analytic return through the ROI even when a single RK4 advance lands at release', () => {
  const gap = computeResidenceTimeReference(makeGapCrossing())[1];
  expect(gap).toMatchObject({residenceTime: 0.25, exposureTime: 0.5, censored: 0});
  for (const [timeStep, maximumIterations] of [
    [0.25, 8],
    [2, 1]
  ]) {
    const reversing = computeResidenceTimeReference({
      ...makeReversingFlow(),
      timeStep,
      maximumIterations
    })[2];
    const firstExit = 1 - Math.SQRT1_2;
    expect(reversing.residenceTime).toBeCloseTo(firstExit, 12);
    expect(reversing.exposureTime).toBeCloseTo(2 * firstExit, 12);
    expect(reversing).toMatchObject({
      censored: 0,
      iterationCount: maximumIterations,
      iterationLimitReached: 0
    });
  }
  const radial = computeResidenceTimeReference(makeCornerCrossing())[0];
  expect(radial).toMatchObject({residenceTime: 1, exposureTime: 1, censored: 1});
});

it('uses four-stage RK4 and censors a solid-body rotation inside the ROI', () => {
  const strain = computeResidenceTimeReference(makeLinearStrain())[5];
  const time = strain.residenceTime;
  expect(time + (3 / 8) * time ** 2 + time ** 3 / 3).toBeCloseTo(1.5, 12);
  const rotation = computeResidenceTimeReference(makeRotation())[4 * 9 + 5];
  expect(rotation).toMatchObject({
    residenceTime: 7,
    exposureTime: 7,
    censored: 1,
    iterationCount: 56
  });
});

it('finds the first valid backward source, retaining a zero label after crossing later sources', () => {
  const input = makeBackwardAttribution();
  const result = computeResidenceTimeReference(input)[4];
  expect(result.residenceTime).toBeCloseTo(3 - 2 * Math.SQRT2, 12);
  expect(result.exposureTime).toBeCloseTo(3 - 2 * Math.SQRT2, 12);
  expect(result).toMatchObject({originRegionId: 0, iterationCount: 5, validity: 1});
  expect(computeResidenceTimeReference({...input, timeStep: 0.5})[4].originRegionId).toBe(
    0xffffffff
  );
  input.sourceRegions?.set([17], 4);
  expect(computeResidenceTimeReference({...input, timeHorizon: 0})[4]).toMatchObject({
    originRegionId: 17,
    iterationCount: 0,
    validity: 1,
    censored: 1
  });
});

it('preserves the measured prefix at either budget, including a first exit discovered before exhaustion', () => {
  const result = computeResidenceTimeReference({...makeUniformFlow(), maximumIterations: 0})[5];
  expect(result).toMatchObject({
    residenceTime: 0,
    exposureTime: 0,
    validity: 1,
    censored: 1,
    iterationCount: 0,
    iterationLimitReached: 1
  });
  const limited = computeResidenceTimeReference(makeVisitLimit());
  expect(limited[0]).toMatchObject({
    validity: 1,
    residenceTime: 255 / 256,
    exposureTime: 255 / 256,
    iterationCount: 1,
    censored: 0,
    iterationLimitReached: 0,
    traversalLimitReached: 1
  });
  expect(limited[12]).toMatchObject({validity: 1, iterationCount: 1, censored: 0});
  expect(computeResidenceTimeReference(makeExhaustedAfterExit())[0]).toMatchObject({
    validity: 1,
    residenceTime: 1 / 256,
    exposureTime: 1 / 256,
    iterationCount: 1,
    censored: 0,
    iterationLimitReached: 0,
    traversalLimitReached: 1
  });
});

it('has translation-independent residence at sub-ULP grid-wide speeds', () => {
  for (const seedColumn of [0, 32768]) {
    expect(
      computeResidenceTimeReference(makeSlowUniformFlow(seedColumn))[seedColumn]
    ).toMatchObject({residenceTime: 512, exposureTime: 512, censored: 0, validity: 1});
  }
});

it('skips corner-only mask and source cells for either step partition', () => {
  for (const backward of [false, true]) {
    for (const step of [1, 0.5]) {
      expect(computeResidenceTimeReference(makeMixedCorner(step, backward))[2]).toMatchObject({
        residenceTime: 1,
        exposureTime: 1,
        censored: 1,
        originRegionId: backward ? 42 : 0xffffffff
      });
    }
  }
});

it('splits at time-slice kinks in both directions and counts the shortened advances', () => {
  for (const backward of [false, true]) {
    const input = makeSliceKink(backward);
    // The entire ramp contributes exactly (1/2) * (1/8) * 4 = 1/4 pixel.
    expect(computeResidenceTimeReference(input)[0]).toMatchObject({
      residenceTime: 1,
      exposureTime: 1,
      censored: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
    const firstAdvance = backward ? 1 / 8 : 7 / 8;
    expect(computeResidenceTimeReference({...input, maximumIterations: 1})[0]).toMatchObject({
      residenceTime: firstAdvance,
      exposureTime: firstAdvance,
      iterationCount: 1,
      iterationLimitReached: 1
    });
  }
  const crossing = computeResidenceTimeReference(makeSliceKink(false, 12))[0];
  expect(crossing.residenceTime).toBeCloseTo(7 / 8 + Math.sqrt(2 / 3) / 8, 12);
  expect(crossing.censored).toBe(0);
});

it('requires all corners of the shared velocity stencil even when the seed is stationary', () => {
  expect(computeResidenceTimeReference(makeMissingStencilCorner())[0]).toMatchObject({
    validity: 0,
    residenceTime: NaN,
    exposureTime: NaN,
    traversalLimitReached: 0
  });
});
