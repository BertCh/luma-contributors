// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it, vi} from 'vitest';
import {createGPULocalSpatialFrame} from '../../../src/analysis-core/contracts/spatial-frame';
import {GPUPoissonDiskSampleOperation} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample-operation';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  PHILOX_PURPOSES
} from '../../../src/analysis-core/kernels/philox-random';
import {
  GPUPoissonDiskSample,
  type GPUPoissonDiskSampleProps
} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample';
import {
  getGPUPoissonDiskSampleParameterValues,
  getGPUPoissonDiskSampleRasterParameterValues,
  type GPUPoissonDiskSampleRaster
} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  DOCUMENTED_COVERAGE_FACTOR,
  getSquareLatticeControl,
  measureDirectionalPairMoment,
  throwReferenceDarts,
  getEnabledRectangles,
  measurePoissonDiskSample
} from './poisson-disk-sample-oracle';
import {makePoissonTestOutput} from './poisson-disk-sample-test-utils';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const output = makePoissonTestOutput(64, (name, format, length) =>
    createTransientView(graph, name, format, length)
  );
  const values = createTransientView(graph, 'mask', 'uint32', 6);
  const parameters = createTransientView(graph, 'seed', 'uint32', 1);
  const raster: GPUPoissonDiskSampleRaster = {
    kind: 'raster',
    grid: {width: 3, height: 2, affine: [1, 0, 10, 0, -1, 4], pixelInterpretation: 'area'},
    mask: {id: 'inside', format: 'uint32', storage: {kind: 'buffer', values}}
  };
  const props: GPUPoissonDiskSampleProps = {
    id: 'sample',
    domain: {kind: 'rectangle', bounds: [0, 0, 6, 4]},
    radius: 1,
    maximumIterations: 2,
    output
  };
  return {device, graph, raster, props, parameters};
}

type Fixture = ReturnType<typeof makeFixture>;

describe('Poisson disk sampling construction', () => {
  it.each<[string, (fixture: Fixture) => Partial<GPUPoissonDiskSampleProps>]>([
    ['radius must be a finite number in', () => ({radius: 0})],
    ['radius must be a finite number in', () => ({radius: NaN})],
    ['domain.kind must be rectangle or raster', () => ({domain: undefined})],
    [
      'domain.bounds must have four planar edges',
      () => ({domain: {kind: 'rectangle', bounds: undefined!}})
    ],
    [
      'domain.bounds in float32 must be finite with max > min',
      () => ({domain: {kind: 'rectangle', bounds: [0, 0, 0, 1]}})
    ],
    [
      'domain.bounds x extent must be at least radius / 256',
      () => ({domain: {kind: 'rectangle', bounds: [0, 0, 0.001, 1]}})
    ],
    [
      'domain.bounds x origin must be a finite number in',
      () => ({domain: {kind: 'rectangle', bounds: [-5000, 0, 0, 1]}})
    ],
    ['domain sampling cells', () => ({domain: {kind: 'rectangle', bounds: [0, 0, 1000, 1000]}})],
    [
      'does not support longitude-latitude coordinates',
      () => ({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ],
    [
      'planar positions need the native metric',
      () => ({spatialContext: {coordinateSpace: 'planar', metric: 'none'}})
    ],
    [
      'frame units degrees are angular',
      () => ({
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'degrees', kind: 'crs', crs: 'EPSG:4326'}
        }
      })
    ],
    ['attemptsPerRound', () => ({attemptsPerRound: 33})],
    ['maximumIterations', () => ({maximumIterations: 17})],
    ['seed', () => ({seed: 2 ** 32})],
    ['parameters must have 1 rows', ({props}) => ({parameters: props.output.ids})],
    [
      'parameters must be packed',
      ({props}) => ({parameters: props.output.positions as unknown as GraphDataView<'uint32'>})
    ],
    ['output must contain positions, ids and status', () => ({output: undefined})],
    [
      'output.status must contain the named uint32 scalars',
      ({props}) => ({output: {...props.output, status: undefined!}})
    ],
    [
      'output.status.candidateOverflow is unsupported',
      ({props}) =>
        ({
          output: {
            ...props.output,
            status: {...props.output.status, candidateOverflow: props.output.status.count}
          }
        }) as Partial<GPUPoissonDiskSampleProps>
    ],
    [
      'output.ids must be one packed view',
      ({props}) => ({output: {...props.output, ids: undefined!}})
    ],
    [
      'output.ids capacity',
      ({props, graph}) => ({
        output: {
          ...props.output,
          ids: createTransientView(graph, 'oversized-ids', 'uint32', 2 ** 20 + 1)
        }
      })
    ],
    [
      'output.positions must be packed',
      ({props}) => ({
        output: {
          ...props.output,
          positions: props.output.ids as unknown as GraphDataView<'float32x2'>
        }
      })
    ],
    [
      'output.positions must have 64 rows',
      ({props, graph}) => ({
        output: {...props.output, positions: createTransientView(graph, 'short', 'float32x2', 63)}
      })
    ],
    [
      'output.status.converged must have 1 rows',
      ({props}) => ({
        output: {...props.output, status: {...props.output.status, converged: props.output.ids}}
      })
    ],
    [
      'output.status.overflow must be packed',
      ({props}) => ({
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            overflow: props.output.positions as unknown as GraphDataView<'uint32'>
          }
        }
      })
    ],
    [
      'output.status.count and output.status.requiredCount must not overlap',
      ({props}) => ({
        output: {
          ...props.output,
          status: {...props.output.status, requiredCount: props.output.status.count}
        }
      })
    ],
    [
      'outputs must not share buffers with inputs',
      ({props}) => ({parameters: props.output.status.count})
    ]
  ])('rejects %s', (message, patch) => {
    const fixture = makeFixture();
    try {
      expect(() => new GPUPoissonDiskSample({...fixture.props, ...patch(fixture)})).toThrow(
        `sample ${message}`
      );
    } finally {
      fixture.device.destroy();
    }
  });

  it.each<
    [string, (raster: GPUPoissonDiskSampleRaster, fixture: Fixture) => GPUPoissonDiskSampleRaster]
  >([
    ['domain.grid must be raster metadata', raster => ({...raster, grid: undefined!})],
    ['domain.mask must be a uint32 buffer raster band', raster => ({...raster, mask: undefined!})],
    [
      'domain.grid.pixelInterpretation must be area',
      raster => ({...raster, grid: {...raster.grid, pixelInterpretation: 'point'}})
    ],
    [
      'domain.grid.affine must be a finite, axis-aligned six-element transform',
      raster => ({...raster, grid: {...raster.grid, affine: [1, 0.01, 10, 0, -1, 4]}})
    ],
    [
      'domain.grid.affine y absolute pixel size must be finite and at least radius / 3',
      raster => ({...raster, grid: {...raster.grid, affine: [1, 0, 10, 0, -0.1, 4]}})
    ],
    ['domain.grid.width', raster => ({...raster, grid: {...raster.grid, width: 0}})],
    ['domain.grid.height', raster => ({...raster, grid: {...raster.grid, height: 0}})],
    [
      'domain.mask calibration must have scale 1 and offset 0',
      raster => ({...raster, mask: {...raster.mask, scale: 2}})
    ],
    ['domain.mask.noDataValue', raster => ({...raster, mask: {...raster.mask, noDataValue: -1}})],
    [
      'domain.mask.storage.values must have 6 rows',
      (raster, {parameters}) => ({
        ...raster,
        mask: {...raster.mask, storage: {kind: 'buffer', values: parameters}}
      })
    ],
    [
      'domain.mask.validity must have 6 rows',
      (raster, {parameters}) => ({...raster, mask: {...raster.mask, validity: parameters}})
    ]
  ])('rejects raster %s', (message, patch) => {
    const fixture = makeFixture();
    try {
      expect(
        () => new GPUPoissonDiskSample({...fixture.props, domain: patch(fixture.raster, fixture)})
      ).toThrow(`sample ${message}`);
    } finally {
      fixture.device.destroy();
    }
  });

  it('rejects unsupported status destinations hidden by descriptors or inherited getters', () => {
    const {device, props} = makeFixture();
    try {
      for (const inherited of [false, true]) {
        const getter = vi.fn(() => props.output.status.count);
        const status = {...props.output.status};
        if (inherited) {
          Object.setPrototypeOf(
            status,
            Object.defineProperty({}, 'candidateOverflow', {get: getter})
          );
        } else {
          Object.defineProperty(status, 'candidateOverflow', {value: props.output.status.count});
        }
        expect(
          () => new GPUPoissonDiskSample({...props, output: {...props.output, status}})
        ).toThrow(/sample output.status.candidateOverflow is unsupported/);
        expect(getter).not.toHaveBeenCalled();
      }
    } finally {
      device.destroy();
    }
  });

  it('rejects known geographic or contradictory projected CRS metadata', () => {
    const {device, props, raster} = makeFixture();
    try {
      for (const coordinateReferenceSystem of [
        {authority: 'EPSG:4326'},
        {authority: 'urn:ogc:def:crs:OGC::CRS84'},
        {projectionJson: {type: 'GeographicCRS'}},
        {wellKnownText: 'GEOGCRS["degrees"]'}
      ]) {
        expect(
          () =>
            new GPUPoissonDiskSample({
              ...props,
              domain: {
                ...raster,
                grid: {
                  ...raster.grid,
                  coordinateReferenceSystem
                }
              }
            })
        ).toThrow(/sample domain.grid.coordinateReferenceSystem must use planar linear/);
      }
      raster.grid.coordinateReferenceSystem = {authority: 'EPSG:3857'};
      expect(() => new GPUPoissonDiskSample({...props, domain: raster})).not.toThrow();
      expect(
        () =>
          new GPUPoissonDiskSample({
            ...props,
            domain: raster,
            spatialContext: {
              coordinateSpace: 'planar',
              metric: 'native',
              frame: {id: 'feet', kind: 'crs', unit: {name: 'feet', metersPerUnit: 0.3048}}
            }
          })
      ).toThrow(/linear units must match/);
    } finally {
      device.destroy();
    }
  });

  it('constructs a Euclidean grid in a local Lambert equal-area plane', () => {
    const {device, props} = makeFixture();
    try {
      const frame = createGPULocalSpatialFrame({kind: 'lambert-equal-area', origin: [-122, 37]});
      const sampler = new GPUPoissonDiskSample({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters', frame}
      });
      expect(sampler.spatialContext.frame).toEqual(frame);
      expect(sampler.gridSize).toEqual([9, 6]);
    } finally {
      device.destroy();
    }
  });

  it('checks both horizontal CRS axes against a metre declaration', () => {
    const {device, props, raster} = makeFixture();
    const foot = {type: 'LinearUnit', name: 'foot', conversion_factor: 0.3048};
    const wkt = (horizontalUnit: string, verticalUnit: string) =>
      `ENGCRS["Local grid",EDATUM["Local"],CS[Cartesian,2],AXIS["easting",east,${horizontalUnit}],AXIS["northing",north,${verticalUnit}]]`;
    const wktMetre = 'LENGTHUNIT["metre",1]';
    const wktFoot = 'LENGTHUNIT["foot",0.3048]';
    const meters: GPUPoissonDiskSampleProps['spatialContext'] = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters'
    };
    const json = (horizontalUnit: unknown, verticalUnit: unknown) => ({
      type: 'EngineeringCRS',
      coordinate_system: {
        subtype: 'Cartesian',
        axis: [
          {name: 'Easting', abbreviation: 'E', direction: 'east', unit: horizontalUnit},
          {name: 'Northing', abbreviation: 'N', direction: 'north', unit: verticalUnit}
        ]
      }
    });
    const construct = (coordinateReferenceSystem: typeof raster.grid.coordinateReferenceSystem) =>
      new GPUPoissonDiskSample({
        ...props,
        domain: {...raster, grid: {...raster.grid, coordinateReferenceSystem}},
        spatialContext: meters
      });
    try {
      expect(() => construct({projectionJson: json(foot, foot)})).toThrow(
        /linear units must match/
      );
      expect(() => construct({projectionJson: json('metre', foot)})).toThrow(
        /linear units must match/
      );
      expect(() => construct({wellKnownText: wkt(wktMetre, wktFoot)})).toThrow(
        /linear units must match/
      );
      expect(() =>
        construct({wellKnownText: 'LOCAL_CS["Feet",LOCAL_DATUM["Local",0],UNIT["foot",0.3048]]'})
      ).toThrow(/linear units must match/);
      expect(() => construct({projectionJson: json('metre', 'unknown')})).toThrow(
        /must establish a linear unit scale for both horizontal axes/
      );
      expect(() => construct(undefined)).toThrow(/must establish the raster's metre scale/);
      expect(() => construct({projectionJson: json('metre', 'metre')})).not.toThrow();
      expect(() => construct({wellKnownText: wkt(wktMetre, wktMetre)})).not.toThrow();
      expect(
        () =>
          new GPUPoissonDiskSample({
            ...props,
            domain: {
              ...raster,
              grid: {...raster.grid, coordinateReferenceSystem: {projectionJson: json(foot, foot)}}
            },
            spatialContext: {
              coordinateSpace: 'planar',
              metric: 'native',
              frame: {id: 'feet', kind: 'crs', unit: {name: 'feet', metersPerUnit: 0.3048}}
            }
          })
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it('preserves the replay CRS across object key orders and checks axis order', () => {
    const easting = {name: 'Easting', direction: 'east', unit: 'metre'};
    const northing = {name: 'Northing', direction: 'north', unit: 'metre'};
    const projectionJson = {
      type: 'EngineeringCRS',
      coordinate_system: {subtype: 'Cartesian', axis: [easting, northing]}
    };
    const reordered = {
      coordinate_system: {
        axis: [{unit: 'metre', direction: 'east', name: 'Easting'}, northing],
        subtype: 'Cartesian'
      },
      type: 'EngineeringCRS'
    };
    const grid = {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {projectionJson}
    } as const;
    const replay = {
      ...grid,
      affine: [1, 0, 2, 0, 1, 3] as const,
      coordinateReferenceSystem: {projectionJson: reordered}
    };
    expect(getGPUPoissonDiskSampleRasterParameterValues(replay, 1, grid)).toEqual(
      Float32Array.of(2, 3, 1, 1, 3, 4)
    );
    expect(() =>
      getGPUPoissonDiskSampleRasterParameterValues(
        {
          ...replay,
          coordinateReferenceSystem: {
            projectionJson: {
              ...reordered,
              coordinate_system: {...reordered.coordinate_system, axis: [northing, easting]}
            }
          }
        },
        1,
        grid
      )
    ).toThrow(/must preserve the declared CRS/);
  });

  it('packs resident geometry without collapsing affine drift and preserves compiled subdivisions', () => {
    const grid = {
      width: 8001,
      height: 1,
      affine: [0.500000029, 0, -4000, 0, 0.5, 0],
      pixelInterpretation: 'area'
    } as const;
    const words = getGPUPoissonDiskSampleRasterParameterValues(grid, 1);
    expect(words).toHaveLength(6);
    expect(words[2]).toBe(0.5);
    expect(words[4]).toBe(Math.fround(-4000 + 8001 * 0.500000029));
    expect(() =>
      getGPUPoissonDiskSampleRasterParameterValues({...grid, affine: [1, 0, 0, 0, 0.5, 0]}, 1, grid)
    ).toThrow(/terminal/);
    expect(() =>
      getGPUPoissonDiskSampleRasterParameterValues(
        {
          ...grid,
          affine: [0.7, 0, -4000, 0, 0.5, 0]
        },
        1,
        grid
      )
    ).toThrow(/preserve raster dimensions and sampling subdivisions/);
  });

  it('uses the resident raster view in the settings kernel without baking the construction affine', () => {
    const {device, graph, props, raster} = makeFixture();
    try {
      const rasterParameters = createTransientView(graph, 'raster-parameters', 'float32', 6);
      const sampler = new GPUPoissonDiskSample({...props, domain: raster, rasterParameters});
      const kernels = getParsedKernelSources(sampler.getCommandNodes(graph));
      const settingsKernel = kernels.get('sample-reset-settings');
      expect(settingsKernel).toContain('rasterWords: array<u32>');
      expect(settingsKernel).toMatch(
        /if \(any\(\(originWords & exponentMask\).*?stepWords & exponentMask.*?terminalWords & exponentMask.*?return;.*?bitcast<vec2<f32>>.*?abs\(step\) > .*?return;.*?let reconstructed = fma/s
      );
      expect(kernels.constantsById.get('sample-reset-settings')).toMatchObject({
        WIDTH: 3,
        HEIGHT: 2
      });
      expect(kernels.constantsById.get('sample-reset-settings')).not.toHaveProperty('ORIGIN_X');
      expect(kernels.constantsById.get('sample-round-0-coverage')).toMatchObject({
        RASTER_INSET: 1 / 512
      });
      expect(() => new GPUPoissonDiskSample({...props, rasterParameters})).toThrow(
        /rasterParameters require a raster domain/
      );
    } finally {
      device.destroy();
    }
  });

  it('binds named graph inputs and caller-sized outputs on the operation form', () => {
    const operation = new GPUPoissonDiskSampleOperation({
      domain: {
        kind: 'raster',
        grid: {width: 2, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
        mask: {values: 'inputMask', validity: 'inputValidity'}
      },
      radius: 1,
      parameters: 'inputSeed',
      rasterParameters: 'inputAffine',
      capacity: 0,
      output: {
        ids: 'outputIds',
        positions: 'outputPoints',
        status: {
          count: 'outputCount',
          requiredCount: 'required',
          overflow: 'overflow',
          complete: 'complete',
          unresolvedCount: 'unresolved',
          iterationCount: 'iterations',
          converged: 'converged',
          iterationLimitReached: 'limit',
          approximation: 'approximation'
        }
      }
    });
    expect(operation.inputs).toEqual({
      mask: 'inputMask',
      validity: 'inputValidity',
      parameters: 'inputSeed',
      rasterParameters: 'inputAffine'
    });
    expect(operation.outputs).toMatchObject({
      positions: {value: 'outputPoints', format: 'float32x2', length: 0},
      ids: {value: 'outputIds', format: 'uint32', length: 0},
      requiredCount: {value: 'required', format: 'uint32', length: 1}
    });
    expect(Object.keys(operation.outputs)).toHaveLength(11);
    operation.destroy();
  });

  it('packs all uint32 seed bits and rejects a fractional seed', () => {
    expect(getGPUPoissonDiskSampleParameterValues(0xffffffff)).toEqual(Uint32Array.of(0xffffffff));
    expect(() => getGPUPoissonDiskSampleParameterValues(0.25)).toThrow(/poisson-disk-sample seed/);
  });

  it('schedules no sampling iterations for maximumIterations zero', () => {
    const {device, graph, props} = makeFixture();
    try {
      const sampler = new GPUPoissonDiskSample({...props, maximumIterations: 0});
      const nodes = sampler.getCommandNodes(graph);
      expect(nodes.some(node => node.id.includes('-round'))).toBe(false);
      expect(nodes.some(node => node.id === 'sample-publish-progress')).toBe(true);
    } finally {
      device.destroy();
    }
  });

  it('snapshots bounds, budgets and status bindings and gates every round stage', () => {
    const {device, graph, props} = makeFixture();
    try {
      const bounds: [number, number, number, number] = [0, 0, 6, 4];
      const readKind = vi.fn(() => 'rectangle' as const);
      props.domain = {
        get kind() {
          return readKind();
        },
        bounds
      };
      const count = props.output.status.count;
      const sampler = new GPUPoissonDiskSample(props);
      bounds[2] = 1000;
      props.maximumIterations = 0;
      props.output.status.count = props.output.status.requiredCount;
      const nodes = sampler.getCommandNodes(graph);
      expect(readKind).toHaveBeenCalledOnce();
      expect(sampler.gridSize).toEqual([9, 6]);
      expect(nodes.length).toBeLessThanOrEqual(sampler.estimatedCommandNodeCount);
      expect(nodes.filter(node => node.id.includes('-phase-'))).toHaveLength(50);
      expect(
        nodes
          .filter(node => /-round-\d+-(phase-|coverage|remaining)/.test(node.id))
          .every(node => node.condition?.source === 'gpu')
      ).toBe(true);
      expect(
        nodes
          .find(node => node.id === 'sample-publish-cardinality')
          ?.resources?.some(resource => 'buffer' in resource && resource.buffer === count)
      ).toBe(true);
      const kernels = getParsedKernelSources(nodes);
      expect(kernels.get('sample-round-0-phase-0')).toBe(kernels.get('sample-round-1-phase-24'));
      expect(kernels.get('sample-open-rounds')).toContain('fn poissonShufflePhases');
      expect(kernels.get('sample-round-0-phase-0')).toContain('11u + PHASE_SLOT');
      expect(kernels.get('sample-round-0-phase-0')).toContain('const PHASE_STRIDE: u32 = 5u');
      expect(kernels.get('sample-round-0-phase-0')).toContain('const NEIGHBOUR_REACH: i32 = 4');
      expect(kernels.constantsById.get('sample-round-0-phase-0')).toMatchObject({
        COLUMN_COUNT: 9,
        ROW_COUNT: 6
      });
      expect(kernels.constantsById.get('sample-reset-settings')).toMatchObject({TERMINAL_X: 6});
      expect(
        kernels.configurations.every(kernel => getStorageBindingCount(kernel.source) <= 8)
      ).toBe(true);
    } finally {
      device.destroy();
    }
  });

  it('snapshots raster metadata and checks graph ownership', () => {
    const {device, graph, props, raster} = makeFixture();
    try {
      const affine: [number, number, number, number, number, number] = [1, 0, 10, 0, -1, 4];
      raster.grid.affine = affine;
      const sampler = new GPUPoissonDiskSample({...props, domain: raster});
      affine[4] = 1;
      raster.grid.width = 20;
      raster.mask.storage.values = props.output.ids;
      const graphNodes = sampler.getCommandNodes(graph);
      expect(sampler.gridSize).toEqual([6, 4]);
      expect(
        getParsedKernelSources(graphNodes).constantsById.get('sample-reset-settings')
      ).toMatchObject({PARENT_STEP_Y: -1, TERMINAL_X: 13});
      expect(() => sampler.getCommandNodes(new GPUCommandGraph(device))).toThrow(
        /sample views must belong/
      );
    } finally {
      device.destroy();
    }
  });

  it('rejects an oversized grid binding before declaring scratch', () => {
    const {device, graph, props} = makeFixture();
    try {
      Object.assign(device.limits, {maxStorageBufferBindingSize: 600});
      const allocate = vi.spyOn(graph, 'createTransientBuffer');
      const sampler = new GPUPoissonDiskSample({
        ...props,
        domain: {kind: 'rectangle', bounds: [0, 0, 12, 8]}
      });
      expect(() => sampler.getCommandNodes(graph)).toThrow(
        /sample sampling grid positions.*limit 600/
      );
      expect(allocate).not.toHaveBeenCalled();
    } finally {
      device.destroy();
    }
  });

  it('compiles the contributor through GPUCommandGraph.add with gated reduction dispatches', () => {
    const {device, graph, props} = makeFixture();
    try {
      graph.add(
        new GPUPoissonDiskSample({
          ...props,
          domain: {kind: 'rectangle', bounds: [0, 0, 0.5, 0.5]}
        })
      );
      Object.defineProperty(device, 'props', {
        value: {...device.props, _cacheShaders: false, _cachePipelines: false}
      });
      vi.spyOn(device, 'createComputePipeline').mockImplementation(
        ({id}) => ({id, hash: '', destroy() {}}) as ComputePipeline
      );
      const compiled = graph.compile();
      try {
        const gated = compiled.preflight.nodes.filter(node => node.condition?.source === 'gpu');
        expect(gated).toHaveLength(8);
        expect(
          gated
            .filter(node => node.id.includes('-remaining'))
            .every(node => node.condition?.mode === 'indirect')
        ).toBe(true);
      } finally {
        compiled.destroy();
      }
    } finally {
      device.destroy();
    }
  });

  it('keeps its declared node bound at the maximum grid and round budget', () => {
    const {device, graph, props} = makeFixture();
    try {
      const sampler = new GPUPoissonDiskSample({
        ...props,
        domain: {kind: 'rectangle', bounds: [0, 0, 712.5, 712.5]},
        maximumIterations: 16,
        attemptsPerRound: 32
      });
      expect(sampler.gridSize).toEqual([1024, 1024]);
      expect(sampler.getCommandNodes(graph).length).toBeLessThanOrEqual(
        sampler.estimatedCommandNodeCount
      );
    } finally {
      device.destroy();
    }
  });
});

describe('independent geometry oracle', () => {
  it('rejects duplicates, an uncovered corner, and coordinates outside the enabled domain', () => {
    const circleCentre = [0.5, 0.5];
    const domain = [[0, 0, 1, 1]] as const;
    expect(measurePoissonDiskSample(circleCentre, domain)).toEqual({
      allInDomain: true,
      minimumDistance: Infinity,
      maximumDistance: Math.SQRT1_2
    });
    expect(
      measurePoissonDiskSample([...circleCentre, ...circleCentre], domain).minimumDistance
    ).toBe(0);
    expect(measurePoissonDiskSample([0, 0], domain).maximumDistance).toBe(Math.SQRT2);
    expect(measurePoissonDiskSample([NaN, 0], domain).allInDomain).toBe(false);
    expect(measurePoissonDiskSample([], domain).maximumDistance).toBe(Infinity);
  });

  it('detects the central hole between four corners that a radius / 40 lattice misses', () => {
    const edge = 1.515;
    const result = measurePoissonDiskSample(
      [0, 0, edge, 0, 0, edge, edge, edge],
      [[0, 0, edge, edge]]
    );
    expect(result.maximumDistance).toBeCloseTo(edge / Math.SQRT2, 12);
    expect(result.maximumDistance).toBeGreaterThan(DOCUMENTED_COVERAGE_FACTOR);
  });

  it('pins the out-of-mask dart in the old float32-affine path', () => {
    const seed = 98;
    const [word] = getPhilox4x32([8000, 0, 1, 0], [seed, PHILOX_PURPOSES.poissonDiskSampling.id]);
    const originalStep = 0.500000029;
    const roundedStep = Math.fround(originalStep);
    const oldPoint = -4000 + 8000 * roundedStep + roundedStep * getPhiloxOpenUnitFloat(word);
    expect(oldPoint).toBeGreaterThan(0);
    expect(Math.floor((oldPoint + 4000) / originalStep)).toBe(7999);
  });

  it('detects both grid orientations and accepts the serial dart reference for each seed', () => {
    for (const angle of [0, Math.PI / 8]) {
      expect(measureDirectionalPairMoment(getSquareLatticeControl(2, angle), 1)).toBeCloseTo(1, 12);
    }
    for (const seed of [11, 29, 47, 81]) {
      expect(measureDirectionalPairMoment(throwReferenceDarts(seed, 14, 1), 1)).toBeLessThan(0.25);
    }
  });

  it('uses row-major mask, nonzero validity, no-data and descending affine axes', () => {
    const mask = Uint32Array.of(1, 3, 0, 7);
    const validity = Uint32Array.of(0, 1, 1, 2);
    const domain = getEnabledRectangles(2, [-1, 0, 10, 0, -2, 6], mask, validity, 3);
    expect(domain).toEqual([[8, 2, 9, 4]]);
    expect(measurePoissonDiskSample([8.5, 3], domain).allInDomain).toBe(true);
    expect(measurePoissonDiskSample([9.5, 5], domain).allInDomain).toBe(false);
  });
});
