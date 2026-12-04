// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {
  GPURasterToPoints,
  type GPURasterToPointsProps
} from '../../../src/raster-analysis/raster-to-points/gpu-raster-to-points';
import {getGPURasterToPointsParameterValues} from '../../../src/raster-analysis/raster-to-points/raster-to-points-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  enumerateRasterPoints,
  GDAL_XYZ,
  ROTATED_GRID,
  ROTATED_VALUES
} from './raster-to-points-oracle';

function withGraph(callback: (graph: GPUCommandGraph) => void) {
  const device = createNullWebGPUDevice();
  try {
    callback(new GPUCommandGraph(device));
  } finally {
    device.destroy();
  }
}

function createProps(graph: GPUCommandGraph, capacity = 4) {
  return {
    id: 'raster-to-points-check',
    grid: {...ROTATED_GRID, coordinateReferenceSystem: {authority: 'EPSG:32632'}},
    values: {
      id: 'source',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'source', 'float32', 6)
      },
      validity: createTransientView(graph, 'validity', 'uint32', 6)
    },
    parameters: createTransientView(graph, 'placement', 'float32', 6),
    output: {
      ids: createTransientView(graph, 'ids', 'uint32', capacity),
      positions: createTransientView(graph, 'positions', 'float32x2', capacity),
      values: createTransientView(graph, 'point-values', 'float32', capacity),
      status: {
        count: createTransientView(graph, 'count', 'uint32', 1),
        requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
        overflow: createTransientView(graph, 'overflow', 'uint32', 1)
      }
    }
  } satisfies GPURasterToPointsProps;
}

it.each([
  'area',
  'point'
] as const)('enumerates the hand-evaluated GDAL XYZ rows for %s pixels', pixelInterpretation => {
  const grid = {...ROTATED_GRID, pixelInterpretation};
  const band = {format: 'float32' as const, values: ROTATED_VALUES, noDataValue: -9999};
  const points = enumerateRasterPoints(grid, band, 6);
  expect(points.ids).toEqual([0, 2, 3, 5]);
  expect(
    points.values.map((value, row) => [...points.positions.slice(2 * row, 2 * row + 2), value])
  ).toEqual(GDAL_XYZ[pixelInterpretation]);
  expect(points.status).toEqual({count: 4, requiredCount: 4, overflow: 0});
  expect(enumerateRasterPoints(grid, band, 2)).toEqual({
    ids: [0, 2],
    positions: points.positions.slice(0, 4),
    values: [11, 15],
    status: {count: 2, requiredCount: 4, overflow: 1}
  });
  expect(enumerateRasterPoints(grid, band, 0).status).toEqual({
    count: 0,
    requiredCount: 4,
    overflow: 1
  });
});

it('excludes validity, raw sentinel, NaN and infinities before calibrated point values', () => {
  const band = {
    format: 'float32' as const,
    values: [0, -1, NaN, Infinity, -Infinity, -2],
    validity: [7, 1, 1, 1, 1, 0],
    noDataValue: -1,
    scale: 2,
    offset: -1
  };
  const points = enumerateRasterPoints(ROTATED_GRID, band, 6);
  expect(points.ids).toEqual([0]);
  // The calibrated value equals the raw nodata sentinel and must survive.
  expect(points.values).toEqual([-1]);
  expect(points.status).toEqual({count: 1, requiredCount: 1, overflow: 0});
  expect(
    enumerateRasterPoints(ROTATED_GRID, {...band, validity: new Uint32Array(6)}, 0).status
  ).toEqual({count: 0, requiredCount: 0, overflow: 0});
});

it('uses the stored float32 nodata sentinel and converts native integers before calibration', () => {
  const grid = {...ROTATED_GRID, width: 1, height: 1};
  expect(
    enumerateRasterPoints(
      grid,
      {
        format: 'float32',
        values: Float32Array.of(0.1),
        noDataValue: 0.1
      },
      1
    )
  ).toEqual({
    ids: [],
    positions: [],
    values: [],
    status: {count: 0, requiredCount: 0, overflow: 0}
  });
  expect(
    enumerateRasterPoints(
      grid,
      {
        format: 'uint32',
        values: Uint32Array.of(16_777_217),
        scale: 1,
        offset: -16_777_216
      },
      1
    )
  ).toEqual({
    ids: [0],
    positions: [101.5, 198.75],
    values: [0],
    status: {count: 1, requiredCount: 1, overflow: 0}
  });
});

it('packs the first cell center once and rebases a translated grid before float32 conversion', () => {
  const origin: [number, number] = [2 ** 26, -(2 ** 26)];
  const spatialContext: GPUSpatialContext = {
    coordinateSpace: 'planar',
    metric: 'native',
    frame: {id: 'local-grid', kind: 'crs', anchor: 'relative-origin', origin}
  };
  const grid = {
    ...ROTATED_GRID,
    affine: [0.125, 0.25, origin[0] + 0.25, -0.25, 0.5, origin[1] - 0.125] as const
  };
  const target = new Float32Array(7).fill(81);
  expect(getGPURasterToPointsParameterValues(grid, spatialContext, target)).toBe(target);
  expect(Array.from(target)).toEqual([0.125, 0.25, 0.4375, -0.25, 0.5, 0, 81]);
  expect(
    Array.from(
      getGPURasterToPointsParameterValues({...grid, pixelInterpretation: 'point'}, spatialContext)
    )
  ).toEqual([0.125, 0.25, 0.25, -0.25, 0.5, -0.125]);
  expect(() =>
    getGPURasterToPointsParameterValues(grid, spatialContext, new Float32Array(5))
  ).toThrow(/^raster-to-points target must hold 6 values/);
});

it('refuses invalid grid placement, band metadata and packed parameter layouts at construction', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const reject = (changes: object, message: RegExp) => {
      expect(() => new GPURasterToPoints({...props, ...changes})).toThrow(message);
    };
    reject(
      {grid: {...props.grid, width: 0}},
      /^raster-to-points-check grid dimensions.*positive integers/
    );
    reject(
      {grid: {...props.grid, width: 2 ** 24 + 2}},
      /^raster-to-points-check grid\.width.*16777217/
    );
    reject(
      {grid: {...props.grid, height: 2 ** 24 + 2}},
      /^raster-to-points-check grid\.height.*16777217/
    );
    reject(
      {grid: {...props.grid, width: 32768, height: 32769}},
      /^raster-to-points-check grid cell count.*1073741824/
    );
    reject(
      {grid: {...props.grid, pixelInterpretation: 'unknown'}},
      /^raster-to-points-check grid\.pixelInterpretation.*area or point/
    );
    reject(
      {grid: {...props.grid, level: -1}},
      /^raster-to-points-check grid\.level must be an integer in \[0,/
    );
    reject(
      {grid: {...props.grid, levelZeroOrigin: [NaN, 0]}},
      /^raster-to-points-check grid\.levelZeroOrigin must contain two finite/
    );
    reject(
      {grid: {...props.grid, affine: [2, 1, NaN, 0.5, -3, 200]}},
      /^raster-to-points-check grid affine.*six finite/
    );
    reject(
      {grid: {...props.grid, affine: [2, 1, 100, 2, 1, 200]}},
      /^raster-to-points-check grid\.affine.*invertible/
    );
    reject(
      {grid: {...props.grid, affine: [2, 1, 2 ** 128, 0.5, -3, 200]}},
      /^raster-to-points-check grid\.affine float32 placement term sum.*at most/
    );
    reject(
      {spatialContext: {coordinateSpace: 'topology-only', metric: 'none'}},
      /^raster-to-points-check spatialContext.*topology-only/
    );
    reject(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {kind: 'crs', id: 'split', precision: 'float64-split'}
        }
      },
      /^raster-to-points-check spatialContext\.frame\.precision.*float32/
    );
    reject(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {kind: 'crs', id: 'origin', anchor: 'relative-origin', origin: [NaN, 0]}
        }
      },
      /^raster-to-points-check spatialContext\.frame\.origin.*two finite/
    );
    reject(
      {values: undefined},
      /^raster-to-points-check values\.storage.*raster buffer or texture band/
    );
    reject(
      {values: {...props.values, storage: {kind: 'unknown'}}},
      /^raster-to-points-check values\.storage\.kind must be buffer or texture/
    );
    reject(
      {values: {...props.values, storage: {kind: 'buffer'}}},
      /^raster-to-points-check values\.storage.*values view or a texture view/
    );
    reject(
      {values: {...props.values, noDataValue: Infinity}},
      /^raster-to-points-check values\.noDataValue/
    );
    reject(
      {values: {...props.values, storage: {...props.values.storage, values: props.output.values}}},
      /^raster-to-points-check values values must cover the raster grid/
    );
    reject(
      {values: {...props.values, validity: props.output.ids}},
      /^raster-to-points-check values\.validity.*at least 6/
    );
    reject({parameters: props.output.ids}, /^raster-to-points-check parameters.*float32 GPU data/);
    reject(
      {parameters: props.output.values},
      /^raster-to-points-check parameters must have 6 rows/
    );
  });
});

it('inherits the grid CRS and rejects a context that would relabel its native positions', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const spatialContext = {coordinateSpace: 'planar', metric: 'native'} as const;
    const inherited = new GPURasterToPoints({...props, spatialContext});
    expect(inherited.spatialContext.frame).toMatchObject({
      kind: 'crs',
      id: 'EPSG:32632',
      crs: 'EPSG:32632'
    });
    const relative = new GPURasterToPoints({
      ...props,
      spatialContext: {
        ...spatialContext,
        frame: {kind: 'crs', id: 'tile', anchor: 'relative-origin', origin: [100, 200]}
      }
    });
    expect(relative.spatialContext.frame).toMatchObject({id: 'tile', crs: 'EPSG:32632'});
    expect(relative.localOrigin).toEqual([100, 200]);
    const sameAuthority = new GPURasterToPoints({
      ...props,
      spatialContext: {
        ...spatialContext,
        frame: {kind: 'crs', id: 'utm', crs: 'urn:ogc:def:crs:EPSG::32632'}
      }
    });
    expect(sameAuthority.spatialContext.frame?.crs).toBe('EPSG:32632');
    expect(
      () =>
        new GPURasterToPoints({
          ...props,
          spatialContext: {...spatialContext, frame: {kind: 'crs', id: 'web', crs: 'EPSG:3857'}}
        })
    ).toThrow(/^raster-to-points-check spatialContext\.frame\.crs \(EPSG:3857\).*EPSG:32632/);
    expect(
      () =>
        new GPURasterToPoints({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow(/^raster-to-points-check spatialContext\.coordinateSpace must match/);
  });
});

it('retains a WKT-only grid without confusing its base datum ID with its projected CRS', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const wellKnownText =
      'PROJCRS["Synthetic projected CRS",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],CS[Cartesian,2]]';
    const grid = {...props.grid, coordinateReferenceSystem: {wellKnownText}};
    const producer = new GPURasterToPoints({...props, grid});
    expect(producer.spatialContext.frame).toMatchObject({
      kind: 'crs',
      id: wellKnownText,
      crs: wellKnownText
    });
    expect(producer.coordinateReferenceSystem).toEqual({wellKnownText});
    const identifiedWkt = `${wellKnownText.slice(0, -1)},ID["EPSG",32632]]`;
    const identified = new GPURasterToPoints({
      ...props,
      grid: {...grid, coordinateReferenceSystem: {wellKnownText: identifiedWkt}}
    });
    expect(identified.spatialContext.frame?.crs).toBe('EPSG:32632');
    expect(identified.coordinateReferenceSystem?.wellKnownText).toBe(identifiedWkt);
    expect(
      () =>
        new GPURasterToPoints({
          ...props,
          grid: {
            ...grid,
            coordinateReferenceSystem: {authority: 'EPSG:3857', wellKnownText: identifiedWkt}
          }
        })
    ).toThrow(/^raster-to-points-check grid\.coordinateReferenceSystem.*identifiers must agree/);
    const conflictingRoot = `${identifiedWkt.slice(0, -1)},AUTHORITY["EPSG","3857"]]`;
    expect(
      () =>
        new GPURasterToPoints({
          ...props,
          grid: {...grid, coordinateReferenceSystem: {wellKnownText: conflictingRoot}}
        })
    ).toThrow(/^raster-to-points-check grid\.coordinateReferenceSystem.*identifiers must agree/);
  });
});

it('uses one frame identity for equivalent opaque PROJJSON with different key orders', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const frameFor = (projectionJson: Record<string, unknown>) =>
      new GPURasterToPoints({
        ...props,
        grid: {...props.grid, coordinateReferenceSystem: {projectionJson}}
      }).spatialContext.frame;
    const first = frameFor({
      type: 'ProjectedCRS',
      name: 'local',
      coordinate_system: {subtype: 'Cartesian', axis: []}
    });
    const second = frameFor({
      coordinate_system: {axis: [], subtype: 'Cartesian'},
      name: 'local',
      type: 'ProjectedCRS'
    });
    expect(first?.crs).toBe(
      '{"coordinate_system":{"axis":[],"subtype":"Cartesian"},"name":"local","type":"ProjectedCRS"}'
    );
    expect(second).toEqual(first);
  });
});

it('inherits NAD83 from a geographic grid and refuses a WGS84 override', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const grid = {
      ...props.grid,
      coordinateReferenceSystem: {
        projectionJson: {
          type: 'GeographicCRS',
          id: {authority: 'EPSG', code: 4269},
          coordinate_system: {subtype: 'ellipsoidal', axis: [{unit: 'degree'}, {unit: 'degree'}]}
        }
      }
    };
    expect(new GPURasterToPoints({...props, grid}).spatialContext).toMatchObject({
      coordinateSpace: 'longitude-latitude',
      datum: 'EPSG:4269'
    });
    expect(
      new GPURasterToPoints({
        ...props,
        grid,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
      }).spatialContext.datum
    ).toBe('EPSG:4269');
    expect(
      () =>
        new GPURasterToPoints({
          ...props,
          grid,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'none',
            datum: 'EPSG:4326'
          }
        })
    ).toThrow(
      /^raster-to-points-check spatialContext\.datum must match the grid datum \(EPSG:4269\)/
    );
  });
});

it('rejects non-degree angular units in WKT and PROJJSON before packing or declaring', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const grads = {type: 'AngularUnit', name: 'grad', conversion_factor: Math.PI / 200};
    const degreeWkt = 'GEOGCS["Synthetic angular CRS",UNIT["degree",0.0174532925199433]]';
    const gradWkt =
      'GEOGCRS["Synthetic angular CRS",CS[ellipsoidal,2],AXIS["lon",east,ANGLEUNIT["grad",0.015707963267949]],AXIS["lat",north,ANGLEUNIT["grad",0.015707963267949]]]';
    for (const metadata of [
      {wellKnownText: gradWkt},
      {
        projectionJson: {
          type: 'GeographicCRS',
          coordinate_system: {subtype: 'ellipsoidal', axis: [{unit: 'degree'}, {unit: grads}]}
        }
      }
    ]) {
      const grid = {...props.grid, coordinateReferenceSystem: metadata};
      expect(() => new GPURasterToPoints({...props, grid})).toThrow(
        /^raster-to-points-check grid\.coordinateReferenceSystem horizontal angular units must be degrees/
      );
      expect(() => getGPURasterToPointsParameterValues(grid)).toThrow(
        /^raster-to-points grid\.coordinateReferenceSystem horizontal angular units must be degrees/
      );
    }
    const degreeGrid = {...props.grid, coordinateReferenceSystem: {wellKnownText: degreeWkt}};
    expect(new GPURasterToPoints({...props, grid: degreeGrid}).spatialContext.coordinateSpace).toBe(
      'longitude-latitude'
    );
  });
});

it('rejects unusable texture usage and storage binding limits before reserving scratch', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const makeBand = (id: string, usage: number): GPURasterBand<'uint32'> => ({
      id,
      format: 'uint32',
      storage: {
        kind: 'texture',
        view: graph.createTextureView(
          graph.createTransientTexture({
            id,
            format: 'r32uint',
            width: props.grid.width,
            height: props.grid.height,
            usage
          })
        )
      }
    });
    const unusable = makeBand('unusable', Texture.COPY_DST);
    expect(() => graph.add(new GPURasterToPoints({...props, values: unusable}))).toThrow(
      /^raster-to-points-check values\.storage\.view\.texture\.usage must include Texture\.SAMPLE/
    );
    const corrected = new GPURasterToPoints({
      ...props,
      values: makeBand('corrected', Texture.SAMPLE)
    });
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 6,
      configurable: true
    });
    expect(() => graph.add(corrected)).toThrow(
      /^raster-to-points-check scatter storage bindings must be at most 6/
    );
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 7,
      configurable: true
    });
    expect(() => graph.add(corrected)).not.toThrow();
  });
});

it('requires equally sized compact columns, exactly one row per status and distinct writable buffers', () => {
  withGraph(graph => {
    const props = createProps(graph);
    const {output} = props;
    const {status} = output;
    const reject = (changes: object, message: RegExp) => {
      expect(() => new GPURasterToPoints({...props, output: {...output, ...changes}})).toThrow(
        message
      );
    };
    reject(
      {status: undefined},
      /^raster-to-points-check output\.status.*count, requiredCount and overflow/
    );
    reject(
      {status: {...status, requiredCount: undefined}},
      /^raster-to-points-check output\.status\.requiredCount.*view/
    );
    reject(
      {status: {...status, overflow: output.ids}},
      /^raster-to-points-check output\.status\.overflow.*one uint32 row/
    );
    reject(
      {status: {...status, candidateOverflow: status.overflow}},
      /^raster-to-points-check output\.status.*candidateOverflow/
    );
    reject({positions: output.values}, /^raster-to-points-check output\.positions.*float32x2/);
    reject({values: output.ids}, /^raster-to-points-check output\.values.*float32/);
    reject(
      {values: props.values.storage.values},
      /^raster-to-points-check output\.values must have 4 rows/
    );
    reject({ids: status.count}, /^raster-to-points-check output\.positions must have 1 rows/);
    const oversizedIds = createTransientView(graph, 'oversized-ids', 'uint32', 2 ** 30 + 1);
    reject({ids: oversizedIds}, /^raster-to-points-check output\.ids capacity.*1073741824/);
    reject(
      {status: {...status, count: status.overflow}},
      /^raster-to-points-check outputs.*output\.status\.count conflicts with output\.status\.overflow/
    );
    const sourceAlias = graph.createDataView(props.values.storage.values.buffer, {
      format: 'float32',
      length: 4
    });
    reject(
      {values: sourceAlias},
      /^raster-to-points-check outputs.*output\.values conflicts with values\.storage\.values/
    );
  });
});

it('snapshots the frame and emits a bounded rank scatter and separate status kernel', () => {
  withGraph(graph => {
    const props = createProps(graph);
    let storageReads = 0;
    const storage = props.values.storage;
    Object.defineProperty(props.values, 'storage', {
      get: () => {
        storageReads++;
        return storage;
      }
    });
    const contributor = new GPURasterToPoints(props);
    props.grid.width = 6;
    props.grid.coordinateReferenceSystem.authority = 'EPSG:3857';
    props.output.status.count = props.output.status.requiredCount;
    expect(contributor.props.grid.width).toBe(3);
    expect(contributor.props.grid.coordinateReferenceSystem?.authority).toBe('EPSG:32632');
    expect(contributor.spatialContext.frame?.crs).toBe('EPSG:32632');
    expect(contributor.props.output.status.count).not.toBe(props.output.status.count);
    expect(contributor.props.parameters).toBe(props.parameters);
    expect(contributor.props.values.storage).not.toBe(storage);
    expect(storageReads).toBe(1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.startsWith('raster-to-points-check-internal-scan-'))).toBe(
      true
    );
    expect(nodes.some(node => node.id.endsWith('-classify'))).toBe(false);
    const scan = nodes.find(node => node.id.endsWith('-level-0-scan'));
    const scanInput = scan?.resources?.find(
      resource =>
        'buffer' in resource &&
        'buffer' in resource.buffer &&
        resource.buffer.buffer.id === 'raster-to-points-check-internal-band-elevation-validity'
    );
    expect(scanInput?.usage).toBe('storage-read');
    const kernels = getParsedKernelSources(nodes);
    const finiteFlags = kernels.get('raster-to-points-check-finite-point-flags');
    expect(finiteFlags).toContain('isFiniteValueBits(calibratedWords[');
    expect(finiteFlags).toContain('isFiniteValueBits(rawWords[');
    expect(nodes.findIndex(node => node.id.endsWith('-finite-point-flags'))).toBeLessThan(
      nodes.findIndex(node => node.id.endsWith('-level-0-scan'))
    );
    expect(kernels.constantsById.get('raster-to-points-check-scatter')).toMatchObject({
      GRID_WIDTH: 3,
      CAPACITY: 4
    });
    const scatter = kernels.get('raster-to-points-check-scatter');
    expect(scatter).toContain('destination >= CAPACITY');
    expect(scatter).toContain('positionsOffset + 2u * destination');
    expect(scatter).toContain('index % GRID_WIDTH');
    expect(scatter).toContain('index / GRID_WIDTH');
    expect(kernels.get('raster-to-points-check-publish-status')).toContain('total > CAPACITY');
  });
  withGraph(graph => {
    const props = createProps(graph, 0);
    const emptyPositions = graph.createDataView(
      graph.createTransientBuffer({id: 'empty-positions', byteLength: 4, usage: Buffer.COPY_DST}),
      {format: 'float32x2', length: 0, byteOffset: 4}
    );
    const parameters = new GPUCommandGraph(graph.device);
    const foreignPlacement = createTransientView(parameters, 'foreign-placement', 'float32', 6);
    expect(() =>
      new GPURasterToPoints({...props, parameters: foreignPlacement}).getCommandNodes(graph)
    ).toThrow(/^raster-to-points-check views must belong to the target graph/);
    const contributor = new GPURasterToPoints({
      ...props,
      output: {...props.output, positions: emptyPositions}
    });
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 4,
      configurable: true
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-to-points-check status storage bindings must be at most 4/
    );
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 5,
      configurable: true
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.endsWith('-scatter'))).toBe(false);
    expect(nodes.at(-1)?.id).toBe('raster-to-points-check-publish-status');
  });
});
