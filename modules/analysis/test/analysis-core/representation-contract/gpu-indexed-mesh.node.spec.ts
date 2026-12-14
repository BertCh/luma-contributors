// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort,
  type GPUIndexedMeshStatusValues
} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {
  getGPUIndexedMeshDifferentialInputs,
  getGPUIndexedMeshSignedDistanceInputs,
  getGPUIndexedMeshWindingNumberInputs,
  getGPUIndexedMeshVoxelizationInputs,
  getGPULabelSurfaceNetsMesh,
  getGPUTerrainAdaptiveMesh,
  getGPUVolumeIsosurfaceMesh
} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import {
  validateGPURepresentationDescriptor,
  type GPURepresentationFrame
} from '../../../src/analysis-core/representation-contract/representation-descriptor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  EMPTY_MESH_STATUS,
  getTetrahedronDensityOnCPU,
  getTetrahedronMassOnCPU,
  MESH_FRAME,
  TETRAHEDRON_STATUS
} from './indexed-mesh-reference';

const ID = 'indexed-mesh-test';
const VOXEL_OPTIONS = {mode: 'solid', candidateCapacity: 64} as const;

function withPort(run: (graph: GPUCommandGraph, port: GPUIndexedMeshPort) => void): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const positions = createTransientView(graph, 'positions', 'float32x3', 9);
    const triangles = createTransientView(graph, 'triangles', 'uint32x3', 9);
    const normals = createTransientView(graph, 'normals', 'float32x3', 10);
    const vertexSourceRows = createTransientView(graph, 'vertex-sources', 'uint32', 9);
    const triangleSourceRows = createTransientView(graph, 'triangle-sources', 'uint32', 10);
    run(graph, {
      frame: MESH_FRAME,
      positions: graph.createDataView(positions.buffer, {
        format: 'float32x3',
        byteOffset: 12,
        length: 8
      }),
      triangles: graph.createDataView(triangles.buffer, {
        format: 'uint32x3',
        byteOffset: 24,
        length: 7
      }),
      normals: graph.createDataView(normals.buffer, {
        format: 'float32x3',
        byteOffset: 20,
        length: 8
      }),
      vertexSourceRows: graph.createDataView(vertexSourceRows.buffer, {
        format: 'uint32',
        byteOffset: 4,
        length: 8
      }),
      triangleSourceRows: graph.createDataView(triangleSourceRows.buffer, {
        format: 'uint32',
        byteOffset: 12,
        length: 7
      }),
      status: {
        count: createTransientView(graph, 'count', 'uint32', 1),
        requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
        vertexCount: createTransientView(graph, 'vertex-count', 'uint32', 1),
        requiredVertexCount: createTransientView(graph, 'required-vertex-count', 'uint32', 1),
        overflow: createTransientView(graph, 'overflow', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1)
      }
    });
  } finally {
    device.destroy();
  }
}

it('publishes the hand-computable tetrahedron expectations', () => {
  expect(getTetrahedronDensityOnCPU().flatMap((value, row) => (value ? [row] : []))).toEqual([
    0, 1, 3, 9
  ]);
  expect(getTetrahedronMassOnCPU().reduce((sum, value) => sum + value, 0)).toBeCloseTo(
    6 + 2 * Math.sqrt(3),
    12
  );
});

it('maps the three producer layouts and preserves source row domains and status identities', () => {
  withPort((graph, port) => {
    const shared = {
      positions: port.positions,
      triangles: port.triangles,
      sourceCellRows: port.triangleSourceRows!
    };
    const volume = getGPUVolumeIsosurfaceMesh(
      ID,
      {...shared, normals: port.normals!, status: port.status},
      MESH_FRAME
    );
    const smoothingStatus = {
      iterationCount: createTransientView(graph, 'iteration-count', 'uint32', 1),
      converged: createTransientView(graph, 'converged', 'uint32', 1),
      iterationLimitReached: createTransientView(graph, 'iteration-limit', 'uint32', 1)
    };
    const labels = getGPULabelSurfaceNetsMesh(
      ID,
      {
        ...shared,
        labelPairs: createTransientView(graph, 'label-pairs', 'uint32x2', 7),
        status: {...port.status, ...smoothingStatus}
      },
      MESH_FRAME
    );
    const terrain = getGPUTerrainAdaptiveMesh(
      ID,
      {
        vertices: port.positions,
        triangles: port.triangles,
        vertexSourceRows: port.vertexSourceRows!,
        status: {
          ...port.status,
          validity: createTransientView(graph, 'terrain-validity', 'uint32', 1),
          invalidCount: createTransientView(graph, 'terrain-invalid', 'uint32', 1),
          approximation: createTransientView(graph, 'approximation', 'uint32', 1),
          iterationCount: createTransientView(graph, 'terrain-iterations', 'uint32', 1)
        }
      },
      MESH_FRAME
    );
    expect(volume.normals).toBe(port.normals);
    expect(volume.triangleSourceRows).toBe(port.triangleSourceRows);
    expect(volume.vertexSourceRows).toBeUndefined();
    expect(labels.normals).toBeUndefined();
    expect(labels.triangleSourceRows).toBe(port.triangleSourceRows);
    expect(labels.status.iterationCount).toBe(smoothingStatus.iterationCount);
    expect(labels.status.converged).toBe(smoothingStatus.converged);
    expect(labels.status.iterationLimitReached).toBe(smoothingStatus.iterationLimitReached);
    expect(terrain.status.iterationCount).toBeUndefined();
    expect(terrain.normals).toBeUndefined();
    expect(terrain.triangleSourceRows).toBeUndefined();
    expect(terrain.vertexSourceRows).toBe(port.vertexSourceRows);
    for (const mesh of [volume, labels, terrain]) {
      expect(mesh.positions).toBe(port.positions);
      expect(mesh.triangles).toBe(port.triangles);
      expect(mesh.status.vertexCount).toBe(port.status.vertexCount);
      expect(mesh.status.requiredVertexCount).toBe(port.status.requiredVertexCount);
      expect(mesh.status.count).toBe(port.status.count);
      expect(mesh.status.requiredCount).toBe(port.status.requiredCount);
      expect(mesh.status.overflow).toBe(port.status.overflow);
      expect(mesh.status.complete).toBe(port.status.complete);
    }

    expect(() => labels.getLiveViews(graph, TETRAHEDRON_STATUS)).toThrow(
      `${ID} status.iterationCount must be an integer in [0, 4294967295]`
    );
    const disabledSmoothing = {
      ...TETRAHEDRON_STATUS,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    };
    expect(
      getGPUIndexedMeshDifferentialInputs(graph, labels, disabledSmoothing, MESH_FRAME).triangles
        .length
    ).toBe(4);
    const distance = getGPUIndexedMeshSignedDistanceInputs(
      graph,
      labels,
      disabledSmoothing,
      MESH_FRAME
    );
    const winding = getGPUIndexedMeshWindingNumberInputs(
      graph,
      labels,
      disabledSmoothing,
      MESH_FRAME
    );
    expect(distance.positions.length).toBe(disabledSmoothing.vertexCount);
    expect(distance.triangles.length).toBe(disabledSmoothing.count);
    expect(winding).toMatchObject({
      kind: 'triangle-mesh',
      positions: distance.positions,
      triangles: distance.triangles
    });
    expect(() =>
      getGPUIndexedMeshSignedDistanceInputs(
        graph,
        labels,
        {...disabledSmoothing, complete: 0},
        MESH_FRAME
      )
    ).toThrow('status.complete must be 1');
    expect(() =>
      labels.getLiveViews(graph, {...disabledSmoothing, iterationLimitReached: 2})
    ).toThrow(`${ID} status.iterationLimitReached must be an integer in [0, 1]`);
  });
});

it('snapshots the frame and scalar bindings and borrows only live rows at their original offsets', () => {
  withPort((graph, port) => {
    const origin: [number, number, number] = [0, 0, 0];
    const projectionJson = {coordinate_system: {axis: ['x', 'y', 'z']}};
    const originalCount = port.status.count;
    const status = {
      ...port.status,
      get count() {
        return countView;
      }
    };
    let countView = originalCount;
    const mesh = new GPUIndexedMesh(ID, {
      ...port,
      status,
      frame: {...MESH_FRAME, origin, coordinateReferenceSystem: {projectionJson}}
    });
    origin[0] = 20;
    projectionJson.coordinate_system.axis.reverse();
    countView = port.status.requiredCount;
    expect(mesh.frame.origin).toEqual([0, 0, 0]);
    expect(mesh.frame.coordinateReferenceSystem?.projectionJson).toEqual({
      coordinate_system: {axis: ['x', 'y', 'z']}
    });
    expect(mesh.status.count).toBe(originalCount);
    validateGPURepresentationDescriptor(ID, mesh.descriptor, {
      positions: mesh.positions,
      triangles: mesh.triangles,
      normals: mesh.normals!,
      vertexSourceRows: mesh.vertexSourceRows!,
      triangleSourceRows: mesh.triangleSourceRows!
    });
    expect(mesh.descriptor.fields.vertexSourceRows?.rowDomain).toBe('vertices');
    expect(mesh.descriptor.fields.triangleSourceRows?.rowDomain).toBe('triangles');

    const live = mesh.getLiveViews(graph, {...TETRAHEDRON_STATUS, count: 2, requiredCount: 2});
    expect(live.positions).toMatchObject({length: 4, byteOffset: 12, byteStride: 12});
    expect(live.triangles).toMatchObject({length: 2, byteOffset: 24, byteStride: 12});
    expect(live.positions.buffer).toBe(port.positions.buffer);
    expect(live.triangles.buffer).toBe(port.triangles.buffer);
    expect(live.normals).toMatchObject({
      length: 4,
      byteOffset: port.normals!.byteOffset,
      byteStride: 12
    });
    expect(live.normals?.buffer).toBe(port.normals!.buffer);
    expect(live.vertexSourceRows).toMatchObject({
      length: 4,
      byteOffset: port.vertexSourceRows!.byteOffset,
      byteStride: 4
    });
    expect(live.vertexSourceRows?.buffer).toBe(port.vertexSourceRows!.buffer);
    expect(live.triangleSourceRows).toMatchObject({
      length: 2,
      byteOffset: port.triangleSourceRows!.byteOffset,
      byteStride: 4
    });
    expect(live.triangleSourceRows?.buffer).toBe(port.triangleSourceRows!.buffer);
  });
});

it('refuses malformed mesh ports and scalars with the property and its limit', () => {
  withPort((graph, port) => {
    const wrongTriangleStride = graph.createDataView(port.triangles.buffer, {
      format: 'uint32x3',
      byteStride: 16,
      length: 2
    });
    const shortNormals = graph.createDataView(port.normals!.buffer, {
      format: 'float32x3',
      length: 7
    });
    const shortSourceRows = graph.createDataView(port.vertexSourceRows!.buffer, {
      format: 'uint32',
      length: 6
    });
    const statusTooLong = graph.createDataView(port.vertexSourceRows!.buffer, {
      format: 'uint32',
      length: 2
    });
    const cases: [string, Partial<GPUIndexedMeshPort>][] = [
      ['frame must be a three-axis representation frame', {frame: undefined}],
      [
        'frame.axes must have three labels',
        {frame: {...MESH_FRAME, axes: ['x', 'y'], units: ['meters', 'meters'], origin: [0, 0]}}
      ],
      [
        'frame.units must contain one nonempty unit per axis',
        {frame: {...MESH_FRAME, units: ['meters', 'meters']}}
      ],
      [
        'frame.spatialContext.frame.origin must contain two finite coordinates',
        {
          frame: {
            ...MESH_FRAME,
            spatialContext: {
              coordinateSpace: 'planar',
              metric: 'native',
              frame: {id: 'bad-origin', kind: 'crs', origin: 7 as unknown as [number, number]}
            }
          }
        }
      ],
      [
        'positions must be packed, uint32-aligned float32x3',
        {positions: port.triangles as unknown as GraphDataView<'float32x3'>}
      ],
      ['triangles must be packed, uint32-aligned uint32x3', {triangles: wrongTriangleStride}],
      ['normals must have 8 rows', {normals: shortNormals}],
      ['vertexSourceRows must have 8 rows', {vertexSourceRows: shortSourceRows}],
      ['triangleSourceRows must have 7 rows', {triangleSourceRows: shortSourceRows}],
      ['status must supply six uint32 views', {status: undefined}],
      ['status.count must have 1 rows', {status: {...port.status, count: statusTooLong}}],
      [
        'status.overflow must be one packed uint32 view',
        {status: {...port.status, overflow: undefined!}}
      ],
      [
        'status.converged must be one packed uint32 view',
        {status: {...port.status, iterationCount: port.status.count}}
      ]
    ];
    expect(() => new GPUIndexedMesh(ID, undefined!)).toThrow(`${ID} mesh must be a mesh port`);
    for (const [message, invalid] of cases) {
      expect(() => new GPUIndexedMesh(ID, {...port, ...invalid})).toThrow(`${ID} ${message}`);
    }
    for (const [getMesh, expectedOutput] of [
      [getGPUVolumeIsosurfaceMesh, 'a volume isosurface output'],
      [getGPULabelSurfaceNetsMesh, 'a label surface nets output'],
      [getGPUTerrainAdaptiveMesh, 'an adaptive terrain mesh output']
    ] as const) {
      expect(() => getMesh(ID, undefined!, MESH_FRAME)).toThrow(
        `${ID} output must be ${expectedOutput}`
      );
    }
  });
});

it('validates count snapshots and keeps loss visible until a static consumer refuses it', () => {
  withPort((graph, port) => {
    const mesh = new GPUIndexedMesh(ID, port);
    const cases: [string, Partial<GPUIndexedMeshStatusValues>][] = [
      ['status.vertexCount must be an integer in [0, 8]', {vertexCount: 9}],
      ['status.count must be an integer in [0, 7]', {count: 0.5}],
      [
        'status.requiredVertexCount must be an integer in [4, 4294967295]',
        {requiredVertexCount: 3}
      ],
      ['status.requiredCount must be an integer in [4, 4294967295]', {requiredCount: 3}],
      ['status.overflow must be an integer in [0, 1]', {overflow: 2}],
      ['status.complete must be an integer in [0, 1]', {complete: -1}],
      ['status.vertexCount must be positive', {vertexCount: 0}],
      ['status.overflow must be 1 when live counts fall short', {requiredCount: 5}],
      ['status.complete must be 0 when status.overflow is 1', {overflow: 1}]
    ];
    expect(() => mesh.getLiveViews(graph, undefined!)).toThrow(
      `${ID} status must supply six uint32 values`
    );
    expect(() => mesh.getLiveViews(new GPUCommandGraph(graph.device), TETRAHEDRON_STATUS)).toThrow(
      `${ID} views must belong to the target graph`
    );
    for (const [message, status] of cases) {
      expect(() => mesh.getLiveViews(graph, {...TETRAHEDRON_STATUS, ...status})).toThrow(
        `${ID} ${message}`
      );
    }
    const overflow = {...TETRAHEDRON_STATUS, requiredVertexCount: 5, overflow: 1, complete: 0};
    expect(mesh.getLiveViews(graph, overflow).status).toEqual(overflow);
    expect(() => getGPUIndexedMeshDifferentialInputs(graph, mesh, overflow, MESH_FRAME)).toThrow(
      `${ID} status.overflow must be 0`
    );
    expect(() =>
      getGPUIndexedMeshVoxelizationInputs(
        graph,
        mesh,
        {...TETRAHEDRON_STATUS, complete: 0},
        MESH_FRAME,
        VOXEL_OPTIONS
      )
    ).toThrow(`${ID} status.complete must be 1`);
    expect(() =>
      getGPUIndexedMeshDifferentialInputs(graph, mesh, TETRAHEDRON_STATUS, {
        ...MESH_FRAME,
        origin: [0, 0, 1]
      })
    ).toThrow(`${ID} frame.origin must match expectedFrame.origin`);
    expect(() =>
      getGPUIndexedMeshVoxelizationInputs(graph, mesh, TETRAHEDRON_STATUS, MESH_FRAME, undefined!)
    ).toThrow(`${ID} options must specify mode and candidateCapacity`);
  });
});

it('keeps an empty mesh indexed and exposes only companions supplied by its producer', () => {
  withPort((graph, port) => {
    const mesh = new GPUIndexedMesh(ID, {
      frame: port.frame,
      positions: port.positions,
      triangles: port.triangles,
      status: port.status
    });
    expect(Object.keys(mesh.descriptor.fields)).toEqual(['positions', 'triangles']);
    const live = mesh.getLiveViews(graph, EMPTY_MESH_STATUS);
    expect(live).not.toHaveProperty('normals');
    expect(live).not.toHaveProperty('vertexSourceRows');
    expect(live).not.toHaveProperty('triangleSourceRows');
    const {input} = getGPUIndexedMeshVoxelizationInputs(
      graph,
      mesh,
      EMPTY_MESH_STATUS,
      MESH_FRAME,
      VOXEL_OPTIONS
    );
    expect(input.positions.length).toBe(0);
    expect(input.indices).toMatchObject({length: 0, byteOffset: port.triangles.byteOffset});
    expect(() =>
      getGPUIndexedMeshVoxelizationInputs(
        graph,
        mesh,
        {...EMPTY_MESH_STATUS, complete: 0},
        MESH_FRAME,
        VOXEL_OPTIONS
      )
    ).toThrow(`${ID} status.complete must be 1`);
    expect(() =>
      getGPUIndexedMeshDifferentialInputs(graph, mesh, EMPTY_MESH_STATUS, MESH_FRAME)
    ).toThrow(`${ID} status.count must be an integer in [1, 131072]`);
  });
});

it('requires a Cartesian frame and one linear scale even when the expected frame matches', () => {
  withPort((graph, port) => {
    const invalidFrames: [GPURepresentationFrame, string][] = [
      [
        {...MESH_FRAME, units: ['meters', 'meters', 'centimeters']},
        'frame.units must share one linear scale'
      ],
      [
        {...MESH_FRAME, units: ['degrees', 'degrees', 'degrees']},
        'frame.units must share one linear scale'
      ],
      [
        {...MESH_FRAME, axes: ['longitude', 'latitude', 'height']},
        'frame.axes must describe Cartesian coordinates'
      ],
      [
        {...MESH_FRAME, coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::4326'}},
        'frame.coordinateReferenceSystem must identify Cartesian coordinates'
      ],
      [
        {
          ...MESH_FRAME,
          coordinateReferenceSystem: {wellKnownText: 'GEOGCRS["Geographic",CS[ellipsoidal,2]]'}
        },
        'frame.coordinateReferenceSystem must identify Cartesian coordinates'
      ],
      [
        {...MESH_FRAME, coordinateReferenceSystem: {projectionJson: {type: 'GeographicCRS'}}},
        'frame.coordinateReferenceSystem must identify Cartesian coordinates'
      ],
      [
        {...MESH_FRAME, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        'frame.spatialContext does not support longitude-latitude coordinates'
      ]
    ];
    for (const [frame, message] of invalidFrames) {
      const mesh = new GPUIndexedMesh(ID, {...port, frame});
      expect(() =>
        getGPUIndexedMeshDifferentialInputs(graph, mesh, TETRAHEDRON_STATUS, frame)
      ).toThrow(`${ID} ${message}`);
      expect(() =>
        getGPUIndexedMeshVoxelizationInputs(graph, mesh, TETRAHEDRON_STATUS, frame, VOXEL_OPTIONS)
      ).toThrow(`${ID} ${message}`);
    }

    const linearFrames: GPURepresentationFrame[] = [
      {
        ...MESH_FRAME,
        units: ['m', 'metres', 'meters'],
        coordinateReferenceSystem: {authority: 'EPSG:3857'}
      },
      {
        ...MESH_FRAME,
        coordinateReferenceSystem: {wellKnownText: 'projcrs["Projected",cs[Cartesian,2]]'}
      },
      {...MESH_FRAME, units: ['native', 'native', 'native']},
      {...MESH_FRAME, units: ['sample-index', 'sample-index', 'sample-index']}
    ];
    for (const frame of linearFrames) {
      const mesh = new GPUIndexedMesh(ID, {...port, frame});
      expect(
        getGPUIndexedMeshDifferentialInputs(graph, mesh, TETRAHEDRON_STATUS, frame).positions.length
      ).toBe(4);
      expect(
        getGPUIndexedMeshVoxelizationInputs(graph, mesh, TETRAHEDRON_STATUS, frame, VOXEL_OPTIONS)
          .input.indices?.length
      ).toBe(4);
    }
  });
});

it('reconciles WKT and PROJJSON coordinate-axis units with the frame and consumer context', () => {
  withPort((graph, port) => {
    const engineeringWKT = (heightFactor: number) =>
      'ENGINEERINGCRS["Workshop",EDATUM["Local datum"],CS[Cartesian,3],' +
      'AXIS["X",east,LENGTHUNIT["metre",1]],AXIS["Y",north,LENGTHUNIT["metre",1]],' +
      `AXIS["Z",up,LENGTHUNIT["height unit",${heightFactor}]]]`;
    const engineeringJSON = (heightFactor: number) => ({
      type: 'EngineeringCRS',
      coordinate_system: {
        subtype: 'Cartesian',
        axis: [
          {name: 'X', direction: 'east', unit: 'metre'},
          {name: 'Y', direction: 'north', unit: 'metre'},
          {
            name: 'Z',
            direction: 'up',
            unit: {type: 'LinearUnit', name: 'height unit', conversion_factor: heightFactor}
          }
        ]
      }
    });
    const nativeFrame = {...MESH_FRAME, units: ['native', 'native', 'native']} as const;
    const centimeterFrame = {
      ...MESH_FRAME,
      units: ['centimeters', 'centimeters', 'centimeters']
    } as const;
    const meterContext = {coordinateSpace: 'planar', metric: 'native', units: 'meters'} as const;
    const uniformCentimeterWKT =
      'ENGCRS["Workshop",EDATUM["Local datum"],CS[Cartesian,3],LENGTHUNIT["centimetre",0.01]]';
    const scaleError = `${ID} frame.units must share one linear scale`;
    const cases: {frame: GPURepresentationFrame; error?: string}[] = [
      {frame: {...nativeFrame, coordinateReferenceSystem: {wellKnownText: engineeringWKT(1)}}},
      {frame: {...nativeFrame, coordinateReferenceSystem: {projectionJson: engineeringJSON(1)}}},
      {
        frame: {
          ...nativeFrame,
          coordinateReferenceSystem: {projectionJson: {id: {authority: 'EPSG', code: 3857}}}
        }
      },
      {
        frame: {...nativeFrame, coordinateReferenceSystem: {wellKnownText: engineeringWKT(0.01)}},
        error: scaleError
      },
      {
        frame: {...nativeFrame, coordinateReferenceSystem: {projectionJson: engineeringJSON(0.01)}},
        error: scaleError
      },
      {
        frame: {
          ...centimeterFrame,
          coordinateReferenceSystem: {projectionJson: engineeringJSON(1)}
        },
        error: scaleError
      },
      {
        frame: {
          ...nativeFrame,
          spatialContext: meterContext,
          coordinateReferenceSystem: {wellKnownText: uniformCentimeterWKT}
        },
        error: scaleError
      },
      {
        frame: {
          ...centimeterFrame,
          coordinateReferenceSystem: {wellKnownText: uniformCentimeterWKT}
        }
      },
      {
        frame: {...nativeFrame, coordinateReferenceSystem: {projectionJson: engineeringJSON(0)}},
        error: `${ID} frame.coordinateReferenceSystem.projectionJson axis units must have finite positive linear factors`
      }
    ];
    for (const {frame, error} of cases) {
      const mesh = new GPUIndexedMesh(ID, {...port, frame});
      const differential = () =>
        getGPUIndexedMeshDifferentialInputs(graph, mesh, TETRAHEDRON_STATUS, frame);
      const voxelization = () =>
        getGPUIndexedMeshVoxelizationInputs(graph, mesh, TETRAHEDRON_STATUS, frame, VOXEL_OPTIONS);
      if (error) {
        expect(differential).toThrow(error);
        expect(voxelization).toThrow(error);
      } else {
        expect(differential().triangles.length).toBe(4);
        expect(voxelization().input.indices?.length).toBe(4);
      }
    }
  });
});

it('accepts a projected and vertical compound with a common scale and rejects unequal components', () => {
  withPort((graph, port) => {
    // The angular unit defines the base CRS. The stored horizontal coordinates use metres.
    const horizontalWKT =
      'PROJCRS["Projected",BASEGEOGCRS["Base",ANGLEUNIT["degree",0.0174532925199433]],' +
      'CS[Cartesian,2],AXIS["Easting",east],AXIS["Northing",north],LENGTHUNIT["metre",1]]';
    const compoundWKT = (heightFactor: number) =>
      `COMPOUNDCRS["Projected with heights",${horizontalWKT},VERTCRS["Height",VDATUM["Datum"],` +
      `CS[vertical,1],AXIS["Height",up,LENGTHUNIT["height unit",${heightFactor}]]]]`;
    const legacyWKT =
      'COMPD_CS["Projected with heights",PROJCS["Projected",UNIT["metre",1]],' +
      'VERT_CS["Height",VERT_DATUM["Datum",2005],UNIT["metre",1],AXIS["Height",UP]]]';
    const compoundJSON = (heightFactor: number) => ({
      type: 'CompoundCRS',
      components: [
        {
          type: 'ProjectedCRS',
          base_crs: {type: 'GeographicCRS', coordinate_system: {subtype: 'ellipsoidal'}},
          coordinate_system: {subtype: 'Cartesian', axis: [{unit: 'metre'}, {unit: 'metre'}]}
        },
        {
          type: 'VerticalCRS',
          coordinate_system: {
            subtype: 'vertical',
            axis: [
              {unit: {type: 'LinearUnit', name: 'height unit', conversion_factor: heightFactor}}
            ]
          }
        }
      ]
    });
    const nativeFrame = {
      ...MESH_FRAME,
      axes: ['easting', 'northing', 'height'],
      units: ['native', 'native', 'native']
    } as const;
    const cases: [GPURepresentationFrame['coordinateReferenceSystem'], boolean][] = [
      [{wellKnownText: compoundWKT(1)}, true],
      [{wellKnownText: legacyWKT}, true],
      [{projectionJson: compoundJSON(1)}, true],
      [{wellKnownText: compoundWKT(0.01)}, false],
      [{projectionJson: compoundJSON(0.01)}, false]
    ];
    for (const [coordinateReferenceSystem, accepted] of cases) {
      const frame = {...nativeFrame, coordinateReferenceSystem};
      const mesh = new GPUIndexedMesh(ID, {...port, frame});
      const differential = () =>
        getGPUIndexedMeshDifferentialInputs(graph, mesh, TETRAHEDRON_STATUS, frame);
      const voxelization = () =>
        getGPUIndexedMeshVoxelizationInputs(graph, mesh, TETRAHEDRON_STATUS, frame, VOXEL_OPTIONS);
      if (accepted) {
        expect(differential().positions.length).toBe(4);
        expect(voxelization().input.positions.length).toBe(4);
      } else {
        expect(differential).toThrow(`${ID} frame.units must share one linear scale`);
        expect(voxelization).toThrow(`${ID} frame.units must share one linear scale`);
      }
    }
  });
});

it('checks the differential vertex and triangle limits before callers size outputs', () => {
  withPort((graph, port) => {
    const mesh = new GPUIndexedMesh(ID, {
      frame: MESH_FRAME,
      positions: createTransientView(graph, 'large-positions', 'float32x3', 65_536),
      triangles: createTransientView(graph, 'large-triangles', 'uint32x3', 131_073),
      status: port.status
    });
    for (const [vertexCount, count, message] of [
      [1, 1, 'status.vertexCount must be an integer in [3, 65535]'],
      [2, 1, 'status.vertexCount must be an integer in [3, 65535]'],
      [65_536, 1, 'status.vertexCount must be an integer in [3, 65535]'],
      [4, 131_073, 'status.count must be an integer in [1, 131072]']
    ] as const) {
      const status = {
        vertexCount,
        requiredVertexCount: vertexCount,
        count,
        requiredCount: count,
        overflow: 0,
        complete: 1
      };
      expect(() => getGPUIndexedMeshDifferentialInputs(graph, mesh, status, MESH_FRAME)).toThrow(
        `${ID} ${message}`
      );
    }
    const boundary = {
      vertexCount: 65_535,
      requiredVertexCount: 65_535,
      count: 131_072,
      requiredCount: 131_072,
      overflow: 0,
      complete: 1
    };
    const inputs = getGPUIndexedMeshDifferentialInputs(graph, mesh, boundary, MESH_FRAME);
    expect(inputs.positions.length).toBe(65_535);
    expect(inputs.triangles.length).toBe(131_072);
  });
});
