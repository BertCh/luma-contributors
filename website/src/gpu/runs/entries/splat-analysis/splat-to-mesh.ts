// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatToMesh finds an occupancy crossing on the voxelized synthetic mountain. The orbit
// shows the extracted triangle edges, including interruptions caused by the sampling grid.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatToMeshParameterValues,
  getGPUSplatToVoxelGridParameterValues,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPUSplatToMesh,
  GPUSplatToVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  SPLAT_DEFAULT_ORBIT,
  type SplatOrbit,
  uploadSplatScene
} from './_lib/graph';
import {addMeshProjection, createMeshScene, getMeshGrid} from './_lib/splat-to-mesh-support';
import {parameters} from './splat-to-mesh.parameters';

// The lattice is fixed in cell counts. Scale camera distance with its physical footprint.
const ORBIT_DISTANCE_IN_CELLS = 66;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic occupancy mesh. Terrain splat normal σ increased from 1.3 m to 8 m.',
  createInputs({aspect, world}) {
    const orbit: SplatOrbit = {...SPLAT_DEFAULT_ORBIT};
    return {data: createMeshScene(aspect), image: getSplatImageSize(aspect), world, orbit};
  },
  build(builder, inputs, values) {
    const grid = getMeshGrid(values['cellSize']);
    const [columns, rows, layers] = grid.dimensions;
    // Classic marching cubes emits at most five triangles per extraction cell.
    const triangleCapacity = 5 * (columns - 1) * (rows - 1) * (layers - 1);
    const scene = uploadSplatScene(builder, inputs.data);
    const occupancy = builder.allocate('mesh-occupancy', 'float32', columns * rows * layers);
    const voxelParameters = builder.upload(
      'mesh-voxel-settings',
      'float32',
      getGPUSplatToVoxelGridParameterValues({}, grid)
    );
    const voxelStatus = allocateSplatStatus(builder, 'mesh-voxel', [
      'invalidCount',
      'candidateOverflow',
      'approximation',
      'unresolvedCount',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatToVoxelGrid({
        scene: scene.scene,
        grid,
        parameters: voxelParameters.view,
        output: {occupancy: occupancy.view, status: voxelStatus.views}
      })
    );

    const vertices = builder.allocate('mesh-vertices', 'float32x3', triangleCapacity * 3);
    const meshParameters = builder.upload(
      'mesh-settings',
      'float32',
      getGPUSplatToMeshParameterValues({isovalue: values['isovalue']}, grid)
    );
    const meshStatus = allocateSplatStatus(builder, 'mesh', [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'approximation',
      'unresolvedCount',
      'precisionCullCount',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatToMesh({
        grid,
        field: occupancy.view,
        fieldStatus: voxelStatus.views,
        parameters: meshParameters.view,
        output: {positions: vertices.view, status: meshStatus.views}
      })
    );

    const camera = builder.allocate('mesh-camera', 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
    const writeCamera = () =>
      camera.write(
        getGPUSplatCameraParameterValues(
          getSplatOrbitCamera(inputs.data, inputs.image, inputs.orbit)
        )
      );
    const projection = addMeshProjection(
      builder,
      vertices,
      meshStatus.buffers.count,
      camera,
      inputs.image,
      inputs.world
    );
    return {
      outputs: {
        projection,
        writeCamera,
        status: meshStatus.buffers,
        invalidCount: voxelStatus.buffers.invalidCount
      },
      update(current) {
        const currentGrid = getMeshGrid(current['cellSize']);
        voxelParameters.write(getGPUSplatToVoxelGridParameterValues({}, currentGrid));
        meshParameters.write(
          getGPUSplatToMeshParameterValues({isovalue: current['isovalue']}, currentGrid)
        );
        inputs.orbit.distance = current['cellSize'] * ORBIT_DISTANCE_IN_CELLS;
        writeCamera();
      }
    };
  },
  async afterRun({outputs, upload}) {
    // The layer schedules an instance per index triple. Size it to the written prefix.
    const bytes = await outputs.status.count.buffer.readAsync();
    const count = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
    return upload(
      'mesh-draw-indices',
      'uint32x3',
      Uint32Array.from({length: Math.max(1, count) * 3}, (_, vertex) => vertex)
    );
  },
  interaction: {
    kind: 'aim',
    hint: 'orbit the mesh',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const bearing = SPLAT_DEFAULT_ORBIT.bearing + (pointer.unitX - 0.5) * 150;
      const elevation = SPLAT_DEFAULT_ORBIT.elevation + (0.5 - pointer.unitY) * 24;
      if (bearing !== inputs.orbit.bearing || elevation !== inputs.orbit.elevation) {
        inputs.orbit.bearing = bearing;
        inputs.orbit.elevation = elevation;
        outputs.writeCamera();
        outputs.projection.project();
      }
      const count = peek(outputs.status.count)?.[0];
      const overflow = peek(outputs.status.overflow)?.[0];
      const candidateOverflow = peek(outputs.status.candidateOverflow)?.[0];
      const approximation = peek(outputs.status.approximation)?.[0];
      const unresolvedCount = peek(outputs.status.unresolvedCount)?.[0];
      const precisionCullCount = peek(outputs.status.precisionCullCount)?.[0];
      const complete = peek(outputs.status.complete)?.[0];
      const invalid = peek(outputs.invalidCount)?.[0];
      const triangles = count === undefined ? '…' : count.toLocaleString('en-US');
      const cameraReadout = `${bearing.toFixed(0)}° bearing · ${elevation.toFixed(0)}° up`;
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          cameraReadout +
          (overflow ? ' · triangle capacity exceeded' : '') +
          (candidateOverflow ? ' · field capacity loss' : '') +
          (precisionCullCount ? ` · ${precisionCullCount} projection precision culls` : '') +
          (approximation ? ' · approximate field' : '') +
          (unresolvedCount ? ` · ${unresolvedCount} unresolved field rows` : '') +
          (complete === 0 &&
          !overflow &&
          !candidateOverflow &&
          !unresolvedCount &&
          !precisionCullCount
            ? ' · incomplete extraction'
            : '') +
          (invalid ? ` · ${invalid} invalid` : '') +
          ` · ${triangles} triangles`
      };
    }
  },
  draw: ({outputs, extra, theme}) =>
    extra
      ? [
          {
            layer: 'triangles',
            positions: outputs.projection.positions,
            triangles: extra,
            count: outputs.status.count,
            radius: 0.55,
            color: [...theme.ink, 0.56]
          }
        ]
      : []
});
