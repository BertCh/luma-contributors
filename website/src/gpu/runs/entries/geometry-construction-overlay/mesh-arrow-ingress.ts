// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGLTFToMeshArrow} from '@loaders.gl/scene/gltf/mesh-arrow';
import {
  MeshArrowIngress,
  exportGPUIndexedMeshToOBJ
} from '@luma-contributors/analysis/geospatial-analysis';
import {GPUMeshNormals} from '@luma.gl/graph/gpu-geometry';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './mesh-arrow-ingress.parameters';

const FRAME = {
  id: 'oblique-quad',
  axes: ['x', 'y', 'z'],
  units: ['metre', 'metre', 'metre']
} as const;
const LOCAL_POSITIONS = [-1, -0.5, 0, 1, -0.5, 2, 1, 0.5, 3, -1, 0.5, 1];
const LOCAL_INDICES = [2, 3, 0, 2, 0, 1];
const DIAGONAL_NORMAL = 1 / Math.sqrt(3);
const LOCAL_NORMALS = [
  -1,
  0,
  0,
  0,
  -1,
  0,
  0,
  0,
  1,
  -DIAGONAL_NORMAL,
  -DIAGONAL_NORMAL,
  DIAGONAL_NORMAL
];

// The headless fixture's indexed oblique quad, centred locally and placed twice in the display.
function createIngress(): MeshArrowIngress {
  const arrayBuffer = new ArrayBuffer(108);
  const data = new DataView(arrayBuffer);
  LOCAL_POSITIONS.forEach((value, index) => data.setFloat32(index * 4, value, true));
  LOCAL_NORMALS.forEach((value, index) => data.setFloat32(48 + index * 4, value, true));
  LOCAL_INDICES.forEach((value, index) => data.setUint16(96 + index * 2, value, true));
  return new MeshArrowIngress(
    convertGLTFToMeshArrow({
      buffers: [{arrayBuffer, byteOffset: 0, byteLength: arrayBuffer.byteLength}],
      json: {
        asset: {version: '2.0'},
        scene: 0,
        scenes: [{nodes: [0, 1]}],
        nodes: [
          {mesh: 0, matrix: [0, 1.5, 0, 0, -1.7, 0, 0, 0, 0, 0, 1, 0, 2.8, 6.4, 0, 1]},
          {mesh: 0, translation: [7.2, 5.6, 0], scale: [-1.3, 2.7, 1]}
        ],
        buffers: [{byteLength: arrayBuffer.byteLength}],
        bufferViews: [
          {buffer: 0, byteOffset: 0, byteLength: 48},
          {buffer: 0, byteOffset: 48, byteLength: 48},
          {buffer: 0, byteOffset: 96, byteLength: 12}
        ],
        accessors: [
          {
            bufferView: 0,
            componentType: 5126,
            count: 4,
            type: 'VEC3',
            min: [-1, -0.5, 0],
            max: [1, 0.5, 3]
          },
          {bufferView: 1, componentType: 5126, count: 4, type: 'VEC3'},
          {bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR'}
        ],
        meshes: [{primitives: [{attributes: {POSITION: 0, NORMAL: 1}, indices: 2}]}]
      }
    })
  );
}

export default defineOperationRun({
  parameters,
  caption: 'One uploaded quad, two OBJ placements. Drag to move the reflected copy.',
  createInputs: ({world}) => ({ingress: createIngress(), width: world.width}),
  build(builder, {ingress, width}) {
    const {graph} = builder;
    const primitive = ingress.geometries[0];
    const positions = builder.allocate('positions', 'float32x3', primitive.vertexCount);
    const triangles = builder.allocate('triangles', 'uint32x3', primitive.count);
    const normals = builder.allocate('vertex-normals', 'float32x3', primitive.vertexCount);
    const status = builder.allocate('mesh-status', 'uint32', 6);
    const statusAt = (index: number) =>
      graph.createDataView(status.view.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: status.view.byteOffset + 4 * index
      });
    const buffers = new Map(
      [positions, triangles, normals, status].map(
        buffer => [buffer.view.buffer, buffer.buffer] as const
      )
    );
    const resolveBuffer = (handle: typeof positions.view.buffer) => buffers.get(handle);
    const meshes = ingress.upload(
      graph,
      [
        {
          frame: FRAME,
          positions: positions.view,
          triangles: triangles.view,
          normals: normals.view,
          status: {
            vertexCount: statusAt(0),
            requiredVertexCount: statusAt(1),
            count: statusAt(2),
            requiredCount: statusAt(3),
            overflow: statusAt(4),
            complete: statusAt(5)
          }
        }
      ],
      resolveBuffer
    );
    const faceNormals = builder.allocate('face-normals', 'float32x3', primitive.count);
    const indices = graph.createDataView(triangles.view.buffer, {
      format: 'uint32',
      length: primitive.count * 3,
      byteOffset: triangles.view.byteOffset
    });
    graph.add(new GPUMeshNormals({positions: positions.view, indices, normals: faceNormals.view}));
    const localXY = builder.upload(
      'local-xy',
      'float32x2',
      Float32Array.from(
        Array.from({length: primitive.vertexCount}, (_, vertex) => [
          ((5 + LOCAL_POSITIONS[vertex * 3]) * width) / 10,
          (2.2 + LOCAL_POSITIONS[vertex * 3 + 1]) / 10
        ]).flat()
      )
    );
    const localIndices = builder.upload(
      'local-indices',
      'uint32x3',
      Uint32Array.from(LOCAL_INDICES)
    );
    // Sliders change the export matrix in afterRun. The primitive stays resident across changes.
    return {
      outputs: {graph, meshes, resolveBuffer, faceNormals, localXY, localIndices},
      update: () => {}
    };
  },
  async afterRun({inputs: {ingress, width}, outputs, values, read, upload}) {
    const normalBytes = await read(outputs.faceNormals);
    const normals = new DataView(
      normalBytes.buffer,
      normalBytes.byteOffset,
      normalBytes.byteLength
    );
    return Promise.all(
      ingress.placements.map(async (placement, index) => {
        const worldMatrix = [...placement.worldMatrix];
        if (index === 1) {
          worldMatrix[12] = values['worldMatrix[12]'];
          worldMatrix[13] = values['worldMatrix[13]'];
        }
        const bytes = await exportGPUIndexedMeshToOBJ(
          outputs.graph,
          outputs.meshes[placement.geometryIndex],
          {
            resolveBuffer: outputs.resolveBuffer,
            worldMatrix
          }
        );
        const lines = new TextDecoder().decode(bytes).split('\n');
        const vertices = lines
          .filter(line => line.startsWith('v '))
          .map(line => {
            const [x, y] = line.slice(2).trim().split(/\s+/).map(Number);
            return [(x * width) / 10, y / 10];
          });
        const faces = lines
          .filter(line => line.startsWith('f '))
          .map(line =>
            line
              .slice(2)
              .trim()
              .split(/\s+/)
              .map(field => Number(field.split('/')[0]) - 1)
          );
        const winding = faces.map(([first, second, third], face) => {
          const [firstX, firstY] = vertices[first];
          const [secondX, secondY] = vertices[second];
          const [thirdX, thirdY] = vertices[third];
          const signedArea =
            (secondX - firstX) * (thirdY - firstY) - (secondY - firstY) * (thirdX - firstX);
          return signedArea * normals.getFloat32(face * 12 + 8, true) > 0 ? index * 2 + face : 4;
        });
        return {
          positions: upload(`obj-xy-${index}`, 'float32x2', Float32Array.from(vertices.flat())),
          indices: upload(`obj-indices-${index}`, 'uint32', Uint32Array.from(faces.flat())),
          owners: upload(
            `obj-face-rows-${index}`,
            'uint32',
            Uint32Array.from(faces, (_, face) => face)
          ),
          values: upload(`obj-winding-${index}`, 'uint32', Uint32Array.from(winding)),
          triangleCount: faces.length
        };
      })
    );
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'move reflected copy',
    x: 'worldMatrix[12]',
    y: 'worldMatrix[13]',
    decorate(values, _pointer, {world}) {
      const x = values['worldMatrix[12]'];
      const y = values['worldMatrix[13]'];
      return {
        glyphs: [{shape: 'crosshair', at: [(x * world.width) / 10, y / 10]}],
        readout: `OBJ translation ${x.toFixed(1)}, ${y.toFixed(1)} m`
      };
    }
  }),
  draw: ({outputs, extra}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.localXY,
      triangles: outputs.localIndices,
      count: 2
    },
    ...(extra ?? []).map(placement => ({
      layer: 'polygons' as const,
      ...placement,
      ramp: 'categorical' as const
    }))
  ]
});
