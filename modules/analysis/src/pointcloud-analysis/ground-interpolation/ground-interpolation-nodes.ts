// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUDelaunayTessellation} from '../../analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {getSegmentBVHNodes} from '../../analysis-core/graph-support/segment-bvh';
import type {
  GPUPointCloudGeoid,
  GPUPointCloudGroundHeightProps
} from './gpu-pointcloud-ground-height';
import {
  FINITE_POINT_WGSL,
  getGroundGeoidWGSL,
  getGroundSearchWGSL,
  GROUND_HEIGHT_RANGE_WGSL,
  GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS,
  READ_GROUND_WGSL,
  READ_TRIANGLE_WGSL,
  READ_XYZ_WGSL,
  WRITE_BOUNDS_WGSL
} from './ground-interpolation-kernels';

const OPERATION = 'GPUPointCloudGroundHeight';

const STATUS = GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS;

type TessellationViews = {
  triangles: GraphDataView<'uint32x3'>;
  count: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
  groupConverged: GraphDataView<'uint32'>;
};

export function getPointCloudGroundHeightNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUPointCloudGroundHeightProps>,
  spatialContext: GPUSpatialContext,
  indexPlan: Readonly<{length: number; leafCapacity: number; maximumNodeVisits: number}>
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const {positions, groundPositions, mask, geoid} = props;
  const {length, leafCapacity, maximumNodeVisits} = indexPlan;
  const delaunay = props.method === 'delaunay';
  const read = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'f32') =>
    ({name, view, type, access: 'read'}) satisfies WGSLKernelBinding;
  const write = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'f32') =>
    ({name, view, type, access: 'read_write'}) satisfies WGSLKernelBinding;

  let tessellation: TessellationViews | undefined;
  let samples: GraphDataView<'uint32x2'> | undefined;
  if (length > 0) {
    const maskBindings = mask ? [read('groundMask', mask, 'u32')] : [];
    const excluded = `!finitePoint(ground)${mask ? ' || groundMask[groundMaskOffset + index] == 0u' : ''}`;
    if (delaunay) {
      const sites = createTransientView(graph, `${id}-sites`, 'float32x2', groundPositions.length);
      const siteGroups = createTransientView(
        graph,
        `${id}-site-groups`,
        'uint32',
        groundPositions.length
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-sites`,
          operation: OPERATION,
          variant: 'delaunay-sites',
          bindings: [
            read('groundPositions', groundPositions),
            ...maskBindings,
            write('sites', sites),
            write('siteGroups', siteGroups, 'u32')
          ],
          invocationCount: groundPositions.length,
          declarations: FINITE_POINT_WGSL + READ_GROUND_WGSL,
          body: `let ground = readGround(index);
  let eligible = !(${excluded});
  let location = select(vec2f(0.0), ground.xy, eligible);
  sites[sitesOffset + 2u * index] = location.x;
  sites[sitesOffset + 2u * index + 1u] = location.y;
  siteGroups[siteGroupsOffset + index] = select(0xffffffffu, 0u, eligible);`
        })
      );
      const scalar = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', 1);
      tessellation = {
        triangles: createTransientView(graph, `${id}-triangles`, 'uint32x3', length),
        count: scalar('triangle-count'),
        overflow: scalar('triangle-overflow'),
        groupConverged: scalar('triangle-group-converged')
      };
      nodes.push(
        ...new GPUDelaunayTessellation({
          id: `${id}-delaunay`,
          spatialContext,
          positions: sites,
          groups: {ids: siteGroups, count: 1},
          output: {
            triangles: tessellation.triangles,
            status: {
              count: tessellation.count,
              requiredCount: scalar('required-triangle-count'),
              overflow: tessellation.overflow
            },
            groups: {
              triangleCounts: scalar('group-triangle-count'),
              status: {converged: tessellation.groupConverged}
            }
          }
        }).getCommandNodes(graph)
      );
    }

    const minima = createTransientView(graph, `${id}-bounds-minima`, 'float32x2', length);
    const maxima = createTransientView(graph, `${id}-bounds-maxima`, 'float32x2', length);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-bounds`,
        operation: OPERATION,
        variant: tessellation ? 'triangle-bounds' : 'point-bounds',
        bindings: [
          read('groundPositions', groundPositions),
          ...(tessellation
            ? [
                read('triangles', tessellation.triangles, 'u32'),
                read('triangleCount', tessellation.count, 'u32'),
                read('triangleOverflow', tessellation.overflow, 'u32'),
                read('groupConverged', tessellation.groupConverged, 'u32')
              ]
            : maskBindings),
          write('minima', minima),
          write('maxima', maxima)
        ],
        invocationCount: length,
        declarations:
          FINITE_POINT_WGSL +
          READ_GROUND_WGSL +
          WRITE_BOUNDS_WGSL +
          (tessellation ? READ_TRIANGLE_WGSL : ''),
        body: tessellation
          ? `if (index >= triangleCount[triangleCountOffset] ||
      triangleOverflow[triangleOverflowOffset] != 0u ||
      groupConverged[groupConvergedOffset] != 1u) {
    skipBounds(index);
    return;
  }
  let triangle = readTriangle(index);
  let first = readGround(triangle.x).xy;
  let second = readGround(triangle.y).xy;
  let third = readGround(triangle.z).xy;
  writeBounds(index, min(first, min(second, third)), max(first, max(second, third)));`
          : `let ground = readGround(index);
  if (${excluded}) { skipBounds(index); return; }
  writeBounds(index, ground.xy, ground.xy);`
      })
    );
    const hierarchy = getSegmentBVHNodes(graph, {
      id,
      operation: OPERATION,
      minima,
      maxima,
      leafCapacity,
      spatialSort: true
    });
    const {bvh} = hierarchy;
    nodes.push(...hierarchy.nodes);

    samples = createTransientView(graph, `${id}-ground-samples`, 'uint32x2', positions.length);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-search`,
        operation: OPERATION,
        variant: props.method,
        bindings: [
          read('positions', positions),
          read('groundPositions', groundPositions),
          read('nodeMinima', bvh.nodeMinima),
          read('nodeMaxima', bvh.nodeMaxima),
          read('leafIds', bvh.leafIds, 'u32'),
          ...(tessellation ? [read('triangles', tessellation.triangles, 'u32')] : []),
          write('samples', samples, 'u32')
        ],
        invocationCount: positions.length,
        declarations: getGroundSearchWGSL(props.method, leafCapacity, maximumNodeVisits),
        body: `let point = readPosition(index);
  if (!finitePoint(point)) {
    writeSample(index, GroundSample(0.0, ${STATUS.invalidPoint}u));
    return;
  }
  writeSample(index, searchGround(point));`
      })
    );
  }

  const shifts = geoid && samples ? getGeoidSampleNode(graph, id, positions, geoid) : undefined;
  if (shifts) nodes.push(shifts.node);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: 'publish',
      bindings: [
        read('positions', positions),
        ...(samples ? [read('samples', samples, 'u32')] : []),
        ...(shifts ? [read('shifts', shifts.values, 'u32')] : []),
        ...(tessellation
          ? [
              read('triangleOverflow', tessellation.overflow, 'u32'),
              read('groupConverged', tessellation.groupConverged, 'u32')
            ]
          : []),
        write('heights', props.output.heights),
        write('validity', props.output.validity, 'u32'),
        write('pointStatus', props.output.pointStatus, 'u32')
      ],
      invocationCount: positions.length,
      declarations: `${FINITE_POINT_WGSL}
${READ_XYZ_WGSL}
${shifts ? GROUND_HEIGHT_RANGE_WGSL : ''}
fn publish(row: u32, height: f32, code: u32) {
  heights[heightsOffset + row] = height;
  validity[validityOffset + row] = u32(code == ${STATUS.valid}u);
  pointStatus[pointStatusOffset + row] = code;
}`,
      body: `let position = readPosition(index);
  if (!finitePoint(position)) { publish(index, 0.0, ${STATUS.invalidPoint}u); return; }
  ${
    tessellation
      ? `if (triangleOverflow[triangleOverflowOffset] != 0u ||
      groupConverged[groupConvergedOffset] != 1u) {
    publish(index, 0.0, ${STATUS.inputIncomplete}u); return;
  }`
      : ''
  }
  ${
    samples
      ? `let word = samplesOffset + 2u * index;
  let code = samples[word + 1u];
  if (code != ${STATUS.valid}u) { publish(index, 0.0, code); return; }
  var height = bitcast<f32>(samples[word]);
  ${
    shifts
      ? `let shiftWord = shiftsOffset + 2u * index;
  let shiftCode = shifts[shiftWord + 1u];
  if (shiftCode != ${STATUS.valid}u) { publish(index, 0.0, shiftCode); return; }
  let signedCorrection = ${geoid?.direction === 'ellipsoidal-to-orthometric' ? '-' : ''}bitcast<f32>(shifts[shiftWord]);
  if (!canAddGroundHeights(height, signedCorrection)) {
    publish(index, 0.0, ${STATUS.arithmeticLimitReached}u); return;
  }
  height += signedCorrection;`
      : ''
  }
  if (!isFiniteValue(height)) { publish(index, 0.0, ${STATUS.nonfinite}u); return; }
  publish(index, height, ${STATUS.valid}u);`
      : `publish(index, 0.0, ${STATUS.unsupportedTerrain}u);`
  }`
    })
  );
  return nodes;
}

function getGeoidSampleNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x3'>,
  geoid: GPUPointCloudGeoid
): {values: GraphDataView<'uint32x2'>; node: GPUCommandNode<Parameters>} {
  const {band, grid, parameters} = geoid;
  const values = createTransientView(
    graph,
    `${id}-geoid-undulations`,
    'uint32x2',
    positions.length
  );
  const bindings: WGSLKernelBinding[] = [
    {name: 'positions', view: geoid.positions ?? positions, type: 'f32', access: 'read'},
    {name: 'raster', view: band.storage.values, type: 'f32', access: 'read'},
    {name: 'params', view: parameters, type: 'f32', access: 'read'},
    {name: 'shifts', view: values, type: 'u32', access: 'read_write'}
  ];
  if (band.validity) {
    bindings.push({name: 'validity', view: band.validity, type: 'u32', access: 'read'});
  }
  const centerOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const rowStride = geoid.positions ? 2 : 3;
  const node = createWGSLKernelNode(graph, {
    id: `${id}-geoid`,
    operation: OPERATION,
    variant: 'geoid-bilinear',
    bindings,
    invocationCount: positions.length,
    declarations: getGroundGeoidWGSL(grid.width, grid.height, centerOffset, Boolean(band.validity)),
    body: `let word = positionsOffset + ${rowStride}u * index;
  let point = vec2f(positions[word], positions[word + 1u]);
  let result = sampleGeoid(point);
  let shiftWord = shiftsOffset + 2u * index;
  shifts[shiftWord] = bitcast<u32>(result.undulation);
  shifts[shiftWord + 1u] = result.code;`
  });
  return {values, node};
}
