// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getPointCloudKernelDeclarations} from '../operations/pointcloud-kernel-nodes';
import {
  CLOTH_CLASSIFY_BODY,
  CLOTH_CONTROL_WGSL,
  CLOTH_INITIALIZE_WGSL,
  CLOTH_MISSING,
  CLOTH_RELAX_BODY,
  CLOTH_RELAX_WGSL,
  CLOTH_SCATTER_WGSL,
  CLOTH_STATUS_BODY,
  getClothAcceptBody,
  getClothInitializeControlBody,
  getClothScatterBody,
  getClothSurfaceBody
} from './cloth-ground-kernels';
import {POINT_CLOUD_CLOTH_GROUND_OPERATION} from './cloth-ground-parameters';
import type {GPUPointCloudClothGroundProps} from './gpu-pointcloud-cloth-ground';

/** Fixed nodes including the scatter and classification, without the extent reduction. */
export const CLOTH_FIXED_NODE_COUNT = 9;
/** Relax and accept, without the convergence reduction. */
export const CLOTH_NODES_PER_ROUND = 2;
const DECISION_WORKGROUP_SIZE = 2;

export function getPointCloudClothGroundNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  identifier: string,
  props: GPUPointCloudClothGroundProps & {maximumIterations: number},
  reductionShapes: readonly (readonly [number, number?])[]
): GPUCommandNode<Parameters>[] {
  const {grid, gridParameters, positions, parameters, mask, output, maximumIterations} = props;
  const pointCount = positions.length;
  const cellCount = grid.width * grid.height;
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${identifier}-${name}`, format, length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const operation = POINT_CLOUD_CLOTH_GROUND_OPERATION;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${identifier}-${name}`, operation, ...kernel}));
  };

  const pointCells = pointCount > 0 ? scratch('point-cells', 'uint32', pointCount) : undefined;
  const localSurface = pointCells ? scratch('local-surface', 'float32', cellCount) : undefined;
  const minima = scratch('minima', 'uint32', cellCount);
  const occupied = scratch('occupied', 'uint32', cellCount);
  const extent = scratch('extent', 'uint32', 2);
  const control = scratch('control', 'uint32', 4);
  const firstCloth = scratch('first-cloth', 'float32', cellCount);
  const secondCloth =
    maximumIterations > 0 ? scratch('second-cloth', 'float32', cellCount) : undefined;
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${identifier}-dispatch`,
    operation,
    shapes: [[cellCount], ...reductionShapes]
  });

  nodes.push(
    createFillNode(graph, {
      id: `${identifier}-clear-minima`,
      operation,
      view: minima,
      type: 'u32',
      value: CLOTH_MISSING
    })
  );
  if (pointCells) {
    append('scatter', {
      invocationCount: pointCount,
      bindings: [
        read('positions', positions),
        read('gridParameters', gridParameters),
        ...(mask ? [read('mask', mask)] : []),
        write('pointCells', pointCells),
        getWGSLKernelBinding('minima', minima, 'atomic')
      ],
      declarations:
        CLOTH_SCATTER_WGSL +
        getPointCloudKernelDeclarations({
          inputs: {positions, gridParameters, ...(mask ? {mask} : {})},
          outputs: {}
        }),
      body: getClothScatterBody(grid, Boolean(mask))
    });
  }
  append('occupied', {
    invocationCount: cellCount,
    bindings: [read('minima', minima), write('occupied', occupied)],
    body: `occupied[occupiedOffset + index] = u32(minima[minimaOffset + index] != ${CLOTH_MISSING});`
  });
  // An empty masked uint32 extent is two zero words. Neither is a legal occupied elevation key.
  nodes.push(
    ...new GPUReduction({
      id: `${identifier}-reduce-extent`,
      input: minima,
      mask: occupied,
      output: extent,
      operation: 'extent'
    }).getCommandNodes(graph)
  );
  append('initialize-control', {
    invocationCount: 1,
    bindings: [
      read('extent', extent),
      read('settings', parameters),
      read('gridParameters', gridParameters),
      write('control', control),
      dispatch.binding
    ],
    declarations: CLOTH_INITIALIZE_WGSL,
    body: getClothInitializeControlBody(dispatch.armWGSL, dispatch.disarmWGSL)
  });
  nodes.push(
    createFillNode(graph, {
      id: `${identifier}-initialize-cloth`,
      operation,
      view: firstCloth,
      type: 'f32',
      value: '0.0'
    })
  );

  if (secondCloth) {
    const changed = scratch('changed', 'uint32', cellCount);
    const anyChanged = scratch('any-changed', 'uint32', 1);
    const cellGate = dispatch.getGate(0);
    // Each sweep arms only its own decision. Decisions can therefore disarm the sweep and
    // reduction dispatch without writing the buffer used as their own indirect argument.
    const decisions = createWGSLDispatchGate(graph, {
      id: `${identifier}-decisions`,
      operation,
      shapes: Array.from({length: maximumIterations}, () => [1, DECISION_WORKGROUP_SIZE] as const)
    });
    nodes.push(
      createFillNode(graph, {
        id: `${identifier}-clear-decisions`,
        operation,
        view: decisions.view,
        type: 'u32',
        value: '0u'
      })
    );
    for (let round = 0; round < maximumIterations; round++) {
      const prefix = `round-${round}`;
      const previousCloth = round % 2 === 0 ? firstCloth : secondCloth;
      const nextCloth = round % 2 === 0 ? secondCloth : firstCloth;
      append(`${prefix}-relax`, {
        invocationCount: cellCount,
        bindings: [
          read('previousCloth', previousCloth),
          read('minima', minima),
          read('extent', extent),
          read('settings', parameters),
          write('nextCloth', nextCloth),
          write('changed', changed),
          write('decisionDispatch', decisions.view)
        ],
        declarations: CLOTH_RELAX_WGSL,
        constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height, DECISION_SLOT: round},
        body: CLOTH_RELAX_BODY,
        ...cellGate
      });
      const reductions = new GPUReduction({
        id: `${identifier}-${prefix}-reduce-change`,
        input: changed,
        output: anyChanged,
        operation: 'max'
      }).getCommandNodes(graph);
      validateRequirement(
        identifier,
        reductions.length === reductionShapes.length,
        'GPUReduction dispatches must match the documented 256-row hierarchy and finalizer'
      );
      for (const [level, node] of reductions.entries()) {
        validateRequirement(
          identifier,
          node.type === 'compute',
          'GPUReduction nodes must be compute'
        );
        const reductionGate = dispatch.getGate(level + 1);
        nodes.push({
          ...node,
          condition: reductionGate.condition,
          resources: [...(node.resources ?? []), ...reductionGate.extraResources]
        });
      }
      append(`${prefix}-accept`, {
        invocationCount: 1,
        workgroupSize: DECISION_WORKGROUP_SIZE,
        bindings: [read('anyChanged', anyChanged), write('control', control), dispatch.binding],
        declarations: CLOTH_CONTROL_WGSL,
        body: getClothAcceptBody(dispatch.disarmWGSL),
        ...decisions.getGate(round)
      });
    }
  }

  append('publish-surface', {
    invocationCount: cellCount,
    bindings: [
      read('control', control),
      read('firstCloth', firstCloth),
      ...(secondCloth ? [read('secondCloth', secondCloth)] : []),
      ...(localSurface ? [write('localSurface', localSurface)] : []),
      write('groundSurface', output.groundSurface)
    ],
    declarations: CLOTH_CONTROL_WGSL,
    body: getClothSurfaceBody(Boolean(secondCloth), Boolean(localSurface))
  });
  if (pointCells && localSurface) {
    append('classify', {
      invocationCount: pointCount,
      bindings: [
        read('control', control),
        read('pointCells', pointCells),
        read('positions', positions),
        read('settings', parameters),
        read('localSurface', localSurface),
        write('groundMask', output.groundMask),
        write('validity', output.validity)
      ],
      declarations: CLOTH_CONTROL_WGSL,
      body: CLOTH_CLASSIFY_BODY
    });
  }
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      ...Object.entries(output.status).map(([name, view]) => write(name, view))
    ],
    declarations: CLOTH_CONTROL_WGSL,
    body: CLOTH_STATUS_BODY
  });
  return nodes;
}
