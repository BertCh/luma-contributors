// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPULabelSurfaceNetsOutput, GPULabelSurfaceNetsStatus} from './gpu-label-surface-nets';
import {
  getLabelSurfaceNetsSamplesWGSL,
  LABEL_SURFACE_NETS_ACCEPT_SMOOTHING_BODY,
  LABEL_SURFACE_NETS_CHECK_WINDING_WGSL,
  LABEL_SURFACE_NETS_CLASSIFY_BODY,
  LABEL_SURFACE_NETS_GRID_WGSL,
  LABEL_SURFACE_NETS_LOAD_POSITION_WGSL,
  LABEL_SURFACE_NETS_PROPOSE_SMOOTHING_BODY,
  LABEL_SURFACE_NETS_QUAD_COUNT_BODY,
  LABEL_SURFACE_NETS_QUADS_WGSL,
  LABEL_SURFACE_NETS_TRIANGLES_BODY,
  LABEL_SURFACE_NETS_WRITE_TRIANGLE_WGSL
} from './label-surface-nets-kernels';

const OPERATION = 'GPULabelSurfaceNets';
// The published packed GPUReduction hierarchy processes 256 input rows per workgroup per level.
const REDUCTION_WORKGROUP_SIZE = 256;

type LabelSurfaceNetsNodeProps = {
  id: string;
  dimensions: readonly [number, number, number];
  cellCount: number;
  labels: GraphDataView<'uint32'>;
  validity?: GraphDataView<'uint32'>;
  maximumIterations: number;
  output: GPULabelSurfaceNetsOutput;
};

/** The dispatch shapes of the published packed reduction and its scalar finalizer. @internal */
export function getLabelSurfaceNetsReductionShapes(rowCount: number) {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([rowCount, REDUCTION_WORKGROUP_SIZE]);
    rowCount = Math.ceil(rowCount / REDUCTION_WORKGROUP_SIZE);
  } while (rowCount > 1);
  shapes.push([1]);
  return shapes;
}

/** Declares cell classification, scans, optional smoothing and bounded mesh publication. @internal */
export function getLabelSurfaceNetsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: LabelSurfaceNetsNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, dimensions, cellCount, labels, validity, maximumIterations, output} = props;
  const {status} = output;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...kernel}));
  const cellWords = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', cellCount);
  const [columns, rows] = dimensions;
  const gridConstants = {LABEL_COLUMNS: columns, LABEL_ROWS: rows};
  const labelBinding = getWGSLKernelBinding('labels', labels);
  // Counting and emission visit only the cells and quads admitted by classification.
  const rawLabelLookup = getLabelSurfaceNetsSamplesWGSL();
  const vertexFlags = cellWords('vertex-flags');
  const vertexPrefix = cellWords('vertex-prefix');
  const triangleCounts = cellWords('triangle-counts');
  const trianglePrefix = cellWords('triangle-prefix');
  const quadAxes = cellWords('quad-axes');
  const stencils = cellWords('stencils');
  const initialPositions = createTransientView(
    graph,
    `${id}-initial-positions`,
    'float32x3',
    cellCount
  );

  append('classify', {
    invocationCount: cellCount,
    bindings: [
      labelBinding,
      ...(validity ? [getWGSLKernelBinding('validity', validity)] : []),
      getWGSLKernelBinding('vertexFlags', vertexFlags, 'read_write'),
      getWGSLKernelBinding('stencils', stencils, 'read_write'),
      getWGSLKernelBinding('positionState', initialPositions, 'read_write')
    ],
    constants: gridConstants,
    declarations: LABEL_SURFACE_NETS_GRID_WGSL + getLabelSurfaceNetsSamplesWGSL(Boolean(validity)),
    body: LABEL_SURFACE_NETS_CLASSIFY_BODY
  });
  append('count-quads', {
    invocationCount: cellCount,
    bindings: [
      labelBinding,
      getWGSLKernelBinding('vertexFlags', vertexFlags),
      getWGSLKernelBinding('quadAxes', quadAxes, 'read_write'),
      getWGSLKernelBinding('triangleCounts', triangleCounts, 'read_write')
    ],
    constants: gridConstants,
    declarations: LABEL_SURFACE_NETS_GRID_WGSL + rawLabelLookup + LABEL_SURFACE_NETS_QUADS_WGSL,
    body: LABEL_SURFACE_NETS_QUAD_COUNT_BODY
  });
  nodes.push(
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexFlags,
      output: vertexPrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-triangles`,
      input: triangleCounts,
      output: trianglePrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  );

  let finalPositions = initialPositions;
  let smoothingState: GraphDataView<'uint32'> | undefined;
  if (maximumIterations > 0) {
    const smoothing = getLabelSurfaceNetsSmoothingNodes(
      graph,
      props,
      initialPositions,
      stencils,
      vertexPrefix,
      quadAxes
    );
    nodes.push(...smoothing.nodes);
    finalPositions = smoothing.positions;
    smoothingState = smoothing.control;
  }
  const vertexCapacity = output.positions.length;
  const triangleCapacity = output.triangles.length;
  if (vertexCapacity > 0) {
    append('emit-vertices', {
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('vertexFlags', vertexFlags),
        getWGSLKernelBinding('vertexPrefix', vertexPrefix),
        getWGSLKernelBinding('positionState', finalPositions),
        getWGSLKernelBinding('positions', output.positions, 'read_write')
      ],
      constants: {VERTEX_CAPACITY: vertexCapacity},
      declarations: `override VERTEX_CAPACITY: u32;
${LABEL_SURFACE_NETS_LOAD_POSITION_WGSL}`,
      body: /* wgsl */ `
if (vertexFlags[vertexFlagsOffset + index] == 0u) { return; }
let row = vertexPrefix[vertexPrefixOffset + index] - 1u;
if (row >= VERTEX_CAPACITY) { return; }
let position = loadLabelPosition(index);
let word = positionsOffset + 3u * row;
positions[word] = position.x;
positions[word + 1u] = position.y;
positions[word + 2u] = position.z;
`
    });
  }
  if (vertexCapacity > 0 && triangleCapacity > 0) {
    append('emit-triangles', {
      invocationCount: cellCount,
      bindings: [
        labelBinding,
        getWGSLKernelBinding('quadAxes', quadAxes),
        getWGSLKernelBinding('vertexPrefix', vertexPrefix),
        getWGSLKernelBinding('trianglePrefix', trianglePrefix),
        getWGSLKernelBinding('triangles', output.triangles, 'read_write'),
        getWGSLKernelBinding('labelPairs', output.labelPairs, 'read_write'),
        getWGSLKernelBinding('sourceCellRows', output.sourceCellRows, 'read_write')
      ],
      constants: {
        ...gridConstants,
        VERTEX_CAPACITY: vertexCapacity,
        TRIANGLE_CAPACITY: triangleCapacity
      },
      declarations:
        LABEL_SURFACE_NETS_GRID_WGSL +
        rawLabelLookup +
        LABEL_SURFACE_NETS_QUADS_WGSL +
        LABEL_SURFACE_NETS_WRITE_TRIANGLE_WGSL,
      body: LABEL_SURFACE_NETS_TRIANGLES_BODY
    });
  }

  append('vertex-status', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('vertexPrefix', vertexPrefix),
      getWGSLKernelBinding('vertexCount', status.vertexCount, 'read_write'),
      getWGSLKernelBinding('requiredVertexCount', status.requiredVertexCount, 'read_write')
    ],
    constants: {CELL_COUNT: cellCount, VERTEX_CAPACITY: vertexCapacity},
    declarations: 'override CELL_COUNT: u32;\noverride VERTEX_CAPACITY: u32;',
    body: /* wgsl */ `
let total = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u];
requiredVertexCount[requiredVertexCountOffset] = total;
vertexCount[vertexCountOffset] = min(total, VERTEX_CAPACITY);
`
  });
  append('triangle-status', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('vertexPrefix', vertexPrefix),
      getWGSLKernelBinding('trianglePrefix', trianglePrefix),
      getWGSLKernelBinding('count', status.count, 'read_write'),
      getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
      getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    constants: {
      CELL_COUNT: cellCount,
      VERTEX_CAPACITY: vertexCapacity,
      TRIANGLE_CAPACITY: triangleCapacity
    },
    declarations: /* wgsl */ `
override CELL_COUNT: u32;
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;
${getBinarySearchWGSL('vertexPrefix')}
`,
    body: /* wgsl */ `
let total = trianglePrefix[trianglePrefixOffset + CELL_COUNT - 1u];
let vertexOverflow = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u] > VERTEX_CAPACITY;
var addressable = total;
if (vertexOverflow) {
  // A quad's owner is its highest-numbered vertex. The first missing vertex and every
  // later vertex own only unaddressable quads, so only the preceding prefix is live.
  let cutoff = upperBoundVertexPrefix(0u, CELL_COUNT, VERTEX_CAPACITY);
  addressable = 0u;
  if (cutoff > 0u) { addressable = trianglePrefix[trianglePrefixOffset + cutoff - 1u]; }
}
let kept = min(addressable, TRIANGLE_CAPACITY);
let drops = vertexOverflow || kept < total;
count[countOffset] = kept;
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = select(0u, 1u, drops);
complete[completeOffset] = select(0u, 1u, !drops);
`
  });
  nodes.push(createLabelSurfaceNetsSmoothingStatusNode(graph, id, status, smoothingState));
  return nodes;
}

function getLabelSurfaceNetsSmoothingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, cellCount, dimensions, maximumIterations}: LabelSurfaceNetsNodeProps,
  initialPositions: GraphDataView<'float32x3'>,
  stencils: GraphDataView<'uint32'>,
  vertexPrefix: GraphDataView<'uint32'>,
  quadAxes: GraphDataView<'uint32'>
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const [columns, rows, layers] = dimensions;
  const otherPositions = createTransientView(
    graph,
    `${id}-other-positions`,
    'float32x3',
    cellCount
  );
  const proposedPositions = createTransientView(
    graph,
    `${id}-proposed-positions`,
    'float32x3',
    cellCount
  );
  const changed = createTransientView(graph, `${id}-changed`, 'uint32', cellCount);
  const anyChanged = createTransientView(graph, `${id}-any-changed`, 'uint32', 1);
  const control = createTransientView(graph, `${id}-smoothing-control`, 'uint32', 2);
  const reductionShapes = getLabelSurfaceNetsReductionShapes(cellCount);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-smoothing-dispatch`,
    operation: OPERATION,
    shapes: [[cellCount], ...reductionShapes]
  });
  const controlBinding = getWGSLKernelBinding('control', control, 'read_write');
  const gridConstants = {LABEL_COLUMNS: columns, LABEL_ROWS: rows, LABEL_LAYERS: layers};
  const positionDeclarations =
    LABEL_SURFACE_NETS_GRID_WGSL +
    LABEL_SURFACE_NETS_LOAD_POSITION_WGSL +
    'override LABEL_LAYERS: u32;\n';

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-smoothing`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [getWGSLKernelBinding('vertexPrefix', vertexPrefix), controlBinding, gate.binding],
      constants: {CELL_COUNT: cellCount},
      declarations: 'override CELL_COUNT: u32;',
      body: /* wgsl */ `
let empty = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u] == 0u;
control[controlOffset] = 0u;
control[controlOffset + 1u] = select(0u, 1u, empty);
${gate.armWGSL}
if (empty) { ${gate.disarmWGSL} }
`
    })
  );

  let current = initialPositions;
  let next = otherPositions;
  for (let sweep = 0; sweep < maximumIterations; sweep++) {
    const prefix = `${id}-smooth-${sweep}`;
    const positionBindings = [
      getWGSLKernelBinding('stencils', stencils),
      getWGSLKernelBinding('positionState', current)
    ];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-propose`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          ...positionBindings,
          getWGSLKernelBinding('proposedPositions', proposedPositions, 'read_write')
        ],
        constants: gridConstants,
        declarations: positionDeclarations,
        body: LABEL_SURFACE_NETS_PROPOSE_SMOOTHING_BODY,
        ...gate.getGate(0)
      }),
      createWGSLKernelNode(graph, {
        id: prefix,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          ...positionBindings,
          getWGSLKernelBinding('quadAxes', quadAxes),
          getWGSLKernelBinding('proposedPositions', proposedPositions),
          getWGSLKernelBinding('nextPositions', next, 'read_write'),
          getWGSLKernelBinding('changed', changed, 'read_write')
        ],
        constants: gridConstants,
        declarations:
          positionDeclarations +
          LABEL_SURFACE_NETS_QUADS_WGSL +
          LABEL_SURFACE_NETS_CHECK_WINDING_WGSL,
        body: LABEL_SURFACE_NETS_ACCEPT_SMOOTHING_BODY,
        ...gate.getGate(0)
      })
    );
    const reductions = new GPUReduction({
      id: `${prefix}-check-change`,
      input: changed,
      output: anyChanged,
      operation: 'max'
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      reductions.length === reductionShapes.length,
      'GPUReduction must match its documented 256-row hierarchy and scalar finalizer'
    );
    for (const [level, node] of reductions.entries()) {
      validateRequirement(id, node.type === 'compute', 'GPUReduction must declare compute nodes');
      const {condition, extraResources} = gate.getGate(level + 1);
      nodes.push({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
    }

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-update-dispatch`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [controlBinding, getWGSLKernelBinding('anyChanged', anyChanged), gate.binding],
        body: /* wgsl */ `
if (control[controlOffset + 1u] != 0u) { return; }
control[controlOffset] += 1u;
if (anyChanged[anyChangedOffset] == 0u) {
  control[controlOffset + 1u] = 1u;
  ${gate.disarmWGSL}
}
`
      })
    );
    [current, next] = [next, current];
  }
  // Both ping-pong buffers hold the same active positions when a sweep reports no change.
  // On an empty run the vertex emitter has no live rows and never reads either buffer.
  return {nodes, positions: current, control};
}

function createLabelSurfaceNetsSmoothingStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  status: GPULabelSurfaceNetsStatus,
  control?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-smoothing-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(control ? [getWGSLKernelBinding('control', control)] : []),
      getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
      getWGSLKernelBinding('converged', status.converged, 'read_write'),
      getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write')
    ],
    body: control
      ? /* wgsl */ `
let stopped = control[controlOffset + 1u];
iterationCount[iterationCountOffset] = control[controlOffset];
converged[convergedOffset] = stopped;
iterationLimitReached[iterationLimitReachedOffset] = 1u - stopped;
`
      : /* wgsl */ `
iterationCount[iterationCountOffset] = 0u;
converged[convergedOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = 0u;
`
  });
}
