// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUTileSeamReconciliationStatus,
  PlannedSeamTile
} from './gpu-tile-seam-reconciliation';
import type {SeamSegment} from './tile-seam-layout';
import {
  getSeamFlattenPassCount,
  GPU_TILE_SEAM_NO_LABEL,
  SEAM_SOLVER_WORKGROUP_SIZE,
  TILE_SEAM_CLASS_NODATA,
  TILE_SEAM_LABEL_NODATA
} from './tile-seam-parameters';

const NO_LABEL = `${GPU_TILE_SEAM_NO_LABEL}u`;

type SeamNodePlan = {
  id: string;
  operation: string;
  gridWidth: number;
  tiles: readonly PlannedSeamTile[];
  seams: readonly SeamSegment[];
  status: GPUTileSeamReconciliationStatus;
  maximumIterations: number;
  localRegionKey: 'label-and-class' | 'label';
  cellCount: number;
  pairCount: number;
};

/** Declares class-aware seam edges, root-only union rounds and canonical relabeling. */
export function getTileSeamNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SeamNodePlan
): GPUCommandNode<Parameters>[] {
  const {id, operation, tiles, cellCount, pairCount, status} = plan;
  const localLabels = createTransientView(graph, `${id}-local-labels`, 'uint32', cellCount);
  const categories = createTransientView(graph, `${id}-categories`, 'uint32', cellCount);
  const tileIndices = createTransientView(graph, `${id}-tile-indices`, 'uint32', cellCount);
  const identity = createTransientView(graph, `${id}-identity`, 'uint32', cellCount);
  const anchors = createTransientView(graph, `${id}-anchors`, 'uint32', cellCount);
  const edges =
    pairCount > 0 ? createTransientView(graph, `${id}-edges`, 'uint32x2', pairCount) : undefined;
  const minimums = createTransientView(graph, `${id}-global-minimums`, 'uint32', cellCount);
  const inputIncomplete = createTransientView(graph, `${id}-input-incomplete`, 'uint32', 1);
  const solverConverged = createTransientView(graph, `${id}-solver-converged`, 'uint32', 1);

  const nodes = tiles.map(tile => {
    const {labels, classes, parameters, cellOffset, tileIndex} = tile;
    const inputCategory = 'inputClasses[inputClassesOffset + index]';
    const categoryBits =
      classes.values.format === 'sint32' ? `bitcast<u32>(${inputCategory})` : inputCategory;
    const membership = [
      `label != ${NO_LABEL}`,
      ...(classes.values.format === 'uint32' ? [`category != ${NO_LABEL}`] : []),
      ...(parameters
        ? [
            `((flags & ${TILE_SEAM_LABEL_NODATA}u) == 0u || label != settings[settingsOffset + 1u])`,
            `((flags & ${TILE_SEAM_CLASS_NODATA}u) == 0u || category != settings[settingsOffset + 2u])`
          ]
        : [
            ...(labels.noDataValue === undefined ? [] : [`label != ${labels.noDataValue}u`]),
            ...(classes.noDataValue === undefined
              ? []
              : [`category != ${classes.noDataValue >>> 0}u`])
          ]),
      ...(labels.validity ? ['labelValidity[labelValidityOffset + index] != 0u'] : []),
      ...(classes.validity ? ['classValidity[classValidityOffset + index] != 0u'] : [])
    ].join(' && ');

    return createWGSLKernelNode(graph, {
      id: `${id}-pack-tile-${tileIndex}`,
      operation,
      variant: 'pack-tile-labels-and-classes',
      bindings: [
        getWGSLKernelBinding('inputLabels', labels.values),
        getWGSLKernelBinding('inputClasses', classes.values),
        ...(labels.validity ? [getWGSLKernelBinding('labelValidity', labels.validity)] : []),
        ...(classes.validity ? [getWGSLKernelBinding('classValidity', classes.validity)] : []),
        ...(parameters ? [getWGSLKernelBinding('settings', parameters)] : []),
        getWGSLKernelBinding('localLabels', localLabels, 'read_write'),
        getWGSLKernelBinding('categories', categories, 'read_write'),
        getWGSLKernelBinding('tileIndices', tileIndices, 'read_write')
      ],
      invocationCount: tile.width * tile.height,
      body: `let cell = ${cellOffset}u + index;
  let label = inputLabels[inputLabelsOffset + index];
  let category = ${categoryBits};
  ${parameters ? 'let flags = settings[settingsOffset];' : ''}
  localLabels[localLabelsOffset + cell] = select(${NO_LABEL}, label, ${membership});
  categories[categoriesOffset + cell] = category;
  tileIndices[tileIndicesOffset + cell] = ${tileIndex}u;`
    });
  });
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-identity`,
      operation,
      variant: 'stable-cell-order',
      bindings: [getWGSLKernelBinding('identity', identity, 'read_write')],
      invocationCount: cellCount,
      body: 'identity[identityOffset + index] = index;'
    })
  );

  // Stable order within a tuple is tile row-major order. The first sorted cell of a tuple
  // is therefore its local minimum cell even with arbitrary or reused label IDs.
  const groupByClass = plan.localRegionKey === 'label-and-class';
  const {nodes: sortNodes, sortedIndices} = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-sort-local-regions`,
    operation,
    indices: identity,
    indicesAreIdentity: true,
    keys: [
      {view: tileIndices, keyBits: 8},
      ...(groupByClass ? [{view: categories}] : []),
      {view: localLabels}
    ]
  });
  nodes.push(...sortNodes);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-local-topology`,
      operation,
      variant: 'local-region-anchors',
      bindings: [
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('localLabels', localLabels),
        ...(groupByClass ? [getWGSLKernelBinding('categories', categories)] : []),
        getWGSLKernelBinding('tileIndices', tileIndices),
        getWGSLKernelBinding('anchors', anchors, 'read_write')
      ],
      invocationCount: cellCount,
      declarations: `fn sameRegion(firstCell: u32, secondCell: u32) -> bool {
  return tileIndices[tileIndicesOffset + firstCell] == tileIndices[tileIndicesOffset + secondCell] &&
    localLabels[localLabelsOffset + firstCell] == localLabels[localLabelsOffset + secondCell]${
      groupByClass
        ? ' &&\n    categories[categoriesOffset + firstCell] == categories[categoriesOffset + secondCell]'
        : ''
    };
}`,
      body: `let cell = sortedIndices[sortedIndicesOffset + index];
  var anchor = ${NO_LABEL};
  if (localLabels[localLabelsOffset + cell] != ${NO_LABEL}) {
    var lower = 0u;
    var upper = index;
    if (index > 0u && sameRegion(cell, sortedIndices[sortedIndicesOffset + index - 1u])) {
      for (var step = 0u; step < 32u && lower < upper; step++) {
        let middle = lower + (upper - lower) / 2u;
        if (sameRegion(cell, sortedIndices[sortedIndicesOffset + middle])) {
          upper = middle;
        } else {
          lower = middle + 1u;
        }
      }
    } else {
      lower = index;
    }
    anchor = sortedIndices[sortedIndicesOffset + lower];
  }
  anchors[anchorsOffset + cell] = anchor;`
    })
  );

  if (edges) {
    for (const [seamIndex, seam] of plan.seams.entries()) {
      const firstTile = tiles[seam.firstTileIndex];
      const secondTile = tiles[seam.secondTileIndex];
      const firstEvidence = firstTile.seamEvidence;
      const evidenceBindings: ReturnType<typeof getWGSLKernelBinding>[] = [];
      let evidenceCondition = '';
      if (firstEvidence) {
        evidenceBindings.push(getWGSLKernelBinding('firstEvidence', firstEvidence.values));
        const firstValue = `firstEvidence[firstEvidenceOffset + (firstCell - ${firstTile.cellOffset}u)]`;
        if (firstEvidence.kind === 'neighbor-mask') {
          evidenceCondition = ` && (${firstValue} & ${seam.directionBit}u) != 0u`;
        } else {
          // Construction requires the same mode on both endpoints.
          evidenceBindings.push(
            getWGSLKernelBinding('secondEvidence', secondTile.seamEvidence!.values)
          );
          const secondValue = `secondEvidence[secondEvidenceOffset + (secondCell - ${secondTile.cellOffset}u)]`;
          evidenceCondition = ` && ${firstValue} != ${NO_LABEL} && ${firstValue} == ${secondValue}`;
        }
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-border-${seamIndex}`,
          operation,
          variant: firstEvidence?.kind ?? 'equal-class-border-pairs',
          bindings: [
            getWGSLKernelBinding('localLabels', localLabels),
            getWGSLKernelBinding('categories', categories),
            getWGSLKernelBinding('anchors', anchors),
            ...evidenceBindings,
            getWGSLKernelBinding('edges', edges, 'read_write')
          ],
          invocationCount: seam.length,
          body: `let firstCell = ${seam.firstCell}u + index * ${seam.firstStride}u;
  let secondCell = ${seam.secondCell}u + index * ${seam.secondStride}u;
  let eligible = localLabels[localLabelsOffset + firstCell] != ${NO_LABEL} &&
      localLabels[localLabelsOffset + secondCell] != ${NO_LABEL} &&
      categories[categoriesOffset + firstCell] == categories[categoriesOffset + secondCell]${evidenceCondition};
  let pairWord = edgesOffset + (${seam.pairOffset}u + index) * 2u;
  edges[pairWord] = select(${NO_LABEL}, anchors[anchorsOffset + firstCell], eligible);
  edges[pairWord + 1u] = select(${NO_LABEL}, anchors[anchorsOffset + secondCell], eligible);`
        })
      );
    }
  }

  const {nodes: solverNodes, parents} = getSeamSolverNodes(
    graph,
    plan,
    edges,
    solverConverged,
    inputIncomplete
  );
  nodes.push(...solverNodes);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-global-minimums`,
      operation,
      view: minimums,
      type: 'u32',
      value: NO_LABEL
    })
  );
  for (const tile of tiles) {
    const {tileIndex, cellOffset, pixelBounds, width, height, inputComplete} = tile;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-minimum-tile-${tileIndex}`,
        operation,
        variant: 'offer-global-minimum',
        bindings: [
          getWGSLKernelBinding('anchors', anchors),
          ...(parents ? [getWGSLKernelBinding('parents', parents)] : []),
          getWGSLKernelBinding('minimums', minimums, 'atomic')
        ],
        invocationCount: width * height,
        // A local anchor is itself the minimum cell of its local region.
        body: `let cell = ${cellOffset}u + index;
  if (anchors[anchorsOffset + cell] != cell) { return; }
  let root = ${parents ? 'parents[parentsOffset + cell]' : 'cell'};
  let column = ${pixelBounds[0]}u + index % ${width}u;
  let row = ${pixelBounds[1]}u + index / ${width}u;
  atomicMin(&minimums[minimumsOffset + root], row * ${plan.gridWidth}u + column);`
      })
    );
    if (inputComplete) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-certificate-tile-${tileIndex}`,
          operation,
          variant: 'propagate-tile-completeness',
          bindings: [
            getWGSLKernelBinding('tileComplete', inputComplete),
            getWGSLKernelBinding('inputIncomplete', inputIncomplete, 'read_write')
          ],
          invocationCount: 1,
          body: `if (tileComplete[tileCompleteOffset] == 0u) {
    inputIncomplete[inputIncompleteOffset] = 1u;
  }`
        })
      );
    }
  }

  for (const {tileIndex, cellOffset, width, height, output} of tiles) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-tile-${tileIndex}`,
        operation,
        variant: 'minimum-cell-ids',
        bindings: [
          getWGSLKernelBinding('anchors', anchors),
          ...(parents ? [getWGSLKernelBinding('parents', parents)] : []),
          getWGSLKernelBinding('minimums', minimums),
          getWGSLKernelBinding('outputLabels', output.labels, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write')
        ],
        invocationCount: width * height,
        body: `let anchor = anchors[anchorsOffset + ${cellOffset}u + index];
  var label = ${NO_LABEL};
  if (anchor != ${NO_LABEL}) {
    label = minimums[minimumsOffset + ${parents ? 'parents[parentsOffset + anchor]' : 'anchor'}];
  }
  outputLabels[outputLabelsOffset + index] = label;
  validity[validityOffset + index] = u32(label != ${NO_LABEL});`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      variant: 'seam-result-status',
      bindings: [
        getWGSLKernelBinding('solverConverged', solverConverged),
        getWGSLKernelBinding('inputIncomplete', inputIncomplete),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write'),
        getWGSLKernelBinding('outputInputIncomplete', status.inputIncomplete, 'read_write')
      ],
      invocationCount: 1,
      body: `let finished = solverConverged[solverConvergedOffset] != 0u;
  let incomplete = inputIncomplete[inputIncompleteOffset] != 0u;
  converged[convergedOffset] = u32(finished);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!finished);
  complete[completeOffset] = u32(finished && !incomplete);
  outputInputIncomplete[outputInputIncompleteOffset] = u32(incomplete);`
    })
  );
  return nodes;
}

function getSeamSolverNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SeamNodePlan,
  edges: GraphDataView<'uint32x2'> | undefined,
  converged: GraphDataView<'uint32'>,
  inputIncomplete: GraphDataView<'uint32'>
): {nodes: GPUCommandNode<Parameters>[]; parents?: GraphDataView<'uint32'>} {
  const {id, operation, maximumIterations, cellCount, pairCount} = plan;
  const {iterationCount} = plan.status;
  const workgroupSize = SEAM_SOLVER_WORKGROUP_SIZE;
  const gate =
    edges &&
    createWGSLDispatchGate(graph, {
      id: `${id}-iteration-dispatch`,
      operation,
      shapes: [
        [pairCount, workgroupSize],
        [cellCount, workgroupSize]
      ]
    });
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-control`,
      operation,
      variant: 'initialize-seam-control',
      bindings: [
        ...(gate ? [gate.binding] : []),
        getWGSLKernelBinding('converged', converged, 'read_write'),
        getWGSLKernelBinding('iterationCount', iterationCount, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', inputIncomplete, 'read_write')
      ],
      invocationCount: 1,
      body: `iterationCount[iterationCountOffset] = 0u;
  inputIncomplete[inputIncompleteOffset] = 0u;
  converged[convergedOffset] = ${edges ? 0 : 1}u;
  ${gate?.armWGSL ?? ''}`
    })
  ];
  if (!edges || !gate) return {nodes};

  const parents = createTransientView(graph, `${id}-parents`, 'uint32', cellCount);
  const previousParents = createTransientView(graph, `${id}-previous-parents`, 'uint32', cellCount);
  const proposals = createTransientView(graph, `${id}-proposals`, 'uint32', cellCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-forest`,
      operation,
      variant: 'initialize-seam-forest',
      bindings: [
        getWGSLKernelBinding('parents', parents, 'read_write'),
        getWGSLKernelBinding('proposals', proposals, 'read_write')
      ],
      invocationCount: cellCount,
      body: `parents[parentsOffset + index] = index;
  proposals[proposalsOffset + index] = ${NO_LABEL};`
    })
  );

  const pairGate = gate.getGate(0);
  const cellGate = gate.getGate(1);
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-iteration-${iteration}-snapshot`,
        operation,
        variant: 'snapshot-seam-parents-and-reset-convergence',
        bindings: [
          getWGSLKernelBinding('parents', parents),
          getWGSLKernelBinding('previousParents', previousParents, 'read_write'),
          getWGSLKernelBinding('converged', converged, 'read_write')
        ],
        invocationCount: cellCount,
        workgroupSize,
        ...cellGate,
        body: `previousParents[previousParentsOffset + index] = parents[parentsOffset + index];
  if (index == 0u) { converged[convergedOffset] = 1u; }`
      }),
      // The propose pass sees an immutable forest. A deeper path is deferred until compression
      // exposes its root. Every offer is for a verified root and goes to a smaller verified root.
      createWGSLKernelNode(graph, {
        id: `${id}-iteration-${iteration}-propose`,
        operation,
        variant: 'propose-root-unions',
        bindings: [
          getWGSLKernelBinding('edges', edges),
          getWGSLKernelBinding('parents', parents),
          getWGSLKernelBinding('proposals', proposals, 'atomic'),
          getWGSLKernelBinding('converged', converged, 'atomic')
        ],
        invocationCount: pairCount,
        workgroupSize,
        ...pairGate,
        body: `let pairWord = edgesOffset + index * 2u;
  let firstAnchor = edges[pairWord];
  if (firstAnchor == ${NO_LABEL}) { return; }
  let secondAnchor = edges[pairWord + 1u];
  let firstRoot = parents[parentsOffset + firstAnchor];
  let secondRoot = parents[parentsOffset + secondAnchor];
  if (parents[parentsOffset + firstRoot] != firstRoot ||
      parents[parentsOffset + secondRoot] != secondRoot) {
    atomicStore(&converged[convergedOffset], 0u);
    return;
  }
  if (firstRoot != secondRoot) {
    atomicMin(&proposals[proposalsOffset + max(firstRoot, secondRoot)], min(firstRoot, secondRoot));
    atomicStore(&converged[convergedOffset], 0u);
  }`
      }),
      // Each invocation writes its own parent and reads ancestors from the same round snapshot.
      createWGSLKernelNode(graph, {
        id: `${id}-iteration-${iteration}-commit`,
        operation,
        variant: 'commit-root-unions-and-shorten-paths',
        bindings: [
          getWGSLKernelBinding('previousParents', previousParents),
          getWGSLKernelBinding('parents', parents, 'read_write'),
          getWGSLKernelBinding('proposals', proposals, 'read_write')
        ],
        invocationCount: cellCount,
        workgroupSize,
        ...cellGate,
        body: `let offer = proposals[proposalsOffset + index];
  proposals[proposalsOffset + index] = ${NO_LABEL};
  let parent = previousParents[previousParentsOffset + index];
  if (parent == index) {
    parents[parentsOffset + index] = select(parent, offer, offer != ${NO_LABEL});
  } else {
    parents[parentsOffset + index] = previousParents[previousParentsOffset + parent];
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-advance-${iteration}`,
        operation,
        variant: 'advance-seam-iteration',
        bindings: [
          getWGSLKernelBinding('converged', converged),
          getWGSLKernelBinding('iterationCount', iterationCount, 'read_write'),
          gate.binding
        ],
        invocationCount: 1,
        body: `if (dispatch[dispatchOffset] != 0u) {
    iterationCount[iterationCountOffset] += 1u;
    if (converged[convergedOffset] != 0u) { ${gate.disarmWGSL} }
  }`
      })
    );
  }

  // A converged round verifies direct roots for every accepted seam endpoint. On exhaustion,
  // pointer doubling normalizes the remaining forest without accepting any further seams.
  const flattenPassCount = getSeamFlattenPassCount(cellCount);
  if (flattenPassCount > 0) {
    for (let pass = 0; pass < flattenPassCount; pass++) {
      const [source, destination] =
        pass % 2 === 0 ? [parents, previousParents] : [previousParents, parents];
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-flatten-${pass}`,
          operation,
          variant: 'normalize-partial-parents',
          bindings: [
            getWGSLKernelBinding('source', source),
            getWGSLKernelBinding('destination', destination, 'read_write')
          ],
          invocationCount: cellCount,
          workgroupSize,
          ...cellGate,
          body: `let parent = source[sourceOffset + index];
  destination[destinationOffset + index] = source[sourceOffset + parent];`
        })
      );
    }
  }
  return {nodes, parents};
}
