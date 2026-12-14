// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan, GPUSort, GPUUint32Gather} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUObjectBoxes3DProps} from './gpu-object-boxes-3d';
import {
  CLASSIFY_DECLARATIONS,
  CHECK_FIT_ORIGIN_BODY,
  CHECK_FIT_ORIGIN_DECLARATIONS,
  FIT_PROJECTION_BODY,
  FIT_PROJECTION_DECLARATIONS,
  FRAME_DECLARATIONS,
  FRAME_WORDS,
  getClassifyBody,
  getFrameBody,
  getObjectMetadataBody,
  getPublishBody,
  HULL_TILE_PIXELS,
  HULL_TILE_WORDS,
  KEY_BODY,
  KEY_DECLARATIONS,
  MAP_LABEL_IDS_BODY,
  MAP_LABEL_IDS_DECLARATIONS,
  MERGE_HULL_BODY,
  MERGE_HULL_DECLARATIONS,
  NORMAL_SUM_WORDS,
  OBJECT_DIAGNOSTIC_WORDS,
  PROJECT_BODY,
  PROJECT_DECLARATIONS,
  PUBLISH_DECLARATIONS,
  RECTANGLE_BODY,
  RECTANGLE_DECLARATIONS,
  RECTANGLE_SLOTS,
  RECTANGLE_WORDS,
  RESOLVE_RETAINED_BODY,
  RETAIN_BODY,
  RETAIN_DECLARATIONS,
  TILE_HULL_BODY,
  TILE_HULL_DECLARATIONS,
  TILE_LAYOUT_BODY,
  TRIM_BODY,
  TRIM_DECLARATIONS,
  TRIM_WORDS
} from './object-boxes-3d-kernels';

// Ten stable key passes, each with room for a published radix hierarchy, gathers and block sums.
const SORT_NODES_PER_PASS = 512;
const SETUP_AND_SCAN_NODES = 32;
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function getTileSlotCount(pixelCount: number, objectCount: number): number {
  // For consecutive objects, floor(nextStart / tile) + object + 1 is at least the end
  // of the previous object's ceil(count / tile) slots. Empty objects consume no live slots.
  return Math.floor(pixelCount / HULL_TILE_PIXELS) + objectCount;
}

function getMergeLevelCount(pixelCount: number): number {
  return Math.ceil(Math.log2(Math.ceil(pixelCount / HULL_TILE_PIXELS)));
}

/** Upper bound including the published sort and scan implementations. @internal */
export function getObjectBoxes3DNodeBudget(pixelCount: number): number {
  return 10 * SORT_NODES_PER_PASS + SETUP_AND_SCAN_NODES + getMergeLevelCount(pixelCount);
}

/** Binding preflight before any graph mutation. @internal */
export function getObjectBoxes3DScratchSizes(pixelCount: number, objectCount: number) {
  return {
    'projected coordinates': pixelCount * 3 * WORD_BYTES,
    'sort keys and indices (each)': pixelCount * WORD_BYTES,
    'hull tiles': getTileSlotCount(pixelCount, objectCount) * HULL_TILE_WORDS * WORD_BYTES,
    'rectangle candidates': objectCount * RECTANGLE_SLOTS * RECTANGLE_WORDS * WORD_BYTES
  };
}

/** Declares a scan, stable sorts, a bounded parallel hull hierarchy and publication. @internal */
export function getObjectBoxes3DNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Pick<
    GPUObjectBoxes3DProps,
    | 'labels'
    | 'labelEncoding'
    | 'pointMap'
    | 'validity'
    | 'objectIds'
    | 'classIds'
    | 'plane'
    | 'normals'
    | 'output'
  >,
  width: number,
  objectCount: number,
  frameParameters: GraphDataView<'float32'> | Float32Array
): GPUCommandNode<Parameters>[] {
  const {
    labels: inputLabels,
    labelEncoding,
    pointMap,
    validity,
    objectIds,
    classIds,
    plane,
    normals,
    output
  } = props;
  const labelIds = labelEncoding === 'object-id' ? objectIds : undefined;
  const pixelCount = inputLabels.length;
  const tileSlots = getTileSlotCount(pixelCount, objectCount);
  const internalId = `${id}-internal`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const allocateWords = (name: string, length: number) =>
    createContributorTransientView(graph, `${internalId}-${name}`, 'uint32', length);
  const allocateFloats = (name: string, length: number) =>
    createContributorTransientView(graph, `${internalId}-${name}`, 'float32', length);
  const addKernel = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(createWGSLKernelNode(graph, {...kernel, id: `${id}-${name}`, operation: id}));
  };
  const frame = allocateFloats('frame', FRAME_WORDS);
  const diagnostics = allocateWords('diagnostics', objectCount * OBJECT_DIAGNOSTIC_WORDS);
  const counts = allocateWords('valid-counts', objectCount);
  const starts = allocateWords('valid-starts', objectCount);
  const tileStarts = allocateWords('tile-starts', objectCount);
  const memberships = allocateWords('memberships', pixelCount);
  const retainedLabels = allocateWords('retained-labels', pixelCount);
  const projected = allocateFloats('projected', pixelCount * 3);
  const identity = allocateWords('identity', pixelCount);
  const firstKeys = allocateWords('first-keys', pixelCount);
  const secondKeys = allocateWords('second-keys', pixelCount);
  const heightKeys = allocateWords('height-keys', pixelCount);
  const trimBounds = allocateFloats('trim-bounds', objectCount * TRIM_WORDS);
  const hullTiles = allocateWords('hull-tiles', tileSlots * HULL_TILE_WORDS);
  const rectangles = allocateFloats('rectangles', objectCount * RECTANGLE_SLOTS * RECTANGLE_WORDS);
  const objectMetadata =
    objectIds || classIds ? allocateWords('object-metadata', 1 + 2 * objectCount) : undefined;
  const labels = labelIds ? allocateWords('label-slots', pixelCount) : inputLabels;
  const normalSums = normals
    ? createContributorTransientView(graph, `${internalId}-normal-sums`, 'sint32', NORMAL_SUM_WORDS)
    : undefined;
  const settings = allocateScratchResource(`${internalId}-parameters`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, frameParameters)
  );
  nodes.push(...settings.nodes);

  const objectShape = `const OBJECT_COUNT: u32 = ${objectCount}u;`;
  const imageBindings = [
    read('labels', labels),
    read('pointMap', pointMap),
    read('validity', validity)
  ];
  const parameterBinding = read('parameters', settings.parameters);
  if (objectMetadata) {
    addKernel('object-metadata', {
      // contract-allow: single-invocation checks and packs only the bounded slot dictionary, GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS = 256.
      invocationCount: 1,
      bindings: [
        write('objectMetadata', objectMetadata),
        ...(objectIds ? [read('objectIds', objectIds)] : []),
        ...(classIds ? [read('classIds', classIds)] : [])
      ],
      declarations: objectShape,
      body: getObjectMetadataBody(Boolean(objectIds), Boolean(classIds))
    });
    if (labelIds) {
      addKernel('map-label-ids', {
        invocationCount: pixelCount,
        bindings: [
          read('inputLabels', inputLabels),
          read('objectIds', labelIds),
          read('objectMetadata', objectMetadata),
          write('labels', labels)
        ],
        declarations: `${objectShape}\n${MAP_LABEL_IDS_DECLARATIONS}`,
        body: MAP_LABEL_IDS_BODY
      });
    }
  }
  addKernel('clear-diagnostics', {
    invocationCount: objectCount * OBJECT_DIAGNOSTIC_WORDS,
    bindings: [write('diagnostics', diagnostics)],
    body: /* wgsl */ `
      diagnostics[diagnosticsOffset + index] = select(0u, 0xffffffffu, index % ${OBJECT_DIAGNOSTIC_WORDS}u == 2u);
    `
  });
  if (normalSums) {
    addKernel('clear-normal-sums', {
      invocationCount: NORMAL_SUM_WORDS,
      bindings: [write('normalSums', normalSums)],
      body: 'normalSums[normalSumsOffset + index] = 0;'
    });
  }
  addKernel('classify-pixels', {
    invocationCount: pixelCount,
    bindings: [
      ...imageBindings,
      read('diagnostics', diagnostics, 'atomic'),
      ...(normals && normalSums
        ? [read('normals', normals), read('normalSums', normalSums, 'atomic'), parameterBinding]
        : [])
    ],
    declarations: `
      ${objectShape}
      const IMAGE_WIDTH: u32 = ${width}u;
      const PIXEL_COUNT: u32 = ${pixelCount}u;
      ${CLASSIFY_DECLARATIONS}
    `,
    body: getClassifyBody(Boolean(normals))
  });
  addKernel('gravity-frame', {
    invocationCount: 1,
    bindings: [
      parameterBinding,
      write('frame', frame),
      ...(plane
        ? [read('planeCoefficients', plane.coefficients), read('planeValidity', plane.validity)]
        : []),
      ...(normalSums ? [read('normalSums', normalSums)] : [])
    ],
    declarations: FRAME_DECLARATIONS,
    body: getFrameBody(plane ? 'plane' : normals ? 'normals' : 'vector')
  });
  addKernel('valid-counts', {
    invocationCount: objectCount,
    bindings: [read('diagnostics', diagnostics), write('counts', counts)],
    body: `counts[countsOffset + index] = diagnostics[diagnosticsOffset + index * ${OBJECT_DIAGNOSTIC_WORDS}u + 1u];`
  });
  nodes.push(
    ...new GPUScan({
      id: `${internalId}-valid-prefix`,
      input: counts,
      output: starts
    }).getCommandNodes(graph)
  );
  addKernel('project-points', {
    invocationCount: pixelCount,
    bindings: [
      ...imageBindings,
      read('frame', frame),
      write('memberships', memberships),
      write('projected', projected)
    ],
    declarations: `${objectShape}\n${PROJECT_DECLARATIONS}`,
    body: PROJECT_BODY
  });
  addKernel('projection-keys', {
    invocationCount: pixelCount,
    bindings: [
      read('projected', projected),
      write('identity', identity),
      write('firstKeys', firstKeys),
      write('secondKeys', secondKeys),
      write('heightKeys', heightKeys)
    ],
    declarations: KEY_DECLARATIONS,
    body: KEY_BODY
  });

  const sortProjection = (
    name: string,
    axisKeys: GraphDataView<'uint32'>,
    indices: GraphDataView<'uint32'>,
    objectKeys: GraphDataView<'uint32'>
  ): GraphDataView<'uint32'> => {
    const keyBits = Math.ceil(Math.log2(objectCount + 1));
    let order = indices;
    for (const [pass, source] of [axisKeys, objectKeys].entries()) {
      const stage = `${name}-pass-${pass}`;
      let keys = source;
      if (order !== identity) {
        keys = allocateWords(`${stage}-gathered-keys`, pixelCount);
        nodes.push(
          ...new GPUUint32Gather({
            id: `${internalId}-${stage}-gather`,
            source,
            indices: order,
            output: keys
          }).getCommandNodes(graph)
        );
      }
      const outputKeys = allocateWords(`${stage}-sorted-keys`, pixelCount);
      const outputValues = allocateWords(`${stage}-indices`, pixelCount);
      nodes.push(
        ...new GPUSort({
          id: `${internalId}-${stage}-sort`,
          keys,
          values: order,
          outputKeys,
          outputValues,
          keyBits: pass === 0 ? 32 : keyBits
        }).getCommandNodes(graph)
      );
      order = outputValues;
    }
    return order;
  };
  const secondOrder = sortProjection('second-order', secondKeys, identity, memberships);
  const firstOrder = sortProjection('first-order', firstKeys, secondOrder, memberships);
  const heightOrder = sortProjection('height-order', heightKeys, identity, memberships);
  addKernel('percentile-bounds', {
    invocationCount: objectCount,
    bindings: [
      read('projected', projected),
      read('counts', counts),
      read('starts', starts),
      read('frame', frame),
      read('firstOrder', firstOrder),
      read('secondOrder', secondOrder),
      read('heightOrder', heightOrder),
      write('trimBounds', trimBounds)
    ],
    declarations: TRIM_DECLARATIONS,
    body: TRIM_BODY
  });
  addKernel('retain-points', {
    invocationCount: pixelCount,
    bindings: [
      read('firstOrder', firstOrder),
      read('memberships', memberships),
      read('projected', projected),
      read('trimBounds', trimBounds),
      read('diagnostics', diagnostics, 'atomic'),
      write('retainedLabels', retainedLabels)
    ],
    declarations: `${objectShape}\n${RETAIN_DECLARATIONS}`,
    body: RETAIN_BODY
  });
  addKernel('retained-counts-and-anchors', {
    invocationCount: objectCount,
    bindings: [
      write('diagnostics', diagnostics),
      read('firstOrder', firstOrder),
      write('counts', counts)
    ],
    body: RESOLVE_RETAINED_BODY
  });
  nodes.push(
    ...new GPUScan({
      id: `${internalId}-retained-prefix`,
      input: counts,
      output: starts
    }).getCommandNodes(graph)
  );
  addKernel('check-fit-origin', {
    invocationCount: pixelCount,
    bindings: [
      read('retainedLabels', retainedLabels),
      read('diagnostics', diagnostics, 'atomic'),
      read('pointMap', pointMap),
      read('frame', frame)
    ],
    declarations: `${objectShape}\n${CHECK_FIT_ORIGIN_DECLARATIONS}`,
    body: CHECK_FIT_ORIGIN_BODY
  });
  addKernel('project-retained-points', {
    invocationCount: pixelCount,
    bindings: [
      read('retainedLabels', retainedLabels),
      read('diagnostics', diagnostics),
      read('pointMap', pointMap),
      read('frame', frame),
      write('projected', projected),
      write('firstKeys', firstKeys),
      write('secondKeys', secondKeys)
    ],
    declarations: `${objectShape}\n${FIT_PROJECTION_DECLARATIONS}`,
    body: FIT_PROJECTION_BODY
  });
  const fitSecondOrder = sortProjection('fit-second-order', secondKeys, identity, retainedLabels);
  // Sort again after reprojecting original coordinates. Rounding may change the order of X/Y ties.
  const fitFirstOrder = sortProjection(
    'fit-first-order',
    firstKeys,
    fitSecondOrder,
    retainedLabels
  );
  addKernel('tile-starts', {
    invocationCount: objectCount,
    bindings: [read('starts', starts), write('tileStarts', tileStarts)],
    body: TILE_LAYOUT_BODY
  });
  const tileBindings = [
    read('tileStarts', tileStarts),
    read('counts', counts),
    read('projected', projected),
    write('hullTiles', hullTiles)
  ];
  addKernel('tile-hulls', {
    invocationCount: tileSlots,
    workgroupSize: 32,
    bindings: [...tileBindings, read('firstOrder', fitFirstOrder), read('starts', starts)],
    declarations: `${objectShape}\n${TILE_HULL_DECLARATIONS}`,
    body: TILE_HULL_BODY
  });
  // Each level reduces disjoint pairs in place. Missing right siblings already hold
  // their complete result, so a level never copies or rereads finished chains.
  for (let level = 0; level < getMergeLevelCount(pixelCount); level++) {
    addKernel(`merge-hulls-${level}`, {
      invocationCount: tileSlots,
      workgroupSize: 32,
      bindings: tileBindings,
      constants: {TILE_SPAN: 2 ** level},
      declarations: `${objectShape}\n${MERGE_HULL_DECLARATIONS}`,
      body: MERGE_HULL_BODY
    });
  }
  addKernel('score-rectangles', {
    invocationCount: objectCount * RECTANGLE_SLOTS,
    workgroupSize: 64,
    bindings: [
      read('tileStarts', tileStarts),
      read('counts', counts),
      read('projected', projected),
      read('hullTiles', hullTiles),
      write('rectangles', rectangles)
    ],
    declarations: RECTANGLE_DECLARATIONS,
    body: RECTANGLE_BODY
  });
  addKernel('publish-boxes', {
    invocationCount: objectCount,
    bindings: [
      read('tileStarts', tileStarts),
      read('hullTiles', hullTiles),
      read('diagnostics', diagnostics),
      read('pointMap', pointMap),
      read('frame', frame),
      read('rectangles', rectangles),
      write('boxes', output.boxes),
      ...(objectMetadata ? [read('objectMetadata', objectMetadata)] : [])
    ],
    declarations: PUBLISH_DECLARATIONS,
    body: getPublishBody(Boolean(objectMetadata), Boolean(normals))
  });
  return nodes;
}
