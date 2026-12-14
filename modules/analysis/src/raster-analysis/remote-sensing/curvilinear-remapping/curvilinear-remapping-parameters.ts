// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphPorts,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterWritableDispatches} from '../../raster-grid/raster-view-validation';
import {
  MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS,
  type GPURasterConservativeRemappingProps
} from '../gpu-raster-conservative-remapping';

/** Bounds the power-of-two BVH allocation and its build depth. */
const MAXIMUM_SOURCE_CELLS = 2 ** 20;
/** Destination integer edges must remain consecutive in float32, with room for subdivisions. */
const MAXIMUM_DESTINATION_AXIS_LENGTH = 2 ** 20;
/** Bounds both the query work and the number of exact polygon clips in one invocation. */
const MAXIMUM_NODE_VISITS = 4096;
/** Holds typical local overlaps without reserving the maximum stride for every destination. */
const DEFAULT_MAXIMUM_CANDIDATES = 16;
/** Two words per weight plus the binding offset must fit uint32 addressing. */
const MAXIMUM_WEIGHT_ROWS = 2 ** 30;
/** Smallest normal float32. A physical area scale must survive shader denormal flushing. */
const MINIMUM_DESTINATION_AREA = 2 ** -126;
/** Normalized corners stay in a finite range for edge differences and cross products. */
export const MAXIMUM_CURVILINEAR_CORNER_COORDINATE = 2 ** 22;

/** Per-destination status codes. Codes 3 and 4 withhold the value and covered area. */
export const GPU_RASTER_CURVILINEAR_REMAP_STATUS = Object.freeze({
  success: 0,
  noValidOverlap: 1,
  arithmeticOverflow: 2,
  candidateOverflow: 3,
  invalidGeometry: 4
} as const);

export type GPURasterCurvilinearGrid = {
  width: number;
  height: number;
  /**
   * Four cyclic (clockwise or counterclockwise) corners per source cell, row-major.
   * In destination cell coordinates, (0, 0) is destination.origin and integer lines are cell
   * edges. Convert high-origin world coordinates before uploading to float32. Required for
   * preparation. Each cell must be a simple quadrilateral with positive area.
   */
  corners?: GraphDataView<'float32x2'>;
};

export type GPURasterCurvilinearPreparedWeights = {
  /** Source row at each slot, destination-major with stride maximumCandidates. */
  indices: GraphDataView<'uint32'>;
  /** (Overlap / destination cell area, overlap / source cell area) at each slot. */
  areas: GraphDataView<'float32x2'>;
  /** (Live prefix length, geometry status code) per destination. Tails are unspecified. */
  status: GraphDataView<'uint32x2'>;
};

export type GPURasterCurvilinearConservativeRemappingOutput = {
  values: GraphDataView<'float32'>;
  /** Valid overlap in physical area units. NaN when the area is unknown or unrepresentable. */
  coveredArea: GraphDataView<'float32'>;
  /** One code per destination cell from GPU_RASTER_CURVILINEAR_REMAP_STATUS. */
  status: GraphDataView<'uint32'>;
};

export type GPURasterCurvilinearConservativeRemappingProps = Pick<
  GPURasterConservativeRemappingProps,
  'id' | 'destination' | 'values' | 'mask' | 'weightMode' | 'normalization'
> & {
  source: GPURasterCurvilinearGrid;
  /** Linear planar frame of the destination. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** One float32 word with the positive, normal physical area of one destination cell. */
  parameters: GraphDataView<'float32'>;
  /** Destination stride and maximum positive-area overlaps per cell. Defaults to 16. */
  maximumCandidates?: number;
  /** Maximum BVH nodes visited per destination cell. Defaults to 4096. */
  maximumNodeVisits?: number;
  preparedWeights?: GPURasterCurvilinearPreparedWeights;
  output: GPURasterCurvilinearConservativeRemappingOutput;
};

function getDestinationArea(id: string, spacing: readonly [number, number]): number {
  validateRequirement(
    id,
    Number.isFinite(spacing?.[0]) &&
      spacing[0] > 0 &&
      Number.isFinite(spacing?.[1]) &&
      spacing[1] > 0,
    'destination.spacing must be positive and finite'
  );
  const area = Math.fround(spacing[0] * spacing[1]);
  validateRequirement(
    id,
    area >= MINIMUM_DESTINATION_AREA && Number.isFinite(area),
    'destination.spacing product must be positive, normal and finite in float32'
  );
  return area;
}

/** Packs destination spacing into the one-word parameter view, in squared planar units. */
export function getGPURasterCurvilinearConservativeRemappingParameterValues(
  destination: Pick<GPURasterCurvilinearConservativeRemappingProps['destination'], 'spacing'>
): Float32Array {
  return Float32Array.of(
    getDestinationArea(
      'getGPURasterCurvilinearConservativeRemappingParameterValues',
      destination.spacing
    )
  );
}

export function snapshotCurvilinearRemappingProps(
  input: GPURasterCurvilinearConservativeRemappingProps
) {
  const captured = captureConstructionFields(input, [
    'id',
    'source',
    'destination',
    'spatialContext',
    'parameters',
    'values',
    'mask',
    'maximumCandidates',
    'maximumNodeVisits',
    'preparedWeights',
    'weightMode',
    'normalization',
    'output'
  ]);
  const {source, destination, preparedWeights, output} = captured;
  const grid =
    destination && typeof destination === 'object'
      ? captureConstructionFields(destination, ['width', 'height', 'origin', 'spacing'])
      : undefined;
  return Object.freeze({
    ...captured,
    spatialContext: resolveGPUSpatialContext(
      `${captured.id ?? 'raster-curvilinear-conservative-remapping'} spatialContext`,
      captured.spatialContext,
      {coordinateSpaces: ['planar'], measure: 'area'}
    ),
    source:
      source && typeof source === 'object'
        ? captureConstructionFields(source, ['width', 'height', 'corners'])
        : source,
    destination: grid
      ? Object.freeze({
          width: grid.width,
          height: grid.height,
          origin: Object.freeze([grid.origin?.[0], grid.origin?.[1]] as const),
          spacing: Object.freeze([grid.spacing?.[0], grid.spacing?.[1]] as const)
        })
      : destination,
    preparedWeights:
      preparedWeights && typeof preparedWeights === 'object'
        ? captureConstructionFields(preparedWeights, ['indices', 'areas', 'status'])
        : preparedWeights,
    output:
      output && typeof output === 'object'
        ? captureConstructionFields(output, ['values', 'coveredArea', 'status'])
        : output
  });
}

export function validateCurvilinearRemappingProps(
  id: string,
  props: ReturnType<typeof snapshotCurvilinearRemappingProps>
) {
  const {source, destination, preparedWeights, output} = props;
  validateRequirement(id, source && typeof source === 'object', 'source must be a grid');
  validateRequirement(
    id,
    destination && typeof destination === 'object',
    'destination must be a rectilinear grid'
  );
  const reuse = props.weightMode === 'reuse';
  validateRequirement(
    id,
    props.weightMode === undefined || props.weightMode === 'prepare' || reuse,
    "weightMode must be 'prepare' or 'reuse'"
  );
  validateRequirement(
    id,
    preparedWeights === undefined ||
      (preparedWeights !== null && typeof preparedWeights === 'object'),
    'preparedWeights must be a port map with indices, areas and status'
  );
  validateRequirement(
    id,
    !reuse || preparedWeights !== undefined,
    "weightMode 'reuse' requires preparedWeights"
  );
  validateRequirement(
    id,
    ['destination-area', 'covered-area', 'extensive'].includes(props.normalization),
    "normalization must be 'destination-area', 'covered-area' or 'extensive'"
  );
  validateCapacity(id, 'source.width', source.width, 1, MAXIMUM_SOURCE_CELLS);
  validateCapacity(id, 'source.height', source.height, 1, MAXIMUM_SOURCE_CELLS);
  const sourceCount = source.width * source.height;
  validateCapacity(id, 'source cell count', sourceCount, 1, MAXIMUM_SOURCE_CELLS);
  validateCapacity(id, 'destination.width', destination.width, 1, MAXIMUM_DESTINATION_AXIS_LENGTH);
  validateCapacity(
    id,
    'destination.height',
    destination.height,
    1,
    MAXIMUM_DESTINATION_AXIS_LENGTH
  );
  const destinationCount = destination.width * destination.height;
  validateRequirement(
    id,
    destination.origin.every(Number.isFinite),
    'destination.origin must be finite'
  );
  getDestinationArea(id, destination.spacing);
  const maximumCandidates =
    props.maximumCandidates === undefined ? DEFAULT_MAXIMUM_CANDIDATES : props.maximumCandidates;
  const maximumNodeVisits =
    props.maximumNodeVisits === undefined ? MAXIMUM_NODE_VISITS : props.maximumNodeVisits;
  validateCapacity(
    id,
    'maximumCandidates',
    maximumCandidates,
    1,
    MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS
  );
  validateCapacity(id, 'maximumNodeVisits', maximumNodeVisits, 1, MAXIMUM_NODE_VISITS);
  const weightCount = destinationCount * maximumCandidates;
  validateCapacity(
    id,
    'destination cell count times maximumCandidates',
    weightCount,
    1,
    MAXIMUM_WEIGHT_ROWS
  );

  const ports = [
    ['source.corners', reuse ? undefined : source.corners, 'float32x2', !reuse, 4 * sourceCount],
    ['values', props.values, 'float32', true, sourceCount],
    ['mask', props.mask, 'uint32', false, sourceCount],
    ['parameters', props.parameters, 'float32', true, 1],
    [
      'preparedWeights.indices',
      preparedWeights?.indices,
      'uint32',
      Boolean(preparedWeights),
      weightCount
    ],
    [
      'preparedWeights.areas',
      preparedWeights?.areas,
      'float32x2',
      Boolean(preparedWeights),
      weightCount
    ],
    [
      'preparedWeights.status',
      preparedWeights?.status,
      'uint32x2',
      Boolean(preparedWeights),
      destinationCount
    ],
    ['output.values', output?.values, 'float32', true, destinationCount],
    ['output.coveredArea', output?.coveredArea, 'float32', true, destinationCount],
    ['output.status', output?.status, 'uint32', true, destinationCount]
  ] as const;
  validateGraphPorts(
    id,
    Object.fromEntries(ports.map(([name, view]) => [name, view] as const)),
    Object.fromEntries(
      ports.map(
        ([name, , format, required]) =>
          [name, {viewType: 'data', formats: [format], required}] as const
      )
    )
  );
  for (const [name, view, format, , length] of ports) {
    if (view === undefined) continue;
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (name === 'source.corners' || name === 'parameters' || name.startsWith('preparedWeights.')) {
      validateViewLength(id, name, view, length);
    } else {
      validateRequirement(id, view.length >= length, `${name} must have at least ${length} rows`);
    }
  }
  const corners = reuse ? undefined : source.corners;
  const observations = [props.values, ...(props.mask ? [props.mask] : [])];
  const weights = preparedWeights ? Object.values(preparedWeights) : [];
  const outputs = Object.values(output);
  const inputs = [
    ...observations,
    props.parameters,
    ...(corners ? [corners] : []),
    ...(reuse ? weights : [])
  ];
  const writable = [...outputs, ...(!reuse ? weights : [])];
  validateRasterWritableDispatches(id, inputs, writable, [
    ...(!reuse && preparedWeights && corners ? [{inputs: [corners], outputs: weights}] : []),
    {inputs: [...observations, ...weights], outputs},
    {inputs: [props.parameters], outputs}
  ]);

  const leafCapacity = 2 ** Math.ceil(Math.log2(sourceCount));
  const levelCount = Math.log2(leafCapacity) + 1;
  return {
    corners,
    sourceCount,
    destinationCount,
    maximumCandidates,
    maximumNodeVisits,
    weightCount,
    leafCapacity,
    levelCount,
    nodeCount: 2 * leafCapacity - 1,
    views: [...inputs, ...writable]
  };
}

export type CurvilinearRemappingPlan = ReturnType<typeof validateCurvilinearRemappingProps>;
