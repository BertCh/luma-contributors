// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  assertCompatibleGPUVerticalDatums,
  type GPUTerrainHeightReference,
  type GPUVerticalDatumMetadata
} from '../../analysis-core/contracts/vertical-datum';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPolygonAttributeBurn,
  type GPUPolygonAttributeBurnOutput,
  type GPUPolygonAttributeBurnSource
} from '../../raster-analysis/polygon-attribute-burn/index';
import {getGPUPolygonRasterizationParameterValues} from '../../raster-analysis/polygon-rasterization/index';
import {
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {getCenteredIntegerCalibration} from '../../raster-analysis/band-calibration/band-calibration-encoding';
import {getStaticInundationElevationNodes} from '../static-inundation/static-inundation-elevation';
import {GPUUrbanSurface} from './gpu-urban-surface';

const STATUS_FIELDS = ['complete', 'candidateOverflow'] as const;
// Two interleaved float32 words per cell in the optional ground/canopy scratch binding.
const MAXIMUM_CELLS_WITH_CANOPY = 0x7fffffff;

/** Caller-owned DSM destinations with one row per cell in grid order. */
export type GPUUrbanSurfaceOutput = {
  /** Finite surface elevation where valid, NaN elsewhere. */
  values: GraphDataView<'float32'>;
  /** One for a usable DSM cell, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  status: {
    /** One if the burn completed on the declared grid and the DSM was published under the no-data rule. */
    complete: GraphDataView<'uint32'>;
    /** One if footprint rasterization exceeded its scanline crossing capacity. */
    candidateOverflow: GraphDataView<'uint32'>;
  };
};

export type GPUUrbanSurfaceFootprints = Omit<
  Extract<GPUPolygonAttributeBurnSource, {overlapPolicy: 'maximum'}>,
  'overlapPolicy'
> & {
  /** One float32 height per feature. NaN, infinity and masked rows are missing observations. */
  heights: GraphDataView<'float32'>;
  /** `ground` adds the local DEM cell elevation. `absolute` uses the roof elevation directly. */
  heightReference: GPUTerrainHeightReference;
  /** Optional per-feature keep flags. */
  mask?: GraphDataView<'uint32'>;
  /** Datum of absolute roof elevations when known. */
  verticalDatum?: string;
};

export type GPUUrbanSurfaceRecipeProps = {
  id?: string;
  /** Shared raster lattice for the DEM, optional canopy band, footprint burn and DSM. */
  grid: GPURasterMetadata;
  /** Bare-earth elevation and, when known, its vertical datum. */
  elevation: GPURasterBand & GPUVerticalDatumMetadata;
  /** Optional height above the local DEM, sampled on the same grid and in the same vertical units. */
  canopyHeight?: GPURasterBand;
  /** GeoArrow polygon views and one height convention for the whole feature column. */
  footprints: GPUUrbanSurfaceFootprints;
  output: GPUUrbanSurfaceOutput;
};

export type GPUUrbanSurfaceRecipeResult = GPURecipeResult<
  GPUUrbanSurfaceOutput & {band: GPURasterBufferBand<'float32'> & GPUVerticalDatumMetadata},
  {footprintHeights: GPURasterBufferBand<'float32'>}
> & {grid: GPURasterMetadata};

/**
 * Rasterizes footprint heights by cell-center coverage and composes an absolute DSM. The DEM
 * must be valid. Missing roofs and canopy cells contribute nothing. Finite above-ground heights
 * below zero and roofs below the DEM cannot lower the surface. An incomplete or misaligned
 * footprint burn withholds the entire DSM. A sum above the largest finite float32 value
 * invalidates its own cell.
 *
 * Integer bands apply native no-data and validity before rebasing. With a nonzero float32 scale,
 * observations outside the exact integer delta range (±2^24), or with nonfinite calibrated
 * values, become missing in that band and clear its named calibration stage's `complete` flag.
 *
 * The four polygon placement words must be exactly representable in float32. The inherited
 * polygon burn includes centers on the left edge of a horizontal span and excludes centers on
 * its right edge. GDAL assigns the opposite ownership when the edges pass through centers.
 *
 * Grid, band metadata, footprint convention, view layouts and crossing capacity are fixed at
 * declaration. Sample values, validity masks, footprint geometry and rasterization parameter
 * words are per-frame. Populate `footprints.parameters` using
 * `getGPUPolygonRasterizationParameterValues(grid)` for every submission.
 * Pass the result's `grid` and `outputs.band` to downstream terrain contributors on this graph.
 */
export function addUrbanSurfaceRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUUrbanSurfaceRecipeProps
): GPUUrbanSurfaceRecipeResult {
  return addPreparedRecipe(graph, props, declareUrbanSurfaceRecipe);
}

function declareUrbanSurfaceRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUUrbanSurfaceRecipeProps
): GPUUrbanSurfaceRecipeResult {
  const id = props.id ?? 'urban-surface';
  validateRequirement(
    id,
    Array.isArray(props.grid?.affine),
    'grid.affine must be six finite values'
  );
  const grid = snapshotRasterGrid(props.grid);
  const cellCount = validateRasterGrid(id, grid);
  const [stepX, shearX, originX, shearY, stepY, originY] = grid.affine;
  validateRequirement(
    id,
    shearX === 0 && shearY === 0 && stepX > 0 && stepY !== 0,
    'grid.affine must be axis-aligned with positive x step and nonzero y step'
  );
  const placement = getGPUPolygonRasterizationParameterValues(grid);
  validateRequirement(
    id,
    placement.every(Number.isFinite) && placement[2] > 0 && placement[3] !== 0,
    'grid.affine must pack to finite float32 placement with positive x step and nonzero y step'
  );
  // Any placement rounding can move a center across a footprint edge. Check the signed steps
  // and the scan converter's lower-left origin, including the half-cell shift for point pixels.
  const cornerShift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  const cornerX = originX + cornerShift * stepX;
  const cornerY = originY + cornerShift * stepY;
  const lowerY = stepY < 0 ? cornerY + grid.height * stepY : cornerY;
  validateRequirement(
    id,
    placement[0] === cornerX &&
      placement[1] === lowerY &&
      placement[2] === stepX &&
      placement[3] === stepY,
    'grid.affine polygon placement origin and steps must be exactly representable in float32'
  );
  if (props.canopyHeight !== undefined) {
    validateMaximumCount(
      id,
      'grid cell count with canopyHeight',
      cellCount,
      MAXIMUM_CELLS_WITH_CANOPY
    );
  }
  const elevation = captureBand(id, 'elevation', props.elevation, grid);
  const canopy =
    props.canopyHeight === undefined
      ? undefined
      : captureBand(id, 'canopyHeight', props.canopyHeight, grid);
  const groundCalibration =
    elevation.format === 'float32'
      ? undefined
      : getCenteredIntegerCalibration(
          elevation.format,
          elevation.scale ?? 1,
          elevation.offset ?? 0
        );
  const canopyCalibration =
    canopy && canopy.format !== 'float32'
      ? getCenteredIntegerCalibration(canopy.format, canopy.scale ?? 1, canopy.offset ?? 0)
      : undefined;
  if (groundCalibration)
    validateFiniteNumber(id, 'elevation centered offset', groundCalibration.offset);
  if (canopyCalibration)
    validateFiniteNumber(id, 'canopyHeight centered offset', canopyCalibration.offset);

  validateRequirement(
    id,
    props.footprints?.polygons != null,
    'footprints.polygons must provide GeoArrow geometry'
  );
  const footprints = captureConstructionFields(props.footprints, [
    'polygons',
    'heights',
    'heightReference',
    'verticalDatum',
    'mask',
    'parameters',
    'crossingCapacity',
    'spatialContext'
  ]);
  const polygons = captureConstructionFields(footprints.polygons, [
    'positions',
    'featureOffsets',
    'polygonOffsets',
    'ringOffsets'
  ]);
  const {heightReference} = footprints;
  validateRequirement(
    id,
    heightReference === 'ground' || heightReference === 'absolute',
    'footprints.heightReference must be ground or absolute'
  );
  if (heightReference === 'absolute') {
    assertCompatibleGPUVerticalDatums(
      id,
      footprints.verticalDatum,
      elevation.verticalDatum,
      'footprints'
    );
  }

  validateRequirement(
    id,
    props.output?.status != null,
    'output.status must provide complete and candidateOverflow'
  );
  const destinations = captureConstructionFields(props.output, ['values', 'validity', 'status']);
  const status = captureWritableStatusFields(id, destinations.status, STATUS_FIELDS);
  const output = Object.freeze({
    values: destinations.values,
    validity: destinations.validity,
    status
  });
  validateSinglePackedView(output.values, ['float32'], `${id} output.values`);
  validateViewLength(id, 'output.values', output.values, cellCount);
  validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
  validateViewLength(id, 'output.validity', output.validity, cellCount);
  for (const name of STATUS_FIELDS) {
    validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`);
    validateViewLength(id, `output.status.${name}`, status[name], 1);
  }
  const valueViews = {'output.values': output.values, 'output.validity': output.validity};
  const statusViews = {
    'output.status.complete': status.complete,
    'output.status.candidateOverflow': status.candidateOverflow
  };
  const outputViews = {...valueViews, ...statusViews};
  const bandViews = [
    ...getRasterBandViews(elevation),
    ...(canopy ? getRasterBandViews(canopy) : [])
  ];
  validateGraphOutputsDisjointFromInputs(id, outputViews, [
    ...bandViews,
    footprints.heights,
    footprints.mask,
    footprints.parameters,
    ...Object.values(polygons)
  ]);
  validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
  validateDisjointWritableViews(id, valueViews, {strictAlignedBindings: true});
  validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
  validateWritableBuffersDisjointFromReadOnly(id, valueViews, {
    'output.status.complete': status.complete
  });
  validateRasterStorageBindings(graph, id, [...bandViews, ...Object.values(outputViews)], {
    'footprint values or validity': cellCount * 4,
    'expected grid placement': placement.byteLength,
    ...(groundCalibration || canopyCalibration
      ? {'native raster calibration values or validity': cellCount * 4}
      : {}),
    ...(canopy ? {'ground and canopy pairs': cellCount * 8} : {})
  });

  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const burnOutput: GPUPolygonAttributeBurnOutput = {
    values: scratch('footprint-values', 'float32', cellCount),
    validity: scratch('footprint-validity', 'uint32', cellCount),
    status: {
      complete: scratch('footprint-complete', 'uint32', 1),
      candidateOverflow: scratch('footprint-overflow', 'uint32', 1)
    }
  };
  const burn = new GPUPolygonAttributeBurn({
    id: `${id}-internal-footprints`,
    grid,
    attributes: footprints.heights,
    mask: footprints.mask,
    source: {
      overlapPolicy: 'maximum',
      polygons,
      crossingCapacity: footprints.crossingCapacity,
      parameters: footprints.parameters,
      spatialContext: footprints.spatialContext
    },
    output: burnOutput
  });
  const groundSource =
    groundCalibration &&
    getStaticInundationElevationNodes(
      graph,
      `${id}-internal-ground`,
      grid,
      elevation,
      groundCalibration
    );
  const canopySource =
    canopy &&
    canopyCalibration &&
    getStaticInundationElevationNodes(
      graph,
      `${id}-internal-canopy`,
      grid,
      canopy,
      canopyCalibration
    );
  const surface = new GPUUrbanSurface({
    id,
    grid,
    elevation: groundSource?.band ?? elevation,
    canopy: canopySource?.band ?? canopy,
    burn: burnOutput,
    heightReference,
    expectedPlacement: placement,
    parameters: footprints.parameters,
    output
  });
  validateCommandNodeBudget(
    id,
    burn.estimatedCommandNodeCount +
      surface.estimatedCommandNodeCount +
      (groundSource?.nodes.length ?? 0) +
      (canopySource?.nodes.length ?? 0)
  );
  const builder = new RecipeBuilder(graph);
  builder.add(burn);
  if (groundSource) builder.addGlue('elevation-calibration', groundSource.nodes);
  if (canopySource) builder.addGlue('canopy-calibration', canopySource.nodes);
  builder.add(surface);
  const band = Object.freeze({
    id,
    format: 'float32' as const,
    storage: Object.freeze({kind: 'buffer' as const, values: output.values}),
    validity: output.validity,
    verticalDatum: elevation.verticalDatum
  });
  return {
    contributors: builder.contributors,
    grid,
    outputs: {...output, band},
    intermediates: {footprintHeights: burn.band},
    status: {
      stages: [
        {stage: 'footprint-burn', status: burnOutput.status},
        ...(groundSource?.complete
          ? [{stage: 'elevation-calibration', status: {complete: groundSource.complete}}]
          : []),
        ...(canopySource?.complete
          ? [{stage: 'canopy-calibration', status: {complete: canopySource.complete}}]
          : []),
        {stage: 'urban-surface', status}
      ]
    }
  };
}

function captureBand(
  id: string,
  name: string,
  band: GPURasterBand & GPUVerticalDatumMetadata,
  grid: GPURasterMetadata
) {
  validateRequirement(id, band?.storage != null, `${name} must provide a raster band with storage`);
  const captured = Object.freeze(snapshotRasterBand(band));
  const label = `${id} ${name}`;
  if (captured.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, captured.scale);
  if (captured.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, captured.offset);
  if (captured.storage.kind === 'texture') {
    validateRasterTextureBand(label, captured, grid);
  } else {
    new GPURaster({id: label, metadata: grid, bands: [captured]});
  }
  return captured;
}
