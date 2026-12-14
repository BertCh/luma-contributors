// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

import type {
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import type {
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  getGraphViewChunks,
  validateCommandNodeBudget,
  validateSinglePackedView,
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_POINT_CLOUD_MAXIMUM_IDW_POWER,
  GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS
} from './pointcloud-limits';
import {
  planGraphChunkDispatch,
  validateGraphChunkBindingRanges,
  validateGraphChunkDispatchBindings,
  type GraphChunkDispatchPlan
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getPointCloudChunkKernelNodes,
  validatePointCloudChunkViews
} from './pointcloud-chunk-kernel-nodes';
import type {PointCloudKernelProps} from './pointcloud-kernel-nodes';
import {validatePointCloudGridParameters} from './pointcloud-grid-parameters';
import {POINT_CLOUD_RASTER_CELL_WGSL} from './pointcloud-grid-index';
import {
  getPointCloudCellSource,
  validatePointCloudGrid,
  type PointCloudRasterGrid
} from './gpu-pointcloud-surfaces';

// Exact coverage mask/support/loop reach and bitcast float32 radius squared/power divided by two.
export const GPU_POINT_CLOUD_HEIGHT_PARAMETER_LENGTH = 5;

export type GPUPointCloudHeightSettings = {
  /** Mask of accepted terrain coverage bits, defaulting to all 32 bits. */
  coverageBit?: number;
  /** Supplies numeric settings for inverse-distance weighting, with radius in grid coordinate units and the method fixed at construction. */
  interpolation?: GPUPointCloudHeightProps['interpolation'];
};

/** Pack runtime sampling settings; interpolation method and grid stay compile-time. */
export function getGPUPointCloudHeightParameterValues(
  settings: GPUPointCloudHeightSettings,
  grid: PointCloudRasterGrid
): Uint32Array {
  const identifier = 'gpu-pointcloud-height';
  validatePointCloudGrid(grid, identifier);
  validateCapacity(identifier, 'coverageBit', settings.coverageBit ?? 0xffffffff);
  const interpolation = settings.interpolation;
  const values = new Uint32Array(GPU_POINT_CLOUD_HEIGHT_PARAMETER_LENGTH);
  values[0] = settings.coverageBit ?? 0xffffffff;
  if (interpolation?.method === 'idw') {
    validatePointCloudHeightInterpolation(identifier, interpolation, grid);
    new Float32Array(values.buffer).set(
      [interpolation.radius ** 2, (interpolation.power ?? 2) / 2],
      1
    );
    values[3] = interpolation.minimumSupport ?? 1;
    values[4] = Math.ceil(interpolation.radius / grid.cellSize) + 1;
  }
  return values;
}

function validatePointCloudHeightInterpolation(
  identifier: string,
  interpolation: Extract<NonNullable<GPUPointCloudHeightProps['interpolation']>, {method: 'idw'}>,
  grid: PointCloudRasterGrid
): void {
  validateRequirement(
    identifier,
    interpolation.radius > 0 &&
      Math.fround(interpolation.radius ** 2) > 0 &&
      Number.isFinite(Math.fround(interpolation.radius ** 2)),
    'interpolation.radius must be positive with a finite nonzero float32 square'
  );
  validateMaximumCount(
    identifier,
    'interpolation.radius in cells',
    interpolation.radius / grid.cellSize,
    GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS
  );
  validateRequirement(
    identifier,
    Math.fround((interpolation.power ?? 2) / 2) > 0 &&
      (interpolation.power ?? 2) <= GPU_POINT_CLOUD_MAXIMUM_IDW_POWER,
    `interpolation.power must be positive in float32 and at most GPU_POINT_CLOUD_MAXIMUM_IDW_POWER (${GPU_POINT_CLOUD_MAXIMUM_IDW_POWER})`
  );
  validateCapacity(identifier, 'interpolation.minimumSupport', interpolation.minimumSupport ?? 1);
}

export type GPUPointCloudHeightOutput = {
  heights: GraphDataView<'float32'> | GraphVectorView<'float32'>;
  /**
   * Per-point status code: `GPU_POINT_CLOUD_HEIGHT_STATUS_VALID` (0)
   * valid sample, `..._INVALID_POINT` (1) the point is outside the grid or not finite,
   * `..._UNSUPPORTED_TERRAIN` (2) the terrain under the point is unsupported (or the interpolation
   * lacks support), `..._NONFINITE` (3) the elevation or height is nonfinite,
   * `..._PRECISION_LIMIT` (4) the extreme interpolation encountered a known precision risk.
   * Each nonzero status writes zero height.
   */
  status: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
};

export type GPUPointCloudHeightProps = {
  /** Runtime origin/cellSize, packed by getGPUPointCloudGridParameterValues; grid dimensions stay fixed. */
  gridParameters?: GraphDataView<'float32'>;
  /** Runtime coverageBit and IDW numeric settings, packed by getGPUPointCloudHeightParameterValues. */
  parameters?: GraphDataView<'uint32'>;
  id?: string;
  positions: GraphDataView<'float32x3'> | GraphVectorView<'float32x3'>;
  grid: PointCloudRasterGrid;
  terrain: GraphDataView<'float32'>;
  /** Nonzero cells are supported. For Surfaces coverage pass coverageBit: 2. */
  coverage: GraphDataView<'uint32'>;
  coverageBit?: number;
  /** Cell sampling by default; bilinear requires every positive-weight corner, IDW fills from finite supported centers inside radius. */
  interpolation?:
    | {method: 'bilinear'}
    | {method: 'idw'; radius: number; power?: number; minimumSupport?: number};
  /** Caller-owned result views; their contents are written by the graph. */
  output: GPUPointCloudHeightOutput;
};

type HeightInterpolation = NonNullable<GPUPointCloudHeightProps['interpolation']>;
type HeightInterpolationFields = HeightInterpolation &
  Partial<
    Pick<Extract<HeightInterpolation, {method: 'idw'}>, 'radius' | 'power' | 'minimumSupport'>
  >;

/** `GPUPointCloudHeight` status code: valid sample. */
export const GPU_POINT_CLOUD_HEIGHT_STATUS_VALID = 0;

/** `GPUPointCloudHeight` status code: the point is outside the grid or has a nonfinite coordinate. */
export const GPU_POINT_CLOUD_HEIGHT_STATUS_INVALID_POINT = 1;

/** `GPUPointCloudHeight` status code: unsupported terrain under the point, or too little interpolation support. */
export const GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN = 2;

/** `GPUPointCloudHeight` status code: the elevation or height is not finite in float32. */
export const GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE = 3;

/** `GPUPointCloudHeight` status code: extreme interpolation was withheld at a precision limit. */
export const GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT = 4;

const CONSTRUCTION_FIELDS = [
  'gridParameters',
  'parameters',
  'id',
  'positions',
  'grid',
  'terrain',
  'coverage',
  'coverageBit',
  'interpolation',
  'output'
] as const satisfies readonly (keyof GPUPointCloudHeightProps)[];
const OUTPUT_FIELDS = [
  'heights',
  'status'
] as const satisfies readonly (keyof GPUPointCloudHeightProps['output'])[];

const GRID_FIELDS = [
  'origin',
  'cellSize',
  'width',
  'height',
  'rowDirection',
  'cellMembership'
] as const satisfies readonly (keyof PointCloudRasterGrid)[];
const INTERPOLATION_FIELDS = [
  'method',
  'radius',
  'power',
  'minimumSupport'
] as const satisfies readonly (keyof HeightInterpolationFields)[];
type HeightInterpolationSnapshot<Interpolation extends HeightInterpolation = HeightInterpolation> =
  Interpolation extends unknown
    ? Readonly<
        Pick<Interpolation, Extract<(typeof INTERPOLATION_FIELDS)[number], keyof Interpolation>>
      >
    : never;

type GPUPointCloudHeightSnapshot = Readonly<
  Pick<
    GPUPointCloudHeightProps,
    Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output' | 'grid' | 'interpolation'>
  > & {
    grid: Readonly<Pick<PointCloudRasterGrid, (typeof GRID_FIELDS)[number]>>;
    interpolation?: HeightInterpolationSnapshot;
    output: Readonly<Pick<GPUPointCloudHeightProps['output'], (typeof OUTPUT_FIELDS)[number]>>;
  }
>;

const HEIGHT_INTERPOLATION_WGSL = /* wgsl */ `
const MAXIMUM_TERRAIN_ELEVATION: f32 = 0x1.fffffep127f;
const HALF_MAXIMUM_TERRAIN_ELEVATION: f32 = 0x1.fffffep126f;
// Spacing between adjacent values at the float32 elevation endpoint, before halving.
const TERRAIN_ENDPOINT_ULP: f32 = 0x1p104f;

fn halveTerrainElevation(value: f32) -> f32 {
  let word = bitcast<u32>(value);
  if ((word & 0x7f800000u) >= 0x01000000u) {
    // Rebase the exponent so fast math cannot move the halving after a weighted addition.
    return bitcast<f32>(word - 0x00800000u);
  }
  return value * 0.5;
}

fn restoreTerrainElevation(halfElevation: f32, minimum: f32, maximum: f32) -> f32 {
  if (!isFiniteValue(halfElevation)) { return halfElevation; }
  // Positive weights bound the elevation by the support. Clamp only after all signed
  // contributions, so rounding near the endpoints cannot overflow on restoration.
  let bounded = clamp(halfElevation, halveTerrainElevation(minimum), halveTerrainElevation(maximum));
  let word = bitcast<u32>(bounded);
  if ((word & 0x7f800000u) != 0u) {
    return bitcast<f32>(word + 0x00800000u);
  }
  return bounded * 2.0;
}
`;

const HEIGHT_INTERPOLATION_STATE_WGSL = /* wgsl */ `
var useScaledElevation = false;
var minimumTerrainElevation = MAXIMUM_TERRAIN_ELEVATION;
var maximumTerrainElevation = -MAXIMUM_TERRAIN_ELEVATION;
`;

function getHeightInterpolationSampleSource(accumulator: 'elevation' | 'meanElevation'): string {
  return /* wgsl */ `
minimumTerrainElevation = min(minimumTerrainElevation, terrainElevation);
maximumTerrainElevation = max(maximumTerrainElevation, terrainElevation);
// With bounded normalized weights, taps in the lower half of the float32 range have ample headroom.
// Switch once and keep the half-scale units even when later taps cancel the extreme values.
if (!useScaledElevation && abs(terrainElevation) > HALF_MAXIMUM_TERRAIN_ELEVATION) {
  ${accumulator} = halveTerrainElevation(${accumulator});
  useScaledElevation = true;
}
var interpolationElevation = terrainElevation;
if (useScaledElevation) {
  interpolationElevation = halveTerrainElevation(terrainElevation);
}
`;
}

/**
 * Height above ground, preserving negative heights. Positions, heights and status accept identical
 * ordered chunk lengths; terrain/coverage stay resident. Per-frame: parameters, gridParameters
 * (origin/cellSize) and input contents. Compile-time: grid dimensions/row direction, interpolation
 * method and chunk topology. IDW reach remains bounded by
 * GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS when packing parameters.
 * At extreme magnitudes, status 4 withholds mixed-sign bilinear results less than one endpoint ULP
 * from zero when support contains a nonzero elevation below that ULP (2^104). It also withholds
 * nonconstant scaled IDW results when rescaling erases the previous total or either positive
 * addend rounds away in the combined weight.
 * These checks flag specific precision risks. Interpolation still uses float32 arithmetic.
 */
export class GPUPointCloudHeight implements GPUCommandNodeProducer {
  readonly props: GPUPointCloudHeightSnapshot;
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunkPlan: GraphChunkDispatchPlan;
  constructor(inputProps: GPUPointCloudHeightProps) {
    this.props = inputProps;
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = captured.id ?? 'gpu-pointcloud-height';
    validateRequirement(
      this.id,
      captured.output !== undefined && captured.output !== null,
      'output must be given'
    );
    const grid = captureConstructionFields(captured.grid, GRID_FIELDS);
    const suppliedInterpolation: HeightInterpolationFields | undefined = captured.interpolation;
    // Capture all fields in order without reading method in advance to select a branch.
    const interpolation =
      suppliedInterpolation &&
      (captureConstructionFields(
        suppliedInterpolation,
        INTERPOLATION_FIELDS
      ) as HeightInterpolationSnapshot);
    const props = Object.freeze({
      ...captured,
      grid: Object.freeze({
        ...grid,
        origin: Object.freeze([grid.origin[0], grid.origin[1]] as const)
      }),
      interpolation,
      output: captureConstructionFields(captured.output, OUTPUT_FIELDS)
    });
    this.props = props;
    validatePointCloudGrid(props.grid, this.id);
    validatePointCloudGridParameters(this.id, props.gridParameters);
    if (props.interpolation?.method === 'idw')
      validatePointCloudHeightInterpolation(this.id, props.interpolation, props.grid);
    if (props.parameters) {
      validateSinglePackedView(props.parameters, ['uint32'], `${this.id} parameters`);
      validateViewLength(
        this.id,
        'parameters',
        props.parameters,
        GPU_POINT_CLOUD_HEIGHT_PARAMETER_LENGTH
      );
    }
    validateSinglePackedView(props.terrain, ['float32'], `${this.id} terrain`);
    validateSinglePackedView(props.coverage, ['uint32'], `${this.id} coverage`);
    for (const [name, view, format] of [
      ['positions', props.positions, 'float32x3'],
      ['heights', props.output.heights, 'float32'],
      ['status', props.output.status, 'uint32']
    ] as const)
      for (const chunk of getGraphViewChunks(view))
        validateSinglePackedView(chunk, [format], `${this.id} ${name}`);
    this.chunkPlan = planGraphChunkDispatch(this.id, {
      positions: props.positions,
      heights: props.output.heights,
      status: props.output.status
    });
    validatePointCloudChunkViews(
      this.id,
      this.chunkPlan,
      ['positions'],
      ['heights', 'status'],
      {
        terrain: props.terrain,
        coverage: props.coverage,
        parameters: props.parameters,
        gridParameters: props.gridParameters
      },
      [
        {
          inputNames: ['positions'],
          outputNames: ['heights', 'status'],
          inputs: {
            terrain: props.terrain,
            coverage: props.coverage,
            parameters: props.parameters,
            gridParameters: props.gridParameters
          }
        }
      ]
    );
    this.estimatedCommandNodeCount = 1 + this.chunkPlan.nonemptyChunkCount;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    const cells = props.grid.width * props.grid.height;
    validateViewLength(this.id, 'terrain', props.terrain, cells);
    validateViewLength(this.id, 'coverage', props.coverage, cells);
    validateViewLength(this.id, 'heights', props.output.heights, props.positions.length);
    validateViewLength(this.id, 'status', props.output.status, props.positions.length);
    validateCapacity(this.id, 'coverageBit', props.coverageBit ?? 0xffffffff);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      positions,
      grid,
      terrain,
      coverage,
      interpolation,
      output: {heights, status}
    } = this.props;
    if (!this.chunkPlan.nonemptyChunkCount) return [];
    validateGraphChunkDispatchBindings(graph, this.id, this.chunkPlan);
    validateGraphChunkBindingRanges(graph, this.id, {
      terrain,
      coverage,
      parameters: this.props.parameters,
      gridParameters: this.props.gridParameters
    });
    const coverageMask = this.props.parameters
      ? 'readParameters(0u)'
      : `${this.props.coverageBit ?? 0xffffffff}u`;
    const supported = `(readCoverage(sampleIndex)&${coverageMask})!=0u && isFiniteValue(terrainElevation)`;
    let sample = `elevation = readTerrain(cellIndex);
if ((readCoverage(cellIndex) & ${coverageMask}) == 0u || !isFiniteValue(elevation)) { writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN}u); return; }`;
    if (interpolation?.method === 'bilinear')
      sample = `
${HEIGHT_INTERPOLATION_STATE_WGSL}
let centered=coordinate-vec2f(0.5);let lower=vec2i(floor(centered));let fraction=fract(centered);
var valid=true;
var hasSmallTerrainTap = false;
for(var vertical=0;vertical<2;vertical++){for(var horizontal=0;horizontal<2;horizontal++){
 let weight=select(1.0-fraction.x,fraction.x,horizontal==1)*select(1.0-fraction.y,fraction.y,vertical==1);
 if(weight==0.0){continue;}let location=lower+vec2i(horizontal,vertical);
 if(any(location<vec2i(0))||any(location>=vec2i(${grid.width},${grid.height}))){valid=false;continue;}
 let sampleIndex=u32(location.y)*${grid.width}u+u32(location.x);
 let terrainElevation=readTerrain(sampleIndex);
 if(!(${supported})){valid=false;continue;}
 let terrainMagnitude = bitcast<u32>(terrainElevation) & 0x7fffffffu;
 hasSmallTerrainTap = hasSmallTerrainTap ||
   (terrainMagnitude != 0u && terrainMagnitude < bitcast<u32>(TERRAIN_ENDPOINT_ULP));
 ${getHeightInterpolationSampleSource('elevation')}
 elevation+=weight*interpolationElevation;
}}
if(!valid){writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN}u);return;}
if(useScaledElevation){
 if (hasSmallTerrainTap && minimumTerrainElevation < 0.0 && maximumTerrainElevation > 0.0 &&
     abs(elevation) < TERRAIN_ENDPOINT_ULP * 0.5) {
   writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT}u); return;
 }
 elevation=restoreTerrainElevation(elevation, minimumTerrainElevation, maximumTerrainElevation);
}`;
    if (interpolation?.method === 'idw') {
      const reach = this.props.gridParameters
        ? '(i32(ceil(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0))) + 1)'
        : this.props.parameters
          ? 'i32(readParameters(4u))'
          : Math.ceil(interpolation.radius / grid.cellSize) + 1;
      const radiusSquared = this.props.parameters
        ? 'bitcast<f32>(readParameters(1u))'
        : Math.fround(interpolation.radius ** 2);
      const halfPower = this.props.parameters
        ? 'bitcast<f32>(readParameters(2u))'
        : Math.fround((interpolation.power ?? 2) / 2);
      const minimumSupport = this.props.parameters
        ? 'readParameters(3u)'
        : `${interpolation.minimumSupport ?? 1}u`;
      const idwSample = (scaled: boolean) => /* wgsl */ `
${scaled ? `${HEIGHT_INTERPOLATION_STATE_WGSL}\nvar lostPositiveWeight = false;` : ''}
let center=vec2i(${grid.cellMembership === 'exact' ? 'cell' : 'floor(coordinate)'});var meanElevation=0.0;var totalWeight=0.0;var minimumSquaredDistance=3.402823e38;var support=0u;var exact=false;
for(var row=max(0,center.y-${reach});row<=min(${grid.height - 1},center.y+${reach});row++){
 for(var column=max(0,center.x-${reach});column<=min(${grid.width - 1},center.x+${reach});column++){
  let sampleIndex=u32(row)*${grid.width}u+u32(column);
  let terrainElevation=readTerrain(sampleIndex);
  if(!(${supported})){continue;}
  let difference=(vec2f(f32(column),f32(row))+vec2f(0.5)-coordinate)*${this.props.gridParameters ? 'readGridParameters(3u)' : Math.fround(grid.cellSize)};
  let distanceSquared=dot(difference,difference);if(distanceSquared>${radiusSquared}){continue;}
  support++;if(distanceSquared==0.0){exact=true;elevation=terrainElevation;continue;}
  ${
    scaled
      ? ''
      : `if (abs(terrainElevation) > HALF_MAXIMUM_TERRAIN_ELEVATION) {
    needsScaledElevation = true;
    break;
  }`
  }
  // Normalize to the closest sample so near-centre queries cannot overflow inverse powers.
  if(distanceSquared<minimumSquaredDistance){
   ${
     scaled
       ? `let rescaledWeight=totalWeight*pow(getScaledQuotient(distanceSquared,minimumSquaredDistance,1.0,0),${halfPower});
   lostPositiveWeight = lostPositiveWeight || (totalWeight > 0.0 && rescaledWeight == 0.0);
   totalWeight=rescaledWeight;`
       : `totalWeight*=pow(getScaledQuotient(distanceSquared,minimumSquaredDistance,1.0,0),${halfPower});`
   }
   minimumSquaredDistance=distanceSquared;
  }
  let weight=pow(getScaledQuotient(minimumSquaredDistance,distanceSquared,1.0,0),${halfPower});
  let combinedWeight=totalWeight+weight;
  ${
    scaled
      ? `let combinedWeightWord = bitcast<u32>(combinedWeight);
  let previousWeightWord = bitcast<u32>(totalWeight);
  let newWeightWord = bitcast<u32>(weight);
  lostPositiveWeight = lostPositiveWeight ||
    (newWeightWord != 0u && combinedWeightWord == previousWeightWord) ||
    (previousWeightWord != 0u && combinedWeightWord == newWeightWord);
  ${getHeightInterpolationSampleSource('meanElevation')}`
      : ''
  }
  meanElevation=meanElevation*(totalWeight/combinedWeight)+${scaled ? 'interpolationElevation' : 'terrainElevation'}*(weight/combinedWeight);
  totalWeight=combinedWeight;
 }
 ${scaled ? '' : 'if (needsScaledElevation) { break; }'}
}
${scaled ? '' : 'if (!needsScaledElevation) {'}
let valid=exact||(support>=${minimumSupport}&&totalWeight>0.0);
if(!valid){writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN}u);return;}
if(!exact){
 ${
   scaled
     ? `if (useScaledElevation && lostPositiveWeight && minimumTerrainElevation != maximumTerrainElevation) {
   writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT}u); return;
 }`
     : ''
 }
 elevation=meanElevation;
 ${scaled ? 'if(useScaledElevation){elevation=restoreTerrainElevation(elevation, minimumTerrainElevation, maximumTerrainElevation);}' : ''}
}
${scaled ? '' : '}'}
`;
      sample = `${
        this.props.gridParameters
          ? `let radiusSquared = ${radiusSquared};
if (!(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0) <= ${GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS}.0)) { writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_UNSUPPORTED_TERRAIN}u); return; }`
          : ''
      }
// Keep the ordinary weight calculation independent of the precision diagnostics.
var needsScaledElevation = false;
{
 ${idwSample(false)}
}
if (needsScaledElevation) {
 ${idwSample(true)}
}`;
    }
    const kernelProps: PointCloudKernelProps = {
      id: this.id,
      length: positions.length,
      inputs: {
        positions: getGraphViewChunks(positions)[0],
        terrain,
        coverage,
        ...(this.props.parameters ? {parameters: this.props.parameters} : {}),
        ...(this.props.gridParameters ? {gridParameters: this.props.gridParameters} : {})
      },
      outputs: {heights: getGraphViewChunks(heights)[0], status: getGraphViewChunks(status)[0]},
      declarations:
        IS_FINITE_VALUE_WGSL +
        (grid.cellMembership === 'exact' ? POINT_CLOUD_RASTER_CELL_WGSL : '') +
        (interpolation ? HEIGHT_INTERPOLATION_WGSL : ''),
      body: `let position = readPositions(index);
${getPointCloudCellSource(grid, 'position', Boolean(this.props.gridParameters))}
writeHeights(index, 0.0);
if (!inside || !isFiniteValue(position.x) || !isFiniteValue(position.y) || !isFiniteValue(position.z)) { writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_INVALID_POINT}u); return; }
var elevation=0.0;
${sample}
let height=position.z-elevation;
// The signed difference can still overflow after a finite interpolation.
if(!isFiniteValue(elevation)||!isFiniteValue(height)){writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_NONFINITE}u);return;}
writeHeights(index,height);writeStatus(index, ${GPU_POINT_CLOUD_HEIGHT_STATUS_VALID}u);`
    };
    return getPointCloudChunkKernelNodes(graph, {...kernelProps, plan: this.chunkPlan});
  }
}
