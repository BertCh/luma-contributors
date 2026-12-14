// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TerrainAtLeastOne} from './terrain-output';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridWGSL,
  writeRasterGridPrefix
} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  validateParameterTarget,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal,
  validateRasterParameters
} from '../../raster-analysis/raster-band-utils';

const OPERATION = 'GPUTerrainHydrologicIndices';

const HYDROLOGIC_INDICES_WGSL = /* wgsl */ `
fn getContourWidth(ground: vec2<f32>) -> f32 {
  if (ground.x > 0.0 && ground.y > 0.0 && isFiniteValue(ground.x) && isFiniteValue(ground.y)) {
    let column = frexp(ground.x);
    let row = frexp(ground.y);
    let exponent = column.exp + row.exp;
    // The significand product is in [0.25, 1). Scale before multiplying when
    // the product could overflow or fall below the normal float32 range.
    if (exponent > 128 || exponent < -124) {
      let halfExponent = exponent >> 1u;
      let remainder = exponent - 2 * halfExponent;
      let significand = ldexp(column.fract * row.fract, remainder);
      return ldexp(sqrt(significand), halfExponent);
    }
  }
  return sqrt(ground.x * ground.y);
}

fn getWetnessIndex(area: f32, contourWidth: f32, tangent: f32) -> f32 {
  if (contourWidth > 0.0 && isFiniteValue(contourWidth)) {
    // Resolve these limits before division can round a positive area to zero.
    if (area <= 0.0) { return -getInfinity(); }
    if (tangent == 0.0) { return getInfinity(); }
    if (tangent > 0.0 && isFiniteValue(tangent)) {
      let exponent = frexp(area).exp - frexp(contourWidth).exp;
      // Avoid forming specific catchment area if it could overflow or flush to zero.
      if (exponent >= 128 || exponent <= -126) {
        return log(area) - log(contourWidth) - log(tangent);
      }
    }
  }
  let catchment = area / contourWidth;
  // WGSL leaves division by zero and log(0) unspecified, so write the limits explicitly.
  if (catchment <= 0.0) { return -getInfinity(); }
  if (tangent > 0.0) {
    if (isFiniteValue(catchment) && isFiniteValue(tangent)) {
      let exponent = frexp(catchment).exp - frexp(tangent).exp;
      // The significand ratio is in (0.5, 2). Avoid forming a quotient that could
      // overflow or be flushed to zero as a subnormal.
      if (exponent >= 128 || exponent <= -126) {
        return log(catchment) - log(tangent);
      }
    }
    return log(catchment / tangent);
  }
  return getInfinity();
}

struct StreamPowerOperand {
  significand: f32,
  exponent: i32,
}

fn splitStreamPowerOperand(value: f32) -> StreamPowerOperand {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    // Decode a nonzero subnormal as an integer multiple of 2^-149.
    let signedMagnitude = select(f32(magnitude), -f32(magnitude), (bits & 0x80000000u) != 0u);
    let parts = frexp(signedMagnitude);
    return StreamPowerOperand(parts.fract, parts.exp - 149i);
  }
  let parts = frexp(value);
  return StreamPowerOperand(parts.fract, parts.exp);
}

fn getStreamPowerIndex(area: f32, contourWidth: f32, tangent: f32, catchment: f32) -> f32 {
  // The kernel already checked that area is finite. Check for zero by bits so nonzero
  // subnormals have a chance to reach the scaled path if the device retains them.
  let widthBits = bitcast<u32>(contourWidth);
  if ((bitcast<u32>(area) & 0x7fffffffu) != 0u && widthBits > 0u && widthBits < 0x7f800000u &&
      isFiniteValue(tangent)) {
    let areaParts = splitStreamPowerOperand(area);
    let widthParts = splitStreamPowerOperand(contourWidth);
    let catchmentExponent = areaParts.exponent - widthParts.exponent;
    // A significand ratio at least one raises the normalized exponent by one.
    let normalizedExponent = catchmentExponent +
      select(0, 1, abs(areaParts.significand) >= widthParts.significand);
    if (normalizedExponent > 128 || normalizedExponent <= -126) {
      // Preserve the sign of zero even if the rounded catchment is infinite.
      if ((bitcast<u32>(tangent) & 0x7fffffffu) == 0u) { return area * tangent; }
      let slope = splitStreamPowerOperand(tangent);
      let power = frexp((areaParts.significand / widthParts.significand) * slope.significand);
      let exponent = catchmentExponent + slope.exponent + power.exp;
      if (exponent > 128) { return select(-getInfinity(), getInfinity(), areaParts.significand > 0.0); }
      return ldexp(power.fract, exponent);
    }
  }
  return catchment * tangent;
}
`;

/** Number of float32 values read from `GPUTerrainHydrologicIndicesProps.parameters`. */
export const GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH = 8;

/** Default lower bound of `tan(beta)` used by the indices. */
export const GPU_TERRAIN_HYDROLOGIC_INDICES_DEFAULT_MINIMUM_SLOPE = 0.001;

/**
 * CPU-side description packed by {@link getGPUTerrainHydrologicIndicesParameterValues}.
 *
 * Cell sizes and the latitude band come from the grid passed next to it: with `cellSizeMode`
 * `'uniform'` the cell size is in projected meters; with `'web-mercator'` (equatorial meters) or
 * `'geographic'` (degrees) the ground spacing is evaluated per row from the grid's row edges
 * (latitude-dependent cell width), for both the slope and the contour width.
 */
export type GPUTerrainHydrologicIndicesSettings = {
  /**
   * Lower bound applied to `tan(beta)` before the indices are formed, so filled flats do not give
   * an infinite wetness index. Negative or non-finite values act as 0 (no clamp: zero slopes give
   * `+Infinity` wetness and zero stream power). Defaults to
   * {@link GPU_TERRAIN_HYDROLOGIC_INDICES_DEFAULT_MINIMUM_SLOPE} (0.001, about 0.06 degrees).
   */
  minimumSlope?: number;
};

/**
 * Packs `[cellSizeX, cellSizeY, northEdge, southEdge, minimumSlope, 0, 0, 0]`, with the cell size
 * and the row-edge world y taken from `grid`.
 *
 * @throws If `target` holds fewer than 8 values.
 */
export function getGPUTerrainHydrologicIndicesParameterValues(
  settings: GPUTerrainHydrologicIndicesSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(
    'getGPUTerrainHydrologicIndicesParameterValues',
    target,
    GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH
  );
  writeRasterGridPrefix(target, grid);
  target[4] = settings.minimumSlope ?? GPU_TERRAIN_HYDROLOGIC_INDICES_DEFAULT_MINIMUM_SLOPE;
  target[5] = 0;
  target[6] = 0;
  target[7] = 0;
  return target;
}

/** Caller-owned outputs of {@link GPUTerrainHydrologicIndices}; at least one is required. */
export type GPUTerrainHydrologicIndicesOutput = TerrainAtLeastOne<{
  /** Tangent of the steepest D8 descent (rise over run, dimensionless), clamped to `minimumSlope`. Presence is compile-time. */
  descentTangent?: GraphDataView<'float32'>;
  /** Specific catchment area `a = A / b` in meters. Presence is compile-time. */
  specificCatchmentArea?: GraphDataView<'float32'>;
  /** Topographic wetness index `ln(a / tan(beta))`. Presence is compile-time. */
  wetnessIndex?: GraphDataView<'float32'>;
  /** Stream power index `a * tan(beta)` in meters. Presence is compile-time. */
  streamPowerIndex?: GraphDataView<'float32'>;
}>;

/**
 * Properties for {@link GPUTerrainHydrologicIndices}.
 *
 * Compile-time: `grid` size, `cellSizeMode`, the elevation format and calibration, and which
 * outputs are provided. Per-frame: the contents of `elevation`, `accumulation`, and `parameters`.
 * Outputs never share a buffer with an input or with each other.
 */
export type GPUTerrainHydrologicIndicesProps = {
  /** Prefix for node and transient IDs. Defaults to `'terrain-hydrologic-indices'`. Compile-time. */
  id?: string;
  /** Raster grid: its width and height size the kernels. */
  grid: GPURasterMetadata;
  /**
   * Routing surface the slope is measured on, normally the `filledElevation` of
   * `GPUTerrainFlow` (or the raw DEM when it was not filled). Validity, nodata, scale and offset
   * are honored.
   */
  elevation: GPURasterBand;
  /**
   * Upslope contributing area in m^2 per cell, including the cell itself: `GPUTerrainFlow`
   * `accumulation` with `accumulationUnits: 'area'` (any routing). Non-finite values give NaN;
   * zero gives a wetness index of `-Infinity`.
   */
  accumulation: GraphDataView<'float32'>;
  /** Parameters with at least 8 float32 values, see {@link getGPUTerrainHydrologicIndicesParameterValues}. Per-frame. */
  parameters: GraphDataView<'float32'>;
  /** Cell size interpretation. Defaults to `'uniform'`. Compile-time. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Caller-owned outputs. */
  output: GPUTerrainHydrologicIndicesOutput;
};

const OUTPUT_FIELDS = [
  'descentTangent',
  'specificCatchmentArea',
  'wetnessIndex',
  'streamPowerIndex'
] as const satisfies readonly (keyof GPUTerrainHydrologicIndicesOutput)[];

const CONSTRUCTION_FIELDS = [
  'id',
  'grid',
  'elevation',
  'accumulation',
  'parameters',
  'cellSizeMode',
  'output'
] as const satisfies readonly (keyof GPUTerrainHydrologicIndicesProps)[];

type GPUTerrainHydrologicIndicesOutputSnapshot<
  Output extends
    GPUTerrainHydrologicIndicesProps['output'] = GPUTerrainHydrologicIndicesProps['output']
> = Output extends unknown ? Readonly<Pick<Output, (typeof OUTPUT_FIELDS)[number]>> : never;

type GPUTerrainHydrologicIndicesSnapshot = Readonly<
  Pick<
    GPUTerrainHydrologicIndicesProps,
    Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output'>
  > & {
    output: GPUTerrainHydrologicIndicesOutputSnapshot;
  }
>;

/**
 * Flow-accumulation-based terrain indices on one raster tile: specific catchment area, the
 * topographic wetness index (Beven and Kirkby 1979) and the stream power index (Moore, Grayson and
 * Ladson 1991).
 *
 * Definitions, per valid cell with a finite contributing area `A`:
 * - `tan(beta)` is the steepest D8 descent on the routing surface, `max((z - z_n) / d_n, 0)` over
 *   valid neighbors with ground distances `d_n` (the slope `GPUTerrainFlow` routes D8 flow on),
 *   then raised to `minimumSlope`.
 * - Contour width `b = sqrt(groundX * groundY)` at the cell's row, so `b` is the cell size on
 *   square projected grids (the TauDEM and Whitebox convention) and the equal-area side otherwise.
 * - `a = A / b`, wetness `ln(a / tan(beta))`, stream power `a * tan(beta)`.
 *   Contour width scales the product for extreme cell sizes. Wetness uses a difference of logs
 *   when either positive finite quotient could overflow or underflow float32. Nonpositive
 *   catchment gives `-Infinity` wetness, and positive catchment at zero slope gives `+Infinity`.
 *   Stream power scales the operands when their catchment quotient falls outside the normal
 *   float32 range and the operands are finite and normal.
 *
 * Invalid cells and cells with a non-finite `A` get NaN. Implementations differ mainly in the
 * slope: Whitebox and SAGA usually take a 3x3 (Horn or Zevenbergen-Thorne) slope raster and
 * TauDEM the D-infinity slope; this contributor uses the D8 descent slope so `tan(beta)` and the flow
 * routing agree on flats and filled depressions. One kernel, no iteration.
 */
export class GPUTerrainHydrologicIndices implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUTerrainHydrologicIndicesSnapshot;

  constructor(inputProps: GPUTerrainHydrologicIndicesProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    const id = captured.id ?? 'terrain-hydrologic-indices';
    const props = Object.freeze({
      ...captured,
      output: captureConstructionFields(
        captured.output,
        OUTPUT_FIELDS
      ) as GPUTerrainHydrologicIndicesOutputSnapshot
    });
    this.id = id;
    this.props = props;
    const cellCount = validateRasterGrid(id, props.grid);
    validateRasterParameters(id, props.parameters, GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH);
    validateRasterCellSizeMode(id, props.cellSizeMode);
    validateRasterGridAxisAligned(id, props.grid, props.cellSizeMode);
    // The D8 descent slope divides by the diagonal step sqrt(x^2 + y^2): orthogonal axes only.
    validateRasterGridOrthogonal(id, props.grid);
    const outputs = this.getOutputs();
    if (outputs.length === 0) {
      throw new Error(`${id} requires at least one output`);
    }
    for (const [name, view] of [
      ['accumulation', props.accumulation],
      ...outputs.map(([outputName, outputView]) => [`output.${outputName}`, outputView] as const)
    ] as const) {
      validateSinglePackedView(view, ['float32'], `${id} ${name}`);
      if (view.length !== cellCount) {
        throw new Error(`${id} ${name} must contain one value per cell`);
      }
    }
    const outputBuffers = outputs.map(([, view]) => view.buffer);
    if (new Set(outputBuffers).size !== outputBuffers.length) {
      throw new Error(`${id} outputs must not share buffers with each other`);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      outputs.map(([, view]) => view),
      [...getRasterBandViews(props.elevation), props.accumulation, props.parameters]
    );
  }

  /** Returns the elevation canonicalization node and the index kernel. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTerrainBindings(graph, this.id, this.props, {
      'canonical elevation': 4 * this.props.grid.width * this.props.grid.height
    });
    const {id, props} = this;
    const {width, height} = props.grid;
    const outputs = this.getOutputs();
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.accumulation,
      props.parameters,
      ...outputs.map(([, view]) => view)
    ]);
    const source = getRasterBufferBandNodes(graph, id, props.elevation, props.grid, true);
    const elevation = source.band.storage.values as GraphDataView<'float32'>;
    const bindings: WGSLKernelBinding[] = [
      {name: 'elevation', view: elevation, type: 'f32', access: 'read'},
      {name: 'accumulation', view: props.accumulation, type: 'f32', access: 'read'},
      {name: 'settings', view: props.parameters, type: 'f32', access: 'read'},
      ...outputs.map(([name, view]) => ({
        name,
        view,
        type: 'f32' as const,
        access: 'read_write' as const
      }))
    ];
    const write = (value: (name: string) => string) =>
      outputs.map(([name]) => `${name}[${name}Offset + index] = ${value(name)};`).join('\n  ');
    const values: Record<string, string> = {
      descentTangent: 'tangent',
      specificCatchmentArea: 'catchment',
      wetnessIndex: 'wetness',
      streamPowerIndex: 'getStreamPowerIndex(area, contourWidth, tangent, catchment)'
    };
    const indices = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-indices`,
      operation: OPERATION,
      variant: 'indices',
      bindings,
      invocationCount: width * height,
      declarations: `${getRasterGridWGSL({
        width,
        height,
        cellSizeMode: props.cellSizeMode ?? 'uniform'
      })}\n${HYDROLOGIC_INDICES_WGSL}`,
      body: `let row = index / GRID_WIDTH;
  let center = elevation[elevationOffset + index];
  let area = accumulation[accumulationOffset + index];
  if (!isFiniteValue(center) || !isFiniteValue(area)) {
    ${write(() => 'getQuietNaN()')}
    return;
  }
  var steepest = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor == GRID_NONE) { continue; }
    let neighborValue = elevation[elevationOffset + neighbor];
    if (!isFiniteValue(neighborValue)) { continue; }
    steepest = max(steepest, (center - neighborValue) / getD8Distance(direction, row));
  }
  var minimumSlope = settings[settingsOffset + 4u];
  if (!(minimumSlope >= 0.0) || !isFiniteValue(minimumSlope)) { minimumSlope = 0.0; }
  let tangent = max(steepest, minimumSlope);
  let ground = getGroundCellSizeAtRowCoordinate(f32(row) + 0.5);
  let contourWidth = getContourWidth(ground);
  let catchment = area / contourWidth;
  let wetness = getWetnessIndex(area, contourWidth, tangent);
  ${write(name => values[name])}`
    });
    return [...source.nodes, indices];
  }

  private getOutputs(): [string, GraphDataView<'float32'>][] {
    const {output} = this.props;
    const outputs: [string, GraphDataView<'float32'> | undefined][] = [
      ['descentTangent', output.descentTangent],
      ['specificCatchmentArea', output.specificCatchmentArea],
      ['wetnessIndex', output.wetnessIndex],
      ['streamPowerIndex', output.streamPowerIndex]
    ];
    return outputs.filter((entry): entry is [string, GraphDataView<'float32'>] =>
      Boolean(entry[1])
    );
  }
}
