// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFieldSubset,
  captureContributorProps
} from '../../analysis-core/kernels/construction-snapshot';
import type {TerrainAtLeastOne} from '../hydrology/terrain-output';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterHaloStage, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureRasterBand,
  snapshotRasterGrid,
  getRasterBandViews,
  getRasterBufferBandNodes,
  RASTER_WGSL_HELPERS,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal,
  validateParameterTarget,
  validateRasterParameters,
  type RasterBufferBandSource
} from '../../raster-analysis/raster-band-utils';
import {
  TERRAIN_GEOMORPHOMETRY_CELL_SLOTS,
  resolveTerrainRowDirection,
  writeTerrainGeomorphometryCellSettings,
  TERRAIN_GEOMORPHOMETRY_SHARED_PARAMETER_LENGTH,
  TERRAIN_ONE_SIDED_BORDER_WGSL,
  type TerrainGeomorphometryCellSettings
} from './terrain-geomorphometry-utils';
import {
  getRasterGroundCellSizeWGSL,
  type GPURasterCellSizeMode,
  type GPURasterRowDirection,
  validateRasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';

/**
 * Estimator of the local partial derivatives `p, q, r, s, t`.
 *
 * - `'evans-young'`: 3x3 quadratic least squares (Evans 1979, Young 1978).
 * - `'zevenbergen-thorne'`: 3x3 partial quartic (Zevenbergen and Thorne 1987).
 * - `'florinsky'`: 5x5 third-order (cubic) polynomial least squares (Florinsky 2009, 2016). It is
 *   not a quadratic fit: on `z = x^3` it gives `p = 0` at the origin, where a 5x5 quadratic fit
 *   gives 3.4 (in cell units). The partials match WhiteboxTools and xDEM.
 */
export type GPUTerrainCurvatureMethod = 'evans-young' | 'zevenbergen-thorne' | 'florinsky';

/**
 * One curvature measure. With `p = dz/dx` (east), `q = dz/dy` (north), `r = d2z/dx2`,
 * `s = d2z/dxdy`, `t = d2z/dy2`, `G = p^2 + q^2`, `W = 1 + G` (Florinsky 2016, WhiteboxTools sign
 * convention: a convex hill top is positive, a concave valley floor is negative):
 *
 * - `'tangential'`: `-(q^2 r - 2pqs + p^2 t) / (G sqrt(W))`
 * - `'plan'`: `-(q^2 r - 2pqs + p^2 t) / G^1.5`
 * - `'profile'`: `-(p^2 r + 2pqs + q^2 t) / (G W^1.5)`
 * - `'mean'`: `-((1+q^2) r - 2pqs + (1+p^2) t) / (2 W^1.5)`
 * - `'gaussian'`: `(rt - s^2) / W^2`
 * - `'unsphericity'`: `sqrt(max(H^2 - K, 0))` for mean `H` and Gaussian `K`
 * - `'minimal'`, `'maximal'`: `H -/+ unsphericity`
 * - `'difference'`: `(profile - tangential) / 2`
 * - `'horizontal-excess'`: `tangential - minimal`; `'vertical-excess'`: `profile - minimal`
 * - `'accumulation'`: `tangential * profile`
 * - `'ring'`: `horizontal-excess * vertical-excess`
 * - `'rotor'`: `((p^2 - q^2) s - pq (r - t)) / G^1.5`
 * - `'laplacian'`: `r + t`
 */
export type GPUTerrainCurvatureKind =
  | 'profile'
  | 'plan'
  | 'tangential'
  | 'mean'
  | 'gaussian'
  | 'minimal'
  | 'maximal'
  | 'unsphericity'
  | 'difference'
  | 'horizontal-excess'
  | 'vertical-excess'
  | 'accumulation'
  | 'ring'
  | 'rotor'
  | 'laplacian';

/** Number of float32 values read from `GPUTerrainCurvatureProps.parameters`. */
export const GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH = 12;

/** Maximum number of rings of the multi-radius ring curvature. */
const MAXIMUM_RING_COUNT = 4;
const DEFAULT_FLAT_GRADIENT = 1e-6;
const DEFAULT_RING_GAINS = [0.55, 0.45, 0, 0] as const;
const OUTPUTS_PER_KERNEL = 5;

/** Every curvature kind in the fixed output order used to group kernels. */
const CURVATURE_KINDS: readonly GPUTerrainCurvatureKind[] = [
  'profile',
  'plan',
  'tangential',
  'mean',
  'gaussian',
  'minimal',
  'maximal',
  'unsphericity',
  'difference',
  'horizontal-excess',
  'vertical-excess',
  'accumulation',
  'ring',
  'rotor',
  'laplacian'
];

/**
 * CPU-side description packed by {@link getGPUTerrainCurvatureParameterValues}.
 *
 * Cell-size model: the cell size and latitude band come from the grid (projected metres for
 * `cellSizeMode: 'uniform'`, EPSG:3857 metres for `'web-mercator'`, degrees for `'geographic'`).
 * Both curved modes scale each row to WGS84 ground metres at the latitude of the row centre (see
 * `GPURasterCellSizeMode`). Curvatures are in 1/ground-unit (Gaussian in 1/unit^2).
 */
export type GPUTerrainCurvatureSettings = TerrainGeomorphometryCellSettings & {
  /**
   * Gradients with `p^2 + q^2 <= flatGradient^2` are flat: the direction-dependent curvatures
   * (profile, plan, tangential, difference, excesses, accumulation, ring, rotor) are 0 there.
   * Defaults to 1e-6.
   */
  flatGradient?: number;
  /**
   * Up to four per-ring gains of the multi-radius ring curvature, one per entry of `ringRadii`.
   * Defaults to `[0.55, 0.45, 0, 0]`.
   *
   * These are mt-image's pre-division weights. mt-image additionally divides ring 0 by 0.35 and
   * ring 1 by 0.3; reproduce it with `[0.55 / 0.35, 0.45 / 0.3]`.
   */
  ringGains?: readonly number[];
};

/**
 * Packs settings into the 12-float layout read by {@link GPUTerrainCurvature}:
 * `[cellSizeX, cellSizeY, zFactor, northEdge, southEdge, flatGradient, gain0, gain1, gain2, gain3, 0, 0]`,
 * with the cell size and the row-edge world y taken from `grid`.
 *
 * Cell-size model: see {@link GPUTerrainCurvatureSettings}.
 */
export function getGPUTerrainCurvatureParameterValues(
  settings: GPUTerrainCurvatureSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH)
): Float32Array {
  validateRasterGridOrthogonal('getGPUTerrainCurvatureParameterValues', grid);
  validateParameterTarget(
    'getGPUTerrainCurvatureParameterValues',
    target,
    GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH
  );
  const gains = settings.ringGains ?? DEFAULT_RING_GAINS;
  if (gains.length > MAXIMUM_RING_COUNT) {
    throw new Error('Terrain curvature ringGains must hold at most 4 values');
  }
  target.fill(0, 0, GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH);
  writeTerrainGeomorphometryCellSettings(settings, grid, target);
  const shared = TERRAIN_GEOMORPHOMETRY_SHARED_PARAMETER_LENGTH;
  target[shared] = settings.flatGradient ?? DEFAULT_FLAT_GRADIENT;
  for (const [index, gain] of gains.entries()) {
    target[shared + 1 + index] = gain;
  }
  return target;
}

/** Caller-owned outputs of {@link GPUTerrainCurvature}; at least one is required. */
export type GPUTerrainCurvatureOutput =
  | TerrainAtLeastOne<
      {
        /**
         * Optional float32 outputs, one value per pixel, NaN where invalid. Sign convention: a convex
         * hill gives positive profile, plan, tangential and mean curvature (see
         * {@link GPUTerrainCurvatureKind}).
         */
        curvatures?: Partial<Record<GPUTerrainCurvatureKind, GraphDataView<'float32'>>>;
        /**
         * Optional multi-radius ring curvature (mt-image): per ring of radius `r` cells, the sum of
         * the centre-minus-sample differences of 8 samples (axis samples at `r`, diagonal samples at
         * `max(1, round(r / sqrt(2)))`) divided by `8 r sqrt(cellX cellY)`, weighted by `ringGains` and
         * multiplied by `zFactor`. Positive on convex ground. Any sample outside the raster or invalid
         * makes the value invalid regardless of `borderMode`.
         */
        ringCurvature?: GraphDataView<'float32'>;
        /** Optional per-pixel 1 where every requested output is valid, else 0. */
        validity?: GraphDataView<'uint32'>;
      },
      'ringCurvature' | 'validity'
    >
  | {
      curvatures: TerrainAtLeastOne<
        Partial<Record<GPUTerrainCurvatureKind, GraphDataView<'float32'>>>
      >;
      ringCurvature?: GraphDataView<'float32'>;
      validity?: GraphDataView<'uint32'>;
    };

/**
 * Properties for {@link GPUTerrainCurvature}.
 *
 * Cell-size model: the grid and `cellSizeMode` follow {@link GPUTerrainCurvatureSettings}
 * (projected metres `'uniform'`, `'web-mercator'`, or `'geographic'` degrees with
 * latitude-dependent row spacing).
 *
 * Topology: grid size, elevation format, `method`, which outputs exist, `ringRadii`,
 * `ringSquash`, `cellSizeMode`, `rowDirection`, `borderMode`. Per-frame: `parameters` (including
 * the grid cell size and latitude band), elevation.
 */
export type GPUTerrainCurvatureProps = {
  /** Prefix for node and transient IDs. Defaults to `'terrain-curvature'`. */
  id?: string;
  /** Raster grid: its width and height size the kernels. */
  grid: GPURasterMetadata;
  /** Elevation band, buffer or texture; scale, offset, nodata and validity are honored. */
  elevation: GPURasterBand;
  /** Per-frame parameters with at least 12 float32 values, see {@link getGPUTerrainCurvatureParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Partial derivative estimator. Defaults to `'evans-young'`. */
  method?: GPUTerrainCurvatureMethod;
  /** Caller-owned outputs. */
  output: GPUTerrainCurvatureOutput;
  /** One to four strictly ascending integer ring radii in cells. Defaults to `[2, 8]`. */
  ringRadii?: readonly number[];
  /** `'pade-tanh'` clamps to [-3, 3] and applies `x (27 + x^2) / (27 + 9 x^2)`. Defaults to `'none'`. */
  ringSquash?: 'none' | 'pade-tanh';
  /** Cell size interpretation. Defaults to `'uniform'`. */
  cellSizeMode?: GPURasterCellSizeMode;
  /**
   * Direction in which the row index increases. Defaults to the direction the grid states: the
   * sign of the row term `grid.affine[4]` (negative: `'south'`, a north-up raster; positive:
   * `'north'`). An explicit value that contradicts the grid throws at construction.
   */
  rowDirection?: GPURasterRowDirection;
  /**
   * Treatment of window samples outside the raster. Defaults to `'one-sided'`.
   * - `'one-sided'`: an outside sample is the quadratic through the three nearest in-grid samples
   *   along that axis (the line through two when the third is missing or invalid). The first
   *   derivatives across the edge are then the second-order one-sided stencil
   *   `(-3 f0 + 4 f1 - f2) / (2 h)` of luma.gl's `GPUFiniteDifference2D`, and the second
   *   derivatives are the second difference one cell inward: every curvature is 0 on a plane and
   *   exact on a quadratic surface up to the border.
   * - `'clamp'`: repeats edge samples. On a plane of gradient `g` this reports `r = g / h` in the
   *   border column (gradient 0.2 on 10 m cells: profile curvature -0.0197 1/m with
   *   `'zevenbergen-thorne'`), so use it only to reproduce earlier output.
   * - `'nodata'`: invalidates windows leaving the raster.
   */
  borderMode?: 'one-sided' | 'clamp' | 'nodata';
};

type OutputSlot =
  | {kind: 'curvature'; curvature: GPUTerrainCurvatureKind; view: GraphDataView<'float32'>}
  | {kind: 'ring'; view: GraphDataView<'float32'>}
  | {kind: 'validity'; view: GraphDataView<'uint32'>};

// Not GPURasterConvolution/GPURasterNeighborhood: curvature needs per-row cell-size modes and
// one-sided edge extrapolation that they lack.
/**
 * Computes second-order terrain curvatures (profile, plan, tangential, mean, Gaussian, principal,
 * excess, and more) and the multi-radius ring curvature from an elevation raster.
 *
 * Cell-size model: projected metres (`'uniform'`), Web Mercator metres (`'web-mercator'`), or
 * geographic degrees with latitude-dependent row spacing (`'geographic'`), per row, with the
 * WGS84 row-constant scale of `GPUTerrainDerivatives`.
 *
 * Window samples are differenced against the centre elevation before any sum, so large base
 * heights do not cost f32 precision. Requested outputs are split into kernels of at most five
 * outputs, each recomputing the partials. Invalid or non-finite window samples, and (with
 * `borderMode: 'nodata'`) windows leaving the raster, give NaN and validity 0. Satisfies the
 * `GPURasterHaloStage` contract through `requiredHalo`.
 */
export class GPUTerrainCurvature implements GPUCommandNodeProducer, GPURasterHaloStage {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUTerrainCurvatureProps;
  /** Source-pixel radius: at least 2 for one-sided borders or Florinsky, including larger rings. */
  readonly requiredHalo: number;
  /** Row direction the kernels use: the prop, or the direction the grid affine states. */
  readonly rowDirection: GPURasterRowDirection;

  constructor(inputProps: GPUTerrainCurvatureProps) {
    const {id, props} = captureContributorProps(inputProps, 'terrain-curvature', {
      grid: snapshotRasterGrid,
      elevation: captureRasterBand,
      parameters: true,
      method: true,
      output: {
        curvatures: (curvatures, contributorId) => {
          for (const kind of Object.keys(curvatures)) {
            if (!CURVATURE_KINDS.includes(kind as GPUTerrainCurvatureKind)) {
              throw new Error(`${contributorId} unknown curvature kind ${kind}`);
            }
          }
          return captureConstructionFieldSubset(curvatures, CURVATURE_KINDS);
        },
        ringCurvature: true,
        validity: true
      },
      ringRadii: values => Object.freeze([...values] as const),
      ringSquash: true,
      cellSizeMode: true,
      rowDirection: true,
      borderMode: true
    });
    this.id = id;
    this.props = props;
    const pixelCount = validateRasterGrid(id, props.grid);
    const method = props.method ?? 'evans-young';
    if (!['evans-young', 'zevenbergen-thorne', 'florinsky'].includes(method)) {
      throw new Error(`${id} method must be evans-young, zevenbergen-thorne, or florinsky`);
    }
    const {output} = props;
    const kinds = Object.keys(output.curvatures ?? {});
    const curvatureViews = kinds
      .map(kind => output.curvatures?.[kind as GPUTerrainCurvatureKind])
      .filter(view => view !== undefined);
    if (curvatureViews.length === 0 && !output.ringCurvature && !output.validity) {
      throw new Error(`${id} requires at least one output`);
    }
    for (const [name, view] of [
      ...kinds.map(kind => [kind, output.curvatures?.[kind as GPUTerrainCurvatureKind]] as const),
      ['ringCurvature', output.ringCurvature] as const
    ]) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
        if (view.length !== pixelCount) {
          throw new Error(`${id} output.${name} must contain one value per pixel`);
        }
      }
    }
    if (output.validity) {
      validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
      if (output.validity.length !== pixelCount) {
        throw new Error(`${id} output.validity must contain one value per pixel`);
      }
    }
    validateRasterParameters(id, props.parameters, GPU_TERRAIN_CURVATURE_PARAMETER_LENGTH);
    validateRasterCellSizeMode(id, props.cellSizeMode);
    validateRasterGridAxisAligned(id, props.grid, props.cellSizeMode);
    // Distances and gradients use the two pixel-axis lengths as if perpendicular.
    validateRasterGridOrthogonal(id, props.grid);
    this.rowDirection = resolveTerrainRowDirection(id, props.grid, props.rowDirection);
    if (!['one-sided', 'clamp', 'nodata'].includes(props.borderMode ?? 'one-sided')) {
      throw new Error(`${id} borderMode must be one-sided, clamp, or nodata`);
    }
    if (!['none', 'pade-tanh'].includes(props.ringSquash ?? 'none')) {
      throw new Error(`${id} ringSquash must be none or pade-tanh`);
    }
    const radii = props.ringRadii ?? [2, 8];
    if (
      radii.length < 1 ||
      radii.length > MAXIMUM_RING_COUNT ||
      radii.some(
        (radius, index) =>
          !Number.isInteger(radius) || radius < 1 || (index > 0 && radius <= radii[index - 1])
      )
    ) {
      throw new Error(`${id} ringRadii must be 1 to 4 strictly ascending integers of at least 1`);
    }
    validateRasterBuffersDistinct(
      id,
      [...curvatureViews, output.ringCurvature, output.validity],
      [...getRasterBandViews(props.elevation), props.parameters]
    );
    const methodHalo =
      method === 'florinsky' || (props.borderMode ?? 'one-sided') === 'one-sided' ? 2 : 1;
    this.requiredHalo = output.ringCurvature
      ? Math.max(methodHalo, radii[radii.length - 1])
      : methodHalo;
  }

  /** Returns the elevation canonicalization nodes and one kernel per group of five outputs. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTerrainBindings(graph, this.id, this.props, {
      'canonical elevation': 4 * this.props.grid.width * this.props.grid.height
    });
    const {id, props} = this;
    const {output} = props;
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      ...CURVATURE_KINDS.map(kind => output.curvatures?.[kind]),
      output.ringCurvature,
      output.validity
    ]);
    const source = getRasterBufferBandNodes(graph, id, props.elevation, props.grid, true);
    const slots: OutputSlot[] = [];
    for (const curvature of CURVATURE_KINDS) {
      const view = output.curvatures?.[curvature];
      if (view) slots.push({kind: 'curvature', curvature, view});
    }
    if (output.ringCurvature) slots.push({kind: 'ring', view: output.ringCurvature});
    if (output.validity) slots.push({kind: 'validity', view: output.validity});
    const hasWindowOutput = slots.some(slot => slot.kind === 'curvature');
    const hasRingOutput = Boolean(output.ringCurvature);

    const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
    for (let start = 0, group = 0; start < slots.length; start += OUTPUTS_PER_KERNEL, group++) {
      nodes.push(
        getCurvatureNode(graph, {
          id: `${id}-curvature-${group}`,
          props,
          rowDirection: this.rowDirection,
          source,
          slots: slots.slice(start, start + OUTPUTS_PER_KERNEL),
          hasWindowOutput,
          hasRingOutput
        })
      );
    }
    return nodes;
  }
}

/** Declares `name` as the WGSL float expression of one curvature kind. */
const CURVATURE_EXPRESSIONS: Record<GPUTerrainCurvatureKind, string> = {
  profile: 'profile',
  plan: 'plan',
  tangential: 'tangential',
  mean: 'meanCurvature',
  gaussian: 'gaussian',
  minimal: 'minimal',
  maximal: 'maximal',
  unsphericity: 'unsphericity',
  difference: 'differenceCurvature',
  'horizontal-excess': 'horizontalExcess',
  'vertical-excess': 'verticalExcess',
  accumulation: 'accumulation',
  ring: 'ringProduct',
  rotor: 'rotor',
  laplacian: 'laplacian'
};

/** Returns WGSL `let z.. = readWindowDelta(...)` lines and the partial derivative expressions. */
function getWindowSource(
  method: GPUTerrainCurvatureMethod,
  northSign: number
): {samples: string; partials: string} {
  const lines: string[] = [];
  /** `northOffset` > 0 is toward geographic north. */
  const read = (name: string, dx: number, northOffset: number) => {
    lines.push(
      `let ${name} = readWindowDelta(column, row, ${dx}, ${northOffset * northSign}, centre);`
    );
  };
  if (method === 'florinsky') {
    for (let n = 0; n < 25; n++) {
      read(`z${n}`, (n % 5) - 2, 2 - Math.floor(n / 5));
    }
    return {
      samples: lines.join('\n  '),
      partials: `let r = zFactor * (2.0 * (z0 + z4 + z5 + z9 + z10 + z14 + z15 + z19 + z20 + z24) - 2.0 * (z2 + z7 + z12 + z17 + z22) - z1 - z3 - z6 - z8 - z11 - z13 - z16 - z18 - z21 - z23) / (35.0 * wx * wx);
  let t = zFactor * (2.0 * (z0 + z1 + z2 + z3 + z4 + z20 + z21 + z22 + z23 + z24) - 2.0 * (z10 + z11 + z12 + z13 + z14) - z5 - z6 - z7 - z8 - z9 - z15 - z16 - z17 - z18 - z19) / (35.0 * wy * wy);
  let s = zFactor * (z8 + z16 - z6 - z18 + 4.0 * (z4 + z20 - z0 - z24) + 2.0 * (z3 + z9 + z15 + z21 - z1 - z5 - z19 - z23)) / (100.0 * wx * wy);
  let p = zFactor * (44.0 * (z3 + z23 - z1 - z21) + 31.0 * (z0 + z20 - z4 - z24 + 2.0 * (z8 + z18 - z6 - z16)) + 17.0 * (z14 - z10 + 4.0 * (z13 - z11)) + 5.0 * (z9 + z19 - z5 - z15)) / (420.0 * wx);
  let q = zFactor * (44.0 * (z5 + z9 - z15 - z19) + 31.0 * (z20 + z24 - z0 - z4 + 2.0 * (z6 + z8 - z16 - z18)) + 17.0 * (z2 - z22 + 4.0 * (z7 - z17)) + 5.0 * (z1 + z3 - z21 - z23)) / (420.0 * wy);`
    };
  }
  // 3x3 labels (north-up): z1 NW, z2 N, z3 NE, z4 W, z5 centre (0), z6 E, z7 SW, z8 S, z9 SE.
  const labels: [number, number, number][] = [
    [1, -1, 1],
    [2, 0, 1],
    [3, 1, 1],
    [4, -1, 0],
    [6, 1, 0],
    [7, -1, -1],
    [8, 0, -1],
    [9, 1, -1]
  ];
  for (const [label, dx, northOffset] of labels) {
    read(`z${label}`, dx, northOffset);
  }
  const cross = 'zFactor * (z3 + z7 - z1 - z9) / (4.0 * wx * wy)';
  if (method === 'zevenbergen-thorne') {
    return {
      samples: lines.join('\n  '),
      partials: `let p = zFactor * (z6 - z4) / (2.0 * wx);
  let q = zFactor * (z2 - z8) / (2.0 * wy);
  let r = zFactor * (z4 + z6) / (wx * wx);
  let t = zFactor * (z2 + z8) / (wy * wy);
  let s = ${cross};`
    };
  }
  return {
    samples: lines.join('\n  '),
    partials: `let p = zFactor * (z3 + z6 + z9 - z1 - z4 - z7) / (6.0 * wx);
  let q = zFactor * (z1 + z2 + z3 - z7 - z8 - z9) / (6.0 * wy);
  let r = zFactor * (z1 + z3 + z4 + z6 + z7 + z9 - 2.0 * (z2 + z8)) / (3.0 * wx * wx);
  let t = zFactor * (z1 + z2 + z3 + z7 + z8 + z9 - 2.0 * (z4 + z6)) / (3.0 * wy * wy);
  let s = ${cross};`
  };
}

/** Returns WGSL computing `ringValue` (and `ringValid`) from the multi-radius ring samples. */
function getRingSource(radii: readonly number[], squash: 'none' | 'pade-tanh'): string {
  const terms: string[] = [];
  const lines: string[] = [];
  for (const [index, radius] of radii.entries()) {
    const diagonal = Math.max(1, Math.round(radius / Math.SQRT2));
    const offsets: [number, number][] = [
      [radius, 0],
      [-radius, 0],
      [0, radius],
      [0, -radius],
      [diagonal, diagonal],
      [diagonal, -diagonal],
      [-diagonal, diagonal],
      [-diagonal, -diagonal]
    ];
    const sum = offsets
      .map(([dx, dy]) => `readRingDelta(column, row, ${dx}, ${dy}, centre)`)
      .join(' + ');
    lines.push(`let ringSum${index} = ${sum};`);
    // Centre minus sample is the negated sum of the differences.
    terms.push(
      `settings[settingsOffset + ${TERRAIN_GEOMORPHOMETRY_SHARED_PARAMETER_LENGTH + 1 + index}u] * (-ringSum${index}) / (${getWGSLFloatLiteral(8 * radius)} * cellMetres)`
    );
  }
  return `${lines.join('\n  ')}
  var ringValue = zFactor * (${terms.join(' + ')});
  ${
    squash === 'pade-tanh'
      ? `let squashed = clamp(ringValue, -3.0, 3.0);
  ringValue = squashed * (27.0 + squashed * squashed) / (27.0 + 9.0 * squashed * squashed);`
      : ''
  }`;
}

/** Builds one kernel writing up to five outputs. */
function getCurvatureNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    props: GPUTerrainCurvatureProps;
    rowDirection: GPURasterRowDirection;
    source: RasterBufferBandSource<Parameters>;
    slots: readonly OutputSlot[];
    hasWindowOutput: boolean;
    hasRingOutput: boolean;
  }
): GPUCommandNode<Parameters> {
  const {props, source, slots} = options;
  const {width, height} = props.grid;
  const method = props.method ?? 'evans-young';
  const northSign = options.rowDirection === 'south' ? -1 : 1;
  const borderMode = props.borderMode ?? 'one-sided';
  const needsWindow =
    slots.some(slot => slot.kind === 'curvature') ||
    (options.hasWindowOutput && slots.some(slot => slot.kind === 'validity'));
  const needsRing =
    slots.some(slot => slot.kind === 'ring') ||
    (options.hasRingOutput && slots.some(slot => slot.kind === 'validity'));
  const sourceBand = source.band;
  const bindings: WGSLKernelBinding[] = [
    {name: 'elevationValues', view: sourceBand.storage.values, type: 'f32', access: 'read'},
    {
      name: 'elevationValidity',
      view: sourceBand.validity as GraphDataView<'uint32'>,
      type: 'u32',
      access: 'read'
    },
    {name: 'settings', view: props.parameters, type: 'f32', access: 'read'}
  ];
  for (const [index, slot] of slots.entries()) {
    bindings.push({
      name: `output${index}`,
      view: slot.view,
      type: slot.kind === 'validity' ? 'u32' : 'f32',
      access: 'read_write'
    });
  }
  const window = getWindowSource(method, northSign);
  const radii = props.ringRadii ?? [2, 8];
  const writes = slots
    .map((slot, index) => {
      const name = `output${index}`;
      if (slot.kind === 'validity') {
        const conditions = [
          options.hasWindowOutput ? 'windowValid' : 'true',
          options.hasRingOutput ? 'ringValid' : 'true'
        ];
        return `${name}[${name}Offset + index] = select(0u, 1u, centreValid && ${conditions.join(' && ')});`;
      }
      if (slot.kind === 'ring') {
        return `${name}[${name}Offset + index] = select(invalidValue, ringValue, ringValid && centreValid && isFiniteValue(ringValue));`;
      }
      return `${name}[${name}Offset + index] = select(invalidValue, ${CURVATURE_EXPRESSIONS[slot.curvature]}, windowValid && centreValid);`;
    })
    .join('\n  ');
  const flatCurvatureSource = /* wgsl */ `
  let gradientSquared = p * p + q * q;
  let weight = 1.0 + gradientSquared;
  let weightRoot = sqrt(weight);
  let weightPower = weight * weightRoot;
  let flatLimit = settings[settingsOffset + 5u];
  let isFlat = gradientSquared <= flatLimit * flatLimit;
  let safeGradient = select(gradientSquared, 1.0, isFlat);
  let safeGradientPower = safeGradient * sqrt(safeGradient);
  let planNumerator = q * q * r - 2.0 * p * q * s + p * p * t;
  let profileNumerator = p * p * r + 2.0 * p * q * s + q * q * t;
  let tangential = select(-planNumerator / (safeGradient * weightRoot), 0.0, isFlat);
  let plan = select(-planNumerator / safeGradientPower, 0.0, isFlat);
  let profile = select(-profileNumerator / (safeGradient * weightPower), 0.0, isFlat);
  let meanCurvature = -((1.0 + q * q) * r - 2.0 * p * q * s + (1.0 + p * p) * t) / (2.0 * weightPower);
  let gaussian = (r * t - s * s) / (weight * weight);
  let unsphericity = sqrt(max(meanCurvature * meanCurvature - gaussian, 0.0));
  let minimal = meanCurvature - unsphericity;
  let maximal = meanCurvature + unsphericity;
  let differenceCurvature = (profile - tangential) * 0.5;
  let horizontalExcess = select(tangential - minimal, 0.0, isFlat);
  let verticalExcess = select(profile - minimal, 0.0, isFlat);
  let accumulation = tangential * profile;
  let ringProduct = horizontalExcess * verticalExcess;
  let rotor = select(((p * p - q * q) * s - p * q * (r - t)) / safeGradientPower, 0.0, isFlat);
  let laplacian = r + t;
  windowValid = windowValid && isFiniteValue(p) && isFiniteValue(q) && isFiniteValue(r) &&
    isFiniteValue(s) && isFiniteValue(t) && isFiniteValue(gradientSquared);`;
  const body = `let row = index / WIDTH;
  let column = index - row * WIDTH;
  let centre = elevationValues[elevationValuesOffset + index];
  let centreValid = elevationValidity[elevationValidityOffset + index] != 0u && isFiniteValue(centre);
  let groundCell = getGroundCellSize(row);
  let wx = groundCell.x;
  let wy = groundCell.y;
  let zFactor = settings[settingsOffset + 2u];
  let cellsValid = wx > 0.0 && wy > 0.0 && isFiniteValue(wx) && isFiniteValue(wy) && isFiniteValue(zFactor);
  let cellMetres = sqrt(wx * wy);
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  windowCentre = centre;
  windowValid = cellsValid;
  ringValid = cellsValid;
  ${
    needsWindow
      ? `${window.samples}
  ${window.partials}${flatCurvatureSource}`
      : ''
  }
  ${needsRing ? getRingSource(radii, props.ringSquash ?? 'none') : ''}
  ${writes}`;
  return createWGSLKernelNode<Parameters>(graph, {
    id: options.id,
    operation: 'GPUTerrainCurvature',
    variant: `${method}-${props.cellSizeMode ?? 'uniform'}-${borderMode}`,
    bindings,
    invocationCount: width * height,
    declarations: `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const WIDTH_SIGNED: i32 = ${width};
const HEIGHT_SIGNED: i32 = ${height};
var<private> windowValid: bool;
var<private> ringValid: bool;
var<private> windowCentre: f32;
${RASTER_WGSL_HELPERS}
${getRasterGroundCellSizeWGSL(props.cellSizeMode ?? 'uniform', TERRAIN_GEOMORPHOMETRY_CELL_SLOTS)}
${
  borderMode === 'one-sided'
    ? `// In-grid elevation minus the window centre; .y is 1 when the sample is valid.
fn readGridSample(column: i32, row: i32) -> vec2<f32> {
  let sampleIndex = u32(row * WIDTH_SIGNED + column);
  let value = elevationValues[elevationValuesOffset + sampleIndex];
  let isValid = elevationValidity[elevationValidityOffset + sampleIndex] != 0u && isFiniteValue(value);
  return vec2<f32>(select(0.0, value - windowCentre, isValid), select(0.0, 1.0, isValid));
}
${TERRAIN_ONE_SIDED_BORDER_WGSL}`
    : ''
}
// Elevation of an offset sample minus the centre elevation; flags the window invalid on failure.
fn readWindowDelta(column: u32, row: u32, dx: i32, dy: i32, centre: f32) -> f32 {
  var sampleColumn = i32(column) + dx;
  var sampleRow = i32(row) + dy;
  ${
    borderMode === 'clamp'
      ? `sampleColumn = clamp(sampleColumn, 0, WIDTH_SIGNED - 1);
  sampleRow = clamp(sampleRow, 0, HEIGHT_SIGNED - 1);`
      : `if (sampleColumn < 0 || sampleRow < 0 || sampleColumn >= WIDTH_SIGNED || sampleRow >= HEIGHT_SIGNED) {
    ${
      borderMode === 'one-sided'
        ? `// One-sided border: extrapolate the centre-relative surface past the edge.
    let extended = readExtendedSample(sampleColumn, sampleRow);
    if (extended.y == 0.0) { windowValid = false; }
    return extended.x;`
        : `windowValid = false;
    return 0.0;`
    }
  }`
  }
  let sampleIndex = u32(sampleRow) * WIDTH + u32(sampleColumn);
  let value = elevationValues[elevationValuesOffset + sampleIndex];
  if (elevationValidity[elevationValidityOffset + sampleIndex] == 0u || !isFiniteValue(value)) {
    windowValid = false;
    return 0.0;
  }
  return value - centre;
}
// Ring samples never clamp: any sample outside the raster or invalid invalidates the ring.
fn readRingDelta(column: u32, row: u32, dx: i32, dy: i32, centre: f32) -> f32 {
  let sampleColumn = i32(column) + dx;
  let sampleRow = i32(row) + dy;
  if (sampleColumn < 0 || sampleRow < 0 || sampleColumn >= WIDTH_SIGNED || sampleRow >= HEIGHT_SIGNED) {
    ringValid = false;
    return 0.0;
  }
  let sampleIndex = u32(sampleRow) * WIDTH + u32(sampleColumn);
  let value = elevationValues[elevationValuesOffset + sampleIndex];
  if (elevationValidity[elevationValidityOffset + sampleIndex] == 0u || !isFiniteValue(value)) {
    ringValid = false;
    return 0.0;
  }
  return value - centre;
}`,
    body
  });
}
