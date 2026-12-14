// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPURasterArithmeticSettings,
  GPURasterCellStatisticsSettings,
  GPURasterConditionalSettings,
  GPURasterRankFilterProps,
  GPUWeightedOverlayLayerSettings,
  GPUWeightedOverlaySettings
} from '@luma-contributors/analysis/raster-analysis';

export type RasterStatistic =
  | 'minimum'
  | 'maximum'
  | 'range'
  | 'sum'
  | 'mean'
  | 'standardDeviation'
  | 'majority'
  | 'minority';

type RankStep = {kind: 'rank'} & Pick<
  GPURasterRankFilterProps,
  'radius' | 'quantile' | 'borderMode' | 'noDataPolicy'
>;

/** Every step consumes the preceding result. Only the first step may consume a stack. */
export type RasterStep =
  | ({kind: 'arithmetic'; operand?: Buffer} & GPURasterArithmeticSettings)
  | ({kind: 'conditional'} & GPURasterConditionalSettings)
  | RankStep
  | ({
      kind: 'statistics';
      layerCount: number;
      statistic: RasterStatistic;
    } & GPURasterCellStatisticsSettings)
  | ({
      kind: 'overlay';
      layers: readonly Pick<
        GPUWeightedOverlayLayerSettings,
        'weight' | 'inputMinimum' | 'inputMaximum' | 'invert'
      >[];
    } & Omit<GPUWeightedOverlaySettings, 'layers'>);

export type RasterRecipe = {
  grid: GPURasterMetadata;
  /** A finite sentinel in the source and any additional operand. Intermediate nodata is NaN. */
  noDataValue?: number;
  steps: readonly RasterStep[];
};

export type RasterInput = {
  /** One packed float32 band or a band-sequential stack for statistics and overlays. */
  values: Buffer;
  steps: readonly RasterStep[];
  /** Increment after in-place changes to a GPU input. */
  revision?: number;
};

export type RasterResult = {
  grid: GPURasterMetadata;
  width: number;
  height: number;
  values: Buffer;
  revision: number;
  /** False once a newer binding starts or the session retires. */
  isCurrent(): boolean;
  retain(): () => void;
};

type Stage =
  | {kind: 'arithmetic'; hasOperand: boolean}
  | {kind: 'conditional'}
  | Required<RankStep>
  | {kind: 'statistics'; layerCount: number; statistic: RasterStatistic}
  | {kind: 'overlay'; layerCount: number};

export type RasterSetup = Omit<RasterRecipe, 'steps'> & {stages: readonly Stage[]};

function stageOf(step: RasterStep): Stage {
  switch (step.kind) {
    case 'arithmetic':
      return {kind: step.kind, hasOperand: Boolean(step.operand)};
    case 'conditional':
      return {kind: step.kind};
    case 'rank':
      return {
        kind: step.kind,
        radius: step.radius,
        quantile: step.quantile ?? 0.5,
        borderMode: step.borderMode ?? 'clamp',
        noDataPolicy: step.noDataPolicy ?? 'propagate'
      };
    case 'statistics':
      return {kind: step.kind, layerCount: step.layerCount, statistic: step.statistic};
    case 'overlay':
      return {kind: step.kind, layerCount: step.layers.length};
  }
}

export function getRasterSetup({grid, noDataValue, steps}: RasterRecipe): RasterSetup {
  return {grid, noDataValue, stages: steps.map(stageOf)};
}

/** Key the grid by the same CRS content used to compare raster lattices. */
export function getRasterGridKey(grid: GPURasterMetadata) {
  const coordinateReferenceSystem = grid.coordinateReferenceSystem;
  return [
    grid.width,
    grid.height,
    ...grid.affine,
    grid.pixelInterpretation,
    grid.level,
    grid.levelZeroOrigin?.[0],
    grid.levelZeroOrigin?.[1],
    coordinateReferenceSystem !== undefined,
    coordinateReferenceSystem?.authority,
    coordinateReferenceSystem?.wellKnownText,
    JSON.stringify(coordinateReferenceSystem?.projectionJson)
  ];
}

function hasDistinctFloat32Centers(start: number, end: number, count: number) {
  const step = Math.fround(Math.fround(end - start) / Math.fround(count));
  if (!Number.isFinite(step) || step === 0) return false;
  let previous = Math.fround(start + Math.fround(step / 2));
  for (let index = 1; index < count; index++) {
    const offset = Math.fround(Math.fround(Math.fround(index) + 0.5) * step);
    const center = Math.fround(start + offset);
    if (center === previous) return false;
    previous = center;
  }
  return true;
}

/** Validate packed centers for an eastward, north-up geographic area grid. */
export function validateGeographicInterpolationGrid(
  {width, height, affine}: Pick<GPURasterMetadata, 'width' | 'height' | 'affine'>,
  method: 'idw' | 'kriging'
) {
  const [columnStep, , originLongitude, , rowStep, originLatitude] = affine;
  const west = Math.fround(originLongitude);
  const east = Math.fround(originLongitude + columnStep * width);
  const north = Math.fround(originLatitude);
  const south = Math.fround(originLatitude + rowStep * height);
  // IDW reverses the row index and uses positive offsets. Kriging uses the signed row step.
  const [firstRow, lastRow] = method === 'idw' ? [south, north] : [north, south];
  if (
    !hasDistinctFloat32Centers(west, east, width) ||
    !hasDistinctFloat32Centers(firstRow, lastRow, height)
  ) {
    throw new RangeError(
      'Interpolation grid cells share a center at float32 precision. Choose a coarser resolution or a larger extent.'
    );
  }
}

function getStageKey(stage: Stage): (string | number | boolean)[] {
  switch (stage.kind) {
    case 'arithmetic':
      return [stage.kind, stage.hasOperand];
    case 'conditional':
      return [stage.kind];
    case 'rank':
      return [stage.kind, stage.radius, stage.quantile, stage.borderMode, stage.noDataPolicy];
    case 'statistics':
      return [stage.kind, stage.layerCount, stage.statistic];
    case 'overlay':
      return [stage.kind, stage.layerCount];
  }
}

export function rasterSetupKey({grid, noDataValue, stages}: RasterSetup) {
  return [...getRasterGridKey(grid), noDataValue, ...stages.flatMap(getStageKey)];
}

export function checkStage(stage: Stage, step: RasterStep) {
  // This also runs on borrowed frame encoders. Keep the comparison allocation-free.
  switch (stage.kind) {
    case 'arithmetic':
      if (step.kind === 'arithmetic' && stage.hasOperand === Boolean(step.operand)) return;
      break;
    case 'conditional':
      if (step.kind === 'conditional') return;
      break;
    case 'rank':
      if (
        step.kind === 'rank' &&
        stage.radius === step.radius &&
        stage.quantile === (step.quantile ?? 0.5) &&
        stage.borderMode === (step.borderMode ?? 'clamp') &&
        stage.noDataPolicy === (step.noDataPolicy ?? 'propagate')
      )
        return;
      break;
    case 'statistics':
      if (
        step.kind === 'statistics' &&
        stage.layerCount === step.layerCount &&
        stage.statistic === step.statistic
      )
        return;
      break;
    case 'overlay':
      if (step.kind === 'overlay' && stage.layerCount === step.layers.length) return;
      break;
  }
  throw new Error('Raster step topology changed. Create a new session for this recipe.');
}

/** Inline JS objects compare by their controls. Omit structural fields already in the setup key. */
export function rasterInputKey({values, steps, revision}: RasterInput) {
  const key: unknown[] = [values, revision];
  for (const step of steps) {
    switch (step.kind) {
      case 'arithmetic':
        key.push(
          step.operand,
          step.operation,
          step.scaleA,
          step.offsetA,
          step.scaleB,
          step.offsetB,
          step.constantB,
          step.clampMinimum,
          step.clampMaximum
        );
        break;
      case 'conditional':
        key.push(
          step.comparison,
          step.threshold,
          step.upperThreshold,
          step.constantA,
          step.constantB
        );
        break;
      case 'statistics':
        key.push(step.noDataPolicy, step.minimumValidCount);
        break;
      case 'overlay':
        key.push(step.noDataPolicy, step.normalizeWeights);
        for (const layer of step.layers)
          key.push(layer.weight, layer.inputMinimum, layer.inputMaximum, layer.invert);
        break;
    }
  }
  return key;
}
