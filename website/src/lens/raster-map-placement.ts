// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type RasterAffine = readonly [number, number, number, number, number, number];
const RASTER_FRAME_FIELDS = ['frameId', 'crs', 'coordinateModel', 'unit'] as const;

export type RasterMapGeometry = {
  kind: string;
  shape?: readonly [number, number];
  origin?: readonly [number, number];
  cellSize?: number;
  rowDirection?: string;
  affine?: RasterAffine;
  pixelInterpretation?: 'area' | 'point';
  coordinateModel?: string;
  unit?: string;
  frameId?: string;
  crs?: string;
};

type RasterMapCapture = {
  graph?: string;
  role?: string;
  keySpace?: string;
  values: ArrayLike<number>;
  components?: number;
  geometry?: RasterMapGeometry;
};

export type MapKeySpace = {
  id: string;
  size?: number;
  indexSpace?: string;
  shape?: readonly number[];
};

export type LensMapFrame = {
  width: number;
  height: number;
  project: (x: number, y: number) => [number, number];
};

type RasterPlacement = {
  affine: RasterAffine;
  geometry: RasterMapGeometry;
  bounds: RasterBounds;
};

type RasterBounds = {
  frame: LensMapFrame;
  minimumX: number;
  maximumY: number;
  determinant?: number;
};

export function createAxisAlignedMapFrame(
  minimumX: number,
  maximumX: number,
  minimumY: number,
  maximumY: number
): LensMapFrame {
  const width = maximumX - minimumX;
  const height = maximumY - minimumY;
  return {
    width,
    height,
    project: (x, y) => [(x - minimumX) / width, 1 - (y - minimumY) / height]
  };
}

/** Finds the first placed output, then the first placed raster of any other role. */
export function extractPlacedRaster<Capture extends RasterMapCapture>(
  captures: readonly Capture[],
  keySpaces: readonly MapKeySpace[]
) {
  const rasterCaptures = captures.filter(capture => hasCompleteRaster(capture));
  const placements = new Map<Capture, RasterPlacement>();
  for (const capture of rasterCaptures) {
    const placement = getIndependentPlacement(capture, keySpaces);
    if (placement) placements.set(capture, placement);
  }
  const ordered = [
    ...rasterCaptures.filter(capture => capture.role === 'output'),
    ...rasterCaptures.filter(capture => capture.role !== 'output')
  ];
  for (const capture of ordered) {
    const shape = capture.geometry?.shape;
    if (!shape) continue;
    const placement = resolveRasterPlacement(capture, placements);
    if (!placement) continue;
    const [columns, rows] = shape;
    const {affine, bounds} = placement;
    const legacyAffine = readRasterTransform({
      ...capture.geometry,
      kind: 'raster',
      affine: undefined,
      pixelInterpretation: 'area'
    });
    const keepLegacyPreview = legacyAffine?.every((value, index) => value === affine[index]);
    const raster = packRasterSamples(capture, columns, rows, affine, bounds, !!keepLegacyPreview);
    const projectOverlay = makeOverlayProjector(
      capture,
      placement,
      placements,
      keySpaces,
      raster.frame
    );
    return {capture, projectOverlay, ...raster};
  }
  return undefined;
}

function hasCompleteRaster(capture: RasterMapCapture): boolean {
  const geometry = capture.geometry;
  if (geometry?.kind !== 'raster' || !geometry.shape) return false;
  const [width, height] = geometry.shape;
  const components = capture.components ?? 1;
  const valueCount = width * height * components;
  return (
    Number.isSafeInteger(width) &&
    width > 0 &&
    Number.isSafeInteger(height) &&
    height > 0 &&
    Number.isSafeInteger(components) &&
    components > 0 &&
    Number.isSafeInteger(valueCount) &&
    valueCount === capture.values.length
  );
}

/** Returns the affine from outer pixel corners, including for point-interpreted captures. */
function readRasterTransform(geometry: RasterMapGeometry): RasterAffine | undefined {
  const {affine, origin, cellSize, rowDirection, pixelInterpretation} = geometry;
  if (affine !== undefined) {
    if (affine.length !== 6 || ![...affine].every(Number.isFinite)) return undefined;
    if (pixelInterpretation !== 'point') return affine;
    const [columnX, rowX, originX, columnY, rowY, originY] = affine;
    return [
      columnX,
      rowX,
      originX - (columnX + rowX) / 2,
      columnY,
      rowY,
      originY - (columnY + rowY) / 2
    ];
  }
  if (
    !origin ||
    !Number.isFinite(origin[0]) ||
    !Number.isFinite(origin[1]) ||
    cellSize === undefined ||
    !Number.isFinite(cellSize) ||
    cellSize <= 0
  )
    return undefined;
  const rowSize = rowDirection === 'north' ? cellSize : -cellSize;
  const halfCell = pixelInterpretation === 'point' ? 0.5 : 0;
  return [cellSize, 0, origin[0] - halfCell * cellSize, 0, rowSize, origin[1] - halfCell * rowSize];
}

function getIndependentPlacement(
  capture: RasterMapCapture,
  keySpaces: readonly MapKeySpace[]
): RasterPlacement | undefined {
  const geometry = capture.geometry;
  if (!geometry?.shape) return undefined;
  const [width, height] = geometry.shape;
  let affine = readRasterTransform(geometry);
  // A matching grid permits legacy defaults when the record supplies at least an origin or scale.
  if (!affine && geometry.affine === undefined && hasDeclaredGrid(capture, keySpaces)) {
    const localScale =
      geometry.cellSize !== undefined &&
      geometry.frameId === undefined &&
      geometry.crs === undefined &&
      geometry.coordinateModel !== 'geographic';
    if (geometry.origin !== undefined || localScale) {
      const cellSize = geometry.cellSize ?? 1;
      affine = readRasterTransform({
        ...geometry,
        cellSize,
        origin: geometry.origin ?? [0, geometry.rowDirection === 'north' ? 0 : height * cellSize]
      });
    }
  }
  if (!affine) return undefined;
  const bounds = getRasterBounds(affine, width, height);
  return bounds ? {affine, geometry, bounds} : undefined;
}

function hasDeclaredGrid(capture: RasterMapCapture, keySpaces: readonly MapKeySpace[]): boolean {
  const shape = capture.geometry?.shape;
  const grid = keySpaces.find(space => space.id === capture.keySpace);
  return (
    !!shape &&
    grid?.indexSpace === '2d' &&
    grid.shape?.length === 2 &&
    grid.shape[0] === shape[0] &&
    grid.shape[1] === shape[1] &&
    (grid.size === undefined || grid.size === shape[0] * shape[1])
  );
}

function resolveRasterPlacement(
  capture: RasterMapCapture,
  placements: ReadonlyMap<RasterMapCapture, RasterPlacement>
): RasterPlacement | undefined {
  const geometry = capture.geometry;
  const own = placements.get(capture);
  if (
    !geometry?.shape ||
    !capture.keySpace ||
    geometry.affine !== undefined ||
    (geometry.origin !== undefined && (own || geometry.cellSize !== undefined))
  )
    return own;
  const [width, height] = geometry.shape;
  let inherited = own;
  let foundAnchor = false;
  let ambiguous = false;
  for (const [peer, placement] of placements) {
    const {geometry: peerGeometry, affine} = placement;
    if (
      peer === capture ||
      peer.keySpace !== capture.keySpace ||
      peerGeometry.shape?.[0] !== width ||
      peerGeometry.shape?.[1] !== height ||
      !matchesRasterMetadata(geometry, peerGeometry, affine)
    )
      continue;
    const anchored = peerGeometry.affine !== undefined || peerGeometry.origin !== undefined;
    if (anchored && !foundAnchor) {
      // A recorded world origin takes precedence over the format's local-origin default.
      inherited = placement;
      foundAnchor = true;
      ambiguous = false;
    } else if (anchored === foundAnchor) {
      if (inherited && !sameRasterPlacement(inherited, placement)) ambiguous = true;
      else inherited = placement;
    }
  }
  return ambiguous ? undefined : inherited;
}

function sameRasterPlacement(first: RasterPlacement, second: RasterPlacement): boolean {
  return (
    first.affine.every((coefficient, index) => coefficient === second.affine[index]) &&
    first.geometry.shape?.[0] === second.geometry.shape?.[0] &&
    first.geometry.shape?.[1] === second.geometry.shape?.[1] &&
    RASTER_FRAME_FIELDS.every(field => first.geometry[field] === second.geometry[field])
  );
}

function matchesRasterMetadata(
  geometry: RasterMapGeometry,
  peer: RasterMapGeometry,
  affine: RasterAffine
): boolean {
  if (
    RASTER_FRAME_FIELDS.some(
      field => geometry[field] !== undefined && peer[field] !== geometry[field]
    )
  )
    return false;
  if (
    geometry.pixelInterpretation !== undefined &&
    geometry.pixelInterpretation !== (peer.pixelInterpretation ?? 'area')
  )
    return false;
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  if (
    geometry.rowDirection !== undefined &&
    (geometry.rowDirection === 'north' ? rowY <= 0 : rowY >= 0)
  )
    return false;
  if (
    geometry.cellSize !== undefined &&
    (columnX !== geometry.cellSize ||
      rowX !== 0 ||
      columnY !== 0 ||
      Math.abs(rowY) !== geometry.cellSize)
  )
    return false;
  const shift = geometry.pixelInterpretation === 'point' ? 0.5 : 0;
  return (
    !geometry.origin ||
    (geometry.origin[0] === originX + shift * (columnX + rowX) &&
      geometry.origin[1] === originY + shift * (columnY + rowY))
  );
}

// Oblique previews invert the recorded linear part directly in Float64. A determinant below
// the normal range may have lost significant bits (or underflowed to zero).
const MINIMUM_OBLIQUE_DETERMINANT = 2 ** -1022;

function getRasterBounds(
  affine: RasterAffine,
  columns: number,
  rows: number
): RasterBounds | undefined {
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const columnEndX = originX + columnX * columns;
  const rowEndX = originX + rowX * rows;
  const farEndX = columnEndX + rowX * rows;
  const columnEndY = originY + columnY * columns;
  const rowEndY = originY + rowY * rows;
  const farEndY = columnEndY + rowY * rows;
  const minimumX = Math.min(originX, columnEndX, rowEndX, farEndX);
  const maximumX = Math.max(originX, columnEndX, rowEndX, farEndX);
  const minimumY = Math.min(originY, columnEndY, rowEndY, farEndY);
  const maximumY = Math.max(originY, columnEndY, rowEndY, farEndY);
  const frame = createAxisAlignedMapFrame(minimumX, maximumX, minimumY, maximumY);
  if (
    !Number.isFinite(frame.width) ||
    frame.width <= 0 ||
    !Number.isFinite(frame.height) ||
    frame.height <= 0
  )
    return undefined;
  if (rowX === 0 && columnY === 0) return {frame, minimumX, maximumY};
  const determinant = columnX * rowY - rowX * columnY;
  if (!Number.isFinite(determinant) || Math.abs(determinant) < MINIMUM_OBLIQUE_DETERMINANT)
    return undefined;
  return {frame, minimumX, maximumY, determinant};
}

function makeOverlayProjector(
  raster: RasterMapCapture,
  placement: RasterPlacement,
  placements: ReadonlyMap<RasterMapCapture, RasterPlacement>,
  keySpaces: readonly MapKeySpace[],
  frame: LensMapFrame
) {
  const {geometry: grid, affine} = placement;
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const declaredGrid = hasDeclaredGrid(raster, keySpaces);
  const graphHasOneGrid =
    raster.graph !== undefined &&
    [...placements].every(
      ([peer, other]) =>
        peer === raster ||
        peer.graph !== raster.graph ||
        (peer.keySpace === raster.keySpace && sameRasterPlacement(placement, other))
    );
  return (overlay: RasterMapCapture): LensMapFrame['project'] | undefined => {
    const geometry = overlay.geometry;
    if (!geometry) return undefined;
    if (
      (geometry.frameId !== undefined && geometry.frameId !== grid.frameId) ||
      (geometry.crs !== undefined && geometry.crs !== grid.crs)
    )
      return undefined;
    const sameGraph = raster.graph !== undefined && raster.graph === overlay.graph;
    if (geometry.unit === 'cell') {
      if (!declaredGrid) return undefined;
      if (overlay.keySpace !== raster.keySpace) {
        const namesOtherGrid = keySpaces.some(
          space => space.id === overlay.keySpace && space.indexSpace === '2d'
        );
        if (namesOtherGrid || !sameGraph || !graphHasOneGrid) return undefined;
      }
      // Cell coordinates are centre-relative in the record, including fractional contour points.
      return (column, row) =>
        frame.project(
          originX + columnX * (column + 0.5) + rowX * (row + 0.5),
          originY + columnY * (column + 0.5) + rowY * (row + 0.5)
        );
    }
    const sameFrame =
      (geometry.frameId !== undefined && geometry.frameId === grid.frameId) ||
      (geometry.crs !== undefined && geometry.crs === grid.crs);
    if (
      (sameFrame || sameGraph) &&
      geometry.unit === grid.unit &&
      geometry.coordinateModel === grid.coordinateModel &&
      (geometry.coordinateModel === 'projected' || geometry.coordinateModel === 'geographic')
    )
      return frame.project;
    return undefined;
  };
}

const MAXIMUM_RASTER_CELLS = 2000;

function packRasterSamples(
  capture: RasterMapCapture,
  width: number,
  height: number,
  affine: RasterAffine,
  bounds: RasterBounds,
  keepLegacyPreview: boolean
) {
  const [columnX, , , , rowY] = affine;
  const flipColumns = columnX < 0;
  const flipRows = rowY > 0;
  const oblique = bounds.determinant !== undefined;
  // Models whose legacy placement was already correct must keep the exact established byte walk.
  const stride = keepLegacyPreview ? 1 : (capture.components ?? 1);
  const factor = Math.max(1, Math.ceil(Math.sqrt((width * height) / MAXIMUM_RASTER_CELLS)));
  const outputWidth = Math.ceil(width / factor);
  const outputHeight = Math.ceil(height / factor);
  const cells = new Float64Array(outputWidth * outputHeight);
  const counts = new Float64Array(outputWidth * outputHeight);
  for (let row = 0; row < height; row++) {
    const sourceRow = !oblique && flipRows ? height - 1 - row : row;
    const outputRow = keepLegacyPreview
      ? Math.floor(row / factor)
      : Math.floor(((row + 0.5) * outputHeight) / height);
    for (let column = 0; column < width; column++) {
      const sourceColumn = !oblique && flipColumns ? width - 1 - column : column;
      const value = capture.values[(sourceRow * width + sourceColumn) * stride];
      if (!Number.isFinite(value)) continue;
      const outputColumn = keepLegacyPreview
        ? Math.floor(column / factor)
        : Math.floor(((column + 0.5) * outputWidth) / width);
      const outputCell = outputRow * outputWidth + outputColumn;
      cells[outputCell] += value;
      counts[outputCell] += 1;
    }
  }
  const means = Array.from(cells, (total, index) => (counts[index] ? total / counts[index] : 0));
  const sorted = means.filter(Number.isFinite).sort((first, second) => first - second);
  const minimum = sorted[Math.floor(sorted.length * 0.01)] ?? 0;
  const maximum = sorted[Math.floor(sorted.length * 0.99)] ?? 1;
  const range = maximum - minimum || 1;
  const bytes = Uint8Array.from(means, value =>
    Math.round(255 * Math.min(1, Math.max(0, (value - minimum) / range)))
  );
  const {frame} = bounds;
  if (bounds.determinant !== undefined) {
    const resampled = resampleObliqueRaster(
      bytes,
      outputWidth,
      outputHeight,
      width,
      height,
      affine,
      bounds,
      bounds.determinant
    );
    return {
      ...resampled,
      frame,
      minimum,
      maximum,
      worldAspectRatio: frame.width / frame.height
    };
  }
  const displayFrame =
    keepLegacyPreview && (width % factor !== 0 || height % factor !== 0)
      ? {
          ...frame,
          project: (x: number, y: number): [number, number] => {
            const [column, row] = frame.project(x, y);
            return [
              projectLegacyBlock(column, width, factor, outputWidth),
              projectLegacyBlock(row, height, factor, outputHeight)
            ];
          }
        }
      : frame;
  return {
    width: outputWidth,
    height: outputHeight,
    minimum,
    maximum,
    bytes,
    frame: displayFrame,
    worldAspectRatio: keepLegacyPreview ? undefined : frame.width / frame.height
  };
}

/** Map old block edges to the equal-width display cells without changing the encoded raster. */
function projectLegacyBlock(
  position: number,
  size: number,
  factor: number,
  blocks: number
): number {
  if (size % factor === 0) return position;
  const cell = position * size;
  const block = Math.min(blocks - 1, Math.max(0, Math.floor(cell / factor)));
  const start = block * factor;
  return (block + (cell - start) / Math.min(factor, size - start)) / blocks;
}

/** Pull nearest neighbours into world-aligned bounds, leaving empty corners at byte zero. */
function resampleObliqueRaster(
  source: Uint8Array,
  sourceWidth: number,
  sourceHeight: number,
  columns: number,
  rows: number,
  affine: RasterAffine,
  bounds: RasterBounds,
  determinant: number
) {
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const {frame, minimumX, maximumY} = bounds;
  const cellStep =
    Math.min(
      Math.max(Math.abs(columnX), Math.abs(columnY)),
      Math.max(Math.abs(rowX), Math.abs(rowY))
    ) / 2;
  const step = Math.max(
    cellStep,
    frame.width / MAXIMUM_RASTER_CELLS,
    frame.height / MAXIMUM_RASTER_CELLS
  );
  const desiredWidth = Math.ceil(frame.width / step);
  const desiredHeight = Math.ceil(frame.height / step);
  const factor = Math.max(
    1,
    Math.ceil(Math.sqrt((desiredWidth * desiredHeight) / MAXIMUM_RASTER_CELLS))
  );
  const width = Math.ceil(desiredWidth / factor);
  const height = Math.ceil(desiredHeight / factor);
  const bytes = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    const offsetY = maximumY - originY - ((row + 0.5) / height) * frame.height;
    for (let column = 0; column < width; column++) {
      const offsetX = minimumX - originX + ((column + 0.5) / width) * frame.width;
      const sourceColumn = (rowY * offsetX - rowX * offsetY) / determinant;
      const sourceRow = (columnX * offsetY - columnY * offsetX) / determinant;
      if (sourceColumn >= 0 && sourceColumn < columns && sourceRow >= 0 && sourceRow < rows) {
        const sourcePreviewRow = Math.min(
          sourceHeight - 1,
          Math.floor((sourceRow / rows) * sourceHeight)
        );
        const sourcePreviewColumn = Math.min(
          sourceWidth - 1,
          Math.floor((sourceColumn / columns) * sourceWidth)
        );
        bytes[row * width + column] = source[sourcePreviewRow * sourceWidth + sourcePreviewColumn];
      }
    }
  }
  return {width, height, bytes};
}
