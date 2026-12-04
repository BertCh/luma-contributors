import{f as e,s as t}from"./raster-grid-004g_EJ0.js";import{p as n,s as r}from"./wgsl-common-BKrfDSni.js";var i=[{code:1,columnOffset:1,rowOffset:0},{code:2,columnOffset:1,rowOffset:1},{code:4,columnOffset:0,rowOffset:1},{code:8,columnOffset:-1,rowOffset:1},{code:16,columnOffset:-1,rowOffset:0},{code:32,columnOffset:-1,rowOffset:-1},{code:64,columnOffset:0,rowOffset:-1},{code:128,columnOffset:1,rowOffset:-1}];function a(t,n){e(t,n,{cellSizeIndex:0,northEdgeIndex:2})}function o(e){let i=e.cellSizeMode===`uniform`?`return cellSize;`:`let rowFraction = rowCoordinate / f32(GRID_HEIGHT);
  let edge = mix(settings[settingsOffset + 2u], settings[settingsOffset + 3u], rowFraction);
  ${t(e.cellSizeMode)}
  return cellSize * groundScale;`;return`
const GRID_WIDTH: u32 = ${e.width}u;
const GRID_HEIGHT: u32 = ${e.height}u;
const GRID_NONE: u32 = 0xffffffffu;

// Bit tests: shader compilers may fold 'value != value' away under fast-math assumptions.
${n}
fn isNaNValue(value: f32) -> bool { return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u; }
fn getInfinity() -> f32 { var bits = 0x7f800000u; return bitcast<f32>(bits); }
${r}

// Offsets are packed as two-bit (offset + 1) fields so no dynamically indexed private array is needed.
fn getD8ColumnOffset(direction: u32) -> i32 {
  return i32((0x901au >> ((direction & 7u) * 2u)) & 3u) - 1;
}
fn getD8RowOffset(direction: u32) -> i32 {
  return i32((0x1a9u >> ((direction & 7u) * 2u)) & 3u) - 1;
}
fn getD8Code(direction: u32) -> u32 { return 1u << direction; }

// Returns the neighboring cell index in one D8 direction, or GRID_NONE outside the grid.
fn getD8Neighbor(cell: u32, direction: u32) -> u32 {
  let column = i32(cell % GRID_WIDTH) + getD8ColumnOffset(direction);
  let row = i32(cell / GRID_WIDTH) + getD8RowOffset(direction);
  if (column < 0 || row < 0 || column >= i32(GRID_WIDTH) || row >= i32(GRID_HEIGHT)) {
    return GRID_NONE;
  }
  return u32(row) * GRID_WIDTH + u32(column);
}

// Ground meters per cell at a continuous row coordinate (row index + 0.5 is a cell center).
fn getGroundCellSizeAtRowCoordinate(rowCoordinate: f32) -> vec2<f32> {
  let cellSize = vec2<f32>(settings[settingsOffset], settings[settingsOffset + 1u]);
  ${i}
}

// Ground length of one D8 move from centerRow, measured at the midpoint row (symmetric).
fn getD8Distance(direction: u32, centerRow: u32) -> f32 {
  let rowOffset = getD8RowOffset(direction);
  let neighborRow = i32(centerRow) + rowOffset;
  let ground = getGroundCellSizeAtRowCoordinate((f32(centerRow) + f32(neighborRow) + 1.0) * 0.5);
  if (rowOffset == 0) { return ground.x; }
  if (getD8ColumnOffset(direction) == 0) { return ground.y; }
  return sqrt(ground.x * ground.x + ground.y * ground.y);
}`}export{o as n,a as r,i as t};