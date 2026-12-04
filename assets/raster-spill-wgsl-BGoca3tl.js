import{p as e}from"./wgsl-common-BKrfDSni.js";function t(t,n){return`
const SPILL_WIDTH: u32 = ${t}u;
const SPILL_HEIGHT: u32 = ${n}u;
const SPILL_NONE: u32 = 0xffffffffu;
const SPILL_BOUNDARY_FLAG: u32 = 0x80000000u;
const SPILL_ID_MASK: u32 = 0x7fffffffu;
const SPILL_INFINITE_KEY: u32 = 0xffffffffu;

fn getSpillNeighbor(cell: u32, direction: u32) -> u32 {
  var columnOffsets = array<i32, 8>(1, 1, 0, -1, -1, -1, 0, 1);
  var rowOffsets = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  let column = i32(cell % SPILL_WIDTH) + columnOffsets[direction];
  let row = i32(cell / SPILL_WIDTH) + rowOffsets[direction];
  if (column < 0 || row < 0 || column >= i32(SPILL_WIDTH) || row >= i32(SPILL_HEIGHT)) {
    return SPILL_NONE;
  }
  return u32(row) * SPILL_WIDTH + u32(column);
}

${e}
fn getSpillKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, bits >= 0x80000000u);
}

fn getSpillValueBits(key: u32) -> u32 {
  return select(~key, key & 0x7fffffffu, key >= 0x80000000u);
}`}export{t};