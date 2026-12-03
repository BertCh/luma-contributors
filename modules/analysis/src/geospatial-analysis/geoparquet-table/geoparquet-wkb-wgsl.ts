// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Bounds both the cursor walk and the maximum nested XY work of one invocation. */
export const GEOPARQUET_MAXIMUM_WKB_BYTES_PER_ROW = 8192;

export const GEOPARQUET_FLOAT_WORDS_WGSL = /* wgsl */ `
fn isNan64(words: vec2u) -> bool {
  return (words.x & 0x7fffffffu) > 0x7ff00000u ||
    ((words.x & 0x7fffffffu) == 0x7ff00000u && words.y != 0u);
}

fn narrowCoordinate(words: vec2u) -> u32 {
  return sub_fp64u32_to_f32_bits(words, vec2u(0u));
}

fn isFinite32(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}
`;

export function getGeoParquetWKBWalkWGSL(
  kind: 'points' | 'lines' | 'polygons',
  emit: boolean
): string {
  const typeCode = kind === 'points' ? 1 : kind === 'lines' ? 2 : 3;
  const writeVertex = emit
    ? `let word = positionsOffset + 2u * ((*walk).vertexBase + (*walk).vertexCount);
  positions[word] = bitcast<f32>(roundedX);
  positions[word + 1u] = bitcast<f32>(roundedY);`
    : '';
  const writePart =
    emit && kind !== 'points'
      ? `partOffsets[partOffsetsOffset + (*walk).partBase + (*walk).partCount] =
    (*walk).vertexBase + (*walk).vertexCount;`
      : '';
  const writePolygon =
    emit && kind === 'polygons'
      ? `polygonOffsets[polygonOffsetsOffset + (*walk).polygonBase + (*walk).polygonCount] =
    (*walk).partBase + (*walk).partCount;`
      : '';
  const walkBody =
    kind === 'points'
      ? 'return readPosition(walk, littleEndian, topLevel);'
      : kind === 'lines'
        ? 'return readPart(walk, littleEndian, false);'
        : `
  let ringCount = readCount(walk, littleEndian, 4u);
  if (!(*walk).accepted) { return false; }
  ${writePolygon}
  (*walk).polygonCount += 1u;
  for (var ringIndex = 0u; ringIndex < ringCount; ringIndex++) {
    if (!readPart(walk, littleEndian, true)) { return false; }
  }
  return true;`;

  return /* wgsl */ `
${GEOPARQUET_FLOAT_WORDS_WGSL}

const SINGLE_TYPE: u32 = ${typeCode}u;
const MAXIMUM_WKB_BYTES: u32 = ${GEOPARQUET_MAXIMUM_WKB_BYTES_PER_ROW}u;

struct GeometryWalk {
  cursor: u32,
  end: u32,
  vertexBase: u32,
  partBase: u32,
  polygonBase: u32,
  vertexCount: u32,
  partCount: u32,
  polygonCount: u32,
  accepted: bool,
}

fn readByte(byteIndex: u32) -> u32 {
  let word = payload[payloadOffset + byteIndex / 4u];
  return (word >> ((byteIndex % 4u) * 8u)) & 255u;
}

fn readWord(byteIndex: u32, littleEndian: bool) -> u32 {
  let first = readByte(byteIndex);
  let second = readByte(byteIndex + 1u);
  let third = readByte(byteIndex + 2u);
  let fourth = readByte(byteIndex + 3u);
  return select(
    (first << 24u) | (second << 16u) | (third << 8u) | fourth,
    first | (second << 8u) | (third << 16u) | (fourth << 24u),
    littleEndian
  );
}

fn readDouble(byteIndex: u32, littleEndian: bool) -> vec2u {
  let first = readWord(byteIndex, littleEndian);
  let second = readWord(byteIndex + 4u, littleEndian);
  return select(vec2u(first, second), vec2u(second, first), littleEndian);
}

// Canonicalize the signs of binary64 zeros for a linear ring closure comparison.
fn canonicalDouble(words: vec2u) -> vec2u {
  return select(words, vec2u(0u), (words.x & 0x7fffffffu) == 0u && words.y == 0u);
}

fn readCount(walk: ptr<function, GeometryWalk>, littleEndian: bool, minimumBytes: u32) -> u32 {
  if ((*walk).end - (*walk).cursor < 4u) {
    (*walk).accepted = false;
    return 0u;
  }
  let count = readWord((*walk).cursor, littleEndian);
  (*walk).cursor += 4u;
  if (count > ((*walk).end - (*walk).cursor) / minimumBytes) {
    (*walk).accepted = false;
    return 0u;
  }
  return count;
}

fn readPosition(
  walk: ptr<function, GeometryWalk>, littleEndian: bool, allowEmpty: bool
) -> bool {
  let byteIndex = (*walk).cursor;
  if ((*walk).end - byteIndex < 16u) { return false; }
  let sourceX = readDouble(byteIndex, littleEndian);
  let sourceY = readDouble(byteIndex + 8u, littleEndian);
  (*walk).cursor += 16u;
  if (allowEmpty && isNan64(sourceX) && isNan64(sourceY)) { return true; }
  let roundedX = narrowCoordinate(sourceX);
  let roundedY = narrowCoordinate(sourceY);
  if (!isFinite32(roundedX) || !isFinite32(roundedY)) { return false; }
  ${writeVertex}
  (*walk).vertexCount += 1u;
  return true;
}

fn readPart(walk: ptr<function, GeometryWalk>, littleEndian: bool, isRing: bool) -> bool {
  let vertexCount = readCount(walk, littleEndian, 16u);
  if (!(*walk).accepted || (isRing && vertexCount < 4u) ||
      (!isRing && vertexCount == 1u)) { return false; }
  if (isRing) {
    let first = (*walk).cursor;
    let last = first + 16u * (vertexCount - 1u);
    if (any(canonicalDouble(readDouble(first, littleEndian)) !=
            canonicalDouble(readDouble(last, littleEndian))) ||
        any(canonicalDouble(readDouble(first + 8u, littleEndian)) !=
            canonicalDouble(readDouble(last + 8u, littleEndian)))) { return false; }
  }
  ${writePart}
  (*walk).partCount += 1u;
  for (var vertexIndex = 0u; vertexIndex < vertexCount; vertexIndex++) {
    if (!readPosition(walk, littleEndian, false)) { return false; }
  }
  return true;
}

fn readSingle(walk: ptr<function, GeometryWalk>, littleEndian: bool, topLevel: bool) -> bool {
  ${walkBody}
}

fn readHeader(walk: ptr<function, GeometryWalk>) -> vec2u {
  let byteIndex = (*walk).cursor;
  if ((*walk).end - byteIndex < 5u) { return vec2u(0u); }
  let order = readByte(byteIndex);
  if (order > 1u) { return vec2u(0u); }
  (*walk).cursor += 5u;
  return vec2u(readWord(byteIndex + 1u, order == 1u), order);
}

fn walkGeometry(walk: ptr<function, GeometryWalk>) -> bool {
  let header = readHeader(walk);
  if (header.x == SINGLE_TYPE) {
    return readSingle(walk, header.y == 1u, true) && (*walk).cursor == (*walk).end;
  }
  if (header.x != SINGLE_TYPE + 3u) { return false; }
  // A child includes its own byte order and type; nine bytes is a lower bound.
  let childCount = readCount(walk, header.y == 1u, 9u);
  if (!(*walk).accepted) { return false; }
  for (var childIndex = 0u; childIndex < childCount; childIndex++) {
    let child = readHeader(walk);
    if (child.x != SINGLE_TYPE || !readSingle(walk, child.y == 1u, false)) { return false; }
  }
  return (*walk).cursor == (*walk).end;
}
`;
}
