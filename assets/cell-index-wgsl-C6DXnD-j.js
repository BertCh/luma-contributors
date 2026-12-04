import{i as e,n as t,r as n,t as r}from"./s2-hilbert-tables-D0rMRerU.js";function i(){let e=[];for(let t of r){let n=[0,0,0,0];t.forEach((e,t)=>{n[e]=t}),e.push(...n)}return e}function a(e){return`
fn ${e}(degrees: f32) -> f32 {
  let bits = bitcast<u32>(degrees);
  let biasedExponent = (bits >> 23u) & 0xffu;
  if (biasedExponent < 151u || biasedExponent == 255u) {
    return degrees;
  }
  // degrees = +-mantissa * 2^(biasedExponent - 150) with a 24-bit integer mantissa.
  let mantissa = (bits & 0x7fffffu) | 0x800000u;
  var power = 1u;
  for (var step = 151u; step <= biasedExponent; step++) {
    power = (power * 2u) % 360u;
  }
  let residue = f32(((mantissa % 360u) * power) % 360u);
  return select(residue, -residue, (bits >> 31u) != 0u);
}
`}function o(e,t,n){return`fn ${e}(angle: f32) -> vec2f {
  let degrees = ${t}(angle);
  let quadrant = round(${n===`s2`?`degrees / 90.0`:`degrees * (1.0 / 90.0)`});
${n===`s2`?`  let x = (degrees - quadrant * 90.0) * CELL_INDEX_S2_RADIANS_PER_DEGREE;
  let x2 = x * x;
  let sine = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0)))));
  let cosine = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0)))));
`:`  let reduced = (degrees - quadrant * 90.0) * 0.017453292519943295;
  let x2 = reduced * reduced;
  let sine = reduced * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 +
    x2 * (1.0 / 362880.0 + x2 * (-1.0 / 39916800.0))))));
  let cosine = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 +
    x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0 + x2 * (1.0 / 479001600.0))))));
`}
  let turn = u32(i32(quadrant)) & 3u;
  if (turn == 1u) { return vec2f(cosine, -sine); }
  if (turn == 2u) { return vec2f(-sine, -cosine); }
  if (turn == 3u) { return vec2f(-cosine, sine); }
  return vec2f(sine, cosine);
}
`}var s=`
${n}
${e}
fn cellIndexQuadkeyFromLngLat(longitude: f32, latitude: f32, zoom: u32) -> vec2u {
  let x = quadbinGetTileX(longitude, zoom);
  let y = quadbinGetTileY(latitude, zoom);
  let morton = quadbinGetCompactKey(x, y);
  return vec2u(morton.x | (zoom << 26u), morton.y);
}
`,c=`
${n}
${e}
fn cellIndexGeohashFromLngLat(longitude: f32, latitude: f32, length: u32) -> vec2u {
  let totalBits = 5u * length;
  let longitudeBits = (totalBits + 1u) / 2u;
  let latitudeBits = totalBits / 2u;
  var longitudeIndex = cellMaskLow32(longitudeBits);
  if (longitude < 180.0) {
    longitudeIndex = quadbinGetTileX(longitude, longitudeBits);
  }
  var latitudeIndex = cellMaskLow32(latitudeBits);
  if (latitude < 90.0) {
    latitudeIndex = quadbinGetTileX(2.0 * max(latitude, -90.0), latitudeBits);
  }
  var interleaved = quadbinGetCompactKey(longitudeIndex, latitudeIndex);
  if ((totalBits & 1u) == 0u) {
    interleaved = quadbinGetCompactKey(latitudeIndex, longitudeIndex);
  }
  return vec2u(interleaved.x | (length << 28u), interleaved.y);
}
`,l=`
${n}
const CELL_INDEX_S2_IJ_TO_POSITION = array<u32, 16>(${i().map(e=>`${e}u`).join(`, `)});
const CELL_INDEX_S2_POSITION_TO_ORIENTATION = array<u32, 4>(${t.map(e=>`${e}u`).join(`, `)});
const CELL_INDEX_S2_RADIANS_PER_DEGREE: f32 = 0.017453292519943295;
${a(`cellIndexS2ReduceDegrees`)}
/**
 * (sin, cos) of an angle in degrees, exact quadrant reduction plus polynomials on [-45, 45].
 * Any finite angle: magnitudes from 2^24 up are first reduced modulo 360 exactly.
 */
${o(`cellIndexS2SinCosDegrees`,`cellIndexS2ReduceDegrees`,`s2`)}
fn cellIndexS2UvToSt(uv: f32) -> f32 {
  if (uv >= 0.0) {
    return 0.5 * sqrt(1.0 + 3.0 * uv);
  }
  return 1.0 - 0.5 * sqrt(1.0 - 3.0 * uv);
}

fn cellIndexS2StToIj(st: f32) -> u32 {
  let scaled = floor(st * 1073741824.0);
  if (scaled >= 1073741824.0) {
    return 1073741823u;
  }
  return u32(max(scaled, 0.0));
}

fn cellIndexS2FromLngLat(longitude: f32, latitude: f32, level: u32) -> vec2u {
  let lngTrig = cellIndexS2SinCosDegrees(longitude);
  let latTrig = cellIndexS2SinCosDegrees(clamp(latitude, -90.0, 90.0));
  let cosLatitude = max(latTrig.y, 0.0);
  let p = vec3f(cosLatitude * lngTrig.y, cosLatitude * lngTrig.x, latTrig.x);
  let magnitude = abs(p);
  var axis = 2u;
  if (magnitude.x > magnitude.y) {
    if (magnitude.x > magnitude.z) {
      axis = 0u;
    }
  } else if (magnitude.y > magnitude.z) {
    axis = 1u;
  }
  let component = select(p.z, select(p.y, p.x, axis == 0u), axis < 2u);
  let face = axis + select(0u, 3u, component < 0.0);
  var uv: vec2f;
  if (face == 0u) {
    uv = vec2f(p.y / p.x, p.z / p.x);
  } else if (face == 1u) {
    uv = vec2f(-p.x / p.y, p.z / p.y);
  } else if (face == 2u) {
    uv = vec2f(-p.x / p.z, -p.y / p.z);
  } else if (face == 3u) {
    uv = vec2f(p.z / p.x, p.y / p.x);
  } else if (face == 4u) {
    uv = vec2f(p.z / p.y, -p.x / p.y);
  } else {
    uv = vec2f(-p.y / p.z, -p.x / p.z);
  }
  let i = cellIndexS2StToIj(cellIndexS2UvToSt(uv.x));
  let j = cellIndexS2StToIj(cellIndexS2UvToSt(uv.y));
  return cellIndexS2Encode(face, i, j, level);
}

// IJ are leaf coordinates. Only the high 'level' bits of each coordinate enter the key.
fn cellIndexS2Encode(face: u32, i: u32, j: u32, level: u32) -> vec2u {
  var orientation = face & 1u;
  // Face in bits 61..63 and the level marker at bit 60 - 2 level.
  var key = cellShiftLeft(vec2u(0u, face), 61u) | cellShiftLeft(vec2u(0u, 1u), 60u - 2u * level);
  for (var step = 0u; step < level; step++) {
    let bit = 29u - step;
    let ij = (((i >> bit) & 1u) << 1u) | ((j >> bit) & 1u);
    let position = CELL_INDEX_S2_IJ_TO_POSITION[orientation * 4u + ij];
    orientation = orientation ^ CELL_INDEX_S2_POSITION_TO_ORIENTATION[position];
    key = key | cellShiftLeft(vec2u(0u, position), 59u - 2u * step);
  }
  return key;
}
`;export{a,o as i,s as n,l as r,c as t};