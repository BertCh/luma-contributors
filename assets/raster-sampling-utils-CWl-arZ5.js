import{y as e}from"./construction-snapshot-DoJVhTks.js";import{g as t}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as r,r as i}from"./wgsl-common-BKrfDSni.js";import{a}from"./raster-grid-metadata-DO6MhI3g.js";import{a as o}from"./raster-algebra-input-BHpCKD9G.js";function s(e){return o(e)?{"values.storage.values":e.storage.kind===`buffer`?e.storage.values:void 0,"values.validity":e.validity}:{values:e}}function c(n,r,i,a,o){if(!i)throw Error(`${n} needs ${r}`);if(t(i))throw Error(`${n} ${r} must be a single packed view, not a chunked vector`);if(e(i,[a],`${n} ${r}`),i.length<o)throw Error(`${n} ${r} must hold at least ${o} rows`)}function l(e,t,n){let r=a(e,t);if(r>2147483647)throw Error(`${e} grid width * height must not exceed 2^31 - 1`);if(n!==void 0&&!Number.isFinite(n))throw Error(`${e} noDataValue must be finite (NaN cells are always nodata)`);return r}var u=`
fn getRasterCellIndex(position: f32, origin: f32, step: f32, inverseStep: f32) -> f32 {
  let offset = position - origin;
  var cell = floor(offset * inverseStep);
  let firstEdge = origin + cell * step;
  let nextEdge = origin + (cell + 1.0) * step;
  if (step > 0.0) {
    if (position < firstEdge) { cell -= 1.0; }
    else if (position >= nextEdge) { cell += 1.0; }
  } else {
    if (position > firstEdge) { cell -= 1.0; }
    else if (position <= nextEdge) { cell += 1.0; }
  }
  return cell;
}`;function d(e){let{width:t,height:a,noDataValue:o,hasValidity:s}=e;return`
const RASTER_WIDTH: i32 = ${t};
const RASTER_HEIGHT: i32 = ${a};
${u}
${i}
fn isNaNValue(value: f32) -> bool { return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u; }
${r}

// Cell value with every nodata convention folded into NaN.
fn fetchCell(column: i32, row: i32) -> f32 {
  let cell = u32(row * RASTER_WIDTH + column);
  var value = raster[rasterOffset + cell];
  // An infinity is nodata like NaN (the published band rule): a weighted sum cannot interpolate it.
  if (!isFiniteValue(value)) { value = getNaN(); }
  ${s?`if (validity[validityOffset + cell] == 0u) { value = getNaN(); }`:``}
  ${o===void 0?``:`if (value == ${n(o)}) { value = getNaN(); }`}
  return value;
}
fn fetchClamped(column: i32, row: i32) -> f32 {
  return fetchCell(clamp(column, 0, RASTER_WIDTH - 1), clamp(row, 0, RASTER_HEIGHT - 1));
}

fn getCubicWeights(t: f32) -> vec4<f32> {
  return vec4<f32>(
    t * (-0.5 + t * (1.0 - 0.5 * t)),
    1.0 + t * t * (-2.5 + 1.5 * t),
    t * (0.5 + t * (2.0 - 1.5 * t)),
    t * t * (-0.5 + 0.5 * t)
  );
}

// A sample participates only when both of its axis weights are nonzero.
fn sampleBilinear(iu: i32, iv: i32, fx: f32, fy: f32, renormalize: bool) -> f32 {
  var wx = array<f32, 2>(1.0 - fx, fx);
  var wy = array<f32, 2>(1.0 - fy, fy);
  var sum = 0.0;
  var weightSum = 0.0;
  var hasNoData = false;
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      if (wx[i] != 0.0 && wy[j] != 0.0) {
        let value = fetchClamped(iu + i, iv + j);
        let weight = wx[i] * wy[j];
        if (isNaNValue(value)) {
          hasNoData = true;
        } else {
          sum += weight * value;
          weightSum += weight;
        }
      }
    }
  }
  if (!hasNoData) {
    return sum;
  }
  if (renormalize && weightSum > 0.0) {
    return sum / weightSum;
  }
  return getNaN();
}

fn sampleBicubic(iu: i32, iv: i32, fx: f32, fy: f32, renormalize: bool) -> f32 {
  let cx = getCubicWeights(fx);
  let cy = getCubicWeights(fy);
  var wx = array<f32, 4>(cx.x, cx.y, cx.z, cx.w);
  var wy = array<f32, 4>(cy.x, cy.y, cy.z, cy.w);
  var cells = array<f32, 16>();
  var hasNoData = false;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      if (wx[i] != 0.0 && wy[j] != 0.0) {
        let value = fetchClamped(iu - 1 + i, iv - 1 + j);
        cells[j * 4 + i] = value;
        if (isNaNValue(value)) {
          hasNoData = true;
        }
      }
    }
  }
  if (hasNoData) {
    return sampleBilinear(iu, iv, fx, fy, renormalize);
  }
  var result = 0.0;
  for (var j = 0; j < 4; j++) {
    if (wy[j] != 0.0) {
      var row = 0.0;
      for (var i = 0; i < 4; i++) {
        if (wx[i] != 0.0) {
          row += wx[i] * cells[j * 4 + i];
        }
      }
      result += wy[j] * row;
    }
  }
  return result;
}

fn sampleRaster(x: f32, y: f32) -> f32 {
  if (isNaNValue(x) || isNaNValue(y)) {
    return getNaN();
  }
  let minX = params[paramsOffset];
  let minY = params[paramsOffset + 1u];
  if (x < minX || x > params[paramsOffset + 2u] || y < minY || y > params[paramsOffset + 3u]) {
    return getNaN();
  }
  let method = u32(params[paramsOffset + 8u]);
  let renormalize = params[paramsOffset + 9u] != 0.0;
  // The row coordinate counts from the outer edge of row 0 with a signed step, so it is correct
  // for rows that advance toward larger or smaller y.
  let tx = (x - minX) * params[paramsOffset + 6u];
  let ty = (y - params[paramsOffset + 11u]) * params[paramsOffset + 7u];
  if (method == 0u) {
    let column = getRasterCellIndex(x, minX, params[paramsOffset + 4u], params[paramsOffset + 6u]);
    let rowStep = select(-params[paramsOffset + 5u], params[paramsOffset + 5u], params[paramsOffset + 7u] > 0.0);
    let row = getRasterCellIndex(y, params[paramsOffset + 11u], rowStep, params[paramsOffset + 7u]);
    // Outermost extent edges remain included in the final cell.
    return fetchClamped(i32(column), i32(row));
  }
  let u = tx - 0.5;
  let v = ty - 0.5;
  let u0 = floor(u);
  let v0 = floor(v);
  if (method == 1u) {
    return sampleBilinear(i32(u0), i32(v0), u - u0, v - v0, renormalize);
  }
  return sampleBicubic(i32(u0), i32(v0), u - u0, v - v0, renormalize);
}`}export{c as a,l as i,s as n,d as r,u as t};