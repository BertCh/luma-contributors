import{n as e}from"./exact-orientation-wgsl-Dp1z44NC.js";import{f as t}from"./gpu-contributor-utils-OuVhDNj4.js";var n={proper:1,touch:2,collinearTouch:3,overlap:4,uncertain:5},r=4294967295;function i(e){return t(e,32)}var a=`
const SEGMENT_NONE: u32 = ${r}u;
const KIND_NONE: u32 = 0u;
const KIND_PROPER: u32 = ${n.proper}u;
const KIND_TOUCH: u32 = ${n.touch}u;
const KIND_COLLINEAR_TOUCH: u32 = ${n.collinearTouch}u;
const KIND_OVERLAP: u32 = ${n.overlap}u;
const KIND_UNCERTAIN: u32 = ${n.uncertain}u;
${e}

struct SegmentHit {
  kind: u32,
  point: vec2f,
  endPoint: vec2f,
  // KIND_TOUCH only: which orientation vanished (0: c on a-b, 1: d on a-b, 2: a on c-d, 3: b on c-d).
  selector: u32,
}

fn axisValue(point: vec2f, useX: bool) -> f32 { return select(point.y, point.x, useX); }

// Picks the point among the four endpoints whose axis coordinate equals value.
fn pointAtAxis(a: vec2f, b: vec2f, c: vec2f, d: vec2f, useX: bool, value: f32) -> vec2f {
  if (axisValue(a, useX) == value) { return a; }
  if (axisValue(b, useX) == value) { return b; }
  if (axisValue(c, useX) == value) { return c; }
  return d;
}

// Classifies segments a-b and c-d, both non-degenerate. withGeometry also fills the points.
fn classifySegments(a: vec2f, b: vec2f, c: vec2f, d: vec2f, withGeometry: bool) -> SegmentHit {
  var hit = SegmentHit(KIND_NONE, a, a, 0u);
  if (max(a.x, b.x) < min(c.x, d.x) || max(c.x, d.x) < min(a.x, b.x) ||
      max(a.y, b.y) < min(c.y, d.y) || max(c.y, d.y) < min(a.y, b.y)) {
    return hit;
  }
  let o1 = orientSign(a, b, c);
  let o2 = orientSign(a, b, d);
  if (o1 == 2 || o2 == 2) { hit.kind = KIND_UNCERTAIN; return hit; }
  if (o1 != 0 && o1 == o2) { return hit; }
  let o3 = orientSign(c, d, a);
  let o4 = orientSign(c, d, b);
  if (o3 == 2 || o4 == 2) { hit.kind = KIND_UNCERTAIN; return hit; }
  if (o3 != 0 && o3 == o4) { return hit; }
  if (o1 == 0 && o2 == 0) {
    // All four orientations vanish: collinear. Compare along the axis the line is not parallel to.
    let useX = a.x != b.x;
    let low = max(min(axisValue(a, useX), axisValue(b, useX)), min(axisValue(c, useX), axisValue(d, useX)));
    let high = min(max(axisValue(a, useX), axisValue(b, useX)), max(axisValue(c, useX), axisValue(d, useX)));
    if (low > high) { return hit; }
    hit.kind = select(KIND_OVERLAP, KIND_COLLINEAR_TOUCH, low == high);
    hit.point = pointAtAxis(a, b, c, d, useX, low);
    hit.endPoint = pointAtAxis(a, b, c, d, useX, high);
    return hit;
  }
  if (o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0) {
    hit.kind = KIND_PROPER;
    if (withGeometry) {
      let r = b - a;
      let s = d - c;
      let denominator = r.x * s.y - r.y * s.x;
      let t = clamp(((c.x - a.x) * s.y - (c.y - a.y) * s.x) / denominator, 0.0, 1.0);
      let crossing = a + r * t;
      hit.point = clamp(crossing, max(min(a, b), min(c, d)), min(max(a, b), max(c, d)));
      hit.endPoint = hit.point;
    }
    return hit;
  }
  hit.kind = KIND_TOUCH;
  if (o1 == 0) { hit.selector = 0u; hit.point = c; } else if (o2 == 0) { hit.selector = 1u; hit.point = d; } else if (o3 == 0) { hit.selector = 2u; hit.point = a; } else { hit.selector = 3u; hit.point = b; }
  hit.endPoint = hit.point;
  return hit;
}

// Rebuilds the points of a classified pair from its kind and touch selector without evaluating any
// orientation predicate, so a pair is classified once and its geometry is derived afterwards.
fn getSegmentHitGeometry(kind: u32, selector: u32, a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> SegmentHit {
  var hit = SegmentHit(kind, a, a, selector);
  if (kind == KIND_PROPER) {
    let r = b - a;
    let s = d - c;
    let denominator = r.x * s.y - r.y * s.x;
    let t = clamp(((c.x - a.x) * s.y - (c.y - a.y) * s.x) / denominator, 0.0, 1.0);
    let crossing = a + r * t;
    hit.point = clamp(crossing, max(min(a, b), min(c, d)), min(max(a, b), max(c, d)));
    hit.endPoint = hit.point;
  } else if (kind == KIND_TOUCH) {
    let touchPoints = array<vec2f, 4>(c, d, a, b);
    hit.point = touchPoints[selector];
    hit.endPoint = hit.point;
  } else if (kind == KIND_OVERLAP || kind == KIND_COLLINEAR_TOUCH) {
    let useX = a.x != b.x;
    let low = max(min(axisValue(a, useX), axisValue(b, useX)), min(axisValue(c, useX), axisValue(d, useX)));
    let high = min(max(axisValue(a, useX), axisValue(b, useX)), max(axisValue(c, useX), axisValue(d, useX)));
    hit.point = pointAtAxis(a, b, c, d, useX, low);
    hit.endPoint = pointAtAxis(a, b, c, d, useX, high);
  }
  return hit;
}

`;function o(e){let t=`${e}Table`,n=e=>`${t}Offset + ${e} * 8u`;return`
fn ${e}Ring(row: u32) -> u32 { return ${t}[${n(`row`)} + 4u]; }
fn ${e}Valid(row: u32) -> bool { return ${e}Ring(row) != SEGMENT_NONE; }
fn ${e}Successor(row: u32) -> u32 { return ${t}[${n(`row`)} + 5u]; }
fn ${e}Feature(row: u32) -> u32 { return ${t}[${n(`row`)} + 6u]; }
fn ${e}Start(row: u32) -> vec2f {
  return vec2f(bitcast<f32>(${t}[${n(`row`)}]), bitcast<f32>(${t}[${n(`row`)} + 1u]));
}
fn ${e}End(row: u32) -> vec2f {
  return vec2f(bitcast<f32>(${t}[${n(`row`)} + 2u]), bitcast<f32>(${t}[${n(`row`)} + 3u]));
}`}export{r as a,n as i,i as n,o as r,a as t};