import{a as e,i as t,n,o as r,r as i}from"./spatial-predicate-wgsl-RSZ9wQS2.js";var a=2147483648,o=[`F`,`0`,`1`,`2`];function s(e){if(!/^[F012]{9}$/.test(e))throw Error(`DE-9IM matrix must be nine characters of F, 0, 1 or 2, got "${e}"`);let t=0;for(let n=0;n<9;n++)t|=o.indexOf(e[n])<<2*n;return t}function c(e){return typeof e==`string`?[e]:e}function l(e){if(!/^[TF012*]{9}$/.test(e))throw Error(`DE-9IM pattern must be nine characters of T, F, 0, 1, 2 or *, got "${e}"`);let t={"*":15,T:14,F:1,0:2};return t[1]=4,t[2]=8,[...e].map(e=>t[e])}function u(e){return e.some(e=>{let t=l(e);return[0,1,3,4].every(e=>!!(t[e]&1))&&!!(t[8]&8)})}function d(e){return e===`points`?0:e===`lines`?1:2}function f(e,t,n){switch(e){case`intersects`:return[`T********`,`*T*******`,`***T*****`,`****T****`];case`contains`:return[`T*****FF*`];case`within`:return[`T*F**F***`];case`covers`:return[`T*****FF*`,`*T****FF*`,`***T**FF*`,`****T*FF*`];case`coveredBy`:return[`T*F**F***`,`*TF**F***`,`**FT*F***`,`**F*TF***`];case`touches`:return t===0&&n===0?[]:[`FT*******`,`F**T*****`,`F***T****`];case`crosses`:return t<n?[`T*T******`]:t>n?[`T*****T**`]:t===1?[`0********`]:[];case`overlaps`:return t===n?t===1?[`1*T***T**`]:[`T*T***T**`]:[];case`equals`:return[`T*F**FFF*`];case`containsProperly`:return[`T**FF*FF*`]}}function p(e){let t=e.map(e=>{let t=l(e).map((e,t)=>e===15?void 0:`((${e}u >> ((m >> ${2*t}u) & 3u)) & 1u) != 0u`).filter(Boolean);return t.length?`(${t.join(` && `)})`:`true`});return`fn relateMatches(m: u32) -> bool { return ${t.length?t.join(` || `):`false`}; }`}function m(e){return`fn relateMatches(m: u32) -> bool {
  for (var slot = 0u; slot < ${e}u; slot++) {
    let low = patternWords[patternWordsOffset + slot * 2u];
    let high = patternWords[patternWordsOffset + slot * 2u + 1u];
    var matched = true;
    for (var cell = 0u; cell < 9u; cell++) {
      let mask = select((low >> (cell * 4u)) & 15u, high & 15u, cell == 8u);
      if (((mask >> ((m >> (cell * 2u)) & 3u)) & 1u) == 0u) { matched = false; break; }
    }
    if (matched) { return true; }
  }
  return false;
}`}var h=`0u`,g=`1u`,_=`2u`;function v(e,t,n){let r=e.prefix,a=e.kind===`points`?h:e.kind===`polygons`?g:`select(0u, 1u, ${r}IsBoundary(v, ${t}))`;return`for (var ${r}r = ${r}RingStart(${t}); ${r}r < ${r}RingEnd(${t}); ${r}r++) {
    let ${r}vs = ${r}RingVertexStart(${r}r);
    let ${r}ve = ${r}RingVertexEnd(${r}r);
    if (${r}ve <= ${r}vs || ${r}ve - ${r}vs < ${i(e.kind)}u) { continue; }
    let ${r}n = ${r}ve - ${r}vs;
    for (var ${r}k = relateLane; ${r}k < ${r}n; ${r}k += relateStride) {
      let v = ${r}Vertex(${r}vs + ${r}k);
      let vc = ${a};
      ${n}
    }
  }`}function y(e,t){return e.kind===`lines`?`${e.prefix}CrossingOnBoundary(a, b, c, d, ${t})`:`false`}function b(e){if(e.kind!==`lines`)return``;let t=e.prefix;return`fn ${t}IsBoundary(query: vec2f, feature: u32) -> bool {
  var endpoints = 0u;
  for (var part = ${t}RingStart(feature); part < ${t}RingEnd(feature); part++) {
    let start = ${t}RingVertexStart(part);
    let end = ${t}RingVertexEnd(part);
    if (end <= start || end - start < 2u) { continue; }
    let first = ${t}Vertex(start);
    let last = ${t}Vertex(end - 1u);
    if (first.x == last.x && first.y == last.y) { continue; }
    if (query.x == first.x && query.y == first.y) { endpoints++; }
    if (query.x == last.x && query.y == last.y) { endpoints++; }
  }
  return (endpoints & 1u) != 0u;
}
fn ${t}CrossingOnBoundary(firstStart: vec2f, firstEnd: vec2f, secondStart: vec2f, secondEnd: vec2f, feature: u32) -> bool {
  for (var part = ${t}RingStart(feature); part < ${t}RingEnd(feature); part++) {
    let start = ${t}RingVertexStart(part);
    let end = ${t}RingVertexEnd(part);
    if (end <= start || end - start < 2u) { continue; }
    let first = ${t}Vertex(start);
    let last = ${t}Vertex(end - 1u);
    if (first.x == last.x && first.y == last.y) { continue; }
    if (onSegment(firstStart, firstEnd, first) && onSegment(secondStart, secondEnd, first) && ${t}IsBoundary(first, feature)) { return true; }
    if (onSegment(firstStart, firstEnd, last) && onSegment(secondStart, secondEnd, last) && ${t}IsBoundary(last, feature)) { return true; }
  }
  return false;
}`}function x(e,t,r,a,o,s,c,l){let u=n(e,t,r,a,c);if(!l||e.kind!==`polygons`)return u;let d=e.prefix;return`if (${d}SlabActive) {
    for (var ${d}r = ${d}RingStart(${t}); ${d}r < ${d}RingEnd(${t}); ${d}r++) {
      let ${d}vs = ${d}RingVertexStart(${d}r);
      let ${d}ve = ${d}RingVertexEnd(${d}r);
      if (${d}ve <= ${d}vs || ${d}ve - ${d}vs < ${i(e.kind)}u) { continue; }
      let ${r} = ${d}Vertex(${d}ve - 1u);
      let ${a} = ${d}Vertex(${d}vs);
      ${c}
    }
    let ${d}QueryFirst = ${d}SlabOf(${o});
    let ${d}QueryLast = ${d}SlabOf(${s});
    for (var ${d}Cursor = ${d}QueryFirst; ${d}Cursor <= ${d}QueryLast; ${d}Cursor++) {
      for (var ${d}Entry = ${d}SlabStarts[${d}Cursor]; ${d}Entry < ${d}SlabStarts[${d}Cursor + 1u]; ${d}Entry++) {
        let ${d}EntryEdge = ${d}SlabEntries[${d}Entry];
        let ${r} = ${d}Vertex(${d}EntryEdge);
        let ${a} = ${d}Vertex(${d}EntryEdge + 1u);
        if (max(${d}QueryFirst, ${d}SlabOf(min(${r}.y, ${a}.y))) != ${d}Cursor) { continue; }
        ${c}
      }
    }
  } else {
    ${u}
  }`}function S(e,r){let i=e.prefix,a=`fn ${i}RelateBox(f: u32) -> vec4f {
  var box = vec4f(FLOAT32_MAXIMUM, FLOAT32_MAXIMUM, -FLOAT32_MAXIMUM, -FLOAT32_MAXIMUM);
  ${n(e,`f`,`a`,`b`,`box = vec4f(min(box.xy, min(a, b)), max(box.zw, max(a, b)));`)}
  return box;
}
// Locate, short-cut for points outside the bounding box of the feature (the box is closed).
fn ${i}RelateLocate(q: vec2f, f: u32) -> u32 {
  if (q.x < ${i}Box.x || q.x > ${i}Box.z || q.y < ${i}Box.y || q.y > ${i}Box.w) { return 0u; }
  ${r&&e.kind===`polygons`?`if (${i}SlabActive) { return ${i}SlabLocate(q, f); }`:``}
  return ${i}Locate(q, f);
}
// False when the segment a-b is outside the bounding box of the feature: nothing there can touch it.
fn ${i}RelateNearEdge(a: vec2f, b: vec2f) -> bool {
  return !(max(a.x, b.x) < ${i}Box.x || min(a.x, b.x) > ${i}Box.z ||
    max(a.y, b.y) < ${i}Box.y || min(a.y, b.y) > ${i}Box.w);
}`;if(e.kind===`points`)return`${a}
fn ${i}RelateNextBreak(a: vec2f, b: vec2f, f: u32, t: f32) -> f32 { return 1.0; }
fn ${i}RelateCollectBreaks(a: vec2f, b: vec2f, f: u32) -> u32 { return 0u; }
fn ${i}RelateBreakAfter(count: u32, t: f32, cursor: ptr<function, u32>) -> f32 { return 1.0; }
fn ${i}RelatePieceCode(a: vec2f, b: vec2f, f: u32, t0: f32, t1: f32) -> u32 { return 0u; }`;let o=e.kind===`polygons`?`return select(0u, 2u, ${i}RelatePieceInside(a, b, f, tm));`:`return 0u;`;return`${a}
${e.kind===`polygons`?t(`${i}RelatePieceInside`,`${i}RelateLocate`,(t,n,i)=>x(e,`f`,`c`,`d`,t,n,i,r)):``}
// Next parameter after t in (0, 1] where segment a-b crosses or starts to overlap an edge.
fn ${i}RelateNextBreak(a: vec2f, b: vec2f, f: u32, t: f32) -> f32 {
  var best = 1.0;
  if (!${i}RelateNearEdge(a, b)) { return best; }
  ${n(e,`f`,`c`,`d`,`if ((c.x == d.x && c.y == d.y) || boxesDisjoint(a, b, c, d)) { continue; }
    let breaks = edgeBreaks(a, b, c, d);
    if (breaks.x >= 1.0 && breaks.y > t && breaks.y < best) { best = breaks.y; }
    if (breaks.x >= 2.0 && breaks.z > t && breaks.z < best) { best = breaks.z; }`)}
  return best;
}
// Every break parameter of a-b against the edges of the feature, ascending, in one pass over those
// edges: the piece loop then reads them in order instead of rescanning the edges for each piece.
// Returns the break count, or RELATE_BREAK_OVERFLOW when more than RELATE_BREAK_CAPACITY exist (the
// caller then falls back to \`RelateNextBreak\`, which finds each break by its own scan).
var<private> ${i}Breaks: array<f32, RELATE_BREAK_CAPACITY>;
// Whether some edge of the feature may be collinear with a-b, so \`RelateCovers\` has to run. The
// collection scan answers it once per edge instead of once per piece.
var<private> ${i}CoverNeeded: bool = false;
fn ${i}RelateCollectBreaks(a: vec2f, b: vec2f, f: u32) -> u32 {
  var count = 0u;
  ${i}CoverNeeded = false;
  if (!${i}RelateNearEdge(a, b)) { return 0u; }
  ${x(e,`f`,`c`,`d`,`min(a.y, b.y)`,`max(a.y, b.y)`,`if (boxesDisjoint(a, b, c, d)) { continue; }
    if (orient(a, b, c) == 0.0 && orient(a, b, d) == 0.0) { ${i}CoverNeeded = true; }
    if (c.x == d.x && c.y == d.y) { continue; }
    let breaks = edgeBreaks(a, b, c, d);
    let found = u32(breaks.x);
    for (var index = 0u; index < found; index++) {
      if (count == RELATE_BREAK_CAPACITY) { ${i}CoverNeeded = true; return RELATE_BREAK_OVERFLOW; }
      var position = count;
      let value = select(breaks.y, breaks.z, index == 1u);
      loop {
        if (position == 0u || ${i}Breaks[position - 1u] <= value) { break; }
        ${i}Breaks[position] = ${i}Breaks[position - 1u];
        position = position - 1u;
      }
      ${i}Breaks[position] = value;
      count = count + 1u;
    }`,r)}
  return count;
}
// First collected break after t, or 1.0. \`cursor\` only moves forward as t increases.
fn ${i}RelateBreakAfter(count: u32, t: f32, cursor: ptr<function, u32>) -> f32 {
  while (*cursor < count && ${i}Breaks[*cursor] <= t) { *cursor = *cursor + 1u; }
  return select(1.0, ${i}Breaks[*cursor], *cursor < count);
}
fn ${i}RelateCovers(a: vec2f, b: vec2f, f: u32, tm: f32) -> bool {
  let ab = b - a;
  let lengthSq = dot(ab, ab);
  if (!${i}RelateNearEdge(a, b)) { return false; }
  ${n(e,`f`,`c`,`d`,`if (boxesDisjoint(a, b, c, d)) { continue; }
    if (orient(a, b, c) == 0.0 && orient(a, b, d) == 0.0) {
      let tc = dot(c - a, ab) / lengthSq;
      let td = dot(d - a, ab) / lengthSq;
      if (min(tc, td) <= tm && tm <= max(tc, td)) { return true; }
    }`)}
  return false;
}
// 0: the piece [t0, t1] of a-b lies outside, 1: on the boundary or line, 2: strictly inside.
fn ${i}RelatePieceCode(a: vec2f, b: vec2f, f: u32, t0: f32, t1: f32) -> u32 {
  let tm = 0.5 * (t0 + t1);
  if (${i}CoverNeeded && ${i}RelateCovers(a, b, f, tm)) { return 1u; }
  ${o}
}`}function C(e,t,r,i){let a=r?`l`:`r`,o=r?`r`:`l`,s=(e,t,n)=>r?`raise(${e}, ${t}, ${n}u);`:`raise(${t}, ${e}, ${n}u);`,c=e.kind===`polygons`?g:h,l=t.kind===`polygons`?g:h,u=(n,r)=>e.kind===`polygons`&&t.kind===`polygons`?`{
    let query = ${n};
    for (var side = 0u; side < 2u; side++) {
      let normalSide = select(1i, -1i, side == 1u);
      let inX = ${e.prefix}ProjectiveLocate(query, a, b, ${r}, normalSide, ${a}) == 1u;
      let inY = ${t.prefix}ProjectiveLocate(query, a, b, ${r}, normalSide, ${o}) == 1u;
      if (inX && inY) { ${s(h,h,2)} }
      else if (inX) { ${s(h,_,2)} }
      else if (inY) { ${s(_,h,2)} }
    }
  }`:``,d=[];if(d.push(v(e,a,s(`vc`,`locationClass(${t.prefix}RelateLocate(v, ${o}))`,0))),e.kind!==`points`&&t.kind!==`points`&&d.push(n(e,a,`a`,`b`,`if (!${t.prefix}RelateNearEdge(a, b)) { continue; }
        ${x(t,o,`c`,`d`,`min(a.y, b.y)`,`max(a.y, b.y)`,`if (boxesDisjoint(a, b, c, d)) { continue; }
      let o1 = orient(a, b, c);
      let o2 = orient(a, b, d);
      let o3 = orient(c, d, a);
      let o4 = orient(c, d, b);
      if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
          ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) &&
          !(${y(e,a)} || ${y(t,o)})) {
        ${s(c,l,0)}
      }
      if (o1 == 0.0 && o2 == 0.0) {
        // Supplied coordinates order a collinear overlap exactly, even on an oblique edge.
        let useX = a.x != b.x;
        let low = max(select(min(a.y, b.y), min(a.x, b.x), useX), select(min(c.y, d.y), min(c.x, d.x), useX));
        let high = min(select(max(a.y, b.y), max(a.x, b.x), useX), select(max(c.y, d.y), max(c.x, d.x), useX));
        if (high > low) { ${s(c,l,1)} }
      }`,i)}`,!0)),e.kind!==`points`&&t.kind!==`polygons`&&d.push(n(e,a,`a`,`b`,`
      if (a.x == b.x && a.y == b.y) { continue; }
      ${t.kind===`points`?s(c,_,1):`if ((${t.prefix}SegmentWithin(a, b, ${o}) & 1u) == 0u) { ${s(c,_,1)} }`}
    `,!0)),e.kind!==`points`&&t.kind===`polygons`){let i=e.kind===`polygons`&&t.kind===`polygons`,l=i?`if (code == 2u) {
        ${s(h,h,2)}
        ${s(_,h,2)}
      }
      if (code == 0u) { ${s(h,_,2)} }
      ${r?`if (code == 1u) {`:`if (false) {`}
        // Symbolic side probes on an exact rational midpoint. No finite offset can be
        // guaranteed representable for a polygon only one ulp wide after translation.
        let query = spatialParameterQuery(a, b, t, next);
        for (var side = 0u; side < 2u; side++) {
          let normalSide = select(1i, -1i, side == 1u);
          let inX = ${e.prefix}ProjectiveLocate(query, a, b, true, normalSide, ${a}) == 1u;
          let inY = ${t.prefix}ProjectiveLocate(query, a, b, true, normalSide, ${o}) == 1u;
          if (inX && inY) { ${s(h,h,2)} }
          else if (inX) { ${s(h,_,2)} }
          else if (inY) { ${s(_,h,2)} }
        }
      }`:``;d.push(n(e,a,`a`,`b`,`if (a.x == b.x && a.y == b.y) { continue; }
    if (${t.prefix}NeedsExactPieces(a, b, ${o})) {
      let cells = ${t.prefix}ExactSegmentCells(a, b, ${o});
      if ((cells & 1u) != 0u) { ${s(c,_,1)} }
      if ((cells & 2u) != 0u) { ${s(c,h,1)} }
      if ((cells & 4u) != 0u) { ${s(c,g,1)} }
      ${u(`spatialEndpointQuery(a)`,`true`)}
      ${i?n(t,o,`c`,`d`,`
        if (orient(c, d, a) * orient(c, d, b) >= 0.0 || !segmentsIntersect(a, b, c, d)) { continue; }
        ${u(`spatialCrossingQuery(a, b, c, d)`,`false`)}
        ${u(`spatialCrossingQuery(a, b, c, d)`,`true`)}
      `):``}
      continue;
    }
    var t = 0.0;
    let breakCount = ${t.prefix}RelateCollectBreaks(a, b, ${o});
    var breakCursor = 0u;
    for (var guard = 0u; guard < ${t.prefix.toUpperCase()}_VERTEX_COUNT * 2u + 4u; guard++) {
      if (t >= 1.0) { break; }
      var next = 1.0;
      if (breakCount == RELATE_BREAK_OVERFLOW) {
        next = ${t.prefix}RelateNextBreak(a, b, ${o}, t);
      } else {
        next = ${t.prefix}RelateBreakAfter(breakCount, t, &breakCursor);
      }
      let code = ${t.prefix}RelatePieceCode(a, b, ${o}, t, next);
      if (code == 0u) { ${s(c,_,1)} }
      if (code == 2u) { ${s(c,h,1)} }
      ${l}
      t = next;
    }`,!0))}return e.kind===`polygons`&&t.kind!==`polygons`&&d.push(s(h,_,2)),d.join(`
  `)}var w=32,T=1280,E=48;function D(e,t){let n=e.prefix;return`for (var ${n}r = ${n}RingStart(f); ${n}r < ${n}RingEnd(f); ${n}r++) {
    let ${n}vs = ${n}RingVertexStart(${n}r);
    let ${n}ve = ${n}RingVertexEnd(${n}r);
    if (${n}ve <= ${n}vs || ${n}ve - ${n}vs < ${i(e.kind)}u) { continue; }
    for (var ${n}k = relateLane; ${n}k + 1u < ${n}ve - ${n}vs; ${n}k += relateStride) {
      let a = ${n}Vertex(${n}vs + ${n}k);
      let b = ${n}Vertex(${n}vs + ${n}k + 1u);
      let edge = ${n}vs + ${n}k;
      ${t}
    }
  }`}function O(e){let t=e.prefix;return`
var<workgroup> ${t}SlabCounts: array<atomic<u32>, 33>;
var<workgroup> ${t}SlabFill: array<atomic<u32>, ${w}>;
var<workgroup> ${t}SlabStarts: array<u32, 33>;
var<workgroup> ${t}SlabEntries: array<u32, ${T}>;
var<workgroup> ${t}SlabFlag: u32;
var<private> ${t}SlabActive: bool = false;
var<private> ${t}SlabLow: f32 = 0.0;
var<private> ${t}SlabScale: f32 = 0.0;
fn ${t}SlabOf(y: f32) -> u32 {
  let t = (y - ${t}SlabLow) * ${t}SlabScale;
  return select(0u, u32(min(t, 31.0)), t > 0.0);
}
fn ${t}BuildSlabs(f: u32, enabled: bool) {
  ${t}SlabActive = false;
  if (relateLane <= ${w}u) { atomicStore(&${t}SlabCounts[relateLane], 0u); }
  if (relateLane < ${w}u) { atomicStore(&${t}SlabFill[relateLane], 0u); }
  workgroupBarrier();
  var usable = false;
  if (enabled) {
    let box = ${t}RelateBox(f);
    let range = box.w - box.y;
    var edges = 0u;
    for (var r = ${t}RingStart(f); r < ${t}RingEnd(f); r++) {
      let vs = ${t}RingVertexStart(r);
      let ve = ${t}RingVertexEnd(r);
      if (ve > vs && ve - vs >= ${i(e.kind)}u) { edges += ve - vs; }
    }
    ${t}SlabLow = box.y;
    ${t}SlabScale = ${w}.0 / range;
    usable = edges >= ${E}u && box.y >= -FLOAT32_MAXIMUM && box.w <= FLOAT32_MAXIMUM &&
      range > 0.0 && ${t}SlabScale <= FLOAT32_MAXIMUM;
  }
  if (usable) {
    ${D(e,`let first = ${t}SlabOf(min(a.y, b.y));
      let last = ${t}SlabOf(max(a.y, b.y));
      for (var slab = first; slab <= last; slab++) { atomicAdd(&${t}SlabCounts[slab], 1u); }`)}
  }
  workgroupBarrier();
  if (relateLane == 0u) {
    var running = 0u;
    for (var slab = 0u; slab < ${w}u; slab++) {
      ${t}SlabStarts[slab] = running;
      running += atomicLoad(&${t}SlabCounts[slab]);
    }
    ${t}SlabStarts[${w}] = running;
    ${t}SlabFlag = select(0u, 1u, usable && running <= ${T}u);
  }
  workgroupBarrier();
  ${t}SlabActive = ${t}SlabFlag != 0u;
  if (${t}SlabActive) {
    ${D(e,`let first = ${t}SlabOf(min(a.y, b.y));
      let last = ${t}SlabOf(max(a.y, b.y));
      for (var slab = first; slab <= last; slab++) {
        let position = atomicAdd(&${t}SlabFill[slab], 1u);
        ${t}SlabEntries[${t}SlabStarts[slab] + position] = edge;
      }`)}
  }
  workgroupBarrier();
}
// Same answer as ${t}Locate for a polygon: 2 on the boundary, 1 inside, 0 outside.
fn ${t}SlabLocate(q: vec2f, f: u32) -> u32 {
  var inside = false;
  for (var r = ${t}RingStart(f); r < ${t}RingEnd(f); r++) {
    let vs = ${t}RingVertexStart(r);
    let ve = ${t}RingVertexEnd(r);
    if (ve <= vs || ve - vs < ${i(e.kind)}u) { continue; }
    let a = ${t}Vertex(ve - 1u);
    let b = ${t}Vertex(vs);
    if (onSegment(a, b, q)) { return 2u; }
    if ((a.y > q.y) != (b.y > q.y)) {
      let o = orient(a, b, q);
      if ((b.y > a.y && o > 0.0) || (b.y < a.y && o < 0.0)) { inside = !inside; }
    }
  }
  let slab = ${t}SlabOf(q.y);
  for (var i = ${t}SlabStarts[slab]; i < ${t}SlabStarts[slab + 1u]; i++) {
    let edge = ${t}SlabEntries[i];
    let a = ${t}Vertex(edge);
    let b = ${t}Vertex(edge + 1u);
    if (onSegment(a, b, q)) { return 2u; }
    if ((a.y > q.y) != (b.y > q.y)) {
      let o = orient(a, b, q);
      if ((b.y > a.y && o > 0.0) || (b.y < a.y && o < 0.0)) { inside = !inside; }
    }
  }
  return select(0u, 1u, inside);
}`}function k(t,n,i=!1){return`${r(!0)}
const RELATE_BREAK_CAPACITY: u32 = 24u;
const RELATE_BREAK_OVERFLOW: u32 = 0xffffffffu;
${e(t)}
${e(n)}
${b(t)}
${b(n)}
${S(t,i)}
${S(n,i)}
var<private> relateMatrix: u32 = 0u;
// Raises cell (a, b) of the matrix to at least dimension \`dimension\`.
fn raise(a: u32, b: u32, dimension: u32) {
  let shift = (a * 3u + b) * 2u;
  let current = (relateMatrix >> shift) & 3u;
  if (dimension + 1u > current) {
    relateMatrix = (relateMatrix & ~(3u << shift)) | ((dimension + 1u) << shift);
  }
}
// Maps an OGC point location (0 exterior, 1 interior, 2 boundary) to a matrix part (I=0, B=1, E=2).
fn locationClass(location: u32) -> u32 {
  return select(select(1u, 0u, location == 1u), 2u, location == 0u);
}
${i?[t,n].filter(e=>e.kind===`polygons`).map(O).join(`
`):``}
var<private> relateLane: u32 = 0u;
var<private> relateStride: u32 = 1u;
var<private> leftBox: vec4f;
var<private> rightBox: vec4f;
// One lane of the matrix of (l, r): this lane handles every relateStride-th edge of the outer loops.
fn pairRelateLane(l: u32, r: u32) -> u32 {
  relateMatrix = 0u;
  uncertainOrientation = false;
  if (leftFirst(l).z == 0.0 || rightFirst(r).z == 0.0) { return 0u; }
  leftBox = leftRelateBox(l);
  rightBox = rightRelateBox(r);
  raise(${_}, ${_}, 2u);
  ${C(t,n,!0,i)}
  ${C(n,t,!1,i)}
  return relateMatrix | select(0u, ${a}u, uncertainOrientation);
}
// The whole matrix of (l, r) in one invocation.
fn pairRelate(l: u32, r: u32) -> u32 {
  relateLane = 0u;
  relateStride = 1u;
  return pairRelateLane(l, r);
}`}function A(e=[]){let t=e.filter(e=>e.kind===`polygons`).map(e=>`${e.prefix}BuildSlabs(${e.prefix===`left`?`l`:`r`}, usable);`).join(`
  `);return`
// Lane matrices merge with atomic ORs: each cell holds a thermometer code of its value (a value v
// sets the low v bits of a 3-bit field), so the OR of the lanes is the cell-wise maximum.
var<workgroup> relateMergedCells: atomic<u32>;
var<workgroup> relateMergedUncertain: atomic<u32>;
fn relateWorkgroupPair(l: u32, r: u32, valid: bool, lane: u32) -> u32 {
  relateLane = lane;
  relateStride = 256u;
  ${t?`// Per-pair y-slab indexes of the polygon sides (barriers: reached by every lane).
  let usable = valid && leftFirst(l).z != 0.0 && rightFirst(r).z != 0.0;
  ${t}`:``}
  if (valid) {
    let lanes = pairRelateLane(l, r);
    var thermometer = 0u;
    for (var cell = 0u; cell < 9u; cell++) {
      thermometer = thermometer | (((1u << ((lanes >> (cell * 2u)) & 3u)) - 1u) << (cell * 3u));
    }
    if (thermometer != 0u) { atomicOr(&relateMergedCells, thermometer); }
    if ((lanes & ${a}u) != 0u) { atomicOr(&relateMergedUncertain, 1u); }
  }
  workgroupBarrier();
  var merged = 0u;
  if (lane == 0u) {
    let cells = atomicLoad(&relateMergedCells);
    for (var cell = 0u; cell < 9u; cell++) {
      merged = merged | (countOneBits((cells >> (cell * 3u)) & 7u) << (cell * 2u));
    }
    merged = merged | select(0u, ${a}u, atomicLoad(&relateMergedUncertain) != 0u);
  }
  return merged;
}`}export{f as a,c,u as i,d as l,A as n,m as o,a as r,p as s,k as t,s as u};