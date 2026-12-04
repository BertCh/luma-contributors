import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{O as r,_ as i,j as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s,t as c}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as l}from"./segment-pair-nodes-D3tYf2Xw.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{i as d}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as p}from"./geometry-storage-validation-B30NLr5Y.js";import{n as m}from"./segment-storage-validation--BHhSzUa.js";import{t as h}from"./validate-outline-output-passes-BsmPd4Rg.js";import{a as g,i as _,r as v}from"./line-feature-provenance-KIOyDmdZ.js";import{M as y,N as b,j as x}from"./pointer-overlay-BrluZLp7.js";import{n as S}from"./define-run-CmSjKmXo.js";import{r as C}from"./text-fVlFSh6m.js";import{h as w,i as T,m as E,s as D,v as O}from"./polygon-set-DMrGwuDH.js";import{o as k}from"./pointer-support-0C5G28pV.js";import{a as A,s as j}from"./shape-segments-C12eHnty.js";import{rf as M}from"./entry-preview-BpX85BBF.js";var N={nonFinite:1,unclosedRing:2,shortRing:4,repeatedVertex:8,selfIntersection:16,crossingRings:32,holeOutsideShell:64,badOrientation:128,uncertain:256,tooFewPoints:512},P=N.nonFinite|N.unclosedRing|N.shortRing|N.selfIntersection|N.crossingRings|N.holeOutsideShell|N.uncertain|N.tooFewPoints,F=`GPUGeometryValidity`,I=64,L=[`id`,`spatialContext`,`polygons`,`points`,`lines`,`output`,`intersectionCapacity`,`leafCapacity`,`ringClosure`,`orientation`],R=[`issueCode`,`validity`,`status`],z=[`overflow`,`intersectionCount`],B=[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`];function V(e,n){let r=t(e,L),i=t(r.output,R);return Object.freeze({...r,...r.points?{points:g(n,r.points)}:r.lines?{lines:_(n,r.lines)}:r.polygons?{polygons:t(r.polygons,B)}:{},output:Object.freeze({...i,status:i.status&&t(i.status,z)})})}var H=class{id;props;spatialContext;featureCount;ringCount;polygons;constructor(e){this.id=e.id??`geometry-validity`,this.spatialContext=u(this.id,e.spatialContext);let t=V(e,this.id);this.props=t;let{id:n}=this,{polygons:r,lines:s,points:c}=t;if(this.polygons=r,[r,s,c].filter(Boolean).length!==1)throw Error(`${n} requires exactly one of polygons, lines and points`);if(r){a(r.positions,[`float32x2`],`${n} polygons.positions`);for(let[e,t]of[[`featureOffsets`,r.featureOffsets],[`polygonOffsets`,r.polygonOffsets],[`ringOffsets`,r.ringOffsets]])if(a(t,[`uint32`],`${n} polygons.${e}`),t.length<1)throw Error(`${n} polygons.${e} requires a terminal entry`);if(this.featureCount=r.featureOffsets.length-1,this.ringCount=r.ringOffsets.length-1,r.positions.length<1)throw Error(`${n} polygons must contain at least one vertex`);if(!t.output.status?.overflow||t.intersectionCapacity===void 0)throw Error(`${n} polygons require status.overflow and intersectionCapacity`)}else if(s){if(a(s.positions,[`float32x2`],`${n} lines.positions`),a(s.lineOffsets,[`uint32`],`${n} lines.lineOffsets`),s.lineOffsets.length<1)throw Error(`${n} lines.lineOffsets requires a terminal entry`);this.featureCount=(s.featureOffsets??s.lineOffsets).length-1,this.ringCount=0}else{let e=c;a(e.positions,[`float32x2`],`${n} points.positions`),this.featureCount=e.featureOffsets?e.featureOffsets.length-1:e.positions.length,this.ringCount=0}if(this.featureCount<1)throw Error(`${n} geometry must contain at least one feature`);let{issueCode:l,validity:d,status:f}=t.output;for(let[e,t]of[[`issueCode`,l],[`validity`,d]])if((t||e!==`validity`)&&(a(t,[`uint32`],`${n} output.${e}`),t.length!==this.featureCount))throw Error(`${n} output.${e} length must equal the feature count`);for(let[e,t]of[[`overflow`,f?.overflow],[`intersectionCount`,f?.intersectionCount]])if(t&&(a(t,[`uint32`],`${n} output.status.${e}`),t.length<1))throw Error(`${n} output.status.${e} must contain one uint32 row`);if(o(`${n} output.validity`,[d],[l,f?.overflow,f?.intersectionCount,t.polygons?.positions,t.polygons?.featureOffsets,t.polygons?.polygonOffsets,t.polygons?.ringOffsets,t.lines?.positions,t.lines?.lineOffsets,t.lines?.featureOffsets,t.points?.featureOffsets,t.points?.positions]),h(n,{issueCode:l,validity:d,"status.overflow":f?.overflow,"status.intersectionCount":f?.intersectionCount},t.polygons?[[`status.overflow`,`status.intersectionCount`]]:[]),o(`${n} diagnostic/status outputs`,[l,f?.overflow,f?.intersectionCount],[t.polygons?.positions,t.polygons?.featureOffsets,t.polygons?.polygonOffsets,t.polygons?.ringOffsets,t.lines?.positions,t.lines?.lineOffsets,t.lines?.featureOffsets,t.points?.featureOffsets,t.points?.positions]),r&&i(n,`intersectionCapacity`,t.intersectionCapacity??0),t.ringClosure&&![`implicit`,`explicit`].includes(t.ringClosure))throw Error(`${n} ringClosure must be implicit or explicit`);if(t.orientation&&![`counter-clockwise-shell`,`clockwise-shell`,`ignore`].includes(t.orientation))throw Error(`${n} orientation must be counter-clockwise-shell, clockwise-shell or ignore`)}getViews(){let{polygons:e,props:t}=this,n=e?[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets]:t.lines?[t.lines.positions,t.lines.lineOffsets,...t.lines.featureOffsets?[t.lines.featureOffsets]:[]]:[t.points.positions,...t.points.featureOffsets?[t.points.featureOffsets]:[]],{issueCode:r,validity:i,status:a}=t.output;return[...n,r,i,a?.overflow,a?.intersectionCount]}getLineOrPointNode(e){let{id:t,props:r,featureCount:i}=this,a=N,{lines:o}=r,s=(o??r.points).positions,l=[{name:`positions`,view:s,type:`f32`,access:`read`}];return o&&l.push({name:`lineOffsets`,view:o.lineOffsets,type:`u32`,access:`read`}),l.push({name:`mask`,view:r.output.issueCode,type:`u32`,access:`read_write`}),n(e,{id:`${t}-simple-kinds`,operation:F,variant:o?`lines`:`points`,bindings:l,invocationCount:i,declarations:`${c}
const VERTEX_COUNT: u32 = ${s.length}u;
const BIT_NON_FINITE: u32 = ${a.nonFinite}u;
const BIT_TOO_FEW: u32 = ${a.tooFewPoints}u;
${d(`vertexAt`,`positions`)}`,body:o?`let start = min(lineOffsets[lineOffsetsOffset + index], VERTEX_COUNT);
  let end = min(lineOffsets[lineOffsetsOffset + index + 1u], VERTEX_COUNT);
  var bits = 0u;
  var distinct = false;
  if (end > start) {
    let first = vertexAt(start);
    for (var k = start; k < end; k++) {
      let vertex = vertexAt(k);
      if (!orientIsFinite(vertex.x) || !orientIsFinite(vertex.y)) { bits = bits | BIT_NON_FINITE; }
      if (vertex.x != first.x || vertex.y != first.y) { distinct = true; }
    }
    if (!distinct) { bits = bits | BIT_TOO_FEW; }
  }
  mask[maskOffset + index] = bits;`:`let vertex = vertexAt(index);
  mask[maskOffset + index] = select(BIT_NON_FINITE, 0u, orientIsFinite(vertex.x) && orientIsFinite(vertex.y));`})}getMultipartSimpleNodes(e){let{id:t,props:r,featureCount:i}=this,a=r.lines??r.points;return[n(e,{id:`${t}-clear-features`,operation:F,invocationCount:i,bindings:[{name:`issues`,view:r.output.issueCode,type:`u32`,access:`read_write`}],body:`issues[issuesOffset+index]=0u;`}),n(e,{id:`${t}-multipart-kinds`,operation:F,invocationCount:r.lines?r.lines.lineOffsets.length-1:a.positions.length,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},...r.lines?[{name:`lineOffsets`,view:r.lines.lineOffsets,type:`u32`,access:`read`}]:[],{name:`features`,view:a.featureOffsets,type:`u32`,access:`read`},{name:`issues`,view:r.output.issueCode,type:`atomic<u32>`,access:`read_write`}],declarations:`${c}\n${d(`vertexAt`,`positions`)}\n${v(a)}`,body:`let first=${r.lines?`lineOffsets[lineOffsetsOffset+index]`:`index`};
let last=${r.lines?`lineOffsets[lineOffsetsOffset+index+1u]`:`index+1u`};
var bits=0u;
if(last>first){let origin=vertexAt(first);var distinct=false;
 for(var vertex=first;vertex<last;vertex++){let point=vertexAt(vertex);if(!orientIsFinite(point.x)||!orientIsFinite(point.y)){bits|=${N.nonFinite}u;}if(any(point!=origin)){distinct=true;}}
 ${r.lines?`if(!distinct){bits|=${N.tooFewPoints}u;}`:``}
}
let feature=lineFeature(index);if(feature<${i}u){atomicOr(&issues[issuesOffset+feature],bits);}`})]}getCommandNodes(t){let{id:i,props:a,polygons:o,featureCount:u,ringCount:h}=this;if(f(t,i,Object.fromEntries(this.getViews().map((e,t)=>[String(t),e]))),a.polygons&&r(i,`polygons.positions rows`,a.polygons.positions.length,s(t.device)),o&&(m(t,i,o.positions.length,o.positions.length,a.intersectionCapacity,a.leafCapacity),p(t,i,{ringBounds:h*16})),!o)return[...(a.lines??a.points)?.featureOffsets?this.getMultipartSimpleNodes(t):[this.getLineOrPointNode(t)],...[`overflow`,`intersectionCount`].flatMap(e=>{let r=a.output.status?.[e];return r?[n(t,{id:`${i}-clear-${e}`,operation:F,variant:`clear-simple-status`,bindings:[{name:`status`,view:r,type:`u32`,access:`read_write`}],invocationCount:1,body:`status[statusOffset] = 0u;`})]:[]}),...this.getValidityNodes(t)];let{issueCode:g,status:_}=a.output,v=a.intersectionCapacity,y=a.orientation??`counter-clockwise-shell`,b=a.ringClosure===`explicit`,x=[];x.push(n(t,{id:`${i}-clear`,operation:F,variant:`clear`,bindings:[{name:`mask`,view:g,type:`u32`,access:`read_write`}],invocationCount:u,body:`mask[maskOffset + index] = 0u;`}));let S=N,C=e(t,`${i}-ring-bounds`,`float32`,Math.max(h,1)*4);x.push(n(t,{id:`${i}-ring-bounds`,operation:F,variant:`ring-bounds`,bindings:[{name:`positions`,view:o.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:o.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:o.polygonOffsets,type:`u32`,access:`read`},{name:`bounds`,view:C,type:`f32`,access:`read_write`}],invocationCount:Math.ceil(h/I)*I,workgroupSize:I,guardIndex:!1,declarations:`${c}
const VERTEX_COUNT: u32 = ${o.positions.length}u;
const POLYGON_COUNT: u32 = ${o.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${h}u;
const RING_LANES: u32 = ${I}u;
const BOUNDS_LARGE: f32 = 3.4e38;
var<workgroup> queueBits: array<atomic<u32>, 2>;
var<workgroup> queueBitsCopy: array<u32, 2>;
var<workgroup> queuedFirst: array<u32, ${I}>;
var<workgroup> queuedLast: array<u32, ${I}>;
var<workgroup> partialMinimum: array<vec2f, ${I}>;
var<workgroup> partialMaximum: array<vec2f, ${I}>;
var<workgroup> partialNonFinite: array<u32, ${I}>;
${d(`vertexAt`,`positions`)}
// Last polygon whose first ring is at most ring, or SEGMENT_NONE.
fn lastPolygonAtMost(ring: u32) -> u32 {
  if (polygonOffsets[polygonOffsetsOffset] > ring) { return SEGMENT_NONE; }
  var low = 0u;
  var high = POLYGON_COUNT;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= ring) { low = middle; } else { high = middle; }
  }
  return low;
}
// Non-finite or empty rings get the whole plane, so the prefilter never rejects through them.
fn writeBounds(ring: u32, minimum: vec2f, maximum: vec2f, nonFinite: u32) {
  let unbounded = nonFinite != 0u || minimum.x > maximum.x;
  let low = select(minimum, vec2f(-BOUNDS_LARGE), unbounded);
  let high = select(maximum, vec2f(BOUNDS_LARGE), unbounded);
  bounds[boundsOffset + 4u * ring] = low.x;
  bounds[boundsOffset + 4u * ring + 1u] = low.y;
  bounds[boundsOffset + 4u * ring + 2u] = high.x;
  bounds[boundsOffset + 4u * ring + 3u] = high.y;
}`,body:`let lane = localInvocationIndex;
  let ringBase = workgroupIndex * RING_LANES;
  let ownRing = ringBase + lane;
  // Phase 1: the shell of a polygon with holes is bounded serially by its own lane when small,
  // and queued for the cooperative phase otherwise.
  if (ownRing < RING_COUNT && POLYGON_COUNT > 0u) {
    let polygon = lastPolygonAtMost(ownRing);
    if (polygon != SEGMENT_NONE && ownRing < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT]) {
      let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
      let nextRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
      if (ownRing == firstRing && nextRing - firstRing >= 2u) {
        let first = ringOffsets[ringOffsetsOffset + ownRing];
        let last = min(ringOffsets[ringOffsetsOffset + ownRing + 1u], VERTEX_COUNT);
        if (last <= first || last - first <= RING_LANES) {
          var minimum = vec2f(BOUNDS_LARGE);
          var maximum = vec2f(-BOUNDS_LARGE);
          var nonFinite = 0u;
          for (var vertex = first; vertex < last; vertex++) {
            let point = vertexAt(vertex);
            if (!orientIsFinite(point.x) || !orientIsFinite(point.y)) {
              nonFinite = 1u;
            } else {
              minimum = min(minimum, point);
              maximum = max(maximum, point);
            }
          }
          writeBounds(ownRing, minimum, maximum, nonFinite);
        } else {
          queuedFirst[lane] = first;
          queuedLast[lane] = last;
          atomicOr(&queueBits[lane / 32u], 1u << (lane % 32u));
        }
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    queueBitsCopy[0] = atomicLoad(&queueBits[0]);
    queueBitsCopy[1] = atomicLoad(&queueBits[1]);
  }
  // Phase 2: queued rings in ascending order; all barriers are in workgroup-uniform control flow.
  for (var word = 0u; word < 2u; word++) {
    var pending = workgroupUniformLoad(&queueBitsCopy[word]);
    while (pending != 0u) {
      let slot = word * 32u + firstTrailingBit(pending);
      pending = pending & (pending - 1u);
      let first = workgroupUniformLoad(&queuedFirst[slot]);
      let last = workgroupUniformLoad(&queuedLast[slot]);
      var minimum = vec2f(BOUNDS_LARGE);
      var maximum = vec2f(-BOUNDS_LARGE);
      var nonFinite = 0u;
      for (var vertex = first + lane; vertex < last; vertex += RING_LANES) {
        let point = vertexAt(vertex);
        if (!orientIsFinite(point.x) || !orientIsFinite(point.y)) {
          nonFinite = 1u;
        } else {
          minimum = min(minimum, point);
          maximum = max(maximum, point);
        }
      }
      partialMinimum[lane] = minimum;
      partialMaximum[lane] = maximum;
      partialNonFinite[lane] = nonFinite;
      workgroupBarrier();
      for (var stride = RING_LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
          partialMinimum[lane] = min(partialMinimum[lane], partialMinimum[lane + stride]);
          partialMaximum[lane] = max(partialMaximum[lane], partialMaximum[lane + stride]);
          partialNonFinite[lane] = partialNonFinite[lane] | partialNonFinite[lane + stride];
        }
        workgroupBarrier();
      }
      if (lane == 0u) {
        writeBounds(ringBase + slot, partialMinimum[0], partialMaximum[0], partialNonFinite[0]);
      }
    }
  }`})),x.push(n(t,{id:`${i}-rings`,operation:F,variant:`rings`,bindings:[{name:`positions`,view:o.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:o.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:o.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:o.featureOffsets,type:`u32`,access:`read`},{name:`ringBounds`,view:C,type:`f32`,access:`read`},{name:`mask`,view:g,type:`atomic<u32>`,access:`read_write`}],invocationCount:Math.ceil(h/I)*I,workgroupSize:I,guardIndex:!1,declarations:`${c}
const VERTEX_COUNT: u32 = ${o.positions.length}u;
const POLYGON_COUNT: u32 = ${o.polygonOffsets.length-1}u;
const FEATURE_COUNT: u32 = ${o.featureOffsets.length-1}u;
const RING_COUNT: u32 = ${h}u;
const RING_LANES: u32 = ${I}u;
const EXPLICIT_CLOSURE: bool = ${b};
const CHECK_ORIENTATION: bool = ${y!==`ignore`};
const SHELL_COUNTER_CLOCKWISE: bool = ${y!==`clockwise-shell`};
const BIT_NON_FINITE: u32 = ${S.nonFinite}u;
const BIT_UNCLOSED: u32 = ${S.unclosedRing}u;
const BIT_SHORT: u32 = ${S.shortRing}u;
const BIT_REPEATED: u32 = ${S.repeatedVertex}u;
const BIT_HOLE_OUTSIDE: u32 = ${S.holeOutsideShell}u;
const BIT_ORIENTATION: u32 = ${S.badOrientation}u;
const BIT_UNCERTAIN: u32 = ${S.uncertain}u;
${d(`vertexAt`,`positions`)}
fn samePoint(first: vec2f, second: vec2f) -> bool { return first.x == second.x && first.y == second.y; }
fn readOffset(kind: u32, row: u32) -> u32 {
  if (kind == 0u) { return polygonOffsets[polygonOffsetsOffset + row]; }
  return featureOffsets[featureOffsetsOffset + row];
}
// Last row in [0, count) whose offset is at most value, or SEGMENT_NONE.
fn lastAtMost(kind: u32, count: u32, value: u32) -> u32 {
  if (count == 0u || readOffset(kind, 0u) > value) { return SEGMENT_NONE; }
  var low = 0u;
  var high = count;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (readOffset(kind, middle) <= value) { low = middle; } else { high = middle; }
  }
  return low;
}
fn ringStartOf(ring: u32) -> u32 { return ringOffsets[ringOffsetsOffset + ring]; }
fn ringEndOf(ring: u32) -> u32 { return min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT); }
// Vertex count without a closing duplicate of the first vertex.
fn effectiveCount(start: u32, end: u32) -> u32 {
  if (end <= start) { return 0u; }
  let count = end - start;
  if (count >= 2u && samePoint(vertexAt(start), vertexAt(end - 1u))) { return count - 1u; }
  return count;
}
const NO_INDEX: u32 = 0xffffffffu;
// Per-ring state of the block, indexed by the ring's lane. Written by the owner lane in phase 1 and
// by lane 0 for cooperatively processed rings; read through workgroupUniformLoad when it steers a barrier.
var<workgroup> ringActive: array<u32, ${I}>;
var<workgroup> ringFeature: array<u32, ${I}>;
var<workgroup> ringIsHole: array<u32, ${I}>;
var<workgroup> ringStart: array<u32, ${I}>;
var<workgroup> ringEnd: array<u32, ${I}>;
var<workgroup> ringFirstRing: array<u32, ${I}>;
var<workgroup> ringLarge: array<u32, ${I}>;
var<workgroup> ringBits: array<u32, ${I}>;
var<workgroup> ringNeeds: array<u32, ${I}>;
var<workgroup> ringEffective: array<u32, ${I}>;
var<workgroup> ringShellStart: array<u32, ${I}>;
var<workgroup> ringShellCount: array<u32, ${I}>;
var<workgroup> ringShellRing: array<u32, ${I}>;
var<workgroup> queueBits: array<atomic<u32>, 2>;
var<workgroup> queueBitsCopy: array<u32, 2>;
var<workgroup> sharedPoint: vec2f;
var<workgroup> sharedResult: array<u32, 2>;
var<workgroup> partialFlags: array<u32, ${I}>;
var<workgroup> partialExtreme: array<u32, ${I}>;
var<workgroup> partialPoint: array<vec2f, ${I}>;
var<workgroup> partialEdge: array<u32, ${I}>;
var<workgroup> partialKind: array<u32, ${I}>;
var<workgroup> partialParity: array<u32, ${I}>;
fn isLexicographicallyLess(candidate: vec2f, best: vec2f) -> bool {
  return candidate.x < best.x || (candidate.x == best.x && candidate.y < best.y);
}
// Winding of the ring at its lexicographically smallest vertex (first one on ties): 1
// counter-clockwise, -1 clockwise, 0 undetermined, 2 uncertain. A known extreme (from the
// cooperative search) skips the serial search when it is not NO_INDEX.
fn ringWinding(start: u32, count: u32, knownExtreme: u32) -> i32 {
  var extreme = 0u;
  if (knownExtreme != NO_INDEX) {
    extreme = knownExtreme;
  } else {
    for (var k = 1u; k < count; k++) {
      if (isLexicographicallyLess(vertexAt(start + k), vertexAt(start + extreme))) { extreme = k; }
    }
  }
  let center = vertexAt(start + extreme);
  var previous = extreme;
  var next = extreme;
  var foundPrevious = false;
  var foundNext = false;
  for (var step = 1u; step < count; step++) {
    if (!foundPrevious) {
      previous = (extreme + count - step) % count;
      foundPrevious = !samePoint(vertexAt(start + previous), center);
    }
    if (!foundNext) {
      next = (extreme + step) % count;
      foundNext = !samePoint(vertexAt(start + next), center);
    }
    // Both neighbours are normally the adjacent vertices: stop instead of walking the whole ring.
    if (foundPrevious && foundNext) { break; }
  }
  if (!foundPrevious || !foundNext) { return 0; }
  return orientSign(vertexAt(start + previous), center, vertexAt(start + next));
}
// Folds the ring-local checks of ring slot into ringBits and decides whether the ring is a hole
// whose containment in its shell must be tested (ringNeeds, with the shell in the other slots arrays).
fn finishRing(slot: u32, start: u32, end: u32, isHole: bool, polygonFirstRing: u32, finiteAll: bool, repeated: bool, extreme: u32) {
  let count = select(0u, end - start, end > start);
  var bits = 0u;
  if (!finiteAll) { bits = bits | BIT_NON_FINITE; }
  if (repeated) { bits = bits | BIT_REPEATED; }
  if (EXPLICIT_CLOSURE && count >= 1u && !samePoint(vertexAt(start), vertexAt(end - 1u))) { bits = bits | BIT_UNCLOSED; }
  let effective = effectiveCount(start, end);
  let isShort = effective < 3u;
  if (isShort) { bits = bits | BIT_SHORT; }
  var needsContainment = 0u;
  if (finiteAll && !isShort) {
    if (CHECK_ORIENTATION) {
      let winding = ringWinding(start, effective, extreme);
      if (winding == 2) { bits = bits | BIT_UNCERTAIN; }
      else if (winding != 0) {
        let wantsCounterClockwise = select(SHELL_COUNTER_CLOCKWISE, !SHELL_COUNTER_CLOCKWISE, isHole);
        if ((winding > 0) != wantsCounterClockwise) { bits = bits | BIT_ORIENTATION; }
      }
    }
    if (isHole) {
      let shellStart = ringStartOf(polygonFirstRing);
      let shellCount = effectiveCount(shellStart, ringEndOf(polygonFirstRing));
      if (shellCount >= 3u) {
        needsContainment = 1u;
        ringEffective[slot] = effective;
        ringShellStart[slot] = shellStart;
        ringShellCount[slot] = shellCount;
        ringShellRing[slot] = polygonFirstRing;
      }
    }
  }
  ringBits[slot] = bits;
  ringNeeds[slot] = needsContainment;
}
// Workgroup-cooperative point-in-ring: 1 inside, 0 outside, 2 on the boundary, 3 uncertain, with
// the serial walk's result: the event (boundary or uncertain) at the lowest edge index wins,
// otherwise the crossing parity decides. A point outside the shell's bounds is outside it.
// Must be called from workgroup-uniform control flow with a uniform argument.
fn locateInShell(point: vec2f, shellStart: u32, count: u32, shellRing: u32, lane: u32) -> u32 {
  if (lane == 0u) {
    let base = ringBoundsOffset + 4u * shellRing;
    sharedResult[0] = select(0u, 1u,
      point.x < ringBounds[base] || point.x > ringBounds[base + 2u] ||
      point.y < ringBounds[base + 1u] || point.y > ringBounds[base + 3u]);
  }
  if (workgroupUniformLoad(&sharedResult[0]) == 1u) { return 0u; }
  var eventEdge = NO_INDEX;
  var eventKind = 0u;
  var parity = 0u;
  for (var k = lane; k < count; k += RING_LANES) {
    let a = vertexAt(shellStart + k);
    let b = vertexAt(shellStart + (k + 1u) % count);
    let inBox = point.x >= min(a.x, b.x) && point.x <= max(a.x, b.x) &&
      point.y >= min(a.y, b.y) && point.y <= max(a.y, b.y);
    let straddles = (a.y > point.y) != (b.y > point.y);
    if (!inBox && !straddles) { continue; }
    let side = orientSign(a, b, point);
    if (side == 2) { eventEdge = k; eventKind = 3u; break; }
    if (inBox && side == 0) { eventEdge = k; eventKind = 2u; break; }
    if (straddles && ((b.y > a.y) == (side > 0))) { parity = parity ^ 1u; }
  }
  partialEdge[lane] = eventEdge;
  partialKind[lane] = eventKind;
  partialParity[lane] = parity;
  workgroupBarrier();
  for (var stride = RING_LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      if (partialEdge[lane + stride] < partialEdge[lane]) {
        partialEdge[lane] = partialEdge[lane + stride];
        partialKind[lane] = partialKind[lane + stride];
      }
      partialParity[lane] = partialParity[lane] ^ partialParity[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    sharedResult[1] = select(partialParity[0], partialKind[0], partialEdge[0] != NO_INDEX);
  }
  return workgroupUniformLoad(&sharedResult[1]);
}`,body:`let lane = localInvocationIndex;
  let ring = workgroupIndex * RING_LANES + lane;
  // Phase 1: this lane's own ring. Small rings run the original serial checks; large rings and
  // holes that need a containment walk are queued (bitmask over the block's lanes).
  if (ring < RING_COUNT) {
    let polygon = lastAtMost(0u, POLYGON_COUNT, ring);
    if (polygon != SEGMENT_NONE && ring < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] &&
        polygon < featureOffsets[featureOffsetsOffset + FEATURE_COUNT]) {
      let feature = lastAtMost(1u, FEATURE_COUNT, polygon);
      if (feature != SEGMENT_NONE) {
        let start = ringStartOf(ring);
        let end = ringEndOf(ring);
        let isHole = ring != polygonOffsets[polygonOffsetsOffset + polygon];
        let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
        ringActive[lane] = 1u;
        ringFeature[lane] = feature;
        ringIsHole[lane] = select(0u, 1u, isHole);
        ringStart[lane] = start;
        ringEnd[lane] = end;
        ringFirstRing[lane] = firstRing;
        let count = select(0u, end - start, end > start);
        if (count <= RING_LANES) {
          var finiteAll = true;
          var repeated = false;
          for (var k = 0u; k < count; k++) {
            let vertex = vertexAt(start + k);
            if (!orientIsFinite(vertex.x) || !orientIsFinite(vertex.y)) { finiteAll = false; }
            if (k + 1u < count && samePoint(vertex, vertexAt(start + k + 1u))) { repeated = true; }
          }
          finishRing(lane, start, end, isHole, firstRing, finiteAll, repeated, NO_INDEX);
          if (ringNeeds[lane] == 1u) { atomicOr(&queueBits[lane / 32u], 1u << (lane % 32u)); }
        } else {
          ringLarge[lane] = 1u;
          atomicOr(&queueBits[lane / 32u], 1u << (lane % 32u));
        }
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    queueBitsCopy[0] = atomicLoad(&queueBits[0]);
    queueBitsCopy[1] = atomicLoad(&queueBits[1]);
  }
  // Phase 2: queued rings in ascending order. Every barrier is in workgroup-uniform control flow:
  // the queue and everything that steers a loop or branch go through workgroupUniformLoad.
  for (var word = 0u; word < 2u; word++) {
    var pending = workgroupUniformLoad(&queueBitsCopy[word]);
    while (pending != 0u) {
      let slot = word * 32u + firstTrailingBit(pending);
      pending = pending & (pending - 1u);
      let start = workgroupUniformLoad(&ringStart[slot]);
      if (workgroupUniformLoad(&ringLarge[slot]) == 1u) {
        // Large ring: lanes scan strided vertices for non-finite coordinates, repeated neighbours
        // and the lexicographic minimum, then a tree combines them.
        let end = workgroupUniformLoad(&ringEnd[slot]);
        let count = select(0u, end - start, end > start);
        let effective = effectiveCount(start, end);
        var flags = 0u;
        var best = NO_INDEX;
        var bestPoint = vec2f(0.0);
        for (var k = lane; k < count; k += RING_LANES) {
          let vertex = vertexAt(start + k);
          if (!orientIsFinite(vertex.x) || !orientIsFinite(vertex.y)) { flags = flags | 1u; }
          if (k + 1u < count && samePoint(vertex, vertexAt(start + k + 1u))) { flags = flags | 2u; }
          if (k < effective && (best == NO_INDEX || isLexicographicallyLess(vertex, bestPoint))) {
            best = k;
            bestPoint = vertex;
          }
        }
        partialFlags[lane] = flags;
        partialExtreme[lane] = best;
        partialPoint[lane] = bestPoint;
        workgroupBarrier();
        for (var stride = RING_LANES / 2u; stride > 0u; stride = stride / 2u) {
          if (lane < stride) {
            partialFlags[lane] = partialFlags[lane] | partialFlags[lane + stride];
            let other = partialExtreme[lane + stride];
            let current = partialExtreme[lane];
            if (other != NO_INDEX && (current == NO_INDEX ||
                isLexicographicallyLess(partialPoint[lane + stride], partialPoint[lane]) ||
                (partialPoint[lane + stride].x == partialPoint[lane].x &&
                 partialPoint[lane + stride].y == partialPoint[lane].y && other < current))) {
              partialExtreme[lane] = other;
              partialPoint[lane] = partialPoint[lane + stride];
            }
          }
          workgroupBarrier();
        }
        if (lane == 0u) {
          finishRing(slot, start, end, ringIsHole[slot] == 1u, ringFirstRing[slot],
            (partialFlags[0] & 1u) == 0u, (partialFlags[0] & 2u) != 0u, partialExtreme[0]);
        }
      }
      // The hole-in-shell test runs on the whole workgroup whatever the hole's size, because the
      // shell may be huge. One hole vertex off the shell boundary decides containment once no ring
      // edges cross.
      if (workgroupUniformLoad(&ringNeeds[slot]) == 1u) {
        let effective = workgroupUniformLoad(&ringEffective[slot]);
        let shellStart = workgroupUniformLoad(&ringShellStart[slot]);
        let shellCount = workgroupUniformLoad(&ringShellCount[slot]);
        let shellRing = workgroupUniformLoad(&ringShellRing[slot]);
        var located = 2u;
        for (var k = 0u; k < effective && located == 2u; k++) {
          if (lane == 0u) { sharedPoint = vertexAt(start + k); }
          let point = workgroupUniformLoad(&sharedPoint);
          located = locateInShell(point, shellStart, shellCount, shellRing, lane);
        }
        if (lane == 0u) {
          if (located == 3u) { ringBits[slot] = ringBits[slot] | BIT_UNCERTAIN; }
          else if (located != 1u) { ringBits[slot] = ringBits[slot] | BIT_HOLE_OUTSIDE; }
        }
      }
    }
  }
  workgroupBarrier();
  if (ringActive[lane] == 1u && ringBits[lane] != 0u) {
    atomicOr(&mask[maskOffset + ringFeature[lane]], ringBits[lane]);
  }`}));let w=e(t,`${i}-pair-left`,`uint32`,v),T=e(t,`${i}-pair-right`,`uint32`,v),E=e(t,`${i}-pair-count`,`uint32`,1),D=e(t,`${i}-kinds`,`uint32`,v),O=e(t,`${i}-left-features`,`uint32`,v),k=e(t,`${i}-left-rings`,`uint32`,v),A=e(t,`${i}-right-rings`,`uint32`,v);return x.push(...l(t,{id:`${i}-intersection`,left:o,sameFeatureOnly:!0,leafCapacity:a.leafCapacity,output:{pairs:{leftRows:w,rightRows:T,status:{count:E,overflow:_?.overflow,requiredCount:_?.intersectionCount}},kinds:D,leftFeatures:O,leftRings:k,rightRings:A}})),x.push(n(t,{id:`${i}-fold`,operation:F,variant:`fold`,bindings:[{name:`pairCount`,view:E,type:`u32`,access:`read`},{name:`kinds`,view:D,type:`u32`,access:`read`},{name:`leftFeatures`,view:O,type:`u32`,access:`read`},{name:`leftRings`,view:k,type:`u32`,access:`read`},{name:`rightRings`,view:A,type:`u32`,access:`read`},{name:`mask`,view:g,type:`atomic<u32>`,access:`read_write`}],invocationCount:v,declarations:`${c}
const BIT_SELF: u32 = ${S.selfIntersection}u;
const BIT_CROSSING: u32 = ${S.crossingRings}u;
const BIT_UNCERTAIN: u32 = ${S.uncertain}u;`,body:`if (index >= pairCount[pairCountOffset]) { return; }
  let kind = kinds[kindsOffset + index];
  var bits = 0u;
  if (kind == KIND_UNCERTAIN) {
    bits = BIT_UNCERTAIN;
  } else if (leftRings[leftRingsOffset + index] == rightRings[rightRingsOffset + index]) {
    bits = BIT_SELF;
  } else if (kind == KIND_PROPER || kind == KIND_OVERLAP) {
    bits = BIT_CROSSING;
  }
  if (bits != 0u) { atomicOr(&mask[maskOffset + leftFeatures[leftFeaturesOffset + index]], bits); }`})),[...x,...this.getValidityNodes(t)]}getValidityNodes(e){let{issueCode:t,validity:r,status:i}=this.props.output;if(!r)return[];let a=this.polygons?i?.overflow:void 0;return[n(e,{id:`${this.id}-validity`,operation:F,variant:`validity`,bindings:[{name:`issueCode`,view:t,type:`u32`,access:`read`},{name:`validity`,view:r,type:`u32`,access:`read_write`},...a?[{name:`overflow`,view:a,type:`u32`,access:`read`}]:[]],invocationCount:this.featureCount,body:`validity[validityOffset + index] = select(0u, 1u,
        (issueCode[issueCodeOffset + index] & ${P}u) == 0u${a?` && overflow[overflowOffset] == 0u`:``});`})]}},U=`let bits = mask[maskOffset + index];
  var result = 4u;
  if (bits == 0u) { result = 0u; }
  else if ((bits & 16u) != 0u) { result = 1u; }
  else if ((bits & 96u) != 0u) { result = 2u; }
  else if (bits == 128u) { result = 3u; }
  else if ((bits & 256u) != 0u) { result = 6u; }
  // Repeated vertices and orientation are advisory; an unchecked row is incomplete.
  if (validity[validityOffset + index] == 0u && (bits & ~136u) == 0u) { result = 5u; }
  classes[classesOffset + index] = result;`,W=[[.435,.545,.722],[1,.42,.42],[.96,.835,.28],[.31,.82,.77],[.78,.57,.92],[.55,.55,.55],[.68,.45,.8]],G=[`valid`,`self-intersecting`,`hole outside, rings cross`,`wrong orientation`,`other diagnostic`,`incomplete check`,`uncertain predicate`],K=.8,q=[`counter-clockwise-shell`,`clockwise-shell`,`ignore`],J=[`bow-tie`,`hole-outside`,`repeated-vertex`],Y=[[1,`nonFinite`],[2,`unclosedRing`],[4,`shortRing`],[8,`repeatedVertex`],[16,`selfIntersection`],[32,`crossingRings`],[64,`holeOutsideShell`],[128,`badOrientation`],[256,`uncertain`]],X=S({parameters:M,caption:`Polygon edges colored by validity class: valid, self-intersecting, hole outside, orientation.`,createInputs:({seed:e,world:t})=>{let n=D(x(e),{width:t.width,height:t.height*K},{hasHoles:!0,rows:3,columns:5,mixedWinding:!0});return{set:n,index:b(n.centers),focus:{feature:-1}}},build(e,{set:t},n){let r=O(e,t),i=e.allocate(`mask`,`uint32`,t.count),a=e.allocate(`validity`,`uint32`,t.count),o=e.allocate(`overflow`,`uint32`,1);e.graph.add(new H({polygons:{kind:`polygons`,positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view},orientation:q[n.orientation],intersectionCapacity:4096,output:{issueCode:i.view,validity:a.view,status:{overflow:o.view}}}));let s=e.allocate(`classes`,`uint32`,t.count);j(e,{id:`validity-classes`,invocationCount:t.count,bindings:[{name:`mask`,buffer:i,access:`read`},{name:`validity`,buffer:a,access:`read`},{name:`classes`,buffer:s,access:`read_write`}],body:U});let c=e.upload(`feature-of-vertex`,`uint32`,T(t));return{outputs:{...r,mask:i,validity:a,overflow:o,vertexMasks:A(e,`class`,s,c)},update:e=>r.positions.write(w(t,e.defects,J))}},rebuildOn:[`orientation`],interaction:{kind:`probe`,hint:`hover a polygon`,rest:({inputs:e,toUnit:t})=>t([e.set.centers[6],e.set.centers[7]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=y(t.index,e.x,e.y,t.focus.feature);if(t.focus.feature=a,a<0)return{};let{set:o}=t,s=w(o,r.defects,J),{first:c,count:l}=E(o,a),u=i(n.mask)?.[a],d=i(n.validity)?.[a],f=u===void 0?[`...`]:Y.filter(([e])=>(u&e)!==0).map(([,e])=>e);return{focus:a,glyphs:[{shape:`polyline`,points:s.subarray(c*2,(c+l)*2),closed:!0},...k(s,c,l).map(e=>({shape:`dot`,at:e}))],readout:u===void 0||d===void 0?`...`:d===0&&!(u&-137)?[`incomplete check`,...f].join(` · `):u===0?`valid`:f.join(` · `)}}},draw:({outputs:e})=>[{layer:`segments`,nodes:e.positions,edges:e.edges,values:e.vertexMasks,categories:W,radius:2.4},{layer:`text`,...C({corner:`top-left`,panel:!1,entries:G.map((e,t)=>({label:e,swatch:W[t]}))})}]});export{X as default};