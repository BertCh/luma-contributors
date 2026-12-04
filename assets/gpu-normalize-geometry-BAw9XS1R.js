import{n as e}from"./refinement-output-validation-o71PoGGY.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as n}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i as r}from"./refinement-storage-validation-BWBLmr9Q.js";import{d as i}from"./construction-snapshot-DoJVhTks.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as o}from"./exact-orientation-wgsl-Dp1z44NC.js";import{_ as s,j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as u}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";var d={point:0,multiPoint:1,lineString:2,linearRing:3,multiLineString:4,polygon:5,multiPolygon:6,collection:7},f=`fn normalizedPoint(vertex: u32) -> vec2f { return vec2f(normalized[normalizedOffset + vertex * 2u], normalized[normalizedOffset + vertex * 2u + 1u]); }
fn comparePoint(left: vec2f, right: vec2f) -> i32 {
  if (left.x != right.x) { return select(1, -1, left.x < right.x); }
  if (left.y != right.y) { return select(1, -1, left.y < right.y); }
  return 0;
}
// Iterative lexicographic tree comparison: no recursion, hashes or host traversal.
fn compareNodes(leftRoot: u32, rightRoot: u32) -> i32 {
  var leftStack: array<u32, 64>; var rightStack: array<u32, 64>; var childStack: array<u32, 64>;
  var depth = 0u; var left = leftRoot; var right = rightRoot;
  loop {
    let leftType = field(left, 0u); let rightType = field(right, 0u);
    if (leftType != rightType) { return select(1, -1, leftType < rightType); }
    let leftFirst = field(left, 1u); let rightFirst = field(right, 1u);
    let leftCount = field(left, 2u); let rightCount = field(right, 2u);
    if (isLeaf(leftType)) {
      if (leftCount != rightCount) { return select(1, -1, leftCount < rightCount); }
      for (var vertex = 0u; vertex < min(leftCount, rightCount); vertex++) {
        let comparison = comparePoint(normalizedPoint(leftFirst + vertex), normalizedPoint(rightFirst + vertex));
        if (comparison != 0) { return comparison; }
      }
      if (leftCount != rightCount) { return select(1, -1, leftCount < rightCount); }
    } else if (min(leftCount, rightCount) > 0u) {
      leftStack[depth] = left; rightStack[depth] = right; childStack[depth] = 1u; depth++;
      left = ordered[orderedOffset + leftFirst]; right = ordered[orderedOffset + rightFirst]; continue;
    } else if (leftCount != rightCount) { return select(1, -1, leftCount < rightCount); }
    var advanced = false;
    loop {
      if (depth == 0u) { return 0; }
      let parentLeft = leftStack[depth - 1u]; let parentRight = rightStack[depth - 1u];
      let nextChild = childStack[depth - 1u];
      let countLeft = field(parentLeft, 2u); let countRight = field(parentRight, 2u);
      if (nextChild < min(countLeft, countRight)) {
        childStack[depth - 1u]++; left = ordered[orderedOffset + field(parentLeft, 1u) + nextChild]; right = ordered[orderedOffset + field(parentRight, 1u) + nextChild]; advanced = true; break;
      }
      if (countLeft != countRight) { return select(1, -1, countLeft < countRight); }
      depth--;
    }
    if (!advanced) { return 0; }
  }
  return 0;
}`,p=64,m=class{id;props;constructor(t){this.id=t.id??`normalize-geometry`,t={...t,output:{...t.output}},this.props=t,s(this.id,`maximumNestingDepth`,t.maximumNestingDepth??p,1,p),c(t.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPUNormalizeGeometry`}),c(t.nodes,[`uint32x4`],`${this.id} nodes`,{id:this.id,contributor:`GPUNormalizeGeometry`}),c(t.children,[`uint32`],`${this.id} children`,{id:this.id,contributor:`GPUNormalizeGeometry`}),c(t.output.positions,[`float32x2`],`${this.id} output.positions`,{id:this.id,contributor:`GPUNormalizeGeometry`}),c(t.output.children,[`uint32`],`${this.id} output.children`,{id:this.id,contributor:`GPUNormalizeGeometry`}),c(t.output.status,[`uint32`],`${this.id} output.status`,{id:this.id,contributor:`GPUNormalizeGeometry`}),e({id:this.id,contributor:`GPUNormalizeGeometry`},`output.positions`,t.output.positions,t.positions.length,`positions.length`),e({id:this.id,contributor:`GPUNormalizeGeometry`},`output.children`,t.output.children,t.children.length,`children.length`),e({id:this.id,contributor:`GPUNormalizeGeometry`},`output.status`,t.output.status,t.nodes.length,`nodes.length`),n(this.id,t.output,[[`positions`,`status`],[`children`,`status`]]),l(this.id,Object.values(t.output),[t.positions,t.nodes,t.children])}getCommandNodes(e){let{props:n,id:s}=this;t(e,s,Object.fromEntries([n.positions,n.nodes,n.children,...Object.values(n.output)].map((e,t)=>[`binding.${t}`,e]))),r(e,s,{nodeScratch:n.nodes.length*4,childScratch:n.children.length*4});let c=i(e,`${s}-hole-flags`,`uint32`,Math.max(n.nodes.length,1));return[a(e,{id:`${s}-copy-children`,operation:`GPUNormalizeGeometry`,variant:`copy-children`,invocationCount:n.children.length,bindings:[{name:`children`,view:n.children,type:`u32`,access:`read`},{name:`ordered`,view:n.output.children,type:`u32`,access:`read_write`}],body:`ordered[orderedOffset + index] = children[childrenOffset + index];`}),a(e,{id:`${s}-copy-positions`,operation:`GPUNormalizeGeometry`,variant:`copy-positions`,invocationCount:n.positions.length*2,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`normalized`,view:n.output.positions,type:`f32`,access:`read_write`}],body:`normalized[normalizedOffset + index] = positions[positionsOffset + index];`}),a(e,{id:`${s}-hole-init`,operation:`GPUNormalizeGeometry`,variant:`hole-init`,invocationCount:n.nodes.length,bindings:[{name:`holeFlags`,view:c,type:`u32`,access:`read_write`}],body:`holeFlags[holeFlagsOffset + index] = 0u;`}),a(e,{id:`${s}-hole-mark`,operation:`GPUNormalizeGeometry`,variant:`hole-mark`,invocationCount:n.nodes.length,bindings:[{name:`nodes`,view:n.nodes,type:`u32`,access:`read`},{name:`children`,view:n.children,type:`u32`,access:`read`},{name:`holeFlags`,view:c,type:`atomic<u32>`,access:`read_write`}],body:`if (nodes[nodesOffset + index * 4u] != 5u) { return; }
let first = nodes[nodesOffset + index * 4u + 1u]; let count = nodes[nodesOffset + index * 4u + 2u];
let limit = min(count, ${n.children.length}u - min(first, ${n.children.length}u));
for (var child = 1u; child < limit; child++) {
  let holeNode = children[childrenOffset + first + child];
  if (holeNode < index) { atomicStore(&holeFlags[holeFlagsOffset + holeNode], 1u); }
}`}),a(e,{id:`${s}-leaves`,operation:`GPUNormalizeGeometry`,variant:`leaves`,invocationCount:n.nodes.length,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`nodes`,view:n.nodes,type:`u32`,access:`read`},{name:`holeFlags`,view:c,type:`u32`,access:`read`},{name:`normalized`,view:n.output.positions,type:`f32`,access:`read_write`},{name:`status`,view:n.output.status,type:`u32`,access:`read_write`}],declarations:`${o}
fn field(node: u32, component: u32) -> u32 { return nodes[nodesOffset + node * 4u + component]; }
fn isLeaf(kind: u32) -> bool { return kind == 0u || kind == 2u || kind == 3u; }
${u(`point`,`positions`)}
fn comparePoint(left: vec2f, right: vec2f) -> i32 {
  if (left.x != right.x) { return select(1, -1, left.x < right.x); }
  if (left.y != right.y) { return select(1, -1, left.y < right.y); }
  return 0;
}`,body:`let node = index;
let kind = field(node, 0u); let first = field(node, 1u); let count = field(node, 2u);
if (kind > 7u) { status[statusOffset + node] = 2u; return; }
if (!isLeaf(kind)) { return; }
status[statusOffset + node] = 0u;
{
    if (first > ${n.positions.length}u || count > ${n.positions.length}u - first || (kind == 0u && count > 1u)) { status[statusOffset + node] = 2u; return; }
    for (var vertex = 0u; vertex < count; vertex++) { if (any((bitcast<vec2u>(point(first + vertex)) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) { status[statusOffset + node] = 1u; } }
    if (status[statusOffset + node] != 0u || count < 2u) { return; }
    let closed = all(point(first) == point(first + count - 1u));
    var rotation = 0u; var reverse = false;
    if (closed || kind == 3u) {
      let uniqueCount = count - select(0u, 1u, closed);
      for (var vertex = 0u; vertex < uniqueCount; vertex++) {
        if (comparePoint(point(first + vertex), point(first + rotation)) < 0) { rotation = vertex; }
      }
      // The extreme-vertex predicate avoids shoelace cancellation on translated rings.
      let center = point(first + rotation);
      var previous = center; var next = center;
      for (var step = 1u; step < uniqueCount; step++) {
        if (all(previous == center)) { previous = point(first + (rotation + uniqueCount - step) % uniqueCount); }
        if (all(next == center)) { next = point(first + (rotation + step) % uniqueCount); }
        if (any(previous != center) && any(next != center)) { break; }
      }
      var winding = 0;
      if (any(previous != center) && any(next != center)) { winding = orientSign(previous, center, next); }
      if (winding == 2) { status[statusOffset + node] = 2u; return; }
      // Holes are the non-first children of polygons, marked once by the hole-mark kernel.
      let hole = kind == 3u && holeFlags[holeFlagsOffset + node] != 0u;
      reverse = select(winding > 0, winding < 0, hole);
      for (var vertex = 0u; vertex < count; vertex++) {
        let offset = vertex % uniqueCount;
        let source = (rotation + select(offset, uniqueCount - offset, reverse)) % uniqueCount;
        let value = point(first + source); normalized[normalizedOffset + (first + vertex) * 2u] = value.x; normalized[normalizedOffset + (first + vertex) * 2u + 1u] = value.y;
      }
    } else {
      for (var vertex = 0u; vertex < count; vertex++) { let comparison = comparePoint(point(first + vertex), point(first + count - 1u - vertex)); if (comparison != 0) { reverse = comparison > 0; break; } }
      if (reverse) { for (var vertex = 0u; vertex < count; vertex++) { let value = point(first + count - 1u - vertex); normalized[normalizedOffset + (first + vertex) * 2u] = value.x; normalized[normalizedOffset + (first + vertex) * 2u + 1u] = value.y; } }
    }
}`}),...this._getCollectionNodes(e)]}_getCollectionNodes(e){let{props:t,id:n}=this,r=t.maximumNestingDepth??64,o=t.nodes.length,s=t.children.length,c=(t,r)=>i(e,`${n}-${t}`,`uint32`,Math.max(r,1)),l=c(`rounds`,o),u=c(`heights`,o),d=c(`scratch-children`,s),p=c(`slot-parents`,s),m=c(`round-state`,1),h=`fn field(node: u32, component: u32) -> u32 { return nodes[nodesOffset + node * 4u + component]; }
fn isLeaf(kind: u32) -> bool { return kind == 0u || kind == 2u || kind == 3u; }`,g=[a(e,{id:`${n}-round-init`,operation:`GPUNormalizeGeometry`,variant:`round-init`,invocationCount:o,bindings:[{name:`nodes`,view:t.nodes,type:`u32`,access:`read`},{name:`rounds`,view:l,type:`u32`,access:`read_write`},{name:`heights`,view:u,type:`u32`,access:`read_write`},{name:`roundState`,view:m,type:`u32`,access:`read_write`}],declarations:h,body:`if (index == 0u) { roundState[roundStateOffset] = 2u; }
let kind = field(index, 0u);
let finished = kind > 7u || isLeaf(kind);
rounds[roundsOffset + index] = select(0u, 1u, finished);
heights[heightsOffset + index] = select(0u, 1u, finished);`})];s>0&&g.push(a(e,{id:`${n}-slot-parent-init`,operation:`GPUNormalizeGeometry`,variant:`slot-parent-init`,invocationCount:s,bindings:[{name:`slotParents`,view:p,type:`u32`,access:`read_write`}],body:`slotParents[slotParentsOffset + index] = 0xffffffffu;`}),a(e,{id:`${n}-slot-parent-mark`,operation:`GPUNormalizeGeometry`,variant:`slot-parent-mark`,invocationCount:o,bindings:[{name:`nodes`,view:t.nodes,type:`u32`,access:`read`},{name:`slotParents`,view:p,type:`u32`,access:`read_write`}],declarations:h,body:`let kind = field(index, 0u);
if (kind > 7u || isLeaf(kind)) { return; }
let first = field(index, 1u); let count = field(index, 2u);
if (first > ${s}u || count > ${s}u - first) { return; }
for (var child = 0u; child < count; child++) { slotParents[slotParentsOffset + first + child] = index; }`}));let _=r+1;for(let i=2;i<=_;i++)g.push(a(e,{id:`${n}-round-${i}-nodes`,operation:`GPUNormalizeGeometry`,variant:`collection-round-nodes`,invocationCount:o,bindings:[{name:`nodes`,view:t.nodes,type:`u32`,access:`read`},{name:`ordered`,view:t.output.children,type:`u32`,access:`read_write`},{name:`scratch`,view:d,type:`u32`,access:`read`},{name:`rounds`,view:l,type:`atomic<u32>`,access:`read_write`},{name:`roundState`,view:m,type:`u32`,access:`read`},{name:`heights`,view:u,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`${h}
const MAXIMUM_DEPTH: u32 = ${r}u;`,body:`let ROUND = roundState[roundStateOffset];
let kind = field(index, 0u); let first = field(index, 1u); let count = field(index, 2u);
if (kind > 7u || isLeaf(kind)) { return; }
let finishedRound = atomicLoad(&rounds[roundsOffset + index]);
if (finishedRound != 0u) {
  if (finishedRound == ROUND - 1u && status[statusOffset + index] == 0u) {
    for (var child = select(0u, 1u, kind == 5u); child < count; child++) {
      ordered[orderedOffset + first + child] = scratch[scratchOffset + first + child];
    }
  }
  return;
}
let valid = first <= ${s}u && count <= ${s}u - first;
var ready = true;
if (valid) {
  for (var child = 0u; child < count; child++) {
    let childNode = ordered[orderedOffset + first + child];
    if (childNode < index) {
      let childRound = atomicLoad(&rounds[roundsOffset + childNode]);
      if (childRound == 0u || childRound >= ROUND) { ready = false; }
    }
  }
}
if (!ready) { return; }
var failed = !valid;
var height = 1u;
if (valid) {
  for (var child = 0u; child < count; child++) {
    let childNode = ordered[orderedOffset + first + child];
    if (childNode >= index || status[statusOffset + childNode] != 0u) { failed = true; } else { height = max(height, heights[heightsOffset + childNode] + 1u); }
  }
}
if (height > MAXIMUM_DEPTH) { failed = true; }
status[statusOffset + index] = select(0u, 2u, failed);
heights[heightsOffset + index] = height;
atomicStore(&rounds[roundsOffset + index], ROUND);`})),s>0&&g.push(a(e,{id:`${n}-round-${i}-rank`,operation:`GPUNormalizeGeometry`,variant:`collection-round-rank`,invocationCount:s,bindings:[{name:`nodes`,view:t.nodes,type:`u32`,access:`read`},{name:`normalized`,view:t.output.positions,type:`f32`,access:`read`},{name:`ordered`,view:t.output.children,type:`u32`,access:`read`},{name:`scratch`,view:d,type:`u32`,access:`read_write`},{name:`slotParents`,view:p,type:`u32`,access:`read`},{name:`rounds`,view:l,type:`u32`,access:`read`},{name:`roundState`,view:m,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read`}],declarations:`${h}
${f}`,body:`let ROUND = roundState[roundStateOffset];
let parent = slotParents[slotParentsOffset + index];
if (parent == 0xffffffffu || rounds[roundsOffset + parent] != ROUND || status[statusOffset + parent] != 0u) { return; }
let first = field(parent, 1u); let count = field(parent, 2u);
let start = select(0u, 1u, field(parent, 0u) == 5u);
let position = index - first;
if (position < start) { return; }
let selected = ordered[orderedOffset + index];
var rank = 0u;
for (var other = start; other < count; other++) {
  if (other == position) { continue; }
  let comparison = compareNodes(ordered[orderedOffset + first + other], selected);
  if (comparison > 0 || (comparison == 0 && other < position)) { rank++; }
}
scratch[scratchOffset + first + start + rank] = selected;`})),g.push(a(e,{id:`${n}-round-${i}-advance`,operation:`GPUNormalizeGeometry`,variant:`collection-round-advance`,invocationCount:1,bindings:[{name:`roundState`,view:m,type:`u32`,access:`read_write`}],body:`roundState[roundStateOffset] += 1u;`}));return g.push(a(e,{id:`${n}-collections-finish`,operation:`GPUNormalizeGeometry`,variant:`collection-finish`,invocationCount:o,bindings:[{name:`nodes`,view:t.nodes,type:`u32`,access:`read`},{name:`ordered`,view:t.output.children,type:`u32`,access:`read_write`},{name:`scratch`,view:d,type:`u32`,access:`read`},{name:`rounds`,view:l,type:`u32`,access:`read`},{name:`roundState`,view:m,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:h,body:`let kind = field(index, 0u); let first = field(index, 1u); let count = field(index, 2u);
if (kind > 7u || isLeaf(kind)) { return; }
let finishedRound = rounds[roundsOffset + index];
if (finishedRound == 0u) { status[statusOffset + index] = 2u; return; }
if (finishedRound + 1u == roundState[roundStateOffset] && status[statusOffset + index] == 0u) {
  for (var child = select(0u, 1u, kind == 5u); child < count; child++) {
    ordered[orderedOffset + first + child] = scratch[scratchOffset + first + child];
  }
}`})),g}};export{d as n,m as t};