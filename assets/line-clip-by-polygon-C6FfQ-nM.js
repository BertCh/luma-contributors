import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,n}from"./line-feature-provenance-KIOyDmdZ.js";import{t as r}from"./capacity-prefix-nodes-B2s0hLJZ.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{s,t as ee}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as c,O as l,_ as u,f as te,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ne}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as re}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as ie}from"./segment-pair-nodes-D3tYf2Xw.js";import{t as ae}from"./gpu-point-in-polygon-join-NiSydjPG.js";import{t as oe}from"./spatial-join-types-BVxJRclf.js";import{p as se}from"./wgsl-common-BKrfDSni.js";import{b as ce,y as p}from"./spatial-context-DmS4L1rK.js";import{n as m}from"./define-run-CmSjKmXo.js";import{o as h}from"./pointer-overlay-BrluZLp7.js";import{c as g,l as _,o as v,r as y}from"./lines-Dx6x66hs.js";import{a as b,l as x,o as S,u as le}from"./polygons-DwtRk1Iz.js";import{t as C}from"./triangulation-DW5B9j1U.js";import{Yf as w}from"./entry-preview-BpX85BBF.js";var T=`GPULineClipByPolygon`,E=8,D=8,ue=1,de=2,O=4;function fe(e){return te(e,32)}function k(e){return a(e,[`id`,`spatialContext`,`polygonsSpatialContext`,`lines`,`polygons`,`mode`,`intersectionCapacity`,`candidateCapacity`,`leafCapacity`,`spatialSort`,`output`])}function A(e,n){let r=a(e.output,[`pieces`,`status`]),i=a(r.pieces,[`geometry`,`sourceFeatureIds`,`sourcePartRows`,`sourceFeatureRows`,`vertexSourceEdges`,`status`]);return Object.freeze({...e,lines:t(n,e.lines),polygons:a(e.polygons,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),output:Object.freeze({pieces:Object.freeze({...i,geometry:a(i.geometry,[`kind`,`positions`,`lineOffsets`,`featureOffsets`,`sourceIds`]),status:a(i.status,[`count`,`vertexCount`,`requiredCount`,`requiredVertexCount`,`overflow`,`candidateOverflow`,`complete`,`unresolvedCount`,`uncertainCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`ringCount`,`requiredRingCount`])}),status:r.status&&a(r.status,[`uncertainCount`])})})}var j=class{id;props;spatialContext;vertexCount;lineCount;pieceCapacity;vertexCapacity;keepInside;constructor(t){let n=k(t);this.id=n.id??`line-clip-by-polygon`;let r=A(n,this.id);this.props=r,e(this.id,r.leafCapacity===void 0||r.leafCapacity>=r.polygons.positions.length||!!(r.output.pieces.status.candidateOverflow||r.output.pieces.status.overflow),`leafCapacity ${String(r.leafCapacity)} below the right segment slot count ${r.polygons.positions.length} requires output.pieces.status.candidateOverflow or output.pieces.status.overflow`),e(this.id,r.output.pieces.geometry.sourceIds===void 0,`output.pieces.geometry.sourceIds is not a clip output; use output.pieces.sourceFeatureIds for caller identities`);for(let t of[`complete`,`unresolvedCount`,`uncertainCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`ringCount`,`requiredRingCount`])e(this.id,r.output.pieces.status[t]===void 0,`output.pieces.status.${t} is not a clip diagnostic; use output.status.uncertainCount and output.pieces.status.overflow`);this.spatialContext=ce(this.id,r.spatialContext),p(this.id,`polygons`,r.polygonsSpatialContext,this.spatialContext);let{id:i}=this,{lines:a,polygons:o}=r,{pieces:s}=r.output;if(a.kind!==`lines`)throw Error(`${i} lines must be linestring geometry`);if(o.kind!==`polygons`)throw Error(`${i} polygons must be polygon geometry`);d(a.positions,[`float32x2`],`${i} lines.positions`),d(a.lineOffsets,[`uint32`],`${i} lines.lineOffsets`),d(o.positions,[`float32x2`],`${i} polygons.positions`);for(let[e,t]of[[`featureOffsets`,o.featureOffsets],[`polygonOffsets`,o.polygonOffsets],[`ringOffsets`,o.ringOffsets]])if(d(t,[`uint32`],`${i} polygons.${e}`),t.length<1)throw Error(`${i} polygons.${e} requires a terminal entry`);if(a.lineOffsets.length<2)throw Error(`${i} lines.lineOffsets requires at least one line and a terminal entry`);if(a.positions.length<1)throw Error(`${i} lines.positions must hold at least one vertex`);if(o.positions.length<1)throw Error(`${i} polygons.positions must hold at least one vertex`);if(r.mode!==void 0&&r.mode!==`inside`&&r.mode!==`outside`)throw Error(`${i} mode must be 'inside' or 'outside'`);if(u(i,`intersectionCapacity`,r.intersectionCapacity),u(i,`candidateCapacity`,r.candidateCapacity),this.keepInside=r.mode!==`outside`,this.vertexCount=a.positions.length,this.lineCount=a.lineOffsets.length-1,e(i,s.sourceFeatureRows!==void 0,`output.pieces.sourceFeatureRows is required`),d(s.sourceFeatureRows,[`uint32`],`${i} output.pieces.sourceFeatureRows`),d(s.geometry.lineOffsets,[`uint32`],`${i} output.pieces.geometry.lineOffsets`),d(s.geometry.positions,[`float32x2`],`${i} output.pieces.geometry.positions`),this.pieceCapacity=s.sourceFeatureRows.length,f(i,[s.sourcePartRows],[a.positions,a.lineOffsets,a.featureOffsets,a.sourceIds,s.sourceFeatureRows,s.sourceFeatureIds,s.geometry.positions,s.geometry.lineOffsets,s.geometry.featureOffsets,s.vertexSourceEdges,r.output.status?.uncertainCount,...Object.values(s.status)]),s.sourcePartRows&&(d(s.sourcePartRows,[`uint32`],`${i} pieces.sourcePartRows`),u(i,`pieces.sourcePartRows.length`,s.sourcePartRows.length,this.pieceCapacity,this.pieceCapacity)),f(i,[s.geometry.positions,s.geometry.lineOffsets,s.geometry.featureOffsets,s.sourcePartRows,s.sourceFeatureRows,s.sourceFeatureIds,s.vertexSourceEdges,...Object.values(s.status),r.output.status?.uncertainCount],[a.positions,a.lineOffsets,a.featureOffsets,a.sourceIds,o.positions,o.featureOffsets,o.polygonOffsets,o.ringOffsets,o.sourceIds]),s.geometry.featureOffsets&&f(i,[s.geometry.featureOffsets],[s.sourceFeatureRows,s.sourceFeatureIds,s.status.count]),this.vertexCapacity=s.geometry.positions.length,s.sourceFeatureIds&&(d(s.sourceFeatureIds,[`uint32`],`${i} pieces.sourceFeatureIds`),s.sourceFeatureIds.length!==this.pieceCapacity))throw Error(`${i} pieces.sourceFeatureIds length must equal piece capacity`);if(s.geometry.featureOffsets&&(d(s.geometry.featureOffsets,[`uint32`],`${i} pieces.geometry.featureOffsets`),s.geometry.featureOffsets.length!==(a.featureOffsets??a.lineOffsets).length))throw Error(`${i} pieces.geometry.featureOffsets length must equal logical feature count plus one`);if(s.vertexSourceEdges&&(d(s.vertexSourceEdges,[`uint32`],`${i} pieces.vertexSourceEdges`),s.vertexSourceEdges.length!==this.vertexCapacity))throw Error(`${i} pieces.vertexSourceEdges length must equal vertex capacity`);if(this.pieceCapacity<1||s.geometry.lineOffsets.length!==this.pieceCapacity+1)throw Error(`${i} output.pieces lineOffsets needs sourceFeatureRows.length + 1 rows`);if(this.vertexCapacity<1)throw Error(`${i} output.pieces.geometry.positions must be non-empty`);for(let[e,t]of[[`count`,s.status.count],[`vertexCount`,s.status.vertexCount],[`overflow`,s.status.overflow],[`candidateOverflow`,s.status.candidateOverflow],[`requiredCount`,s.status.requiredCount],[`requiredVertexCount`,s.status.requiredVertexCount],[`uncertainCount`,r.output.status?.uncertainCount]])if(t&&(d(t,[`uint32`],`${i} output.${e}`),t.length<1))throw Error(`${i} output.${e} needs one row`)}getCommandNodes(e){let{id:t,props:a,vertexCount:u,lineCount:te,pieceCapacity:d,vertexCapacity:f,keepInside:ce}=this,{lines:p,polygons:m}=a,{pieces:h}=a.output,g=h.sourceFeatureIds??h.sourceFeatureRows;c(t,e,[p.positions,p.lineOffsets,p.featureOffsets,p.sourceIds,h.sourcePartRows,h.sourceFeatureRows,h.geometry.featureOffsets,h.sourceFeatureIds,h.vertexSourceEdges,m.positions,m.featureOffsets,m.polygonOffsets,m.ringOffsets,h.geometry.lineOffsets,h.geometry.positions,h.status.count,h.status.vertexCount,h.status.overflow,h.status.candidateOverflow,h.status.requiredCount,h.status.requiredVertexCount,a.output.status?.uncertainCount]);for(let[n,r]of[[`lines.positions rows`,a.lines.positions],[`polygons.positions rows`,a.polygons.positions]])l(t,n,r.length,re(e.device));l(t,`lines.positions rows + 2 x intersectionCapacity`,a.lines.positions.length+2*a.intersectionCapacity,fe(e.device));let _=[];h.vertexSourceEdges&&_.push(ee(e,{id:`${t}-clear-source-edges`,operation:T,view:h.vertexSourceEdges,type:`u32`,value:`0xffffffffu`}));let v=a.intersectionCapacity,y=v*2,b=u+y,x=(n,r,a)=>i(e,`${t}-${n}`,r,a),S=x(`pair-left`,`uint32`,v),le=x(`pair-right`,`uint32`,v),C=x(`pair-count`,`uint32`,1),w=x(`pair-overflow`,`uint32`,1),k=x(`kinds`,`uint32`,v),A=x(`points`,`float32x2`,v),j=x(`end-points`,`float32x2`,v),M=x(`segment-uncertain`,`uint32`,1);_.push(...ie(e,{id:`${t}-intersection`,left:p,right:m,spatialSort:a.spatialSort,leafCapacity:a.leafCapacity,output:{pairs:{leftRows:S,rightRows:le,status:{count:C,overflow:w}},status:{uncertainCount:M},kinds:k,points:A,endPoints:j}}));let N=`
const VERTEX_COUNT: u32 = ${u}u;
const LINE_COUNT: u32 = ${te}u;
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
${se}
// Largest line whose first vertex is at most vertex.
fn lineOfVertex(vertex: u32) -> u32 {
  var low = 0u;
  var high = LINE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= vertex) { low = middle; } else { high = middle - 1u; }
  }
  return low;
}
// Coordinate of p along the segment direction d, on the dominant axis; ascending along d.
fn keyOf(p: vec2f, d: vec2f) -> f32 {
  if (abs(d.x) >= abs(d.y)) { return p.x * select(-1.0, 1.0, d.x > 0.0); }
  return p.y * select(-1.0, 1.0, d.y > 0.0);
}
fn otherOf(p: vec2f, d: vec2f) -> f32 {
  if (abs(d.x) >= abs(d.y)) { return p.y * select(-1.0, 1.0, d.y >= 0.0); }
  return p.x * select(-1.0, 1.0, d.x >= 0.0);
}`,P=x(`segment-table`,`uint32`,u*4);_.push(s(e,{id:`${t}-segment-ranges`,operation:T,variant:`segment-ranges`,bindings:[{name:`positions`,view:p.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:p.lineOffsets,type:`u32`,access:`read`},{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`pairCount`,view:C,type:`u32`,access:`read`},{name:`segmentTable`,view:P,type:`u32`,access:`read_write`}],invocationCount:u,declarations:`${N}
fn lowerBound(value: u32) -> u32 {
  var low = 0u;
  var high = pairCount[pairCountOffset];
  while (low < high) {
    let middle = (low + high) / 2u;
    if (pairLeft[pairLeftOffset + middle] < value) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}`,body:`let line = lineOfVertex(index);
  let lineStart = lineOffsets[lineOffsetsOffset + line];
  let lineEnd = lineOffsets[lineOffsetsOffset + line + 1u];
  let a = vertexAt(index);
  var valid = index >= lineStart && index + 1u < lineEnd && index + 1u < VERTEX_COUNT;
  var b = a;
  if (valid) { b = vertexAt(index + 1u); }
  valid = valid && isFiniteValue(a.x) && isFiniteValue(a.y) && isFiniteValue(b.x) && isFiniteValue(b.y) &&
    (a.x != b.x || a.y != b.y);
  var first = lowerBound(index);
  var last = lowerBound(index + 1u);
  if (!valid) { last = first; }
  let row = segmentTableOffset + index * 4u;
  segmentTable[row] = first;
  segmentTable[row + 1u] = last;
  segmentTable[row + 2u] = select(0u, 1u, valid);
  segmentTable[row + 3u] = line;`}));let F=x(`event-table`,`uint32`,y*E),I=x(`event-segments`,`uint32`,y),L=x(`event-order-keys`,`uint32`,y),R=x(`event-other-keys`,`uint32`,y),z=x(`event-indices`,`uint32`,y);_.push(s(e,{id:`${t}-events`,operation:T,variant:`events`,bindings:[{name:`positions`,view:p.positions,type:`f32`,access:`read`},{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`pairCount`,view:C,type:`u32`,access:`read`},{name:`kinds`,view:k,type:`u32`,access:`read`},{name:`points`,view:A,type:`f32`,access:`read`},{name:`endPoints`,view:j,type:`f32`,access:`read`},{name:`eventTable`,view:F,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const VERTEX_COUNT: u32 = ${u}u;
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
${N.slice(N.indexOf(`// Coordinate of p`))}`,body:`let pair = index / 2u;
  let which = index % 2u;
  var flags = 0u;
  var point = vec2f(0.0);
  var key = 0.0;
  var other = 0.0;
  var kind = 0u;
  if (pair < pairCount[pairCountOffset]) { kind = kinds[kindsOffset + pair]; }
  if (kind >= 1u && kind <= 4u) {
    let segment = pairLeft[pairLeftOffset + pair];
    let a = vertexAt(segment);
    let b = vertexAt(segment + 1u);
    let direction = b - a;
    if (which == 0u) {
      point = vec2f(points[pointsOffset + pair * 2u], points[pointsOffset + pair * 2u + 1u]);
    } else {
      point = vec2f(endPoints[endPointsOffset + pair * 2u], endPoints[endPointsOffset + pair * 2u + 1u]);
    }
    key = keyOf(point, direction);
    other = otherOf(point, direction);
    let interior = !(point.x == a.x && point.y == a.y) && !(point.x == b.x && point.y == b.y);
    if (interior && (which == 0u || kind == 4u)) { flags = 1u; }
    if (kind == 4u) { flags = flags | 2u; }
  }
  let row = eventTableOffset + index * ${E}u;
  eventTable[row] = flags;
  eventTable[row + 1u] = 0u;
  eventTable[row + 2u] = 0u;
  eventTable[row + 3u] = bitcast<u32>(point.x);
  eventTable[row + 4u] = bitcast<u32>(point.y);
  eventTable[row + 5u] = bitcast<u32>(key);
  eventTable[row + 6u] = bitcast<u32>(other);
  eventTable[row + 7u] = 0u;`}),s(e,{id:`${t}-event-sort-keys`,operation:T,variant:`event-sort-keys`,bindings:[{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`eventTable`,view:F,type:`u32`,access:`read`},{name:`eventSegments`,view:I,type:`u32`,access:`read_write`},{name:`eventOrderKeys`,view:L,type:`u32`,access:`read_write`},{name:`eventOtherKeys`,view:R,type:`u32`,access:`read_write`},{name:`eventIndices`,view:z,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const VERTEX_COUNT: u32 = ${u}u;`,body:`let row = eventTableOffset + index * ${E}u;
  let valid = (eventTable[row] & 1u) != 0u;
  let keyBits = eventTable[row + 5u];
  let otherBits = eventTable[row + 6u];
  eventSegments[eventSegmentsOffset + index] = select(VERTEX_COUNT, pairLeft[pairLeftOffset + index / 2u], valid);
  eventOrderKeys[eventOrderKeysOffset + index] = select(keyBits ^ 0xffffffffu, keyBits ^ 0x80000000u, (keyBits & 0x80000000u) == 0u);
  eventOtherKeys[eventOtherKeysOffset + index] = select(otherBits ^ 0xffffffffu, otherBits ^ 0x80000000u, (otherBits & 0x80000000u) == 0u);
  eventIndices[eventIndicesOffset + index] = index;`}));let B=`
fn eventPointBits(event: u32) -> vec2u {
  let row = eventTableOffset + event * ${E}u;
  return vec2u(eventTable[row + 3u], eventTable[row + 4u]);
}
fn eventPoint(event: u32) -> vec2f { return bitcast<vec2f>(eventPointBits(event)); }
fn eventKey(event: u32) -> f32 { return bitcast<f32>(eventTable[eventTableOffset + event * ${E}u + 5u]); }
`,V=ne(e,{id:`${t}-event-order`,operation:T,indices:z,keys:[{view:I,keyBits:Math.max(1,Math.ceil(Math.log2(u+1)))},{view:L},{view:R}]});_.push(...V.nodes);let H=V.sortedPrimaryKeys,U=V.sortedIndices,W=x(`event-unique-flags`,`uint32`,y),G=x(`event-unique-ranks`,`uint32`,y);_.push(s(e,{id:`${t}-event-unique`,operation:T,variant:`event-unique`,bindings:[{name:`sortedSegments`,view:H,type:`u32`,access:`read`},{name:`sortedEvents`,view:U,type:`u32`,access:`read`},{name:`eventTable`,view:F,type:`u32`,access:`read`},{name:`uniqueFlags`,view:W,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const VERTEX_COUNT: u32 = ${u}u;
${B}`,body:`let segment = sortedSegments[sortedSegmentsOffset + index];
  var unique = 1u;
  if (segment >= VERTEX_COUNT) { unique = 0u; }
  if (unique != 0u && index > 0u && sortedSegments[sortedSegmentsOffset + index - 1u] == segment) {
    let event = sortedEvents[sortedEventsOffset + index];
    let previous = sortedEvents[sortedEventsOffset + index - 1u];
    if (all(eventPointBits(event) == eventPointBits(previous))) { unique = 0u; }
  }
  uniqueFlags[uniqueFlagsOffset + index] = unique;`}),...new o({id:`${t}-event-unique-scan`,input:W,output:G,mode:`exclusive`}).getCommandNodes(e),s(e,{id:`${t}-event-rank`,operation:T,variant:`event-rank`,bindings:[{name:`sortedSegments`,view:H,type:`u32`,access:`read`},{name:`sortedEvents`,view:U,type:`u32`,access:`read`},{name:`uniqueFlags`,view:W,type:`u32`,access:`read`},{name:`uniqueRanks`,view:G,type:`u32`,access:`read`},{name:`eventTable`,view:F,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const EVENT_COUNT: u32 = ${y}u;
fn lowerBoundSegment(value: u32) -> u32 {
  var low = 0u;
  var high = EVENT_COUNT;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedSegments[sortedSegmentsOffset + middle] < value) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}`,body:`if (uniqueFlags[uniqueFlagsOffset + index] == 0u) { return; }
  let event = sortedEvents[sortedEventsOffset + index];
  let segment = sortedSegments[sortedSegmentsOffset + index];
  let first = lowerBoundSegment(segment);
  let rank = uniqueRanks[uniqueRanksOffset + index] - uniqueRanks[uniqueRanksOffset + first];
  eventTable[eventTableOffset + event * ${E}u + 1u] = 1u;
  eventTable[eventTableOffset + event * ${E}u + 2u] = rank;
  // Word 7 of the globally compacted unique-event row names the original event. Segment bases
  // turn local ranks into these O(1) lookups without reusing pair-table ranges.
  let globalRank = uniqueRanks[uniqueRanksOffset + index];
  eventTable[eventTableOffset + globalRank * ${E}u + 7u] = event;`}));let K=x(`sub-counts`,`uint32`,u),pe=x(`segment-unique-bases`,`uint32`,u),me=x(`sub-starts`,`uint32`,u);_.push(s(e,{id:`${t}-sub-counts`,operation:T,variant:`sub-counts`,bindings:[{name:`segmentTable`,view:P,type:`u32`,access:`read`},{name:`sortedSegments`,view:H,type:`u32`,access:`read`},{name:`uniqueFlags`,view:W,type:`u32`,access:`read`},{name:`uniqueRanks`,view:G,type:`u32`,access:`read`},{name:`segmentUniqueBases`,view:pe,type:`u32`,access:`read_write`},{name:`subCounts`,view:K,type:`u32`,access:`read_write`}],invocationCount:u,declarations:`const EVENT_COUNT: u32 = ${y}u;
fn lowerBoundSegment(value: u32) -> u32 {
  var low = 0u;
  var high = EVENT_COUNT;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedSegments[sortedSegmentsOffset + middle] < value) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}
fn uniquePrefix(position: u32) -> u32 {
  if (position < EVENT_COUNT) { return uniqueRanks[uniqueRanksOffset + position]; }
  return uniqueRanks[uniqueRanksOffset + EVENT_COUNT - 1u] + uniqueFlags[uniqueFlagsOffset + EVENT_COUNT - 1u];
}`,body:`let row = segmentTableOffset + index * 4u;
  var count = 0u;
  if (segmentTable[row + 2u] != 0u) {
    let begin = lowerBoundSegment(index);
    let end = lowerBoundSegment(index + 1u);
    segmentUniqueBases[segmentUniqueBasesOffset + index] = uniquePrefix(begin);
    count = 1u + uniquePrefix(end) - uniquePrefix(begin);
  }
  subCounts[subCountsOffset + index] = count;`}),...new o({id:`${t}-sub-scan`,input:K,output:me,mode:`exclusive`}).getCommandNodes(e));let q=x(`sub-table`,`uint32`,b*D),he=x(`sub-midpoints`,`float32x2`,b);_.push(s(e,{id:`${t}-sub-pieces`,operation:T,variant:`sub-pieces`,bindings:[{name:`positions`,view:p.positions,type:`f32`,access:`read`},{name:`segmentTable`,view:P,type:`u32`,access:`read`},{name:`eventTable`,view:F,type:`u32`,access:`read`},{name:`subStarts`,view:me,type:`u32`,access:`read`},{name:`subCounts`,view:K,type:`u32`,access:`read`},{name:`segmentUniqueBases`,view:pe,type:`u32`,access:`read`},{name:`subTable`,view:q,type:`u32`,access:`read_write`},{name:`subMidpoints`,view:he,type:`f32`,access:`read_write`}],invocationCount:b,declarations:`const VERTEX_COUNT: u32 = ${u}u;
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
${N.slice(N.indexOf(`// Coordinate of p`))}
${B}
fn pointOfRank(base: u32, rank: u32) -> vec2f {
  return eventPoint(eventTable[eventTableOffset + (base + rank) * ${E}u + 7u]);
}`,body:`let total = subStarts[subStartsOffset + VERTEX_COUNT - 1u] + subCounts[subCountsOffset + VERTEX_COUNT - 1u];
  let row = subTableOffset + index * ${D}u;
  if (index >= total) {
    subTable[row + 6u] = 0u;
    // Nonfinite points are excluded by containment before candidate generation.
    // Finite sentinels can fall inside a valid extreme-magnitude polygon bbox.
    let padding = bitcast<f32>(0x7f800000u | (index & 0u));
    subMidpoints[subMidpointsOffset + index * 2u] = padding;
    subMidpoints[subMidpointsOffset + index * 2u + 1u] = padding;
    return;
  }
  // Last segment whose first sub-piece is at most index; zero-count segments precede it.
  var low = 0u;
  var high = VERTEX_COUNT - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (subStarts[subStartsOffset + middle] <= index) { low = middle; } else { high = middle - 1u; }
  }
  let segment = low;
  let local = index - subStarts[subStartsOffset + segment];
  let uniqueCount = subCounts[subCountsOffset + segment] - 1u;
  let first = segmentTable[segmentTableOffset + segment * 4u];
  let last = segmentTable[segmentTableOffset + segment * 4u + 1u];
  let uniqueBase = segmentUniqueBases[segmentUniqueBasesOffset + segment];
  let a = vertexAt(segment);
  let b = vertexAt(segment + 1u);
  let direction = b - a;
  var startPoint = a;
  var endPoint = b;
  if (local > 0u) { startPoint = pointOfRank(uniqueBase, local - 1u); }
  if (local < uniqueCount) { endPoint = pointOfRank(uniqueBase, local); }
  let startKey = keyOf(startPoint, direction);
  let endKey = keyOf(endPoint, direction);
  var flags = ${O}u;
  for (var pair = first; pair < last; pair++) {
    let overlapEvent = pair * 2u;
    if ((eventTable[eventTableOffset + overlapEvent * ${E}u] & 2u) != 0u) {
      let spanLow = min(eventKey(overlapEvent), eventKey(overlapEvent + 1u));
      let spanHigh = max(eventKey(overlapEvent), eventKey(overlapEvent + 1u));
      if (startKey >= spanLow && endKey <= spanHigh) { flags = flags | ${ue}u; }
    }
  }
  subTable[row] = bitcast<u32>(startPoint.x);
  subTable[row + 1u] = bitcast<u32>(startPoint.y);
  subTable[row + 2u] = bitcast<u32>(endPoint.x);
  subTable[row + 3u] = bitcast<u32>(endPoint.y);
  subTable[row + 4u] = segmentTable[segmentTableOffset + segment * 4u + 3u];
  subTable[row + 5u] = segment;
  subTable[row + 6u] = flags;
  let midpoint = (startPoint + endPoint) * 0.5;
  subMidpoints[subMidpointsOffset + index * 2u] = midpoint.x;
  subMidpoints[subMidpointsOffset + index * 2u + 1u] = midpoint.y;`}));let ge=x(`sub-features`,`uint32`,b),_e=x(`containment-overflow`,`uint32`,1),ve=x(`containment-uncertain`,`uint32`,1);_.push(...new ae({id:`${t}-containment`,points:{kind:`points`,positions:he},polygons:{kind:`polygons`,positions:m.positions,featureOffsets:m.featureOffsets,polygonOffsets:m.polygonOffsets,ringOffsets:m.ringOffsets},candidateCapacity:a.candidateCapacity,boundaryRule:`closed`,output:{pointFeatureIds:ge,status:{overflow:_e,uncertainCount:ve}}}).getCommandNodes(e));let ye=`
const SUB_PIECE_BOUND: u32 = ${b}u;
fn subFlags(piece: u32) -> u32 { return subTable[subTableOffset + piece * ${D}u + 6u]; }
fn isKept(piece: u32) -> bool { return piece < SUB_PIECE_BOUND && (subFlags(piece) & 6u) == 6u; }
// Whether kept sub-piece piece continues the kept sub-piece before it.
fn continuesPrevious(piece: u32) -> bool {
  if (piece == 0u || !isKept(piece) || !isKept(piece - 1u)) { return false; }
  let row = subTableOffset + piece * ${D}u;
  let previous = row - ${D}u;
  return subTable[row + 4u] == subTable[previous + 4u] && subTable[row] == subTable[previous + 2u] &&
    subTable[row + 1u] == subTable[previous + 3u];
}
fn startsRun(piece: u32) -> bool { return isKept(piece) && !continuesPrevious(piece); }
// Whether the end point is a vertex: not when the run goes on along the same segment.
fn emitsEnd(piece: u32) -> bool {
  if (!isKept(piece)) { return false; }
  let sameSegmentNext = continuesPrevious(piece + 1u) &&
    subTable[subTableOffset + (piece + 1u) * ${D}u + 5u] == subTable[subTableOffset + piece * ${D}u + 5u];
  return !sameSegmentNext;
}`,J=x(`run-flags`,`uint32`,b),Y=x(`run-ranks`,`uint32`,b),X=x(`vertex-counts`,`uint32`,b),Z=x(`vertex-starts`,`uint32`,b);_.push(s(e,{id:`${t}-classify`,operation:T,variant:`classify`,bindings:[{name:`subFeatures`,view:ge,type:`u32`,access:`read`},{name:`subTable`,view:q,type:`u32`,access:`read_write`}],invocationCount:b,declarations:`const NO_FEATURE: u32 = ${oe}u;`,body:`let row = subTableOffset + index * ${D}u;
  let flags = subTable[row + 6u];
  if ((flags & ${O}u) == 0u) { return; }
  let inside = (flags & ${ue}u) != 0u || subFeatures[subFeaturesOffset + index] != NO_FEATURE;
  if (inside == ${ce}) { subTable[row + 6u] = flags | ${de}u; }`}),s(e,{id:`${t}-run-flags`,operation:T,variant:`run-flags`,bindings:[{name:`subTable`,view:q,type:`u32`,access:`read`},{name:`runFlags`,view:J,type:`u32`,access:`read_write`},{name:`vertexCounts`,view:X,type:`u32`,access:`read_write`}],invocationCount:b,declarations:ye,body:`let start = select(0u, 1u, startsRun(index));
  runFlags[runFlagsOffset + index] = start;
  vertexCounts[vertexCountsOffset + index] = select(0u, start + select(0u, 1u, emitsEnd(index)), isKept(index));`}),...new o({id:`${t}-run-scan`,input:J,output:Y,mode:`exclusive`}).getCommandNodes(e),...new o({id:`${t}-vertex-scan`,input:X,output:Z,mode:`exclusive`}).getCommandNodes(e));let Q=x(`run-table`,`uint32`,b*2),be=r(e,{id:`${t}-capacity-prefix`,operation:T,length:Math.min(d,b),bindings:[{name:`runFlags`,view:J,type:`u32`,access:`read`},{name:`runRanks`,view:Y,type:`u32`,access:`read`},{name:`vertexCounts`,view:X,type:`u32`,access:`read`},{name:`vertexStarts`,view:Z,type:`u32`,access:`read`},{name:`runTable`,view:Q,type:`u32`,access:`read`}],body:`let total=runRanks[runRanksOffset+${b-1}u]+runFlags[runFlagsOffset+${b-1}u];
if(index>=total) {return;}
var end=vertexStarts[vertexStartsOffset+${b-1}u]+vertexCounts[vertexCountsOffset+${b-1}u];
if(index+1u<total) {end=runTable[runTableOffset+(index+1u)*2u];}
if(end>${f}u) {return;}
if(index+1u<min(total,${d}u)) {
 var nextEnd=vertexStarts[vertexStartsOffset+${b-1}u]+vertexCounts[vertexCountsOffset+${b-1}u];
 if(index+2u<total) {nextEnd=runTable[runTableOffset+(index+2u)*2u];}
 if(nextEnd<=${f}u) {return;}
}`}),xe=x(`flag-state`,`uint32`,3),$=x(`state`,`uint32`,8);_.push(s(e,{id:`${t}-run-table`,operation:T,variant:`run-table`,bindings:[{name:`subTable`,view:q,type:`u32`,access:`read`},{name:`runFlags`,view:J,type:`u32`,access:`read`},{name:`runRanks`,view:Y,type:`u32`,access:`read`},{name:`vertexStarts`,view:Z,type:`u32`,access:`read`},{name:`runTable`,view:Q,type:`u32`,access:`read_write`}],invocationCount:b,body:`if (runFlags[runFlagsOffset + index] == 0u) { return; }
  let rank = runRanks[runRanksOffset + index];
  runTable[runTableOffset + rank * 2u] = vertexStarts[vertexStartsOffset + index];
  runTable[runTableOffset + rank * 2u + 1u] = subTable[subTableOffset + index * ${D}u + 4u];`}),s(e,{id:`${t}-flags`,operation:T,variant:`flags`,bindings:[{name:`pairOverflow`,view:w,type:`u32`,access:`read`},{name:`containmentOverflow`,view:_e,type:`u32`,access:`read`},{name:`segmentUncertain`,view:M,type:`u32`,access:`read`},{name:`containmentUncertain`,view:ve,type:`u32`,access:`read`},{name:`flagState`,view:xe,type:`u32`,access:`read_write`}],invocationCount:1,body:`flagState[flagStateOffset] = select(0u, 1u, pairOverflow[pairOverflowOffset] != 0u || containmentOverflow[containmentOverflowOffset] != 0u || segmentUncertain[segmentUncertainOffset] != 0u || containmentUncertain[containmentUncertainOffset] != 0u);
  flagState[flagStateOffset + 1u] = segmentUncertain[segmentUncertainOffset] + containmentUncertain[containmentUncertainOffset];
  flagState[flagStateOffset + 2u] = select(0u, 1u, pairOverflow[pairOverflowOffset] != 0u);`}),...be.nodes,s(e,{id:`${t}-finalize`,operation:T,variant:`finalize`,bindings:[{name:`fitting`,view:be.count,type:`u32`,access:`read`},{name:`runFlags`,view:J,type:`u32`,access:`read`},{name:`runRanks`,view:Y,type:`u32`,access:`read`},{name:`vertexCounts`,view:X,type:`u32`,access:`read`},{name:`vertexStarts`,view:Z,type:`u32`,access:`read`},{name:`runTable`,view:Q,type:`u32`,access:`read`},{name:`flagState`,view:xe,type:`u32`,access:`read`},{name:`state`,view:$,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LAST: u32 = ${b-1}u;
const PIECE_CAPACITY: u32 = ${d}u;
const VERTEX_CAPACITY: u32 = ${f}u;`,body:`let totalRuns = runRanks[runRanksOffset + LAST] + runFlags[runFlagsOffset + LAST];
  let totalVertices = vertexStarts[vertexStartsOffset + LAST] + vertexCounts[vertexCountsOffset + LAST];
  let low = fitting[fittingOffset];
  var written = totalVertices;
  if (low < totalRuns) { written = runTable[runTableOffset + low * 2u]; }
  state[stateOffset] = low;
  state[stateOffset + 1u] = written;
  state[stateOffset + 2u] = totalRuns;
  state[stateOffset + 3u] = totalVertices;
  state[stateOffset + 4u] = select(0u, 1u, low < totalRuns || flagState[flagStateOffset] != 0u);
  state[stateOffset + 5u] = flagState[flagStateOffset + 1u];
  state[stateOffset + 6u] = flagState[flagStateOffset + 2u];`}),s(e,{id:`${t}-write-pieces`,operation:T,variant:`write-pieces`,bindings:[{name:`state`,view:$,type:`u32`,access:`read`},{name:`runTable`,view:Q,type:`u32`,access:`read`},{name:`lineIds`,view:g,type:`u32`,access:`read_write`},{name:`offsets`,view:h.geometry.lineOffsets,type:`u32`,access:`read_write`}],invocationCount:d+1,declarations:`const PIECE_CAPACITY: u32 = ${d}u;`,body:`if (index < state[stateOffset]) {
    lineIds[lineIdsOffset + index] = runTable[runTableOffset + index * 2u + 1u];
    offsets[offsetsOffset + index] = runTable[runTableOffset + index * 2u];
  } else {
    if (index < PIECE_CAPACITY) { lineIds[lineIdsOffset + index] = 0xffffffffu; }
    offsets[offsetsOffset + index] = state[stateOffset + 1u];
  }`}),s(e,{id:`${t}-write-vertices`,operation:T,variant:`write-vertices`,bindings:[{name:`state`,view:$,type:`u32`,access:`read`},{name:`subTable`,view:q,type:`u32`,access:`read`},{name:`runFlags`,view:J,type:`u32`,access:`read`},{name:`runRanks`,view:Y,type:`u32`,access:`read`},{name:`vertexStarts`,view:Z,type:`u32`,access:`read`},{name:`outPositions`,view:h.geometry.positions,type:`f32`,access:`read_write`},...h.vertexSourceEdges?[{name:`sourceEdges`,view:h.vertexSourceEdges,type:`u32`,access:`read_write`}]:[]],invocationCount:b,declarations:ye,body:`if (!isKept(index)) { return; }
  let start = runFlags[runFlagsOffset + index];
  // Rank of the run this sub-piece belongs to: ranks count run starts before the piece.
  let rank = runRanks[runRanksOffset + index] + start - 1u;
  if (rank >= state[stateOffset]) { return; }
  var slot = vertexStarts[vertexStartsOffset + index];
  let row = subTableOffset + index * ${D}u;
  if (start == 1u) {
    outPositions[outPositionsOffset + slot * 2u] = bitcast<f32>(subTable[row]);
    outPositions[outPositionsOffset + slot * 2u + 1u] = bitcast<f32>(subTable[row + 1u]);
    ${h.vertexSourceEdges?`sourceEdges[sourceEdgesOffset + slot] = subTable[row + 5u];`:``}
    slot = slot + 1u;
  }
  if (emitsEnd(index)) {
    outPositions[outPositionsOffset + slot * 2u] = bitcast<f32>(subTable[row + 2u]);
    outPositions[outPositionsOffset + slot * 2u + 1u] = bitcast<f32>(subTable[row + 3u]);
    ${h.vertexSourceEdges?`var sourceEdge=subTable[row+5u]; if(continuesPrevious(index+1u)){sourceEdge=subTable[row+${D}u+5u];} sourceEdges[sourceEdgesOffset+slot]=sourceEdge;`:``}
  }`}));let Se=[{name:`state`,view:$,type:`u32`,access:`read`}],Ce=[[`count`,h.status.count,0],[`vertexCount`,h.status.vertexCount,1],[`requiredCount`,h.status.requiredCount,2],[`requiredVertexCount`,h.status.requiredVertexCount,3],[`overflow`,h.status.overflow,4],[`uncertainCount`,a.output.status?.uncertainCount,5],[`candidateOverflow`,h.status.candidateOverflow,6]];for(let[e,t]of Ce)t&&Se.push({name:e,view:t,type:`u32`,access:`read_write`});return _.push(s(e,{id:`${t}-scalars`,operation:T,variant:`scalars`,bindings:Se,invocationCount:1,body:Ce.filter(([,e])=>e).map(([e,,t])=>`${e}[${e}Offset] = state[stateOffset + ${t}u];`).join(`
  `)})),h.geometry.featureOffsets&&_.push(s(e,{id:`${t}-feature-offsets`,operation:T,invocationCount:h.geometry.featureOffsets.length,bindings:[{name:`parts`,view:g,type:`u32`,access:`read`},{name:`count`,view:h.status.count,type:`u32`,access:`read`},...p.featureOffsets?[{name:`features`,view:p.featureOffsets,type:`u32`,access:`read`}]:[],{name:`output`,view:h.geometry.featureOffsets,type:`u32`,access:`read_write`}],body:`let part=${p.featureOffsets?`features[featuresOffset+index]`:`index`};var low=0u;var high=count[countOffset];while(low<high){let middle=(low+high)/2u;if(parts[partsOffset+middle]<part){low=middle+1u;}else{high=middle;}}output[outputOffset+index]=low;`})),_.push(...n(e,{id:t,geometry:p,sourceFeatureIds:h.sourceFeatureIds,sourcePartRows:h.sourcePartRows,sourceFeatureRows:h.sourceFeatureRows,count:h.status.count})),_}},M=m({parameters:w,caption:`Lines clipped by polygons: the pieces kept inside or outside are colored.`,createInputs:({random:e,world:t})=>({world:t,drag:[0,0],lines:g(e,t,8,14),getBlobs:(e,n)=>b(C(31),t,{rows:2,columns:3,vertexCount:14,irregularity:.3,fill:.95,shiftX:e,shiftY:n})}),build(e,t,n){let r=t.getBlobs(n.shift,n.shift*.5),i=le(e,`polygons`,r),a=e.upload(`positions`,`float32x2`,t.lines.positions),o=e.upload(`line-offsets`,`uint32`,t.lines.lineOffsets),s=v(e,`clipped`,256,2048);e.graph.add(new j({lines:{kind:`lines`,positions:a.view,lineOffsets:o.view},polygons:x(i),mode:n.mode===0?`inside`:`outside`,intersectionCapacity:2048,candidateCapacity:4096,output:{pieces:s.pieces}}));let ee=y(e,`clipped`,s.positions,s.offsets,{lineCount:s.count}),c=e.upload(`original`,`float32x4`,_(t.lines.positions,t.lines.lineOffsets,!1)),l=e.allocate(`outline`,`float32x4`,S(r).length/4);return{outputs:{original:c,outline:l,...ee},update:e=>{let n=t.getBlobs(e.shift+t.drag[0],e.shift*.5+t.drag[1]);i.positions.write(n.positions),l.write(S(n))}}},rebuildOn:[`mode`],interaction:{kind:`drag`,hint:`drag the polygons`,rest:[.5,.5],resolve(e,{inputs:t,values:n}){let r=[t.world.width/2,t.world.height/2];return t.drag=[h((e.x-r[0])/(t.world.width/3),-.7,.7),h((e.y-r[1])/(t.world.height/2),-.7,.7)],{rerun:!0,glyphs:[{shape:`arrow`,from:r,to:[e.x,e.y]},{shape:`crosshair`,at:[e.x,e.y]}],readout:`keep ${n.mode===0?`inside`:`outside`} · shift ${(n.shift+t.drag[0]).toFixed(2)}, ${(n.shift*.5+t.drag[1]).toFixed(2)} cells`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.original,radius:2},{layer:`lines`,context:!0,segments:e.outline,color:[.5,.6,.8,.7],radius:1.4},{layer:`segments`,nodes:e.points,edges:e.edges,values:e.lineIds,radius:6}]});export{M as default};