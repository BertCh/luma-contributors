import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,n}from"./line-feature-provenance-KIOyDmdZ.js";import{t as r}from"./capacity-prefix-nodes-B2s0hLJZ.js";import{d as i,n as a,v as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{u as l}from"./wgsl-common-BKrfDSni.js";import{D as u,O as d,_ as f,f as p,j as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ee}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as te}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as ne}from"./segment-pair-nodes-D3tYf2Xw.js";import{b as g}from"./spatial-context-DmS4L1rK.js";var _=`GPULineSplit`,re=2147483648,v=8;function ie(e){return p(e,32)}var y=4;function ae(e){return Math.max(1,Math.ceil(Math.log2(e+1)))}var b=class{id;props;spatialContext;vertexCount;lineCount;pieceCapacity;vertexCapacity;constructor(n){let r=a(n,[`id`,`spatialContext`,`lines`,`intersectionCapacity`,`output`,`spatialSort`,`leafCapacity`]);this.id=r.id??`line-split`;let i=a(r.output,[`pieces`,`status`]),s=a(i.pieces,[`geometry`,`sourceFeatureIds`,`sourcePartRows`,`sourceFeatureRows`,`vertexSourceEdges`,`status`]),c=Object.freeze({...r,lines:t(this.id,r.lines),output:Object.freeze({pieces:Object.freeze({...s,geometry:a(s.geometry,[`kind`,`positions`,`lineOffsets`,`featureOffsets`,`sourceIds`]),status:a(s.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`unresolvedCount`,`vertexCount`,`requiredVertexCount`,`uncertainCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`ringCount`,`requiredRingCount`])}),status:i.status&&a(i.status,[`uncertainCount`])})});this.props=c,e(this.id,c.leafCapacity===void 0||c.leafCapacity>=c.lines.positions.length||!!c.output.pieces.status.candidateOverflow,`leafCapacity ${String(c.leafCapacity)} below the right segment slot count ${c.lines.positions.length} requires output.pieces.status.candidateOverflow`),e(this.id,c.output.pieces.geometry.sourceIds===void 0,`output.pieces.geometry.sourceIds is not a split output; use output.pieces.sourceFeatureIds for caller identities`);for(let t of[`complete`,`unresolvedCount`,`uncertainCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`ringCount`,`requiredRingCount`])e(this.id,c.output.pieces.status[t]===void 0,`output.pieces.status.${t} is not a split diagnostic; use output.status.uncertainCount and output.pieces.status.overflow`);this.spatialContext=g(this.id,c.spatialContext);let{id:l}=this,{lines:u}=c,{pieces:d}=c.output;if(u.kind!==`lines`)throw Error(`${l} lines must be linestring geometry`);if(m(u.positions,[`float32x2`],`${l} lines.positions`),o(u.lineOffsets,`${l} lines.lineOffsets`),u.lineOffsets.length<2)throw Error(`${l} lines.lineOffsets requires at least one line and a terminal entry`);if(u.positions.length<1)throw Error(`${l} lines.positions must hold at least one vertex`);if(f(l,`intersectionCapacity`,c.intersectionCapacity),d.geometry.kind!==`lines`)throw Error(`${l} pieces.geometry must be linestring geometry`);if(this.vertexCount=u.positions.length,this.lineCount=u.lineOffsets.length-1,e(l,d.sourceFeatureRows!==void 0,`pieces.sourceFeatureRows is required`),o(d.sourceFeatureRows,`${l} pieces.sourceFeatureRows`),o(d.geometry.lineOffsets,`${l} pieces.geometry.lineOffsets`),m(d.geometry.positions,[`float32x2`],`${l} pieces.geometry.positions`),this.pieceCapacity=d.sourceFeatureRows.length,h(l,[d.sourcePartRows],[u.positions,u.lineOffsets,u.featureOffsets,u.sourceIds,d.sourceFeatureRows,d.sourceFeatureIds,d.geometry.positions,d.geometry.lineOffsets,d.geometry.featureOffsets,d.vertexSourceEdges,c.output.status?.uncertainCount,...Object.values(d.status)]),d.sourcePartRows&&(m(d.sourcePartRows,[`uint32`],`${l} pieces.sourcePartRows`),f(l,`pieces.sourcePartRows.length`,d.sourcePartRows.length,this.pieceCapacity,this.pieceCapacity)),h(l,[d.geometry.positions,d.geometry.lineOffsets,d.geometry.featureOffsets,d.sourceFeatureRows,d.sourceFeatureIds,d.vertexSourceEdges,...Object.values(d.status),c.output.status?.uncertainCount],[u.positions,u.lineOffsets,u.featureOffsets,u.sourceIds]),d.geometry.featureOffsets&&h(l,[d.geometry.featureOffsets],[d.sourceFeatureRows,d.sourceFeatureIds,d.status.count]),d.sourceFeatureIds&&(m(d.sourceFeatureIds,[`uint32`],`${l} pieces.sourceFeatureIds`),d.sourceFeatureIds.length!==this.pieceCapacity))throw Error(`${l} pieces.sourceFeatureIds length must equal piece capacity`);if(d.geometry.featureOffsets&&(m(d.geometry.featureOffsets,[`uint32`],`${l} pieces.geometry.featureOffsets`),d.geometry.featureOffsets.length!==(u.featureOffsets??u.lineOffsets).length))throw Error(`${l} pieces.geometry.featureOffsets length must equal input logical feature count plus one`);if(this.vertexCapacity=d.geometry.positions.length,this.pieceCapacity<1||d.geometry.lineOffsets.length!==this.pieceCapacity+1)throw Error(`${l} pieces.geometry.lineOffsets length must be pieces.sourceFeatureRows.length + 1`);if(this.vertexCapacity<1)throw Error(`${l} pieces.geometry.positions must be non-empty`);if(d.vertexSourceEdges&&(o(d.vertexSourceEdges,`${l} pieces.vertexSourceEdges`),d.vertexSourceEdges.length!==this.vertexCapacity))throw Error(`${l} pieces.vertexSourceEdges length must equal pieces.geometry.positions length`);for(let[e,t]of[[`count`,d.status.count],[`vertexCount`,d.status.vertexCount],[`overflow`,d.status.overflow],[`candidateOverflow`,d.status.candidateOverflow],[`requiredCount`,d.status.requiredCount],[`requiredVertexCount`,d.status.requiredVertexCount],[`status.uncertainCount`,c.output.status?.uncertainCount]])if(t&&(o(t,`${l} ${e}`),t.length<1))throw Error(`${l} ${e} must contain one uint32 row`)}getCommandNodes(e){let{id:t,props:a,vertexCount:o,lineCount:f,pieceCapacity:p,vertexCapacity:m}=this,{lines:h}=a,{pieces:g}=a.output,b=g.sourceFeatureIds??g.sourceFeatureRows;u(t,e,[h.positions,h.lineOffsets,h.featureOffsets,h.sourceIds,g.sourcePartRows,g.sourceFeatureRows,g.sourceFeatureIds,g.geometry.featureOffsets,g.geometry.lineOffsets,g.geometry.positions,g.status.count,g.status.vertexCount,g.status.overflow,g.status.candidateOverflow,g.status.requiredCount,g.status.requiredVertexCount,g.vertexSourceEdges,a.output.status?.uncertainCount]),d(t,`lines.positions rows`,h.positions.length,te(e.device)),d(t,`lines + 4 x intersectionCapacity`,f+4*a.intersectionCapacity,ie(e.device));let x=[],S=a.intersectionCapacity,C=S*4,w=f+C,T=(n,r,a)=>i(e,`${t}-${n}`,r,a),E=T(`pair-left`,`uint32`,S),D=T(`pair-right`,`uint32`,S),O=T(`pair-count`,`uint32`,1),k=T(`pair-overflow`,`uint32`,1),A=a.output.status?.uncertainCount??T(`uncertain-count`,`uint32`,1),j=T(`non-finite-flag`,`uint32`,1);x.push(c(e,{id:`${t}-clear-non-finite`,operation:_,variant:`clear-non-finite`,bindings:[{name:`flag`,view:j,type:`u32`,access:`read_write`}],invocationCount:1,body:`flag[flagOffset] = 0u;`}),c(e,{id:`${t}-flag-non-finite`,operation:_,variant:`flag-non-finite`,bindings:[{name:`positions`,view:h.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:h.lineOffsets,type:`u32`,access:`read`},{name:`flag`,view:j,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:`const VERTEX_COUNT: u32 = ${o}u;
const LINE_COUNT: u32 = ${f}u;
${l}`,body:`let firstRow = lineOffsets[lineOffsetsOffset];
  let endRow = min(lineOffsets[lineOffsetsOffset + LINE_COUNT], VERTEX_COUNT);
  if (index < firstRow || index >= endRow) { return; }
  if (!isFiniteBits(positions[positionsOffset + index * 2u]) || !isFiniteBits(positions[positionsOffset + index * 2u + 1u])) {
    atomicOr(&flag[flagOffset], 1u);
  }`}));let M=T(`kinds`,`uint32`,S),N=T(`points`,`float32x2`,S),oe=T(`end-points`,`float32x2`,S);x.push(...ne(e,{id:`${t}-intersection`,left:h,spatialSort:a.spatialSort,leafCapacity:a.leafCapacity,output:{pairs:{leftRows:E,rightRows:D,status:{count:O,overflow:k}},status:{uncertainCount:A},kinds:M,points:N,endPoints:oe}}));let P=T(`event-segments`,`uint32`,C),F=T(`event-points`,`float32x2`,C),se=T(`event-indices`,`uint32`,C),ce=T(`event-slots`,`uint32`,C),I=T(`event-phases`,`uint32`,C),L=T(`event-order-keys`,`uint32`,C),R=T(`event-table`,`uint32`,C*2);x.push(c(e,{id:`${t}-event-segments`,operation:_,variant:`event-segments`,bindings:[{name:`pairLeft`,view:E,type:`u32`,access:`read`},{name:`pairRight`,view:D,type:`u32`,access:`read`},{name:`kinds`,view:M,type:`u32`,access:`read`},{name:`pairCount`,view:O,type:`u32`,access:`read`},{name:`eventSegments`,view:P,type:`u32`,access:`read_write`}],invocationCount:C,body:`let pair = index / 4u;
  let which = index % 4u;
  let kind = kinds[kindsOffset + pair];
  // Kinds 1 to 4 intersect at a point or span; 5 (uncertain) and 0 produce no split.
  var valid = pair < pairCount[pairCountOffset] && kind >= 1u && kind <= 4u;
  if (which >= 2u && kind != 4u) { valid = false; }
  var segment = pairLeft[pairLeftOffset + pair];
  if ((which & 1u) == 1u) { segment = pairRight[pairRightOffset + pair]; }
  eventSegments[eventSegmentsOffset + index] = select(0xffffffffu, segment, valid);`}),c(e,{id:`${t}-event-points`,operation:_,variant:`event-points`,bindings:[{name:`eventSegments`,view:P,type:`u32`,access:`read`},{name:`points`,view:N,type:`f32`,access:`read`},{name:`endPoints`,view:oe,type:`f32`,access:`read`},{name:`eventPoints`,view:F,type:`f32`,access:`read_write`},{name:`eventIndices`,view:se,type:`u32`,access:`read_write`}],invocationCount:C,body:`let pair = index / 4u;
  var point = vec2f(points[pointsOffset + pair * 2u], points[pointsOffset + pair * 2u + 1u]);
  if (index % 4u >= 2u) {
    point = vec2f(endPoints[endPointsOffset + pair * 2u], endPoints[endPointsOffset + pair * 2u + 1u]);
  }
  eventPoints[eventPointsOffset + index * 2u] = point.x;
  eventPoints[eventPointsOffset + index * 2u + 1u] = point.y;
  eventIndices[eventIndicesOffset + index] = index;`}));let le=`
const VERTEX_COUNT: u32 = ${o}u;
const LINE_COUNT: u32 = ${f}u;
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
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}`;x.push(c(e,{id:`${t}-event-slots`,operation:_,variant:`event-slots`,bindings:[{name:`eventSegments`,view:P,type:`u32`,access:`read`},{name:`eventPoints`,view:F,type:`f32`,access:`read`},{name:`positions`,view:h.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:h.lineOffsets,type:`u32`,access:`read`},{name:`eventSlots`,view:ce,type:`u32`,access:`read_write`},{name:`eventPhases`,view:I,type:`u32`,access:`read_write`},{name:`eventOrderKeys`,view:L,type:`u32`,access:`read_write`},{name:`eventTable`,view:R,type:`u32`,access:`read_write`}],invocationCount:C,declarations:le,body:`let segment = eventSegments[eventSegmentsOffset + index];
  var slot = VERTEX_COUNT;
  var phase = 0u;
  var key = 0.0;
  if (segment != 0xffffffffu) {
    let line = lineOfVertex(segment);
    let lineStart = lineOffsets[lineOffsetsOffset + line];
    let lineEnd = lineOffsets[lineOffsetsOffset + line + 1u];
    let a = vertexAt(segment);
    let b = vertexAt(segment + 1u);
    let p = vec2f(eventPoints[eventPointsOffset + index * 2u], eventPoints[eventPointsOffset + index * 2u + 1u]);
    if (p.x == a.x && p.y == a.y) {
      if (segment > lineStart) { slot = segment; }
    } else if (p.x == b.x && p.y == b.y) {
      if (segment + 1u < lineEnd - 1u) { slot = segment + 1u; }
    } else {
      slot = segment;
      phase = 1u;
      let d = b - a;
      if (abs(d.x) >= abs(d.y)) { key = p.x * select(-1.0, 1.0, d.x > 0.0); }
      else { key = p.y * select(-1.0, 1.0, d.y > 0.0); }
    }
  }
  eventSlots[eventSlotsOffset + index] = slot;
  eventPhases[eventPhasesOffset + index] = phase;
  let keyBits = bitcast<u32>(key);
  eventOrderKeys[eventOrderKeysOffset + index] = select(keyBits ^ 0xffffffffu, keyBits ^ 0x80000000u, (keyBits & 0x80000000u) == 0u);
  eventTable[eventTableOffset + index * 2u] = phase;
  eventTable[eventTableOffset + index * 2u + 1u] = bitcast<u32>(key);`}));let z=ee(e,{id:`${t}-event-order`,operation:_,indices:se,keys:[{view:ce,keyBits:ae(o)},{view:I,keyBits:1},{view:L}]});x.push(...z.nodes);let B=z.sortedPrimaryKeys,V=z.sortedIndices,H=`
const VERTEX_COUNT: u32 = ${o}u;
fn eventPhase(event: u32) -> u32 { return eventTable[eventTableOffset + event * 2u]; }
fn eventKey(event: u32) -> f32 { return bitcast<f32>(eventTable[eventTableOffset + event * 2u + 1u]); }
fn eventSame(first: u32, second: u32) -> bool {
  return eventPhase(first) == eventPhase(second) && eventKey(first) == eventKey(second);
}`,U=T(`unique-flags`,`uint32`,C),W=T(`unique-ranks`,`uint32`,C),G=T(`split-table`,`uint32`,C*y);x.push(c(e,{id:`${t}-unique-flags`,operation:_,variant:`unique-flags`,bindings:[{name:`sortedSlots`,view:B,type:`u32`,access:`read`},{name:`sortedEvents`,view:V,type:`u32`,access:`read`},{name:`eventTable`,view:R,type:`u32`,access:`read`},{name:`uniqueFlags`,view:U,type:`u32`,access:`read_write`}],invocationCount:C,declarations:H,body:`let slot = sortedSlots[sortedSlotsOffset + index];
  var flag = 0u;
  if (slot < VERTEX_COUNT) {
    if (index == 0u || sortedSlots[sortedSlotsOffset + index - 1u] != slot) { flag = 1u; }
    else if (!eventSame(sortedEvents[sortedEventsOffset + index], sortedEvents[sortedEventsOffset + index - 1u])) { flag = 1u; }
  }
  uniqueFlags[uniqueFlagsOffset + index] = flag;`}),...new s({id:`${t}-unique-scan`,input:U,output:W,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${t}-compact-splits`,operation:_,variant:`compact-splits`,bindings:[{name:`sortedSlots`,view:B,type:`u32`,access:`read`},{name:`sortedEvents`,view:V,type:`u32`,access:`read`},{name:`eventTable`,view:R,type:`u32`,access:`read`},{name:`eventPoints`,view:F,type:`u32`,access:`read`},{name:`uniqueFlags`,view:U,type:`u32`,access:`read`},{name:`uniqueRanks`,view:W,type:`u32`,access:`read`},{name:`splitTable`,view:G,type:`u32`,access:`read_write`}],invocationCount:C,declarations:H,body:`if (uniqueFlags[uniqueFlagsOffset + index] == 0u) { return; }
  let rank = uniqueRanks[uniqueRanksOffset + index];
  let event = sortedEvents[sortedEventsOffset + index];
  let row = splitTableOffset + rank * ${y}u;
  splitTable[row] = sortedSlots[sortedSlotsOffset + index];
  splitTable[row + 1u] = eventPhase(event);
  splitTable[row + 2u] = eventPoints[eventPointsOffset + event * 2u];
  splitTable[row + 3u] = eventPoints[eventPointsOffset + event * 2u + 1u];`}));let ue=T(`split-bases`,`uint32`,f),K=T(`piece-counts`,`uint32`,f),q=T(`piece-starts`,`uint32`,f);x.push(c(e,{id:`${t}-line-splits`,operation:_,variant:`line-splits`,bindings:[{name:`lineOffsets`,view:h.lineOffsets,type:`u32`,access:`read`},{name:`sortedSlots`,view:B,type:`u32`,access:`read`},{name:`uniqueFlags`,view:U,type:`u32`,access:`read`},{name:`uniqueRanks`,view:W,type:`u32`,access:`read`},{name:`splitBases`,view:ue,type:`u32`,access:`read_write`},{name:`pieceCounts`,view:K,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`const EVENT_COUNT: u32 = ${C}u;
fn lowerBound(value: u32) -> u32 {
  var low = 0u;
  var high = EVENT_COUNT;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedSlots[sortedSlotsOffset + middle] < value) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}
fn uniqueBefore(position: u32) -> u32 {
  if (position < EVENT_COUNT) { return uniqueRanks[uniqueRanksOffset + position]; }
  return uniqueRanks[uniqueRanksOffset + EVENT_COUNT - 1u] + uniqueFlags[uniqueFlagsOffset + EVENT_COUNT - 1u];
}`,body:`let lineStart = lineOffsets[lineOffsetsOffset + index];
  let lineEnd = lineOffsets[lineOffsetsOffset + index + 1u];
  let first = uniqueBefore(lowerBound(lineStart));
  let last = uniqueBefore(lowerBound(lineEnd));
  splitBases[splitBasesOffset + index] = first;
  pieceCounts[pieceCountsOffset + index] = select(0u, last - first + 1u, lineEnd >= lineStart + 2u);`}),...new s({id:`${t}-piece-scan`,input:K,output:q,mode:`exclusive`}).getCommandNodes(e));let J=T(`piece-table`,`uint32`,w*v),Y=T(`piece-vertex-counts`,`uint32`,w),X=T(`piece-vertex-starts`,`uint32`,w);x.push(c(e,{id:`${t}-pieces`,operation:_,variant:`pieces`,bindings:[{name:`lineOffsets`,view:h.lineOffsets,type:`u32`,access:`read`},{name:`pieceStarts`,view:q,type:`u32`,access:`read`},{name:`pieceCounts`,view:K,type:`u32`,access:`read`},{name:`splitBases`,view:ue,type:`u32`,access:`read`},{name:`splitTable`,view:G,type:`u32`,access:`read`},{name:`pieceTable`,view:J,type:`u32`,access:`read_write`},{name:`pieceVertexCounts`,view:Y,type:`u32`,access:`read_write`}],invocationCount:w,declarations:`const LINE_COUNT: u32 = ${f}u;`,body:`let total = pieceStarts[pieceStartsOffset + LINE_COUNT - 1u] + pieceCounts[pieceCountsOffset + LINE_COUNT - 1u];
  if (index >= total) { pieceVertexCounts[pieceVertexCountsOffset + index] = 0u; return; }
  // Last line whose first piece is at most index.
  var low = 0u;
  var high = LINE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (pieceStarts[pieceStartsOffset + middle] <= index) { low = middle; } else { high = middle - 1u; }
  }
  let line = low;
  let k = index - pieceStarts[pieceStartsOffset + line];
  let lastPiece = pieceCounts[pieceCountsOffset + line] - 1u;
  let base = splitBases[splitBasesOffset + line];
  var firstVertex = lineOffsets[lineOffsetsOffset + line];
  var lastVertex = lineOffsets[lineOffsetsOffset + line + 1u] - 1u;
  var prefix = 0u;
  var suffix = 0u;
  var prefixPoint = vec2u(0u);
  var suffixPoint = vec2u(0u);
  if (k > 0u) {
    let row = splitTableOffset + (base + k - 1u) * ${y}u;
    let slot = splitTable[row];
    let phase = splitTable[row + 1u];
    firstVertex = slot + phase;
    prefix = phase;
    prefixPoint = vec2u(splitTable[row + 2u], splitTable[row + 3u]);
  }
  if (k < lastPiece) {
    let row = splitTableOffset + (base + k) * ${y}u;
    lastVertex = splitTable[row];
    suffix = splitTable[row + 1u];
    suffixPoint = vec2u(splitTable[row + 2u], splitTable[row + 3u]);
  }
  let row = pieceTableOffset + index * ${v}u;
  pieceTable[row] = line;
  pieceTable[row + 1u] = firstVertex;
  pieceTable[row + 2u] = lastVertex;
  pieceTable[row + 3u] = prefix | (suffix << 1u);
  pieceTable[row + 4u] = prefixPoint.x;
  pieceTable[row + 5u] = prefixPoint.y;
  pieceTable[row + 6u] = suffixPoint.x;
  pieceTable[row + 7u] = suffixPoint.y;
  pieceVertexCounts[pieceVertexCountsOffset + index] = lastVertex - firstVertex + 1u + prefix + suffix;`}),...new s({id:`${t}-vertex-scan`,input:Y,output:X,mode:`exclusive`}).getCommandNodes(e));let{vertexSourceEdges:Z}=g,Q=Z?T(`self-contacts`,`uint32`,o):null;Q&&x.push(c(e,{id:`${t}-self-contacts-clear`,operation:_,variant:`self-contacts-clear`,bindings:[{name:`selfContacts`,view:Q,type:`u32`,access:`read_write`}],invocationCount:o,body:`selfContacts[selfContactsOffset + index] = 0u;`}),c(e,{id:`${t}-self-contacts`,operation:_,variant:`self-contacts`,bindings:[{name:`pairLeft`,view:E,type:`u32`,access:`read`},{name:`pairRight`,view:D,type:`u32`,access:`read`},{name:`pairCount`,view:O,type:`u32`,access:`read`},{name:`lineOffsets`,view:h.lineOffsets,type:`u32`,access:`read`},{name:`selfContacts`,view:Q,type:`atomic<u32>`,access:`read_write`}],invocationCount:S,declarations:`const LINE_COUNT: u32 = ${f}u;
// Largest line whose first vertex is at most vertex.
fn lineOfVertex(vertex: u32) -> u32 {
  var low = 0u;
  var high = LINE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= vertex) { low = middle; } else { high = middle - 1u; }
  }
  return low;
}`,body:`if (index >= pairCount[pairCountOffset]) { return; }
  let left = pairLeft[pairLeftOffset + index];
  let right = pairRight[pairRightOffset + index];
  if (lineOfVertex(left) != lineOfVertex(right)) { return; }
  atomicStore(&selfContacts[selfContactsOffset + left], 1u);
  atomicStore(&selfContacts[selfContactsOffset + right], 1u);`}));let $=T(`state`,`uint32`,8),de=r(e,{id:`${t}-capacity-prefix`,operation:_,length:Math.min(p,w),bindings:[{name:`pieceStarts`,view:q,type:`u32`,access:`read`},{name:`pieceCounts`,view:K,type:`u32`,access:`read`},{name:`vertexStarts`,view:X,type:`u32`,access:`read`},{name:`vertexCounts`,view:Y,type:`u32`,access:`read`}],body:`let total=pieceStarts[pieceStartsOffset+${f-1}u]+pieceCounts[pieceCountsOffset+${f-1}u];
if(index>=total || vertexStarts[vertexStartsOffset+index]+vertexCounts[vertexCountsOffset+index]>${m}u) {return;}
if(index+1u<min(total,${p}u) && vertexStarts[vertexStartsOffset+index+1u]+vertexCounts[vertexCountsOffset+index+1u]<=${m}u) {return;}`});x.push(...de.nodes),x.push(c(e,{id:`${t}-finalize`,operation:_,variant:`finalize`,bindings:[{name:`fitting`,view:de.count,type:`u32`,access:`read`},{name:`pieceStarts`,view:q,type:`u32`,access:`read`},{name:`pieceCounts`,view:K,type:`u32`,access:`read`},{name:`vertexStarts`,view:X,type:`u32`,access:`read`},{name:`vertexCounts`,view:Y,type:`u32`,access:`read`},{name:`pairOverflow`,view:k,type:`u32`,access:`read`},{name:`state`,view:$,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LINE_COUNT: u32 = ${f}u;
const PIECE_CAPACITY: u32 = ${p}u;
const VERTEX_CAPACITY: u32 = ${m}u;
fn pieceEnd(piece: u32) -> u32 { return vertexStarts[vertexStartsOffset + piece] + vertexCounts[vertexCountsOffset + piece]; }`,body:`let totalPieces = pieceStarts[pieceStartsOffset + LINE_COUNT - 1u] + pieceCounts[pieceCountsOffset + LINE_COUNT - 1u];
  var totalVertices = 0u;
  if (totalPieces > 0u) { totalVertices = pieceEnd(totalPieces - 1u); }
  let low = fitting[fittingOffset];
  var written = 0u;
  if (low > 0u) { written = pieceEnd(low - 1u); }
  state[stateOffset] = low;
  state[stateOffset + 1u] = written;
  state[stateOffset + 2u] = totalPieces;
  state[stateOffset + 3u] = totalVertices;
  state[stateOffset + 4u] = select(0u, 1u, low < totalPieces);
  state[stateOffset + 5u] = pairOverflow[pairOverflowOffset];`}),c(e,{id:`${t}-write-pieces`,operation:_,variant:`write-pieces`,bindings:[{name:`state`,view:$,type:`u32`,access:`read`},{name:`pieceTable`,view:J,type:`u32`,access:`read`},{name:`vertexStarts`,view:X,type:`u32`,access:`read`},{name:`lineIds`,view:b,type:`u32`,access:`read_write`},{name:`offsets`,view:g.geometry.lineOffsets,type:`u32`,access:`read_write`}],invocationCount:p+1,declarations:`const PIECE_CAPACITY: u32 = ${p}u;`,body:`let kept = state[stateOffset];
  if (index < kept) {
    lineIds[lineIdsOffset + index] = pieceTable[pieceTableOffset + index * ${v}u];
    offsets[offsetsOffset + index] = vertexStarts[vertexStartsOffset + index];
  } else {
    if (index < PIECE_CAPACITY) { lineIds[lineIdsOffset + index] = 0xffffffffu; }
    offsets[offsetsOffset + index] = state[stateOffset + 1u];
  }`}),c(e,{id:`${t}-write-vertices`,operation:_,variant:Q?`write-vertices-with-edges`:`write-vertices`,bindings:[{name:`state`,view:$,type:`u32`,access:`read`},{name:`pieceTable`,view:J,type:`u32`,access:`read`},{name:`vertexStarts`,view:X,type:`u32`,access:`read`},{name:`positions`,view:h.positions,type:`f32`,access:`read`},{name:`outPositions`,view:g.geometry.positions,type:`f32`,access:`read_write`},...Q&&Z?[{name:`selfContacts`,view:Q,type:`u32`,access:`read`},{name:`sourceEdges`,view:Z,type:`u32`,access:`read_write`}]:[]],invocationCount:m,body:`if (index >= state[stateOffset + 1u]) { return; }
  // Last kept piece whose first vertex is at most index.
  var low = 0u;
  var high = state[stateOffset] - 1u;
  while (low < high) {
    let middle = (low + high + 1u) / 2u;
    if (vertexStarts[vertexStartsOffset + middle] <= index) { low = middle; } else { high = middle - 1u; }
  }
  let row = pieceTableOffset + low * ${v}u;
  let firstVertex = pieceTable[row + 1u];
  let runLength = pieceTable[row + 2u] - firstVertex + 1u;
  let flags = pieceTable[row + 3u];
  var local = index - vertexStarts[vertexStartsOffset + low];
  ${Q?`// A prefix point lies inside the edge before firstVertex; input vertex v starts edge v.
  let edge = firstVertex - (flags & 1u) + local;
  var contact = state[stateOffset + 5u] != 0u;
  if (edge < ${o}u && selfContacts[selfContactsOffset + edge] != 0u) { contact = true; }
  sourceEdges[sourceEdgesOffset + index] = edge | select(0u, ${re}u, contact);`:``}
  var point = vec2f(0.0);
  var resolved = false;
  if ((flags & 1u) != 0u) {
    if (local == 0u) {
      point = vec2f(bitcast<f32>(pieceTable[row + 4u]), bitcast<f32>(pieceTable[row + 5u]));
      resolved = true;
    } else { local = local - 1u; }
  }
  if (!resolved) {
    if (local < runLength) {
      let source = positionsOffset + (firstVertex + local) * 2u;
      point = vec2f(positions[source], positions[source + 1u]);
    } else {
      point = vec2f(bitcast<f32>(pieceTable[row + 6u]), bitcast<f32>(pieceTable[row + 7u]));
    }
  }
  outPositions[outPositionsOffset + index * 2u] = point.x;
  outPositions[outPositionsOffset + index * 2u + 1u] = point.y;`})),x.push(c(e,{id:`${t}-incomplete`,operation:_,variant:`incomplete`,bindings:[{name:`uncertainPairs`,view:A,type:`u32`,access:`read`},{name:`incomplete`,view:j,type:`u32`,access:`read_write`}],invocationCount:1,body:`if (uncertainPairs[uncertainPairsOffset] != 0u) { incomplete[incompleteOffset] = 1u; }`}));let fe=[{name:`state`,view:$,type:`u32`,access:`read`},{name:`incomplete`,view:j,type:`u32`,access:`read`}],pe=[[`count`,g.status.count,0],[`vertexCount`,g.status.vertexCount,1],[`requiredCount`,g.status.requiredCount,2],[`requiredVertexCount`,g.status.requiredVertexCount,3],[`overflow`,g.status.overflow,4],[`candidateOverflow`,g.status.candidateOverflow,5]];for(let[e,t]of pe)t&&fe.push({name:e,view:t,type:`u32`,access:`read_write`});return x.push(c(e,{id:`${t}-scalars`,operation:_,variant:`scalars`,bindings:fe,invocationCount:1,body:pe.filter(([,e])=>e).map(([e,,t])=>e===`overflow`?`overflow[overflowOffset] = select(0u, 1u, state[stateOffset + ${t}u] != 0u || incomplete[incompleteOffset] != 0u);`:`${e}[${e}Offset] = state[stateOffset + ${t}u];`).join(`
  `)})),g.geometry.featureOffsets&&x.push(c(e,{id:`${t}-feature-offsets`,operation:_,invocationCount:g.geometry.featureOffsets.length,bindings:[{name:`parts`,view:b,type:`u32`,access:`read`},{name:`count`,view:g.status.count,type:`u32`,access:`read`},...h.featureOffsets?[{name:`features`,view:h.featureOffsets,type:`u32`,access:`read`}]:[],{name:`output`,view:g.geometry.featureOffsets,type:`u32`,access:`read_write`}],body:`let part = ${h.featureOffsets?`features[featuresOffset + index]`:`index`};
var low=0u;var high=count[countOffset];
while(low<high){let middle=(low+high)/2u;if(parts[partsOffset+middle]<part){low=middle+1u;}else{high=middle;}}
output[outputOffset+index]=low;`})),x.push(...n(e,{id:t,geometry:h,sourceFeatureIds:g.sourceFeatureIds,sourcePartRows:g.sourcePartRows,sourceFeatureRows:g.sourceFeatureRows,count:g.status.count})),x}};export{re as n,ie as r,b as t};