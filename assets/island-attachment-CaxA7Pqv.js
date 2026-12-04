import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./statistics-execution-plan-BM1u8G6R.js";import{d as o,f as s,h as c}from"./construction-snapshot-DoJVhTks.js";import{a as l,s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,D as p,F as m,O as h,P as g,_,j as v,s as y,v as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as S,u as C}from"./wgsl-common-BKrfDSni.js";import{n as w,r as T,t as E}from"./gpu-neighbor-search-CG2NB6EB.js";import{t as D}from"./neighbor-search-derived-parameters-CxSq02_h.js";import{b as O,v as k}from"./spatial-context-DmS4L1rK.js";import{t as A}from"./gpu-compaction-By9Qv3eQ.js";import{t as j}from"./statistics-kernel-node-DbH0yRV-.js";import{n as M}from"./point-neighbor-grid-index-VRPoS6gn.js";import{t as ee}from"./geodesic-wgsl-BfTTZBab.js";import{t as te}from"./slot-grouping-DoCTO5oV.js";import{t as ne}from"./spatial-weights-algebra-wgsl-BcVJIjHh.js";import{a as N,c as P,d as F,i as I,l as L,t as R}from"./spatial-weights-PUAK1p6Y.js";import{t as re}from"./spatial-statistics-bindings-Du05cp3H.js";import{t as ie}from"./spatial-weights-aliases-KVlzJVdO.js";import{a as ae,l as z,o as oe,r as se,s as B,u as ce}from"./spatial-weights-loss-CW3ZOBX8.js";import{a as le,i as ue,o as de}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as fe}from"./define-run-CmSjKmXo.js";import{n as pe,r as me}from"./inputs-whB07slW.js";import{M as he,N as ge}from"./pointer-overlay-BrluZLp7.js";import{t as _e}from"./kernel-Cm8qeQQI.js";import{ea as ve}from"./entry-preview-BpX85BBF.js";import{b as ye,h as be,n as V,o as xe,p as Se,t as H,w as Ce}from"./weights-D9RRnpbk.js";var we=4096,U=65535,W=[{name:`auto-scan-crossover`,kind:`auto-crossover`,quantity:`rows`,unit:`rows`,appliesWhen:`nearestSearch auto`,maximum:we,scope:`domain`,alternative:`nearestSearch: 'grid'`,accuracyImplications:`Both routes use the nearest comparison for the selected metric. Unproven grid queries use a bounded fallback.`,source:`modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts`,planner:{package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPUIslandAttachment`}},{name:`forced-scan-maximum`,kind:`hard-limit`,quantity:`rows for nearestSearch scan`,unit:`rows`,appliesWhen:`nearestSearch scan`,maximum:U,scope:`domain`,accuracyImplications:`Exhaustive scan in the selected metric. Grid uses bounded exact fallback.`,source:`modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts`}],Te=`${C}
const NO_ATTACHMENT: u32 = 0xffffffffu;
fn isCloserDifference(difference: vec2<f32>, bestDifference: vec2<f32>, isFirst: bool) -> bool {
 let scale = max(max(abs(difference.x), abs(difference.y)), max(abs(bestDifference.x), abs(bestDifference.y)));
 var closer = isFirst;
 if (scale > 0.0) { let exponent = clamp(i32((bitcast<u32>(scale) >> 23u) & 255u) - 127, -120, 120); let normalizer = bitcast<f32>(u32(127 - exponent) << 23u); let normalized = difference * normalizer; let bestNormalized = bestDifference * normalizer; closer = closer || dot(normalized, normalized) < dot(bestNormalized, bestNormalized); }
 return closer;
}`,G=`${S}
fn getPlanarIslandDistance(halfDifference: vec2f) -> f32 {
  let largest = max(abs(halfDifference.x), abs(halfDifference.y));
  let largestWord = bitcast<u32>(largest) & 0x7fffffffu;
  if (largestWord == 0u) { return 0.0; }
  // A half-displacement of at least 2^127 already makes the full length overflow.
  if (largestWord >= 0x7f000000u) { return getNaN(); }
  let exponent = clamp(frexp(largest).exp, -120, 120);
  let scaledDistance = 2.0 * length(ldexp(halfDifference, vec2i(-exponent)));
  // Compare encoded magnitudes before rescaling. The bound is max(f32) / 2^120.
  if (exponent == 120 && bitcast<u32>(scaledDistance) > 0x437fffffu) { return getNaN(); }
  return ldexp(scaledDistance, exponent);
}`,Ee=65536,K=16777215,De=256;function q(e,t=K,n=Ee){return Math.ceil(e/n)*Math.ceil(e/t)}function Oe(e,t){let{id:n,positions:r,unresolved:i,attachment:a,nearestDeclarations:s,geographic:u,winningDistances:d}=t,p=r.length,m=u?`${p}u`:`(arrayLength(&positions) - positionsOffset) / 2u`,h=u?`isGeographicIslandRepresentative(candidate)`:`isFiniteBits(candidate.x) && isFiniteBits(candidate.y)`,g=u?`vec2<f32>(geodesicCentralAngle(position, candidate), 0.0)`:`position * 0.5 - candidate * 0.5`,v=t.queryBatchSize??16777215,y=t.representativeBatchSize??65536;_(n,`queryBatchSize`,v,1,K),_(n,`representativeBatchSize`,y,1,Ee);let x=Math.min(p,v),S=Math.min(p,y),C=q(p,x,S);b(n,De+3*C);for(let[o,s]of[[`positions`,r],[`unresolved`,i],[`attachment`,a],[`uncertainCount`,t.uncertainCount]])s&&f(e.device,n,o,c(s).size,`reduce rows`);for(let[t,r]of[[`fallback rows`,p*4],[`fallback cursor`,20],[`fallback dispatch`,12]])f(e.device,n,t,r,`reduce rows`);let w=o(e,`${n}-fallback-row-ids`,`uint32`,p),T=o(e,`${n}-fallback-queries`,`uint32`,p),E=t.uncertainCount??o(e,`${n}-fallback-count`,`uint32`,1),D=o(e,`${n}-fallback-cursor`,`uint32`,5),O=(e,t,n=`read`,r=`u32`)=>({name:e,view:t,access:n,type:r}),k=[j(e,{id:`${n}-fallback-row-ids`,operation:`GPUIslandAttachment`,invocationCount:p,bindings:[O(`rowIds`,w,`read_write`)],body:`rowIds[rowIdsOffset + index] = index;`}),...new A({id:`${n}-fallback-compact`,input:w,flags:i,output:T,count:E}).getCommandNodes(e),j(e,{id:`${n}-fallback-initialize`,operation:`GPUIslandAttachment`,invocationCount:1,bindings:[O(`cursor`,D,`read_write`),O(`count`,E)],body:`cursor[cursorOffset] = 0u;
cursor[cursorOffset + 1u] = 0u;
cursor[cursorOffset + 2u] = min(count[countOffset], ${x}u);
cursor[cursorOffset + 3u] = ${S}u;
cursor[cursorOffset + 4u] = ${x}u;`})];for(let t=0;t<C;t++){let i=l(e,{id:`${n}-fallback-dispatch-${t}`,operation:`GPUIslandAttachment`,count:D,countRow:2,maximumItemCount:x,invocationsPerItem:256,workgroupSize:256});k.push(i.updateNode,j(e,{id:`${n}-resolve-unproven-${t}`,operation:`GPUIslandAttachment`,variant:`resolve-unproven`,invocationCount:x*256,workgroupSize:256,guardIndex:!1,condition:i.condition,bindings:[O(`positions`,r,`read`,`f32`),O(`queries`,T),O(`cursor`,D),O(`attachment`,a,`read_write`),...d?[O(`winningDistances`,d,`read_write`,`f32`)]:[]],declarations:`${s}${d&&!u?`\n${G}`:``}
const WORKGROUP_SIZE: u32 = 256u;
var<workgroup> nearestRows: array<u32, 256>;
var<workgroup> nearestDifferences: array<vec2<f32>, 256>;`,body:`let querySlot = workgroupIndex;
let lane = localInvocationIndex;
let inRange = querySlot < cursor[cursorOffset + 2u];
let rowCount = ${m};
let representativeBase = cursor[cursorOffset];
let representativeCount = min(cursor[cursorOffset + 3u], rowCount - representativeBase);
var island = NO_ATTACHMENT;
var position = vec2<f32>(0.0);
if (inRange) {
 island = queries[queriesOffset + cursor[cursorOffset + 1u] + querySlot];
 position = vec2<f32>(positions[positionsOffset + 2u * island], positions[positionsOffset + 2u * island + 1u]);
}
var nearest = NO_ATTACHMENT;
var bestDifference = vec2<f32>(0.0);
if (inRange) {
 for (var slot = lane; slot < representativeCount; slot += WORKGROUP_SIZE) {
  let other = representativeBase + slot;
  let candidate = vec2<f32>(positions[positionsOffset + 2u * other], positions[positionsOffset + 2u * other + 1u]);
  if (other != island && ${h}) {
   let difference = ${g};
   if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT)) {
    nearest = other; bestDifference = difference;
   }
  }
 }
}
nearestRows[lane] = nearest;
nearestDifferences[lane] = bestDifference;
workgroupBarrier();
for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
 if (lane < stride) {
  let other = nearestRows[lane + stride];
  let difference = nearestDifferences[lane + stride];
  nearest = nearestRows[lane];
  bestDifference = nearestDifferences[lane];
  if (other != NO_ATTACHMENT &&
      (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT) ||
       (other < nearest && !isCloserDifference(bestDifference, difference, false)))) {
   nearestRows[lane] = other;
   nearestDifferences[lane] = difference;
  }
 }
 workgroupBarrier();
}
if (inRange && lane == 0u) {
 nearest = nearestRows[0];
 bestDifference = nearestDifferences[0];
 let previous = attachment[attachmentOffset + island];
 if (previous != NO_ATTACHMENT) {
  let candidate = vec2<f32>(positions[positionsOffset + 2u * previous], positions[positionsOffset + 2u * previous + 1u]);
  let difference = ${g};
  if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT) ||
      (previous < nearest && !isCloserDifference(bestDifference, difference, false))) { nearest = previous;${d?` bestDifference = difference;`:``} }
 }
 attachment[attachmentOffset + island] = nearest;${d?`
 if (nearest != NO_ATTACHMENT) {
  winningDistances[winningDistancesOffset + island] = ${u?`bestDifference.x`:`getPlanarIslandDistance(bestDifference)`};
 }`:``}
}`}),j(e,{id:`${n}-fallback-advance-${t}`,operation:`GPUIslandAttachment`,invocationCount:1,bindings:[O(`cursor`,D,`read_write`),O(`count`,E),...u?[]:[O(`positions`,r,`read`,`f32`)]],body:`let rowCount = ${m};
let nextRepresentative = cursor[cursorOffset] + min(cursor[cursorOffset + 3u], rowCount - cursor[cursorOffset]);
if (nextRepresentative == rowCount) {
 cursor[cursorOffset] = 0u;
 let queryBase = min(count[countOffset], cursor[cursorOffset + 1u] + cursor[cursorOffset + 4u]);
 cursor[cursorOffset + 1u] = queryBase;
 cursor[cursorOffset + 2u] = min(cursor[cursorOffset + 4u], count[countOffset] - queryBase);
} else { cursor[cursorOffset] = nextRepresentative; }`}))}return k}var ke=8192,Ae=2048,J=`${C}
fn isGeographicIslandRepresentative(position: vec2f) -> bool {
  return isFiniteBits(position.x) && isFiniteBits(position.y) &&
    abs(position.x) <= 180.0 && abs(position.y) <= 90.0;
}`,je=`${J}
${ee}
const NO_ATTACHMENT: u32 = 0xffffffffu;
fn isCloserDifference(difference: vec2f, bestDifference: vec2f, isFirst: bool) -> bool {
  return isFirst || difference.x < bestDifference.x;
}`;function Me(e,t){let{id:n,positions:r,offsets:i,attachment:a,winningDistances:s,uncertainCount:c,gridColumns:l}=t,d=r.length,f=o(e,`${n}-geographic-pending`,`uint32`,d),p=o(e,`${n}-geographic-nearest`,`uint32`,d),m=[],h=l?Ne(e,n,r,l,m):void 0,g=e=>`vec2f(positions[positionsOffset + 2u * ${e}], positions[positionsOffset + 2u * ${e} + 1u])`,_=s?`
  if (bestRow != NO_ATTACHMENT) { winningDistances[winningDistancesOffset + index] = bestAngle; }`:``;return m.push(...T(e,{id:`${n}-geographic-seed`,operation:`GPUIslandAttachment`,invocationCount:d,bindings:[{name:`offsets`,view:i,type:`u32`,access:`read`},{name:`positions`,view:r,type:`f32`,access:`read`},{name:`pending`,view:f,type:`u32`,access:`read_write`},{name:`nearest`,view:p,type:`u32`,access:`read_write`},...h?[{name:`cellKeys`,view:h.cellKeys,type:`u32`,access:`read`},{name:`cellOffsets`,view:h.cellOffsets,type:`u32`,access:`read`},{name:`sortedRows`,view:h.sortedRows,type:`u32`,access:`read`}]:[],...h&&s?[{name:`winningDistances`,view:s,type:`f32`,access:`read_write`}]:[]],declarations:l?`${je}
const GRID_COLUMNS: i32 = ${l};
const CELL_CAPACITY: u32 = 32u;
const CELL_WIDTH: f32 = 360.0 / f32(GRID_COLUMNS);
const CELL_HEIGHT: f32 = 180.0 / f32(GRID_COLUMNS);
const CELL_SLACK_DEGREES: f32 = 0.001;`:`${J}
const NO_ATTACHMENT: u32 = 0xffffffffu;`,body:`nearest[nearestOffset + index] = NO_ATTACHMENT;
pending[pendingOffset + index] = 0u;
let position = ${g(`index`)};
if (offsets[offsetsOffset + index] != offsets[offsetsOffset + index + 1u] ||
    !isGeographicIslandRepresentative(position)) { return; }
${h?`let centerCell = cellKeys[cellKeysOffset + index];
let centerColumn = i32(centerCell) % GRID_COLUMNS;
let centerRow = i32(centerCell) / GRID_COLUMNS;
let westReach = min(1, GRID_COLUMNS / 2);
let eastReach = min(1, GRID_COLUMNS - 1 - GRID_COLUMNS / 2);
let firstRow = max(0, centerRow - 1);
let lastRow = min(GRID_COLUMNS - 1, centerRow + 1);
var bestRow = NO_ATTACHMENT;
var bestAngle = 4.0;
for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
  let cellRow = centerRow + rowOffset;
  if (cellRow < firstRow || cellRow > lastRow) { continue; }
  for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
    if (columnOffset < -westReach || columnOffset > eastReach) { continue; }
    let cellColumn = (centerColumn + columnOffset + GRID_COLUMNS) % GRID_COLUMNS;
    let cell = u32(cellRow * GRID_COLUMNS + cellColumn);
    let begin = cellOffsets[cellOffsetsOffset + cell];
    let count = cellOffsets[cellOffsetsOffset + cell + 1u] - begin;
    if (count > CELL_CAPACITY) {
      pending[pendingOffset + index] = 1u;
      return;
    }
    for (var candidateSlot = 0u; candidateSlot < CELL_CAPACITY; candidateSlot++) {
      if (candidateSlot >= count) { break; }
      let other = sortedRows[sortedRowsOffset + begin + candidateSlot];
      if (other == index) { continue; }
      let candidate = ${g(`other`)};
      let angle = geodesicCentralAngle(position, candidate);
      if (angle < bestAngle || (angle == bestAngle && other < bestRow)) {
        bestAngle = angle;
        bestRow = other;
      }
    }
  }
}
let allRows = firstRow == 0 && lastRow == GRID_COLUMNS - 1;
let allColumns = westReach + eastReach + 1 == GRID_COLUMNS;
if (allRows && allColumns) {
  nearest[nearestOffset + index] = bestRow;${_}
  return;
}
var latitudeBound = 4.0;
if (firstRow > 0) {
  let southEdge = -90.0 + f32(firstRow) * CELL_HEIGHT;
  latitudeBound = min(latitudeBound, radians(max(0.0, position.y - southEdge - CELL_SLACK_DEGREES)));
}
if (lastRow < GRID_COLUMNS - 1) {
  let northEdge = -90.0 + f32(lastRow + 1) * CELL_HEIGHT;
  latitudeBound = min(latitudeBound, radians(max(0.0, northEdge - position.y - CELL_SLACK_DEGREES)));
}
var longitudeBound = 4.0;
if (!allColumns) {
  // Unwrap the visited arc about the query. The nearest part of its complement
  // is at one of these two edges, even when the arc crosses the seam.
  let westEdge = -180.0 + f32(centerColumn - westReach) * CELL_WIDTH;
  let eastEdge = -180.0 + f32(centerColumn + eastReach + 1) * CELL_WIDTH;
  let clearance = min(position.x - westEdge, eastEdge - position.x);
  let longitudeGap = radians(clamp(clearance - CELL_SLACK_DEGREES, 0.0, 90.0));
  // For a longitude gap delta <= 90°, maximizing the dot product over the
  // other latitude gives sqrt(1 - cos(latitude)^2 * sin(delta)^2).
  // Beyond 90° the dot product is bounded by abs(sin(latitude)) at the nearer pole.
  longitudeBound = asin(clamp(geodesicCosLatitude(position.y) * sin(longitudeGap), 0.0, 1.0));
}
let outsideBound = min(latitudeBound, longitudeBound) * 0.9998779296875;
if (bestAngle < outsideBound) {
  nearest[nearestOffset + index] = bestRow;${_}
} else {
  pending[pendingOffset + index] = 1u;
}`:`pending[pendingOffset + index] = 1u;`}`},l?Ae:void 0),...Oe(e,{id:n,positions:r,unresolved:f,attachment:p,winningDistances:s,uncertainCount:l?c:void 0,nearestDeclarations:je,geographic:!0,queryBatchSize:128,representativeBatchSize:ke}),u(e,{id:`${n}-nearest`,operation:`GPUIslandAttachment`,invocationCount:d,bindings:[{name:`nearest`,view:p,type:`u32`,access:`read`},{name:`attachment`,view:a,type:`u32`,access:`read_write`}],body:`attachment[attachmentOffset + index] = nearest[nearestOffset + index];`})),m}function Ne(e,t,n,r,i){let a=n.length,s=r*r,c=o(e,`${t}-geographic-cell-keys`,`uint32`,a),l=o(e,`${t}-geographic-row-ids`,`uint32`,a),d=M(e,{id:`${t}-geographic-grid`,cellKeys:c,sourceRows:l,rowCount:a,cellCount:s});return i.push(u(e,{id:`${t}-geographic-keys`,operation:`GPUIslandAttachment`,invocationCount:a,bindings:[{name:`positions`,view:n,type:`f32`,access:`read`},{name:`cellKeys`,view:c,type:`u32`,access:`read_write`},{name:`rowIds`,view:l,type:`u32`,access:`read_write`}],declarations:`${J}
const GRID_COLUMNS: u32 = ${r}u;
const CELL_COUNT: u32 = ${s}u;`,body:`let position = vec2f(positions[positionsOffset + 2u * index],
                     positions[positionsOffset + 2u * index + 1u]);
var cell = CELL_COUNT;
if (isGeographicIslandRepresentative(position)) {
  let unit = (position + vec2f(180.0, 90.0)) / vec2f(360.0, 180.0);
  let coordinate = min(vec2u(unit * f32(GRID_COLUMNS)), vec2u(GRID_COLUMNS - 1u));
  cell = coordinate.y * GRID_COLUMNS + coordinate.x;
}
cellKeys[cellKeysOffset + index] = cell;
rowIds[rowIdsOffset + index] = index;`}),...d.nodes),{cellKeys:c,cellOffsets:d.cellOffsets,sortedRows:d.sortedRows}}var Y=16,X=4294967294,Z=4294967295,Pe=4096,Fe=1.00001,Ie=2**-126,Le=`output.addedDistances requires spatialContext.sphereRadius to round to a positive normal float32 whose product with pi fits float32`,Re=`output.distances is unsupported; use output.addedDistances for added-link provenance`;function Q(e){let t=Math.fround(k(e));return t>=Ie&&Number.isFinite(Math.fround(t*Math.fround(Math.PI)))}var ze=class{static get routes(){return W}static getExecutionPlan(e,t){return Ve(e,t)}id;outputWeights;estimatedCommandNodeCount;props;inputLossSources;constructor(n){n=le(n,[`id`,`weights`,`positions`,`spatialContext`,`reciprocal`,`nearestSearch`,`output`]),this.id=n.id??`island-attachment`;let r=O(`${this.id} spatialContext`,n.spatialContext,w),i=r.coordinateSpace===`longitude-latitude`;n=Object.freeze({...n,spatialContext:r,weights:de(n.weights),output:ue(n.output)}),this.props=n;let a=n.nearestSearch??`auto`;e(this.id,[`auto`,`scan`,`grid`].includes(a),`nearestSearch must be 'auto', 'scan' or 'grid'`);let l=P(this.id,n.weights);F(this.id,n.weights.status),e(this.id,n.weights.status?.unresolvedCount===void 0,`weights.status.unresolvedCount cannot be qualified; verify the CSR is complete before omitting this view`);let u=n.weights.status?.requiredCount;u&&v(u,[`uint32`],`${this.id} weights.status.requiredCount`);for(let[t,r]of Object.entries(n.output.status))e(this.id,!r||[`count`,`overflow`,`requiredCount`,`candidateOverflow`,`uncertainCount`,`inputIncomplete`].includes(t),`output.status.${t} is unsupported because attachment does not compute it; omit it and run the matching diagnostic contributor afterward`);this.inputLossSources=z([n.weights],this.id,!0);let d=ce(this.id,[n.weights],!0);_(this.id,`rows`,l,1,X);let{addedDistances:f}=n.output;if(e(this.id,!(`distances`in n.output)||n.output.distances===void 0,Re),f!==void 0&&(v(f,[`float32`],`${this.id} output.addedDistances`),e(this.id,f.length===n.output.neighbors.length,`output.addedDistances length must equal output.neighbors length`),i&&e(this.id,Q(r),Le)),a===`scan`&&l>65535){let t=$({...n,nearestSearch:`grid`},r);e(this.id,!1,`rows for nearestSearch scan must be at most ${U}; received ${l}${t.feasible?`; use nearestSearch: 'grid' subject to device bindings`:`; grid candidate product or command schedule also exceeds its limit`}`)}let p=$(n,r);!i&&p.route===`grid`&&h(this.id,`candidate slots (rows * 16)`,l*Y,Z);let y=n.weights.neighbors.length+l*(n.reciprocal===!1?1:2);if(h(this.id,`maximum output edge count`,y,Z),this.estimatedCommandNodeCount=p.estimatedCommandNodeCount,b(this.id,this.estimatedCommandNodeCount),t(this.id,p),L(this.id,n.output)!==l||n.positions.length!==l||n.output.attachment.length!==l||n.output.added.length!==n.output.neighbors.length)throw Error(`${this.id}: shape mismatch`);v(n.positions,[`float32x2`],`${this.id} positions`),v(n.output.attachment,[`uint32`],`${this.id} output.attachment`),v(n.output.added,[`uint32`],`${this.id} output.added`);let{inputIncomplete:S,...C}=n.output.status;B(this.id,{inputIncomplete:S},[...N(n.weights),...Object.values(n.weights.status??{}),n.positions,...N(n.output),...Object.values(C),n.output.attachment,n.output.added]),x(this.id,[...N(n.output),...I(n.output),n.output.attachment,n.output.added,n.output.status.uncertainCount,n.output.status.count],[...N(n.weights),...d,u,n.positions]),f&&(g(this.id,{"output.addedDistances":f},{"weights.offsets":n.weights.offsets,"weights.neighbors":n.weights.neighbors,"output.offsets":n.output.offsets,"output.attachment":n.output.attachment}),f.length>0&&ie(this.id,{"output.addedDistances":f},{positions:n.positions,"weights.weights":n.weights.weights,"weights.distances":n.weights.distances,"output.neighbors":n.output.neighbors,"output.weights":n.output.weights,"output.added":n.output.added,...Object.fromEntries(Object.entries(n.weights.status??{}).map(([e,t])=>[`weights.status.${e}`,t])),...Object.fromEntries(Object.entries(n.output.status).map(([e,t])=>[`output.status.${e}`,t]))}));let T=[...N(n.output),...I(n.output),n.output.attachment,n.output.added,n.output.status.uncertainCount,n.output.status.count].filter(e=>!!e);n.output.status.count&&(v(n.output.status.count,[`uint32`],`${this.id} output.status.count`),_(this.id,`output.status.count length`,n.output.status.count.length,1,1),x(this.id,[n.output.status.count],[n.output.offsets])),n.output.status.uncertainCount&&(v(n.output.status.uncertainCount,[`uint32`],`${this.id} output.status.uncertainCount`),_(this.id,`output.status.uncertainCount length`,n.output.status.uncertainCount.length,1,1));for(let t=0;t<T.length;t++)for(let n=t+1;n<T.length;n++)e(this.id,!s(T[t],T[n]),`output writable byte ranges must not overlap`);let E=[[[n.output.offsets,!0],[n.output.status.overflow,!0],[n.output.status.requiredCount,!0]],[[this.inputLossSources.complete[0],!1],[S,!0]],...[n.output.neighbors,n.output.weights,n.output.added].map(e=>[[n.output.offsets,!1],[n.output.attachment,!1],[e,!0]])];for(let t of E)for(let n=0;n<t.length;n++)for(let r=n+1;r<t.length;r++){let[i,a]=t[n],[o,s]=t[r];if(!i||!o||!(a||s)||(i.buffer.defaultBuffer?m(i.buffer.defaultBuffer):i.buffer)!==(o.buffer.defaultBuffer?m(o.buffer.defaultBuffer):o.buffer))continue;e(this.id,a===s,`output read-only and writable bindings must use separate physical buffers`),e(this.id,i.buffer===o.buffer,`output views share a physical buffer: import it once and use offset views`);let l=c(i),u=c(o);e(this.id,l.offset+l.size<=u.offset||u.offset+u.size<=l.offset,`output aligned binding ranges used together must not overlap`)}let D=n.output.offsets.buffer.graph,k=`${this.id}-${n.output.offsets.buffer.id}-${n.output.offsets.byteOffset}`,A=!!u||this.inputLossSources.overflow.length>0||this.inputLossSources.candidateOverflow.length>0,{addedDistances:j,...M}=n.output;this.outputWeights=R({...M,status:C},{spatialContext:r,information:{rowCount:l,transform:`raw`,symmetric:n.reciprocal!==!1&&n.weights.information?.symmetric===!0&&n.output.neighbors.length>=y||`unknown`,hasSelfWeights:!1,provenance:{source:`GPUIslandAttachment`,criterion:`nearest-original-island`}},status:{...C,...A&&!C.candidateOverflow?{candidateOverflow:o(D,`${k}-candidate-overflow`,`uint32`,1)}:{},...this.inputLossSources.complete.length?{complete:o(D,`${k}-complete`,`uint32`,1)}:{}}})}getCommandNodes(e){let{props:n,id:r}=this,{spatialContext:i}=n,a=i?.coordinateSpace===`longitude-latitude`,s=$(n,i,e.device.limits);t(r,s),re(e,r,n);let l=this.inputLossSources,m=n.weights.status?.requiredCount,g=n.positions.length,_=n.output.neighbors.length,v=[[`weights.offsets`,n.weights.offsets],[`weights.neighbors`,n.weights.neighbors],[`weights.weights`,n.weights.weights],[`weights.distances`,n.weights.distances],[`weights.status.requiredCount`,m],...l.overflow.map(e=>[`weights.status.overflow`,e]),...l.candidateOverflow.map(e=>[`weights.status.candidateOverflow`,e]),...l.complete.map(e=>[`weights.status.complete`,e]),[`positions`,n.positions],[`output.offsets`,n.output.offsets],[`output.neighbors`,n.output.neighbors],[`output.weights`,n.output.weights],[`output.addedDistances`,n.output.addedDistances],[`output.attachment`,n.output.attachment],[`output.added`,n.output.added],[`output.status.overflow`,n.output.status.overflow],[`output.status.requiredCount`,n.output.status.requiredCount],[`output.status.candidateOverflow`,n.output.status.candidateOverflow],[`output.status.inputIncomplete`,n.output.status.inputIncomplete],[`output.status.uncertainCount`,n.output.status.uncertainCount],[`output.status.count`,n.output.status.count]];for(let[t,n]of v)n&&f(e.device,r,t,c(n).size,`reduce rows or output capacity`);let b=s.route===`grid`,x=b?Math.max(1,Math.ceil(Math.sqrt(g/2))):1,S=[[`CSR counts and starts`,g*4],[`CSR scan total`,4]];n.output.addedDistances&&S.push([`winning distances`,g*4]),n.reciprocal!==!1&&(S.push([`inverse offsets`,(g+1)*4],[`inverse sort rows`,g*4]),g>256&&S.push([`inverse radix histograms`,Math.ceil(g/256)*16*4])),b&&h(r,`gridSize cells`,x*x,y(e.device)),b&&!a&&S.push([`candidate lists and outputs`,g*Y*4],[`neighbor records`,g*3*4],[`neighbor grid positions`,g*2*4],[`neighbor grid offsets`,(x*x+1)*4],[`neighbor bounds partials`,Math.min(256,Math.ceil(g/4096))*16],[`fallback cursor`,20],[`fallback dispatch`,12],[`neighbor parameters`,48]);for(let[t,n]of S)f(e.device,r,t,n,`reduce rows`);let C=(e,t,n=`read`,r=`u32`)=>({name:e,view:t,access:n,type:r}),w=(t,n,i,a,o=``)=>u(e,{id:`${r}-${t}`,operation:`GPUIslandAttachment`,variant:t,invocationCount:n,bindings:i,declarations:o,body:a});p(r,e,[...N(n.weights),...l.overflow,...l.candidateOverflow,...l.complete,m,n.positions,...N(n.output),...I(n.output),n.output.attachment,n.output.added,n.output.addedDistances,n.output.status.inputIncomplete,n.output.status.uncertainCount,n.output.status.count]);let T=n.reciprocal!==!1,O=n.output.addedDistances?o(e,`${r}-internal-winning-distances`,`float32`,g):void 0,k=O?[C(`winningDistances`,O,`read_write`,`f32`)]:[],A=O?`
if (nearest != NO_ATTACHMENT) {
  winningDistances[winningDistancesOffset + index] = getPlanarIslandDistance(bestDifference);
}`:``,j=Te,M=O?`${j}\n${G}`:j,ee=`for (var other = 0u; other < ${g}u; other++) { let candidate = vec2<f32>(positions[positionsOffset + 2u * other], positions[positionsOffset + 2u * other + 1u]);
 if (other != index && isFiniteBits(candidate.x) && isFiniteBits(candidate.y)) {
 let difference = position * 0.5 - candidate * 0.5;
 if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT)) { bestDifference = difference; nearest = other; }
 }
}`,P=[],F=n.output.status.uncertainCount,L=()=>F?[d(e,{id:`${r}-uncertain-count-clear`,operation:`GPUIslandAttachment`,view:F,type:`u32`,value:`0u`,componentCount:1})]:[];if(a)P.push(...b?[]:L(),...Me(e,{id:r,positions:n.positions,offsets:n.weights.offsets,attachment:n.output.attachment,winningDistances:O,uncertainCount:F,gridColumns:b?x:void 0}));else if(!b)P.push(...L(),w(`nearest`,g,[C(`positions`,n.positions,`read`,`f32`),C(`offsets`,n.weights.offsets),C(`attachment`,n.output.attachment,`read_write`),...k],`var nearest = NO_ATTACHMENT; var bestDifference = vec2<f32>(0.0);
let position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
if (offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u] && isFiniteBits(position.x) && isFiniteBits(position.y)) {
${ee}
}
attachment[attachmentOffset + index] = nearest;${A}`,M));else{let t=o(e,`${r}-island-flags`,`uint32`,g),i=o(e,`${r}-unresolved`,`uint32`,g),a=D(e,{id:`${r}-index-parameters`,operation:`GPUIslandAttachment`,positions:n.positions,radius:1/0}),s=o(e,`${r}-index-offsets`,`uint32`,g+1),c=o(e,`${r}-index-neighbors`,`uint32`,g*Y),l=o(e,`${r}-index-distances`,`float32`,g*Y);P.push(w(`island-flags`,g,[C(`offsets`,n.weights.offsets),C(`islandFlags`,t,`read_write`)],`islandFlags[islandFlagsOffset + index] = select(0u, 1u, offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u]);`),...a.nodes,...new E({id:`${r}-index`,mode:`knn`,neighborCount:Y,positions:n.positions,queryPositions:n.positions,queryMask:t,parameters:a.parameters,gridSize:a.gridSize,output:{offsets:s,neighbors:c,weights:o(e,`${r}-index-weights`,`float32`,g*Y),distances:l,status:{overflow:o(e,`${r}-index-overflow`,`uint32`,1)}}}).getCommandNodes(e),w(`nearest`,g,[C(`positions`,n.positions,`read`,`f32`),C(`offsets`,n.weights.offsets),C(`candidateOffsets`,s),C(`candidateNeighbors`,c),C(`candidateDistances`,l,`read`,`f32`),C(`unresolved`,i,`read_write`),C(`attachment`,n.output.attachment,`read_write`),...k],`unresolved[unresolvedOffset + index] = 0u;
var nearest = NO_ATTACHMENT; var bestDifference = vec2<f32>(0.0);
let position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
if (offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u] && isFiniteBits(position.x) && isFiniteBits(position.y)) {
 let begin = candidateOffsets[candidateOffsetsOffset + index];
 let found = candidateOffsets[candidateOffsetsOffset + index + 1u] - begin;
 var farthest = 0.0;
 for (var slot = 0u; slot < found; slot++) {
  let other = candidateNeighbors[candidateNeighborsOffset + begin + slot];
  farthest = max(farthest, candidateDistances[candidateDistancesOffset + begin + slot]);
  let candidate = vec2<f32>(positions[positionsOffset + 2u * other], positions[positionsOffset + 2u * other + 1u]);
  if (other != index && isFiniteBits(candidate.x) && isFiniteBits(candidate.y)) {
   let difference = position * 0.5 - candidate * 0.5;
   if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT)) { bestDifference = difference; nearest = other; }
  }
 }
 // The list is complete when it holds fewer than the candidate count (an empty list means the grid
 // was unusable, for example overflowing bounds). Otherwise the answer is proven when the
 // farthest entry is clearly farther than the chosen one; otherwise use the cooperative pass.
 var proven = found > 0u && found < ${Y}u;
 if (found == ${Y}u && nearest != NO_ATTACHMENT) {
  let chosenDistance = 2.0 * length(bestDifference);
  proven = isFiniteBits(chosenDistance) && isFiniteBits(farthest) && farthest > chosenDistance * ${Fe};
 }
 if (!proven) {
  unresolved[unresolvedOffset + index] = 1u;
  nearest = NO_ATTACHMENT;
 }
}
attachment[attachmentOffset + index] = nearest;${A}`,M),...Oe(e,{id:r,positions:n.positions,unresolved:i,attachment:n.output.attachment,winningDistances:O,uncertainCount:F,nearestDeclarations:j}))}let R;if(T){let t=o(e,`${r}-inverse-offsets`,`uint32`,g+1),i=o(e,`${r}-inverse-keys`,`uint32`,g),a=o(e,`${r}-inverse-indices`,`uint32`,g);P.push(w(`inverse-keys`,g,[C(`attachment`,n.output.attachment),C(`slotKeys`,i,`read_write`),C(`slotIndices`,a,`read_write`)],`let attachedRow = attachment[attachmentOffset + index];
slotKeys[slotKeysOffset + index] = select(${g}u, attachedRow, attachedRow < ${g}u);
slotIndices[slotIndicesOffset + index] = index;`));let s=te(e,{id:`${r}-inverse`,operation:`GPUIslandAttachment`,slotKeys:i,slotIndices:a,columns:g,columnOffsets:t});P.push(...s.nodes),R={offsets:t,islands:s.sortedSlots}}let ie=e=>`var originalNext = offsets[offsetsOffset + index];
let originalEnd = offsets[offsetsOffset + index + 1u];
var attached = attachment[attachmentOffset + index];
${T?`var inverseNext = inverseOffsets[inverseOffsetsOffset + index];
let inverseEnd = inverseOffsets[inverseOffsetsOffset + index + 1u];`:``}
loop {
 var originalId = NO_SLOT; if (originalNext < originalEnd) { originalId = neighbors[neighborsOffset + originalNext]; }
 var inverseId = NO_SLOT;${T?` if (inverseNext < inverseEnd) { inverseId = inverseIslands[inverseIslandsOffset + inverseNext]; }`:``}
 let other = min(min(originalId, attached), inverseId);
 if (other == NO_SLOT) { break; }
 var originalSlot = NO_SLOT;
 if (originalId == other) { originalSlot = originalNext; while (originalNext < originalEnd && neighbors[neighborsOffset + originalNext] == other) { originalNext++; } }
 if (attached == other) { attached = NO_SLOT; }
${T?` if (inverseId == other) { inverseNext++; }
`:``} if (other < ROWS && (originalSlot != NO_SLOT || other != index)) { ${e} }
}`;P.push(...ne(e,{id:`${r}-edges`,operation:`GPUIslandAttachment`,rows:g,targetOffsets:n.output.offsets,capacity:_,overflow:n.output.status.overflow,initializesOverflow:!0,totalNeighbors:n.output.status.requiredCount,bindings:[C(`offsets`,n.weights.offsets),C(`neighbors`,n.weights.neighbors),C(`attachment`,n.output.attachment),...R?[C(`inverseOffsets`,R.offsets),C(`inverseIslands`,R.islands)]:[]],visit:ie,attributes:[{name:`neighbors`,output:n.output.neighbors,type:`u32`,value:`other`},{name:`weights`,output:n.output.weights,type:`f32`,value:`getOriginalWeight(originalSlot)`,bindings:[C(`originalWeights`,n.weights.weights,`read`,`f32`)],declarations:`fn getOriginalWeight(slot: u32) -> f32 {
 if (slot == NO_SLOT) { return 1.0; }
 return originalWeights[originalWeightsOffset + slot];
}`},{name:`added`,output:n.output.added,type:`u32`,value:`select(0u, 1u, originalSlot == NO_SLOT)`},...n.output.addedDistances&&O?[{name:`added-distances`,output:n.output.addedDistances,type:`f32`,value:`getIslandEdgeDistance(index, other, originalSlot)`,bindings:[C(`winningDistances`,O,`read`,`f32`)],declarations:Be(T,i)}]:[]]})),n.output.status.count&&P.push(w(`count`,1,[C(`offsets`,n.output.offsets),C(`count`,n.output.status.count,`read_write`)],`count[countOffset] = offsets[offsetsOffset + ${g}u];`));let z=this.outputWeights.status?.candidateOverflow,B=m?o(e,`${r}-input-required-count-loss`,`uint32`,1):void 0;return[...P,...m&&B?[w(`qualify-input-required-count`,1,[C(`inputOffsets`,n.weights.offsets),C(`inputRequiredCount`,m),C(`requiredCountLoss`,B,`read_write`)],`requiredCountLoss[requiredCountLossOffset] = u32(
  inputRequiredCount[inputRequiredCountOffset] > inputOffsets[inputOffsetsOffset + ${g}u]
);`)]:[],...z?oe(e,`${r}-inherited-candidate`,[...l.overflow,...l.candidateOverflow,...B?[B]:[]],z):[],...se(e,`${r}-complete`,l.complete,this.outputWeights.status),...ae(e,r,l.complete,n.output.status.inputIncomplete)]}};function Be(e,t){let n=t?.coordinateSpace===`longitude-latitude`?`min(winningDistance, ${Math.fround(Math.PI).toPrecision(17)}) * ${Math.fround(k(t)).toPrecision(17)}`:`winningDistance`;return`${S}
fn getIslandEdgeDistance(sourceRow: u32, neighborRow: u32, originalSlot: u32) -> f32 {
  if (originalSlot != NO_SLOT) { return getNaN(); }
  var island = sourceRow;${e?`
  // Inverse-only edges use the originating island. A mutual pair uses its lower row both ways.
  if (attachment[attachmentOffset + sourceRow] != neighborRow ||
      (neighborRow < sourceRow && attachment[attachmentOffset + neighborRow] == sourceRow)) {
    island = neighborRow;
  }`:``}
  let winningDistance = winningDistances[winningDistancesOffset + island];
  return ${n};
}`}function Ve(e,t){return $(e,O(`${e.id??`island-attachment`} spatialContext`,e.spatialContext,w),t)}function $(t,o,s){let c=o?.coordinateSpace===`longitude-latitude`,l=t.weights.offsets.length-1,u=t.nearestSearch??`auto`;e(t.id??`island-attachment`,[`auto`,`scan`,`grid`].includes(u),`nearestSearch must be auto, scan or grid; received ${u}`);let d=u===`grid`||u===`auto`&&l>4096?`grid`:`scan`,f=W[0],p=[a(f,l),a({...f,kind:`hard-limit`,name:`domain-rows`,appliesWhen:`all routes`,maximum:X,minimum:1},l),a({...f,kind:`hard-limit`,name:`output-edge-upper-bound`,quantity:`input edge capacity + rows * reciprocal factor`,unit:`elements`,maximum:Z,appliesWhen:`all routes`},t.weights.neighbors.length+l*(t.reciprocal===!1?1:2))];for(let[e,n]of[[Re,!(`distances`in t.output)||t.output.distances===void 0],[`output.addedDistances length must equal output edge capacity`,t.output.addedDistances===void 0||t.output.addedDistances?.length===t.output.neighbors.length],[Le,!t.output.addedDistances||!c||Q(o)],[`positions row count must equal input CSR rows`,t.positions.length===l],[`output CSR row count must equal input CSR rows`,t.output.offsets.length===l+1],[`input edge weights must match neighbors capacity`,t.weights.weights.length===t.weights.neighbors.length],[`output edge weights must match neighbors capacity`,t.output.weights.length===t.output.neighbors.length],[`attachment row count must equal input CSR rows`,t.output.attachment.length===l],[`added length must equal output edge capacity`,t.output.added.length===t.output.neighbors.length]])p.push(i(f,e,n));d===`scan`?p.push(a(W[1],l)):c||p.push(a({...f,kind:`hard-limit`,name:`grid-candidate-product`,quantity:`rows * 16`,unit:`elements`,maximum:Z,appliesWhen:`nearestSearch grid`,conditionExpression:`rows * 16 <= 4294967295`,alternative:`reduce row count`},l*Y));let m=c?q(l,128,ke):d===`grid`?q(l):0,h=c&&d===`grid`?Math.ceil(l/Ae):0,g=3*m+h,_=!!t.weights.status?.requiredCount,v=Pe+g+Number(_)+Number(!!t.output.addedDistances),y={"input.offsets":t.weights.offsets,"input.neighbors":t.weights.neighbors,"input.weights":t.weights.weights,"input.distances":t.weights.distances,"output.offsets":t.output.offsets,"output.neighbors":t.output.neighbors,"output.weights":t.output.weights,"output.addedDistances":t.output.addedDistances,positions:t.positions,"output.attachment":t.output.attachment,"output.added":t.output.added,...Object.fromEntries(Object.entries(t.weights.status??{}).map(([e,t])=>[`input.status.${e}`,t])),...Object.fromEntries(Object.entries(t.output.status).map(([e,t])=>[`output.status.${e}`,t]))},b=Object.fromEntries(Object.entries(y).flatMap(([e,t])=>t?[[e,n(t)]]:[])),x=d===`grid`?Math.max(1,Math.ceil(Math.sqrt(l/2))):1,S=c?{"geographic search rows":l*4,"geographic fallback cursor":20,"geographic fallback dispatch":12,...d===`grid`?{"geographic grid offsets":(x*x+1)*4}:{}}:d===`grid`?{"candidate lists and outputs":l*16*4}:{};return r(d,p,v,{...b,"positions: rows * 8":l*8,"CSR offsets: (rows + 1) * 4":(l+1)*4,"input edges":t.weights.neighbors.length*4,"output edges":t.output.neighbors.length*4,...t.output.addedDistances?{"winning distances":l*4}:{},..._?{"input required count loss":4}:{},...S},s,c?{...f,accuracyImplications:`Both geographic routes rank float32 great-circle angles with ties to the lowest row.`}:f)}var He=fe({parameters:ve,caption:`Isolated points are attached to their nearest neighbor.`,createInputs:({random:e,world:t})=>{let n=pe(e,t,200,4,.18),r=ye(n.positions,t);return{...n,positions:r,index:ge(r),focus:{row:-1}}},build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),i=Ce(e,`band`,me(t.positions,n.radius)),a=xe(e,`attached`,t.count,i.capacity+t.count*2),o=e.allocate(`attachment`,`uint32`,t.count),s=e.allocate(`added`,`uint32`,a.capacity);e.graph.add(new ze({weights:i.input,positions:r.view,reciprocal:n.reciprocal===1,output:{...a.port,attachment:o.view,added:s.view}}));let c=H(e,`attached`,a),l=H(e,`band`,i),u=e.allocate(`gained-links`,`float32`,t.count);return _e(e,{id:`gained-links`,invocationCount:t.count,bindings:[{name:`after`,buffer:c,access:`read`},{name:`before`,buffer:l,access:`read`},{name:`gained`,buffer:u,access:`read_write`}],body:`gained[gainedOffset + index] = after[afterOffset + index] - before[beforeOffset + index];`}),{outputs:{positions:r,attachment:o,cardinality:c,gained:u,bandLinks:V(e,`band`,i,r),addedLinks:V(e,`added`,a,r,{onlyWhere:s})}}},interaction:{kind:`probe`,hint:`hover a point`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=i(n.attachment);if(!a)return{};let o=-1,s=.3;for(let n=0;n<a.length;n++){if(a[n]===4294967295)continue;let r=t.index.distanceTo(n,e.x,e.y);r<s&&(o=n,s=r)}if(o<0&&(o=he(t.index,e.x,e.y,t.focus.row)),t.focus.row=o,o<0)return{};let c=[t.positions[o*2],t.positions[o*2+1]],l=[{shape:`ring`,at:c,radius:r.radius,dashed:!0}],u=a[o];if(u!==4294967295){let e=[t.positions[u*2],t.positions[u*2+1]];l.push({shape:`line`,from:c,to:e},{shape:`dot`,at:e});let n=Math.hypot(e[0]-c[0],e[1]-c[1]);return{focus:o,glyphs:l,readout:`island ${o} → point ${u} at ${n.toFixed(3)} (band ${r.radius})`}}let d=be(i(n.bandLinks),c);return l.push(...Se(c,d,{dashed:!0})),{focus:o,glyphs:l,readout:`point ${o} · ${d.length} band neighbors, no island`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.bandLinks},{layer:`lines`,segments:e.addedLinks,color:[1,.45,.2,.95],radius:1.8},{layer:`dots`,positions:e.positions,values:e.cardinality,radius:3.4,range:[0,8]},{layer:`dots`,positions:e.positions,values:e.gained,ramp:`sequential`,range:[0,4],fade:!0,sizeByValue:!0,radius:10}]});export{He as default};