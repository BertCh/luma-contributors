import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,I as n,M as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as d}from"./spatial-context-DmS4L1rK.js";import{d as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./binary-search-wgsl-KqEjkes6.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{t as _}from"./gpu-sort-DJW-ayr2.js";import{a as v,d as y,s as b,t as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S}from"./define-run-CmSjKmXo.js";import{s as C,t as w}from"./shape-segments-C12eHnty.js";import{nf as T}from"./entry-preview-BpX85BBF.js";var E=`GPULabelConflictGraph`,D=16384,O=1048576,k=16384,A=2**-60,j=2**60;function M({cellSize:e,gridOrigin:t=[0,0]}){let n=j;return u(E,`cellSize`,e,A,n),u(E,`gridOrigin[0]`,t[0],-n,n),u(E,`gridOrigin[1]`,t[1],-n,n),new Float32Array([e,t[0],t[1]])}var N=16,P=`const MISSING: u32 = 0xffffffffu;`,F=`
const GRID_FALLBACK: u32 = 0x40000000u;
const INVALID_BOX: u32 = 0x80000000u;
`,ee=`
const MINIMUM_CELL_SIZE_BITS: u32 =
  bitcast<u32>(${A.toExponential()}f);
const MAXIMUM_PARAMETER_BITS: u32 =
  bitcast<u32>(${j.toExponential()}f);

fn parametersAreUsable() -> bool {
  let cellSize = parameters[parametersOffset];
  let originX = parameters[parametersOffset + 1u] & 0x7fffffffu;
  let originY = parameters[parametersOffset + 2u] & 0x7fffffffu;
  return cellSize >= MINIMUM_CELL_SIZE_BITS && cellSize <= MAXIMUM_PARAMETER_BITS &&
    originX <= MAXIMUM_PARAMETER_BITS && originY <= MAXIMUM_PARAMETER_BITS;
}
`,I=`
const CELL_AXIS_BITS: u32 = 15u;
const CELL_AXIS_MASK: u32 = 0x7fffu;
const CELL_HASH_MASK: u32 = 0x3fffffffu;
const CELLS_PER_AXIS: u32 = 4u;
const ENTRIES_PER_BOX: u32 = ${N}u;

fn packCell(cell: vec2u) -> u32 {
  return cell.x | (cell.y << CELL_AXIS_BITS);
}

fn unpackCell(packed: u32) -> vec2u {
  return vec2u(packed & CELL_AXIS_MASK, packed >> CELL_AXIS_BITS);
}

fn getEntryDelta(slot: u32) -> vec2u {
  return vec2u(slot % CELLS_PER_AXIS, slot / CELLS_PER_AXIS);
}

fn hashCell(cell: vec2u) -> u32 {
  // Odd multiplication modulo 2^30 permutes the packed cells. Different in-range cells
  // have different keys for the entire supported coordinate domain.
  return (packCell(cell) * 37u) & CELL_HASH_MASK;
}
`,L=`
fn getBoxWord(row: u32, component: u32) -> u32 {
  return boxes[boxesOffset + 4u * row + component];
}

fn coordinateKey(word: u32) -> u32 {
  // Both signed zeros are the same endpoint. The remaining IEEE words retain their order
  // through integer comparison, including the finite subnormal coordinates.
  let normalized = select(word, 0u, (word & 0x7fffffffu) == 0u);
  return select(normalized ^ 0x80000000u, ~normalized, (normalized & 0x80000000u) != 0u);
}
`,R=`
${L}
fn getEndpointKey(row: u32, component: u32) -> u32 {
  return coordinateKey(getBoxWord(row, component));
}

fn isConflict(left: u32, right: u32) -> bool {
  if (featureIds[featureIdsOffset + left] == featureIds[featureIdsOffset + right]) {
    return false;
  }
  return getEndpointKey(left, 0u) < getEndpointKey(right, 2u) &&
    getEndpointKey(left, 1u) < getEndpointKey(right, 3u) &&
    getEndpointKey(right, 0u) < getEndpointKey(left, 2u) &&
    getEndpointKey(right, 1u) < getEndpointKey(left, 3u);
}
`,te=`
${P}
${F}
${ee}
${I}
${L}
const CELL_COORDINATE_LIMIT: i32 = ${k}i;
// Two distinct nonzero float32 coordinates of magnitude at least 2^-60 differ
// by at least 2^-84. The upper bound keeps subtraction away from overflow.
const SAFE_MINIMUM_GRID_WORD: u32 = 0x21800000u;
const SAFE_MAXIMUM_GRID_WORD: u32 = 0x71800000u;
// At a quotient magnitude of at most 32768, 1/16 cell exceeds the sum of
// the WGSL subtraction rounding, 2.5 ULP division, and padding rounding errors.
const CELL_ERROR_MARGIN: f32 = 0.0625;

fn isSafeGridOperand(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= SAFE_MINIMUM_GRID_WORD && magnitude <= SAFE_MAXIMUM_GRID_WORD);
}

fn getConservativeCell(word: u32, originWord: u32, cellSize: f32, padding: f32) -> i32 {
  if (!isSafeGridOperand(word) || !isSafeGridOperand(originWord)) {
    return CELL_COORDINATE_LIMIT;
  }
  let delta = bitcast<f32>(word) - bitcast<f32>(originWord);
  if (abs(delta) > (2.0 * f32(CELL_COORDINATE_LIMIT)) * cellSize) {
    return CELL_COORDINATE_LIMIT;
  }
  // Near the origin the sign determines the exact cell. Skipping division keeps
  // a potentially subnormal quotient out of cell assignment.
  if (abs(delta) <= 0.5 * cellSize) {
    return select(0, -1, delta < 0.0);
  }
  return i32(floor(delta / cellSize + padding));
}

fn isFiniteCoordinate(word: u32) -> bool {
  return (word & 0x7fffffffu) < 0x7f800000u;
}

fn getBoxCells(row: u32) -> vec4u {
  let minimumXWord = getBoxWord(row, 0u);
  let minimumYWord = getBoxWord(row, 1u);
  let maximumXWord = getBoxWord(row, 2u);
  let maximumYWord = getBoxWord(row, 3u);
  if (!parametersAreUsable() || featureIds[featureIdsOffset + row] == MISSING ||
      !isFiniteCoordinate(minimumXWord) || !isFiniteCoordinate(minimumYWord) ||
      !isFiniteCoordinate(maximumXWord) || !isFiniteCoordinate(maximumYWord) ||
      coordinateKey(minimumXWord) >= coordinateKey(maximumXWord) ||
      coordinateKey(minimumYWord) >= coordinateKey(maximumYWord)) {
    return vec4u(INVALID_BOX, 0u, 0u, 0u);
  }
  let originX = parameters[parametersOffset + 1u];
  let originY = parameters[parametersOffset + 2u];
  let cellSize = bitcast<f32>(parameters[parametersOffset]);
  let cells = vec4i(
    getConservativeCell(minimumXWord, originX, cellSize, -CELL_ERROR_MARGIN),
    getConservativeCell(minimumYWord, originY, cellSize, -CELL_ERROR_MARGIN),
    getConservativeCell(maximumXWord, originX, cellSize, CELL_ERROR_MARGIN),
    getConservativeCell(maximumYWord, originY, cellSize, CELL_ERROR_MARGIN)
  );
  if (!all(cells >= vec4i(-CELL_COORDINATE_LIMIT)) ||
      !all(cells < vec4i(CELL_COORDINATE_LIMIT))) {
    return vec4u(GRID_FALLBACK, 0u, 0u, 0u);
  }
  let biasedCells = vec4u(cells + vec4i(CELL_COORDINATE_LIMIT));
  if (any(biasedCells.zw - biasedCells.xy >= vec2u(CELLS_PER_AXIS))) {
    return vec4u(GRID_FALLBACK, 0u, 0u, 0u);
  }
  return biasedCells;
}
`,ne=`
let cells = getBoxCells(index);
let hashed = cells.x < GRID_FALLBACK;
boxIndexStates[boxIndexStatesOffset + index] = select(cells.x, packCell(cells.xy), hashed);
if (cells.x == INVALID_BOX) {
  atomicAdd(&invalidCount[invalidCountOffset], 1u);
}
for (var slot = 0u; slot < ENTRIES_PER_BOX; slot++) {
  let entry = index * ENTRIES_PER_BOX + slot;
  let cell = cells.xy + getEntryDelta(slot);
  let occupied = hashed && all(cell <= cells.zw);
  cellKeys[cellKeysOffset + entry] = select(MISSING, hashCell(cell), occupied);
  cellEntries[cellEntriesOffset + entry] = entry;
}
`,re=`
${P}
${F}
${h(`sortedCellKeys`)}
override ENTRY_COUNT: u32;
override ROW_COUNT: u32;
`,ie=`
var count = 0u;
if (index < ENTRY_COUNT) {
  let key = sortedCellKeys[sortedCellKeysOffset + index];
  if (key != MISSING) {
    count = upperBoundSortedCellKeys(index + 1u, ENTRY_COUNT, key) - index - 1u;
  }
} else if (index < ENTRY_COUNT + ROW_COUNT) {
  // Reserve one visit per other candidate only for rows using exact fallback.
  let state = boxIndexStates[boxIndexStatesOffset + index - ENTRY_COUNT];
  count = select(0u, ROW_COUNT - 1u, state == GRID_FALLBACK);
}
visitCounts[visitCountsOffset + index] = count;
`,ae=`
${P}
${F}
${I}
${h(`visitOffsets`)}
${R}
override ENTRY_COUNT: u32;
override ROW_COUNT: u32;

fn getVisit(index: u32) -> vec3u {
  let entryEnd = ENTRY_COUNT + ROW_COUNT;
  if (index >= visitOffsets[visitOffsetsOffset + entryEnd]) {
    return vec3u(ROW_COUNT, 0u, 0u);
  }
  let entry = upperBoundVisitOffsets(0u, entryEnd + 1u, index) - 1u;
  let visitOffset = index - visitOffsets[visitOffsetsOffset + entry];
  if (entry >= ENTRY_COUNT) {
    let fallbackRow = entry - ENTRY_COUNT;
    let otherRow = visitOffset + select(0u, 1u, visitOffset >= fallbackRow);
    let otherState = boxIndexStates[boxIndexStatesOffset + otherRow];
    if (otherState == INVALID_BOX || (otherState == GRID_FALLBACK && otherRow < fallbackRow)) {
      return vec3u(ROW_COUNT, 0u, 0u);
    }
    return vec3u(min(fallbackRow, otherRow), max(fallbackRow, otherRow), GRID_FALLBACK);
  }
  let leftEntry = sortedCellEntries[sortedCellEntriesOffset + entry];
  let rightEntry = sortedCellEntries[sortedCellEntriesOffset + entry + visitOffset + 1u];
  return vec3u(leftEntry / ENTRIES_PER_BOX, rightEntry / ENTRIES_PER_BOX,
    leftEntry % ENTRIES_PER_BOX);
}

fn isCanonicalConflict(visit: vec3u) -> bool {
  if (visit.z == GRID_FALLBACK) {
    return isConflict(visit.x, visit.y);
  }
  let leftMinimum = unpackCell(boxIndexStates[boxIndexStatesOffset + visit.x]);
  let rightMinimum = unpackCell(boxIndexStates[boxIndexStatesOffset + visit.y]);
  // Test the pair in only the lower-left cell of its shared coverage rectangle.
  let cell = leftMinimum + getEntryDelta(visit.z);
  return all(cell == max(leftMinimum, rightMinimum)) && isConflict(visit.x, visit.y);
}
`,oe=`
let visit = getVisit(index);
if (visit.x >= ROW_COUNT) { return; }
if (isCanonicalConflict(visit)) {
  atomicAdd(&pairCounts[pairCountsOffset + visit.x], 1u);
}
`,se=`
let retained = min(pairOffsets[pairOffsetsOffset + ROW_COUNT], PAIR_CAPACITY);
retention[retentionOffset] = MISSING;
retention[retentionOffset + 1u] = MISSING;
retention[retentionOffset + 2u] = 0u;
if (retained != 0u) {
  let lastLeft = upperBoundPairOffsets(0u, ROW_COUNT + 1u, retained - 1u) - 1u;
  retention[retentionOffset] = lastLeft;
  if (retained < pairOffsets[pairOffsetsOffset + lastLeft + 1u]) {
    retention[retentionOffset + 2u] = retained - pairOffsets[pairOffsetsOffset + lastLeft];
  }
}
`,ce=F+R,le=`
if (index == ROW_COUNT) {
  partialFlags[partialFlagsOffset + index] = 0u;
  return;
}
let lastLeft = retention[retentionOffset];
let partialCount = retention[retentionOffset + 2u];
let usableRight = boxIndexStates[boxIndexStatesOffset + index] != INVALID_BOX;
var conflict = false;
if (partialCount != 0u && index > lastLeft && usableRight) {
  conflict = isConflict(lastLeft, index);
}
partialFlags[partialFlagsOffset + index] = select(0u, 1u, conflict);
cursors[cursorsOffset + index] = pairOffsets[pairOffsetsOffset + index];
`,ue=`
let partialCount = retention[retentionOffset + 2u];
if (partialCount != 0u) {
  retention[retentionOffset + 1u] =
    upperBoundPartialOffsets(0u, ROW_COUNT + 1u, partialCount - 1u) - 1u;
}
`,de=`
let visit = getVisit(index);
if (visit.x >= ROW_COUNT) { return; }
let lastLeft = retention[retentionOffset];
let lastRight = retention[retentionOffset + 1u];
if (lastLeft == MISSING || visit.x > lastLeft ||
    (visit.x == lastLeft && visit.y > lastRight) || !isCanonicalConflict(visit)) {
  return;
}
let destination = atomicAdd(&cursors[cursorsOffset + visit.x], 1u);
directedKeys[directedKeysOffset + 2u * destination] = (visit.x << ROW_BITS) | visit.y;
directedKeys[directedKeysOffset + 2u * destination + 1u] = (visit.y << ROW_BITS) | visit.x;
`,fe=`
let edgeCount = 2u * count[countOffset];
let offset = lowerBoundSortedDirectedKeys(0u, edgeCount, index << ROW_BITS);
let end = lowerBoundSortedDirectedKeys(offset, edgeCount, (index + 1u) << ROW_BITS);
if (index == 0u) { offsets[offsetsOffset] = 0u; }
offsets[offsetsOffset + index + 1u] = end;
degrees[degreesOffset + index] = end - offset;
`,pe=`
let pairCount = count[countOffset];
if (index >= 2u * pairCount) { return; }
let key = sortedDirectedKeys[sortedDirectedKeysOffset + index];
let sourceRow = key >> ROW_BITS;
let neighborRow = key & ((1u << ROW_BITS) - 1u);
neighbors[neighborsOffset + index] = neighborRow;
if (sourceRow < neighborRow) {
  let pairStart = pairOffsets[pairOffsetsOffset + sourceRow];
  let pairEnd = min(pairOffsets[pairOffsetsOffset + sourceRow + 1u], pairCount);
  // Within this CSR row all backward neighbors precede every forward neighbor.
  let forwardStart = offsets[offsetsOffset + sourceRow + 1u] - (pairEnd - pairStart);
  let destination = pairStart + index - forwardStart;
  leftRows[leftRowsOffset + destination] = sourceRow;
  rightRows[rightRowsOffset + destination] = neighborRow;
}
`,me=256;function z(e,{id:t,inputs:n,output:r,storedCapacity:i}){let{boxes:o,featureIds:s,parameters:c}=n,{leftRows:l,rightRows:u,degrees:d,offsets:p,neighbors:m,status:S}=r,C=o.length,w=C*N,T=w+C,D={ENTRY_COUNT:w,ROW_COUNT:C},O=E,k=i>0;a(t,`${k?`emit-directed-edges`:`publish-status`} storage bindings (maxStorageBuffersPerShaderStage)`,k?8:7,e.device.limits.maxStorageBuffersPerShaderStage);let A=(n,r)=>f(e,`${t}-${n}`,`uint32`,r),j=(n,r)=>b(e,{...r,id:`${t}-${n}`,operation:O,variant:n}),M=y,F=(e,t)=>y(e,t,`read_write`),I=(e,t)=>({name:e,view:t,type:`atomic<u32>`,access:`read_write`}),L=(n,r,i=`0u`)=>x(e,{id:`${t}-${n}`,operation:O,view:r,type:`u32`,value:i}),R=(n,r,i)=>new g({id:`${t}-${n}`,input:r,output:i}).getCommandNodes(e),z={name:`boxes`,view:o,type:`u32`,access:`read`},B={name:`parameters`,view:c,type:`u32`,access:`read`},V=A(`pair-offsets`,C+1),H=[L(`clear-invalid-count`,S.invalidCount)];if(C===0)return[...H,L(`clear-pair-offsets`,V),...ge()];let U=A(`box-index-states`,C),W=A(`cell-keys`,w),G=A(`cell-entries`,w),K=A(`sorted-cell-keys`,w),q=A(`sorted-cell-entries`,w),J=A(`visit-counts`,T+1),Y=A(`visit-offsets`,T+1),X=A(`pair-counts`,C+1);H.push(j(`prepare-cell-entries`,{invocationCount:C,bindings:[z,M(`featureIds`,s),B,F(`boxIndexStates`,U),F(`cellKeys`,W),F(`cellEntries`,G),I(`invalidCount`,S.invalidCount)],declarations:te,body:ne}),...new _({id:`${t}-sort-cell-entries`,keys:W,values:G,outputKeys:K,outputValues:q,keyBits:31}).getCommandNodes(e),j(`count-visits`,{invocationCount:T+1,bindings:[M(`sortedCellKeys`,K),M(`boxIndexStates`,U),F(`visitCounts`,J)],declarations:re,constants:D,body:ie}),...R(`scan-visits`,J,Y),L(`clear-pair-counts`,X));let Z=C*(C-1)/2*N,Q=Z>0?v(e,{id:`${t}-dispatch-visits`,operation:O,count:Y,countRow:T,maximumItemCount:Z,workgroupSize:me}):void 0,$={invocationCount:Z,workgroupSize:me,condition:Q?.condition,declarations:ae,constants:D},he=[M(`visitOffsets`,Y),M(`sortedCellEntries`,q),M(`boxIndexStates`,U),z,M(`featureIds`,s)];if(Q&&H.push(Q.updateNode,j(`count-pairs`,{...$,bindings:[...he,I(`pairCounts`,X)],body:oe})),H.push(...R(`scan-pairs`,X,V)),k){let n=A(`retention`,3),r=A(`partial-flags`,C+1),a=A(`partial-offsets`,C+1),o=A(`cursors`,C),c=A(`directed-keys`,2*i),f=Math.max(1,Math.ceil(Math.log2(C)));H.push(j(`find-retained-left`,{invocationCount:1,bindings:[M(`pairOffsets`,V),F(`retention`,n)],declarations:P+h(`pairOffsets`)+`override ROW_COUNT: u32; override PAIR_CAPACITY: u32;`,constants:{ROW_COUNT:C,PAIR_CAPACITY:i},body:se}),j(`rank-partial-row`,{invocationCount:C+1,bindings:[M(`retention`,n),M(`boxIndexStates`,U),z,M(`featureIds`,s),M(`pairOffsets`,V),F(`partialFlags`,r),F(`cursors`,o)],declarations:ce+`override ROW_COUNT: u32;`,constants:{ROW_COUNT:C},body:le}),...R(`scan-partial-row`,r,a),j(`find-retained-right`,{invocationCount:1,bindings:[M(`partialOffsets`,a),F(`retention`,n)],declarations:h(`partialOffsets`)+`override ROW_COUNT: u32;`,constants:{ROW_COUNT:C},body:ue}),L(`clear-directed-keys`,c,`0xffffffffu`),j(`emit-directed-edges`,{...$,bindings:[...he,M(`retention`,n),I(`cursors`,o),F(`directedKeys`,c)],declarations:$.declarations+`override ROW_BITS: u32;`,constants:{...$.constants,ROW_BITS:f},body:de}));let g=A(`sorted-directed-keys`,2*i),v=A(`sorted-directed-payload`,2*i);return H.push(...new _({id:`${t}-sort-directed-edges`,keys:c,values:c,outputKeys:g,outputValues:v,keyBits:2*f+1}).getCommandNodes(e),_e(),j(`publish-offsets`,{invocationCount:C,bindings:[M(`sortedDirectedKeys`,g),M(`count`,S.count),F(`offsets`,p),F(`degrees`,d)],declarations:h(`sortedDirectedKeys`)+`override ROW_BITS: u32;`,constants:{ROW_BITS:f},body:fe}),j(`publish-edges`,{invocationCount:2*i,bindings:[M(`sortedDirectedKeys`,g),M(`count`,S.count),M(`pairOffsets`,V),M(`offsets`,p),F(`neighbors`,m),F(`leftRows`,l),F(`rightRows`,u)],declarations:`override ROW_BITS: u32;`,constants:{ROW_BITS:f},body:pe})),H}return[...H,...ge()];function ge(){return[_e(),L(`publish-empty-offsets`,p),L(`publish-empty-degrees`,d)]}function _e(){return j(`publish-status`,{invocationCount:1,bindings:[M(`pairOffsets`,V),B,M(`invalidCount`,S.invalidCount),F(`count`,S.count),F(`requiredCount`,S.requiredCount),F(`overflow`,S.overflow),F(`complete`,S.complete)],declarations:ee+`override ROW_COUNT: u32; override PAIR_CAPACITY: u32;`,constants:{ROW_COUNT:C,PAIR_CAPACITY:i},body:`
let required = pairOffsets[pairOffsetsOffset + ROW_COUNT];
let retained = min(required, PAIR_CAPACITY);
count[countOffset] = retained;
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = select(0u, 1u, retained < required);
complete[completeOffset] = select(0u, 1u,
  retained == required && invalidCount[invalidCountOffset] == 0u && parametersAreUsable());
`})}}var B=[`count`,`requiredCount`,`overflow`,`invalidCount`,`complete`],V=[`leftRows`,`rightRows`,`degrees`,`offsets`,`neighbors`,`status`],H=class{id;spatialContext;estimatedCommandNodeCount=536;inputs;output;maximumPairs;constructor(t){let a=p(t,[`id`,`spatialContext`,`maximumPairs`,`output`]),u=a.id??`label-conflict-graph`;this.id=u,this.spatialContext=d(`${u} spatialContext`,a.spatialContext),this.maximumPairs=a.maximumPairs,o(u,`maximumPairs`,this.maximumPairs,0,O),this.inputs=p(t,[`boxes`,`featureIds`,`parameters`]);let{boxes:f,featureIds:m,parameters:h}=this.inputs,g={id:u,contributor:E};s(f,[`float32x4`],g,`boxes`);let _=f.length;o(u,`boxes length`,_,0,D),s(m,[`uint32`],g,`featureIds`),i(u,`featureIds`,m,_),s(h,[`float32`],g,`parameters`),i(u,`parameters`,h,3),e(u,a.output!=null&&typeof a.output==`object`,`output must contain the pair, CSR and status views`);let v=p(a.output,V);e(u,v.status!=null&&typeof v.status==`object`,`output.status must contain the named uint32 scalar views`),r(u,v.status,B,e=>`output.status.${String(e)} is unsupported; accepted fields are ${B.join(`, `)}`),this.output=Object.freeze({...v,status:p(v.status,B)});let y={leftRows:this.maximumPairs,rightRows:this.maximumPairs,degrees:_,offsets:_+1,neighbors:2*this.maximumPairs},b=this.getOutputViews();for(let[e,t]of Object.entries(b))s(t,[`uint32`],g,e);for(let e of[`leftRows`,`rightRows`,`degrees`,`offsets`,`neighbors`])i(u,`output.${e}`,this.output[e],y[e]);for(let e of B)i(u,`output.status.${e}`,this.output.status[e],1);l(u,b,this.inputs);let x=new Map;for(let[t,r]of Object.entries(b)){let i=n(r);e(u,!x.has(i),`${t} must use a distinct output buffer from ${x.get(i)}`),x.set(i,t)}c(u,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,inputs:r,output:i,maximumPairs:a}=this;m(e,n,{...r,...this.getOutputViews()});let s=r.boxes.length,c=s*(s-1)/2,l=Math.min(a,c),u={"cell visit offsets":s*(N+1)+1,"pair and partial row offsets":s+1,"directed edge sort keys":Math.max(1,2*l)};for(let[r,i]of Object.entries(u)){let a=i*Uint32Array.BYTES_PER_ELEMENT;t(e.device,n,r,a,`reduce boxes length or maximumPairs`),o(n,`${r} buffer byteLength`,a,0,e.device.limits.maxBufferSize)}return z(e,{id:n,inputs:r,output:i,storedCapacity:l})}getOutputViews(){let{leftRows:e,rightRows:t,degrees:n,offsets:r,neighbors:i,status:a}=this.output;return{"output.leftRows":e,"output.rightRows":t,"output.degrees":n,"output.offsets":r,"output.neighbors":i,...Object.fromEntries(B.map(e=>[`output.status.${e}`,a[e]]))}}},U=[.5,.5],W=32,G=[[3,17,10,21,1],[6,19,13,23,2],[5,16,8,20,1],[10,14,15,17,3],[12,15,18,19,4],[16,12,22,16,5],[18,16,25,20,6],[21,18,29,22,7],[24,20,29,24,7],[22,10,27,14,8],[6,9,12,13,9]];function K(e,t,n){let[r,i]=e,a=n/64,o=2/W;return[Math.fround((r-a)*t.width),Math.fround((i-o)*t.height),Math.fround((r+a)*t.width),Math.fround((i+o)*t.height)]}function q(e){return Math.max(6,Math.min(26,Math.round(e*W)))/W}var J=S({parameters:T,rebuildOn:[`maximumPairs`],caption:`Lines connect conflicting boxes. Drag the dashed box to change the overlaps.`,createInputs({world:e}){let t=G.length+1,n=new Float32Array(t*4),r=new Uint32Array(t);for(let[t,[i,a,o,s,c]]of G.entries()){let l=t+1;n.set([i/W*e.width,a/W*e.height,o/W*e.width,s/W*e.height],l*4),r[l]=c}return{boxes:n,featureIds:r,world:e,center:[U[0],1-U[1]]}},build(e,t,{maximumPairs:n}){let r=t.featureIds.length,i=e.upload(`boxes`,`float32x4`,t.boxes),a=e.upload(`feature-ids`,`uint32`,t.featureIds),o=e.upload(`grid`,`float32`,M({cellSize:t.world.height/4})),s=e.allocate(`left-rows`,`uint32`,n),c=e.allocate(`right-rows`,`uint32`,n),l=e.allocate(`count`,`uint32`,1),u=e.allocate(`required-count`,`uint32`,1);e.graph.add(new H({boxes:i.view,featureIds:a.view,parameters:o.view,maximumPairs:n,output:{leftRows:s.view,rightRows:c.view,degrees:e.allocate(`degrees`,`uint32`,r).view,offsets:e.allocate(`offsets`,`uint32`,r+1).view,neighbors:e.allocate(`neighbors`,`uint32`,2*n).view,status:{count:l.view,requiredCount:u.view,overflow:e.allocate(`overflow`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}}));let d=e.allocate(`conflict-links`,`float32x4`,n);return C(e,{id:`draw-conflict-links`,invocationCount:n,bindings:[{name:`boxes`,buffer:i,access:`read`},{name:`leftRows`,buffer:s,access:`read`},{name:`rightRows`,buffer:c,access:`read`},{name:`pairCount`,buffer:l,access:`read`},{name:`links`,buffer:d,access:`read_write`}],body:`if (index >= pairCount[pairCountOffset]) { return; }
  let left = boxesOffset + 4u * leftRows[leftRowsOffset + index];
  let right = boxesOffset + 4u * rightRows[rightRowsOffset + index];
  let link = linksOffset + 4u * index;
  links[link] = (boxes[left] + boxes[left + 2u]) * 0.5;
  links[link + 1u] = (boxes[left + 1u] + boxes[left + 3u]) * 0.5;
  links[link + 2u] = (boxes[right] + boxes[right + 2u]) * 0.5;
  links[link + 3u] = (boxes[right + 1u] + boxes[right + 3u]) * 0.5;`}),{outputs:{outlines:w(e,`candidates`,i),links:d,count:l,requiredCount:u},update(e){t.boxes.set(K(t.center,t.world,e.boxWidth)),i.write(t.boxes)}}},interaction:{kind:`drag`,hint:`move the box`,rest:U,resolve(e,{inputs:t,values:n,outputs:r,peek:i}){let a=[q(e.unitX),q(1-e.unitY)],o=a[0]!==t.center[0]||a[1]!==t.center[1];t.center=a;let[s,c,l,u]=K(a,t.world,n.boxWidth),d=i(r.count)?.[0],f=i(r.requiredCount)?.[0];return{rerun:o,glyphs:[{shape:`box`,minimum:[s,c],maximum:[l,u],dashed:!0}],readout:`${d??`…`}/${f??`…`} conflicts kept`}}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.outlines,radius:1.2},{layer:`lines`,segments:e.links,count:e.count,radius:5,color:[...t.categories[1],1]}]});export{J as default};