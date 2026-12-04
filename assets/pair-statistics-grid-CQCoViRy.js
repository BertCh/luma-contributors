import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{t as a}from"./gpu-sort-DJW-ayr2.js";import{b as o,p as s,s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as u}from"./point-neighbor-grid-index-VRPoS6gn.js";import{_ as d,f,j as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m,n as h}from"./sorted-segment-sums-CXGMYNg_.js";import{n as g}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as _}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as v,n as y,o as b}from"./study-window-wgsl-b-lhXA3-.js";import{o as x,p as S}from"./wgsl-common-BKrfDSni.js";function C(e){return Math.min(f(e,12),2**24-1)}function w(e,t,n){d(e,`positions length`,n,1,C(t))}var T=4096;function E(t,r){p(r.positions,[`float32x2`],`${t} positions`),p(r.parameters,[`float32`],`${t} parameters`);let i=r.positions.length;d(t,`positions length`,i,1,2**24-1),e(t,r.parameters.length>=r.parameterLength,`parameters length ${r.parameters.length} must hold at least ${r.parameterLength} float32 values`);let[a,o]=r.gridSize;return e(t,Number.isInteger(a)&&Number.isInteger(o)&&a>=1&&o>=1&&a*o<2**24,`gridSize must be two positive integers with columns * rows < 2^24 (16777216)`),r.values&&(p(r.values,[`float32`],`${t} values`),e(t,r.values.length===i,`values length ${r.values.length} must equal positions length (${i})`)),r.mask&&(n(r.mask,`${t} mask`),e(t,r.mask.length===i,`mask length ${r.mask.length} must equal positions length (${i})`)),i}var D=`
${S}
// A runtime operand keeps the quiet-NaN bit pattern out of constant evaluation.
${x}

fn getOrderedFloatKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn getOrderedFloatValue(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}
`;function O(e,t=!1,n=!1){return`
const COLUMNS: u32 = ${e[0]}u;
const ROWS: u32 = ${e[1]}u;
const CELL_COUNT: u32 = ${e[0]*e[1]}u;
const CELL_MARGIN: f32 = 1.0009765625;

struct Lattice {
  valid: bool,
  minimumX: f32,
  minimumY: f32,
  maximumX: f32,
  maximumY: f32,
  cellWidth: f32,
  cellHeight: f32,
  columns: u32,
  rows: u32,
  maximumDistance: f32,
  radiusSquared: f32
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn readLattice() -> Lattice {
  var lattice: Lattice;
  lattice.cellWidth = 1.0;
  lattice.cellHeight = 1.0;
  lattice.columns = 1u;
  lattice.rows = 1u;
  lattice.radiusSquared = 0.0;
  let minimumX = readParameter(0u);
  let minimumY = readParameter(1u);
  let maximumX = readParameter(2u);
  let maximumY = readParameter(3u);
  let radius = readParameter(4u);
  let width = maximumX - minimumX;
  let height = maximumY - minimumY;
  let radiusSquared = ${n?`0.0`:`radius * radius`};
  let cellRadius = ${n?`radius`:`radius * CELL_MARGIN`};
  lattice.valid =
    isFiniteValue(minimumX) && isFiniteValue(minimumY) && isFiniteValue(maximumX) &&
    ${t?`isFiniteValue(maximumY) && isFiniteValue(radius) &&`:`isFiniteValue(maximumY) && isFiniteValue(radius) && isFiniteValue(width) &&
    isFiniteValue(height) && isFiniteValue(radiusSquared) && isFiniteValue(cellRadius) &&`}
    radius > 0.0 && width >= 0.0 && height >= 0.0;
  if (!lattice.valid) {
    return lattice;
  }
  lattice.minimumX = minimumX;
  lattice.minimumY = minimumY;
  lattice.maximumX = maximumX;
  lattice.maximumY = maximumY;${t?`
  lattice.maximumDistance = radius;
  lattice.radiusSquared = radiusSquared;
  // Keep all candidates when a finite-input lattice cannot represent its extent or radius.
  // Single-cell lookups below avoid subtracting the overflowing bounds again.
  if (!isFiniteValue(width) || !isFiniteValue(height) || !isFiniteValue(radiusSquared)) {
    return lattice;
  }`:``}
  lattice.cellWidth = max(width / f32(COLUMNS), cellRadius);
  lattice.cellHeight = max(height / f32(ROWS), cellRadius);
  lattice.columns = min(COLUMNS - 1u, u32(floor(width / lattice.cellWidth))) + 1u;
  lattice.rows = min(ROWS - 1u, u32(floor(height / lattice.cellHeight))) + 1u;
${t?``:`  lattice.maximumDistance = radius;
  lattice.radiusSquared = radiusSquared;
`}  return lattice;
}

fn isPointValid(lattice: Lattice, x: f32, y: f32) -> bool {
  return lattice.valid && isFiniteValue(x) && isFiniteValue(y) &&
    x >= lattice.minimumX && x <= lattice.maximumX &&
    y >= lattice.minimumY && y <= lattice.maximumY;
}

fn getCellColumn(lattice: Lattice, x: f32) -> u32 {
${t?`  if (lattice.columns == 1u) { return 0u; }
`:``}  return min(u32(floor((x - lattice.minimumX) / lattice.cellWidth)), lattice.columns - 1u);
}

fn getCellRow(lattice: Lattice, y: f32) -> u32 {
${t?`  if (lattice.rows == 1u) { return 0u; }
`:``}  return min(u32(floor((y - lattice.minimumY) / lattice.cellHeight)), lattice.rows - 1u);
}

${D}
`}function k(e,n){let r=t(e,`${n.id}-window-parameters`,`float32`,n.parameterLength);return{parameters:r,nodes:[c(e,{id:`${n.id}-window-parameters`,operation:n.operation,variant:`window-parameters`,bindings:[{name:`sourceParameters`,view:n.parameters,type:`u32`,access:`read`},y(n.window),{name:`parameters`,view:r,type:`u32`,access:`read_write`}],invocationCount:n.parameterLength,declarations:`${g}
${_}
${v(b(n.window))}`,body:`var value = sourceParameters[sourceParametersOffset + index];
  if (index < 4u) {
    value = select(0x7fc00000u, bitcast<u32>(studyWindowSummaryValue(index)), isStudyWindowUsable());
  }
  parameters[parametersOffset + index] = value;`})]}}function A(e,n){let{id:l,operation:d,positions:f,values:p,parameters:h,gridSize:x,mask:S,studyWindow:C}=n,w=f.length,E=x[0]*x[1],k=O(x,n.legacyLattice,n.cellSizeHintOnly),A=[],j=t(e,`${l}-cell-keys`,`uint32`,w),N=t(e,`${l}-row-ids`,`uint32`,w),P=n.legacyIndex?void 0:u(e,{id:l,cellKeys:j,sourceRows:N,cellCount:E,rowCount:w}),F=P?.cellOffsets??t(e,`${l}-cell-offsets`,`uint32`,E+1),I=P?.sortedRows??t(e,`${l}-sorted-rows`,`uint32`,w),L=p?t(e,`${l}-value-terms`,`float32`,w):void 0;if(A.push(c(e,{id:`${l}-cell-keys`,operation:d,variant:`cell-keys`,bindings:[...C?[y(C)]:[],{name:`positions`,view:f,type:`f32`,access:`read`},{name:`parameters`,view:h,type:`f32`,access:`read`},...p?[{name:`values`,view:p,type:`f32`,access:`read`}]:[],...S?[{name:`mask`,view:S,type:`u32`,access:`read`}]:[],{name:`cellKeys`,view:j,type:`u32`,access:`read_write`},{name:`rowIds`,view:N,type:`u32`,access:`read_write`},...L?[{name:`valueTerms`,view:L,type:`f32`,access:`read_write`}]:[]],invocationCount:w,declarations:C?`${k}
${g}
${_}
${v(b(C))}`:k,body:`let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let included = ${S?`mask[maskOffset + index] != 0u`:`true`};
  ${p?`let value = values[valuesOffset + index];`:``}
  let valid = included && ${p?`isFiniteValue(value) &&`:``} isPointValid(lattice, x, y)${C?` && isInsideStudyWindow(vec2f(x, y))`:``};
  var key = CELL_COUNT;
  if (valid) {
    key = getCellRow(lattice, y) * lattice.columns + getCellColumn(lattice, x);
  }
  cellKeys[cellKeysOffset + index] = key;
  rowIds[rowIdsOffset + index] = index;
  ${p?`valueTerms[valueTermsOffset + index] = select(0.0, value, valid);`:``}`}),...P?.nodes??(()=>{let n=t(e,`${l}-cell-counts`,`uint32`,E),o=t(e,`${l}-sorted-keys`,`uint32`,w);return[...new r({id:`${l}-cell-counts`,keys:j,output:n}).getCommandNodes(e),...new i({id:`${l}-cell-scan`,input:n,output:F,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${l}-cell-total`,operation:d,variant:`cell-total`,bindings:[{name:`counts`,view:n,type:`u32`,access:`read`},{name:`cellOffsets`,view:F,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LAST_CELL: u32 = ${E-1}u;`,body:`cellOffsets[cellOffsetsOffset + LAST_CELL + 1u] =
    cellOffsets[cellOffsetsOffset + LAST_CELL] + counts[countsOffset + LAST_CELL];`}),...new a({id:`${l}-cell-sort`,keys:j,values:N,outputKeys:o,outputValues:I,keyBits:m(E)}).getCommandNodes(e)]})()),!p||!L)return{nodes:A,sortedRows:I,cellOffsets:F,cellKeys:j};let R=Math.ceil(w/T),z=t(e,`${l}-block-offsets`,`uint32`,R+1),B=t(e,`${l}-total-offsets`,`uint32`,2),V=t(e,`${l}-value-partials`,`float32`,R),H=t(e,`${l}-value-total`,`float32`,1),U=t(e,`${l}-square-terms`,`float32`,w),W=t(e,`${l}-square-partials`,`float32`,R),G=t(e,`${l}-square-total`,`float32`,1),K=t(e,`${l}-extremes`,`uint32`,2),q=w+6,{statisticsScratch:J}=n,Y=J===void 0?t(e,`${l}-statistics`,`float32`,q):o(e,`${J.ownerId}-internal-statistics`,`float32`,q,{recordedId:e.id===J.recordedGraphId&&s(e)?`${J.ownerId}-statistics`:void 0}),X=`const MOMENTS: u32 = ${w}u;
const CELL_COUNT: u32 = ${E}u;`;return A.push(c(e,{id:`${l}-block-offsets`,operation:d,variant:`block-offsets`,bindings:[{name:`blockOffsets`,view:z,type:`u32`,access:`read_write`},{name:`totalOffsets`,view:B,type:`u32`,access:`read_write`},{name:`extremes`,view:K,type:`u32`,access:`read_write`}],invocationCount:R+1,declarations:`const ROW_COUNT: u32 = ${w}u;
const BLOCK_ROWS: u32 = ${T}u;
const BLOCK_COUNT: u32 = ${R}u;`,body:`blockOffsets[blockOffsetsOffset + index] = min(index * BLOCK_ROWS, ROW_COUNT);
  if (index == 0u) {
    totalOffsets[totalOffsetsOffset] = 0u;
    totalOffsets[totalOffsetsOffset + 1u] = BLOCK_COUNT;
    // Ordered keys: 0xffffffff is above every finite key, 0 below every finite key.
    extremes[extremesOffset] = 0xffffffffu;
    extremes[extremesOffset + 1u] = 0u;
  }`}),...M(e,{id:`${l}-value-sum`,operation:d,input:L,partials:V,output:H,blockOffsets:z,totalOffsets:B}),c(e,{id:`${l}-moments-mean`,operation:d,variant:`moments-mean`,bindings:[{name:`cellOffsets`,view:F,type:`u32`,access:`read`},{name:`valueTotal`,view:H,type:`f32`,access:`read`},{name:`statistics`,view:Y,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${X}
${D}`,body:`let count = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  statistics[statisticsOffset + MOMENTS] = count;
  statistics[statisticsOffset + MOMENTS + 1u] =
    select(getQuietNaN(index), valueTotal[valueTotalOffset] / count, count >= 1.0);`}),c(e,{id:`${l}-center`,operation:d,variant:`center`,bindings:[{name:`values`,view:p,type:`f32`,access:`read`},{name:`cellKeys`,view:j,type:`u32`,access:`read`},{name:`statistics`,view:Y,type:`f32`,access:`read_write`},{name:`squareTerms`,view:U,type:`f32`,access:`read_write`},{name:`extremes`,view:K,type:`atomic<u32>`,access:`read_write`}],invocationCount:w,declarations:`${X}
${D}`,body:`let valid = cellKeys[cellKeysOffset + index] < CELL_COUNT;
  let value = values[valuesOffset + index];
  let centered = value - statistics[statisticsOffset + MOMENTS + 1u];
  // Excluded rows store quiet NaN, which every later kernel reads as "not included".
  statistics[statisticsOffset + index] = select(getQuietNaN(index), centered, valid);
  squareTerms[squareTermsOffset + index] = select(0.0, centered * centered, valid);
  if (valid) {
    let key = getOrderedFloatKey(value);
    atomicMin(&extremes[extremesOffset], key);
    atomicMax(&extremes[extremesOffset + 1u], key);
  }`}),...M(e,{id:`${l}-square-sum`,operation:d,input:U,partials:W,output:G,blockOffsets:z,totalOffsets:B}),c(e,{id:`${l}-moments`,operation:d,variant:`moments`,bindings:[{name:`squareTotal`,view:G,type:`f32`,access:`read`},{name:`extremes`,view:K,type:`u32`,access:`read`},{name:`statistics`,view:Y,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${X}
${D}`,body:`let count = statistics[statisticsOffset + MOMENTS];
  let mean = statistics[statisticsOffset + MOMENTS + 1u];
  let hasRows = count >= 1.0;
  let minimum = select(getQuietNaN(index), getOrderedFloatValue(extremes[extremesOffset]), hasRows);
  let maximum = select(getQuietNaN(index), getOrderedFloatValue(extremes[extremesOffset + 1u]), hasRows);
  statistics[statisticsOffset + MOMENTS + 2u] = select(getQuietNaN(index), squareTotal[squareTotalOffset], hasRows);
  statistics[statisticsOffset + MOMENTS + 3u] = minimum;
  statistics[statisticsOffset + MOMENTS + 4u] = maximum;
  statistics[statisticsOffset + MOMENTS + 5u] = max(maximum - mean, mean - minimum);`})),{nodes:A,sortedRows:I,cellOffsets:F,cellKeys:j,statistics:Y}}function j(e,n){let{id:r,operation:i,positions:a,sortedRows:o,cellOffsets:s,gridSize:l}=n,u=a.length,d=t(e,`${r}-sorted-points`,`uint32`,u*3);return{sortedPoints:d,nodes:[c(e,{id:`${r}-sorted-points`,operation:i,variant:`sorted-points`,bindings:[{name:`positions`,view:a,type:`f32`,access:`read`},{name:`sortedRows`,view:o,type:`u32`,access:`read`},{name:`cellOffsets`,view:s,type:`u32`,access:`read`},{name:`sortedPoints`,view:d,type:`u32`,access:`read_write`}],invocationCount:u,declarations:`const CELL_COUNT: u32 = ${l[0]*l[1]}u;`,body:`if (index >= cellOffsets[cellOffsetsOffset + CELL_COUNT]) {
    return;
  }
  let row = sortedRows[sortedRowsOffset + index];
  sortedPoints[sortedPointsOffset + index * 3u] = bitcast<u32>(positions[positionsOffset + row * 2u]);
  sortedPoints[sortedPointsOffset + index * 3u + 1u] = bitcast<u32>(positions[positionsOffset + row * 2u + 1u]);
  sortedPoints[sortedPointsOffset + index * 3u + 2u] = row;`})]}}function M(e,t){return[h(e,{id:`${t.id}-blocks`,operation:t.operation,segmentCount:t.partials.length,input:t.input,segmentOffsets:t.blockOffsets,output:t.partials}),h(e,{id:`${t.id}-total`,operation:t.operation,segmentCount:1,input:t.partials,segmentOffsets:t.totalOffsets,output:t.output})]}function N(e,n){let{id:r,operation:i,input:a,output:o}=n,s=a.length,l=Math.max(1,Math.ceil(s/T)),u=t(e,`${r}-block-offsets`,`uint32`,l+1),d=t(e,`${r}-total-offsets`,`uint32`,2),f=t(e,`${r}-partials`,`float32`,l);return[c(e,{id:`${r}-block-offsets`,operation:i,variant:`block-offsets`,bindings:[{name:`blockOffsets`,view:u,type:`u32`,access:`read_write`},{name:`totalOffsets`,view:d,type:`u32`,access:`read_write`}],invocationCount:l+1,declarations:`const ROW_COUNT: u32 = ${s}u;
const BLOCK_ROWS: u32 = ${T}u;
const BLOCK_COUNT: u32 = ${l}u;`,body:`blockOffsets[blockOffsetsOffset + index] = min(index * BLOCK_ROWS, ROW_COUNT);
  if (index == 0u) {
    totalOffsets[totalOffsetsOffset] = 0u;
    totalOffsets[totalOffsetsOffset + 1u] = BLOCK_COUNT;
  }`}),...M(e,{id:`${r}-sum`,operation:i,input:a,partials:f,output:o,blockOffsets:u,totalOffsets:d})]}function P(e,t,n,r){return l(e,{id:t,operation:n,view:r,type:`u32`,value:`0u`})}export{O as a,k as c,A as i,E as l,P as n,j as o,C as r,N as s,D as t,w as u};