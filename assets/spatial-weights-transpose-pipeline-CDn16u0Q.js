import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{t as a}from"./gpu-sort-DJW-ayr2.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,j as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as f}from"./binary-search-wgsl-KqEjkes6.js";import{a as p}from"./sorted-segment-sums-CXGMYNg_.js";import{t as m}from"./spatial-statistics-writable-dispatches-sx6Zbbgy.js";import{a as h,c as g,t as _}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{c as v,t as y}from"./spatial-weights-PUAK1p6Y.js";import{s as b}from"./spatial-weights-loss-CW3ZOBX8.js";import{o as x}from"./weights-construction-snapshot-BSTQgOz3.js";function S(e){return e?Object.fromEntries(Object.entries(x({status:e}).status).filter(([e])=>e!==`count`&&e!==`requiredCount`)):void 0}function C(t,n,r){let{weights:i,output:a}=r;e(t,!a.status||Object.entries(a.status).every(([e,t])=>e===`inputIncomplete`||!t),`output.status is unsupported for packed transpose except output.status.inputIncomplete; input status is forwarded except count and requiredCount; read offsets[columnCount] for the retained count; use chunked output for capacity destinations`);let o=g(t,i),s=_(i),c=r.columnCount??o;if(!Number.isInteger(c)||c<1)throw Error(`${t} columnCount must be a positive integer`);if(v(t,{...a,status:void 0},`output`)!==c)throw Error(`${t} output.offsets must hold columnCount + 1 entries`);let l=s.reduce((e,t)=>e+t.weights.neighbors.length,0);if(a.neighbors.length<l)throw Error(`${t} output capacity must be >= the input capacity`);if(s[0].isWhole&&s[0].weights.distances&&!a.distances)throw Error(`${t} output.distances is required with weights.distances`);if(a.asymmetricSlots){if(u(a.asymmetricSlots,[`uint32`],`${t} asymmetricSlots`),a.asymmetricSlots.length!==1)throw Error(`${t} asymmetricSlots must hold one uint32 row`);if(o!==c)throw Error(`${t} asymmetricSlots requires square weights`)}a.distances&&(e(t,s.every(e=>!!e.weights.distances),`output.distances requires distances on every input chunk; omit output.distances otherwise`),u(a.distances,[`float32`],`${t} output.distances`));let f=i.information?.transform??`unknown`,p=c===o&&i.information?.symmetric===!0,x=y({...a,status:void 0},{spatialContext:i.spatialContext,information:{rowCount:c,transform:f===`row`||f===`variance`||f===`double`&&!p?`unknown`:f,symmetric:o===c?i.information?.symmetric??`unknown`:`unknown`,hasSelfWeights:i.information?.hasSelfWeights,provenance:{...i.information?.provenance,source:n,criterion:`transpose`}},status:S(i.status)}),C=[typeof r.symmetryTolerance==`object`?r.symmetryTolerance:void 0,...h(i,!0),...Object.values(i.status??{}),...s.flatMap(e=>Object.values(e.weights.status??{}))],w=[a.offsets,a.neighbors,a.weights,a.distances,a.asymmetricSlots];return b(t,{inputIncomplete:a.status?.inputIncomplete},[...C,...w]),d(t,w,C),m(t,{offsets:a.offsets,neighbors:a.neighbors,weights:a.weights,distances:a.distances,asymmetricSlots:a.asymmetricSlots},[[`neighbors`,`weights`,`distances`]]),{rowCount:o,columnCount:c,outputWeights:x}}function w(u,d,m,g,v,y,b){let{weights:x,output:S}=g,{rowCount:C,columnCount:w}=v;e(d,!S.distances||_(x).every(e=>!!e.weights.distances),`output.distances requires distances on every input chunk; restore the source distances or rebuild without the output port`);let E=b?Object.values(b.status):[],D=[...h(x,!0),S.offsets,S.neighbors,S.weights,S.distances,S.asymmetricSlots,...E,typeof g.symmetryTolerance==`object`?g.symmetryTolerance:void 0];for(let e of D)e&&c(u.device,d,`weights or output binding`,n(e).size,`use smaller input or output row chunks`);S.asymmetricSlots&&c(u.device,d,`symmetry rows`,C*4,`use chunked output for a chunked symmetry reduction`),l(d,u,[...h(x,!0),S.offsets,S.neighbors,S.weights,S.distances,S.asymmetricSlots,...E,typeof g.symmetryTolerance==`object`?g.symmetryTolerance:void 0]);let O=_(x),k=!!S.distances&&O.every(e=>e.weights.distances),A=`0xffffffffu`,j=t(u,`${d}-column-counts`,`uint32`,w),M=t(u,`${d}-column-starts`,`uint32`,w),N=t(u,`${d}-column-fill`,`uint32`,w),P=`const COLUMNS: u32 = ${w}u;
const COLUMN_START: u32 = ${b?.rowStart??0}u;
const OUTPUT_CAPACITY: u32 = ${S.neighbors.length}u;`,F=[o(u,{id:`${d}-clear-columns`,operation:m,variant:`clear-columns`,bindings:[{name:`columnCounts`,view:j,type:`u32`,access:`read_write`},{name:`columnFill`,view:N,type:`u32`,access:`read_write`}],invocationCount:w,body:`columnCounts[columnCountsOffset + index] = 0u;
  columnFill[columnFillOffset + index] = 0u;`}),o(u,{id:`${d}-clear-output`,operation:m,variant:k?`clear-output-distances`:`clear-output`,bindings:[{name:`outputNeighbors`,view:S.neighbors,type:`u32`,access:`read_write`},{name:`outputWeights`,view:S.weights,type:`f32`,access:`read_write`},...k?[{name:`outputDistances`,view:S.distances,type:`f32`,access:`read_write`}]:[]],invocationCount:S.neighbors.length,body:`outputNeighbors[outputNeighborsOffset + index] = 0u;
  outputWeights[outputWeightsOffset + index] = 0.0;
  ${k?`outputDistances[outputDistancesOffset + index] = 0.0;`:``}`})],I=O.map(e=>{let n=`${d}${e.idSuffix}`,r=e.weights,i=r.neighbors.length,s=t(u,`${n}-slot-keys`,`uint32`,i),c=t(u,`${n}-slot-indices`,`uint32`,i),l=t(u,`${n}-sorted-keys`,`uint32`,i),f=t(u,`${n}-sorted-slots`,`uint32`,i),h=`${P}
const CHUNK_ROWS: u32 = ${e.rowCount}u;`;return F.push(o(u,{id:`${n}-slot-keys`,operation:m,variant:`slot-keys`,bindings:[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`slotKeys`,view:s,type:`u32`,access:`read_write`},{name:`slotIndices`,view:c,type:`u32`,access:`read_write`}],invocationCount:i,declarations:h,body:`let neighbor = neighbors[neighborsOffset + index];
  let used = index < offsets[offsetsOffset + CHUNK_ROWS] && neighbor >= COLUMN_START && neighbor - COLUMN_START < COLUMNS;
  slotKeys[slotKeysOffset + index] = select(COLUMNS, neighbor - COLUMN_START, used);
  slotIndices[slotIndicesOffset + index] = index;`}),...new a({id:`${n}-sort`,keys:s,values:c,outputKeys:l,outputValues:f,keyBits:p(w)}).getCommandNodes(u),T(u,m,n,`count`,l,i,j)),{dispatch:e,chunkId:n,capacity:i,sortedKeys:l,sortedSlots:f}});if(F.push(...new i({id:`${d}-scan`,input:j,output:M,mode:`exclusive`}).getCommandNodes(u),o(u,{id:`${d}-offsets`,operation:m,variant:`offsets`,bindings:[{name:`columnStarts`,view:M,type:`u32`,access:`read`},{name:`columnCounts`,view:j,type:`u32`,access:`read`},{name:`outputOffsets`,view:S.offsets,type:`u32`,access:`read_write`}],invocationCount:w+1,declarations:P,body:`if (index < COLUMNS) {
    outputOffsets[outputOffsetsOffset + index] = min(columnStarts[columnStartsOffset + index], OUTPUT_CAPACITY);
  } else {
    outputOffsets[outputOffsetsOffset + COLUMNS] =
      min(columnStarts[columnStartsOffset + COLUMNS - 1u] + columnCounts[columnCountsOffset + COLUMNS - 1u], OUTPUT_CAPACITY);
  }`})),b){let e=Object.entries(b.status).filter(([e])=>e===`count`||e===`requiredCount`||e===`overflow`);F.push(o(u,{id:`${d}-status`,operation:m,variant:`status`,bindings:[{name:`columnStarts`,view:M,type:`u32`,access:`read`},{name:`columnCounts`,view:j,type:`u32`,access:`read`},...e.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))],invocationCount:1,declarations:P,body:`let required = columnStarts[columnStartsOffset + COLUMNS - 1u] + columnCounts[columnCountsOffset + COLUMNS - 1u];
  ${b.status.count?`count[countOffset] = min(required, OUTPUT_CAPACITY);`:``}
  ${b.status.requiredCount?`requiredCount[requiredCountOffset] = required;`:``}
  ${b.status.overflow?`overflow[overflowOffset] = u32(required > OUTPUT_CAPACITY);`:``}`}))}for(let{dispatch:e,chunkId:n,capacity:r,sortedKeys:i,sortedSlots:a}of I){let s=e.weights,c=t(u,`${n}-destinations`,`uint32`,r);F.push(o(u,{id:`${n}-destinations`,operation:m,variant:`destinations`,bindings:[{name:`sortedKeys`,view:i,type:`u32`,access:`read`},{name:`columnStarts`,view:M,type:`u32`,access:`read`},{name:`columnFill`,view:N,type:`u32`,access:`read`},{name:`destinations`,view:c,type:`u32`,access:`read_write`}],invocationCount:r,declarations:`${P}
${f(`sortedKeys`)}`,body:`let key = sortedKeys[sortedKeysOffset + index];
  var destination = ${A};
  if (key < COLUMNS) {
    let low = lowerBoundSortedKeys(0u, index, key);
    let candidate = columnStarts[columnStartsOffset + key] + columnFill[columnFillOffset + key] + (index - low);
    if (candidate < OUTPUT_CAPACITY) {
      destination = candidate;
    }
  }
  destinations[destinationsOffset + index] = destination;`}),o(u,{id:`${n}-scatter`,operation:m,variant:k?`scatter-distances`:`scatter`,bindings:[{name:`offsets`,view:s.offsets,type:`u32`,access:`read`},{name:`weights`,view:s.weights,type:`f32`,access:`read`},{name:`sortedSlots`,view:a,type:`u32`,access:`read`},{name:`destinations`,view:c,type:`u32`,access:`read`},{name:`outputNeighbors`,view:S.neighbors,type:`u32`,access:`read_write`},{name:`outputWeights`,view:S.weights,type:`f32`,access:`read_write`},...k?[{name:`distances`,view:s.distances,type:`f32`,access:`read`},{name:`outputDistances`,view:S.distances,type:`f32`,access:`read_write`}]:[]],invocationCount:r,declarations:`const CHUNK_ROWS: u32 = ${e.rowCount}u;
const CHUNK_ROW_START: u32 = ${e.rowStart}u;
${f(`offsets`)}
fn findRow(slot: u32) -> u32 {
  return upperBoundOffsets(0u, CHUNK_ROWS + 1u, slot) - 1u;
}`,body:`let destination = destinations[destinationsOffset + index];
  if (destination != ${A}) {
    let slot = sortedSlots[sortedSlotsOffset + index];
    outputNeighbors[outputNeighborsOffset + destination] = findRow(slot) + CHUNK_ROW_START;
    outputWeights[outputWeightsOffset + destination] = weights[weightsOffset + slot];
    ${k?`outputDistances[outputDistancesOffset + destination] = distances[distancesOffset + slot];`:``}
  }`}),T(u,m,n,`fill`,i,r,N))}if(S.asymmetricSlots){let e=s(u,`${d}-symmetry-parameters`,y);F.push(...e.nodes);let n=t(u,`${d}-row-mismatches`,`uint32`,C);for(let t of O){let r=t.weights;F.push(o(u,{id:`${d}-symmetry-rows${t.idSuffix}`,operation:m,variant:`symmetry-rows`,bindings:[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.weights,type:`f32`,access:`read`},{name:`transposeOffsets`,view:S.offsets,type:`u32`,access:`read`},{name:`transposeNeighbors`,view:S.neighbors,type:`u32`,access:`read`},{name:`transposeWeights`,view:S.weights,type:`f32`,access:`read`},{name:`rowMismatches`,view:n,type:`u32`,access:`read_write`},{name:`tolerance`,view:e.parameters,type:`f32`,access:`read`}],invocationCount:t.rowCount,declarations:`${P}
const CHUNK_ROW_START: u32 = ${t.rowStart}u;
const NONE: u32 = 0xffffffffu;`,body:`let row = index + CHUNK_ROW_START;
  var first = offsets[offsetsOffset + index];
  let firstEnd = offsets[offsetsOffset + index + 1u];
  var second = transposeOffsets[transposeOffsetsOffset + row];
  let secondEnd = transposeOffsets[transposeOffsetsOffset + row + 1u];
  var mismatches = 0u;
  loop {
    while (first < firstEnd && neighbors[neighborsOffset + first] >= COLUMNS) {
      first++;
    }
    if (first >= firstEnd && second >= secondEnd) {
      break;
    }
    let firstColumn = select(NONE, neighbors[neighborsOffset + first], first < firstEnd);
    let secondColumn = select(
      NONE,
      transposeNeighbors[transposeNeighborsOffset + second],
      second < secondEnd
    );
    if (firstColumn == secondColumn) {
      if (abs(weights[weightsOffset + first] - transposeWeights[transposeWeightsOffset + second]) > tolerance[toleranceOffset]) {
        mismatches++;
      }
      first++;
      second++;
    } else if (firstColumn < secondColumn) {
      mismatches++;
      first++;
    } else {
      mismatches++;
      second++;
    }
  }
  rowMismatches[rowMismatchesOffset + row] = mismatches;`}))}F.push(...new r({id:`${d}-symmetry-total`,input:n,output:S.asymmetricSlots,operation:`sum`}).getCommandNodes(u))}return F}function T(e,t,n,r,i,a,s){return o(e,{id:`${n}-${r}-columns`,operation:t,variant:`column-counts`,bindings:[{name:`sortedKeys`,view:i,type:`u32`,access:`read`},{name:`columnTarget`,view:s,type:`u32`,access:`read_write`}],invocationCount:s.length,declarations:f(`sortedKeys`),body:`let low = lowerBoundSortedKeys(0u, ${a}u, index);
  let upper = upperBoundSortedKeys(low, ${a}u, index);
  columnTarget[columnTargetOffset + index] += upper - low;`})}export{w as n,C as r,S as t};