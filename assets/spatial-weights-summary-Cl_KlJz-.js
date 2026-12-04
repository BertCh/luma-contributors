import{d as e,h as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./statistics-kernel-node-DbH0yRV-.js";import{s as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as i}from"./spatial-weights-parameters-9JVKl6hV.js";import{C as a,D as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./slot-grouping-DoCTO5oV.js";import{t as f}from"./spatial-weights-suppression-Oeo1DgCV.js";import{u as p}from"./spatial-weights-loss-CW3ZOBX8.js";import{a as m,o as h}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as g}from"./spatial-statistics-writable-dispatches-sx6Zbbgy.js";import{t as _}from"./spatial-weights-aliases-KVlzJVdO.js";import{r as v}from"./spatial-weights-PUAK1p6Y.js";import{a as y,c as b,t as x}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{n as S}from"./define-run-CmSjKmXo.js";import{f as C,r as w}from"./inputs-whB07slW.js";import{o as T}from"./text-fVlFSh6m.js";import{M as E,N as D}from"./pointer-overlay-BrluZLp7.js";import{wi as O}from"./entry-preview-BpX85BBF.js";import{t as k}from"./labels-BymUYkjU.js";import{m as A,n as j,r as M,w as N,y as P}from"./weights-D9RRnpbk.js";var F=`GPUSpatialWeightsSummary`,I=4096,L=256,R={statistics:{s0:0,s1:1,s2:2,length:3},counts:{slots:0,asymmetricSlots:1,isolates:2,minimumCardinality:3,maximumCardinality:4,emptyRows:5,length:6}},z=class{id;props;toleranceValues;constructor(e){e=m(e,[`id`,`weights`,`output`,`symmetryTolerance`]),e=Object.freeze({...e,weights:h(e.weights),output:m(e.output,[`statistics`,`counts`,`cardinality`])});let t=e.id??`spatial-weights-summary`;this.id=t,this.props=e;let n=b(t,e.weights);if(p(t,[e.weights]),c(e.output.statistics,[`float32`],`${t} statistics`),e.output.statistics.length<R.statistics.length)throw Error(`${t} statistics must hold at least 3 values`);if(c(e.output.counts,[`uint32`],`${t} counts`),e.output.counts.length<R.counts.length)throw Error(`${t} counts must hold at least 6 values`);if(e.output.cardinality&&(c(e.output.cardinality,[`uint32`],`${t} cardinality`),e.output.cardinality.length!==n))throw Error(`${t} cardinality length must equal the weights row count`);let r=e.symmetryTolerance??0;typeof r==`number`?(u(t,`symmetryTolerance`,r,0),this.toleranceValues=i({symmetryTolerance:r})):(c(r,[`float32`],`${t} symmetryTolerance`),s(t,`symmetryTolerance.length`,r.length,1)),l(t,[e.output.statistics,e.output.counts,e.output.cardinality],[...y(e.weights),...p(t,[e.weights]),typeof e.symmetryTolerance==`object`?e.symmetryTolerance:void 0]),g(t,e.output,[[`statistics`,`counts`]]);let a=[e.weights.status,...x(e.weights).map(e=>e.weights.status)];_(t,e.output,Object.fromEntries(a.flatMap((e,t)=>Object.entries(e??{}).map(([e,n])=>[`input status ${t}.${e}`,n]))))}getCommandNodes(i){let{id:s,props:c}=this,{statistics:l,counts:u}=c.output,p=x(c.weights),m=!p[0].isWhole,h=p[0].weights;o(s,i,[...y(c.weights),l,u,c.output.cardinality,typeof c.symmetryTolerance==`object`?c.symmetryTolerance:void 0]),typeof c.symmetryTolerance==`object`&&a(i.device,s,`symmetryTolerance binding`,t(c.symmetryTolerance).size,`use a smaller packed symmetryTolerance view`);let g=p.reduce((e,t)=>e+t.rowCount,0),_=h.neighbors.length;a(i.device,s,`symmetry state`,(g+1)*4,`use fewer weights rows`);let b=r(i,`${s}-parameters`,this.toleranceValues??c.symmetryTolerance),S=b.parameters,C=(t,n,r)=>e(i,`${s}-${t}`,n,r),w=C(`column-sums`,`float32`,g),T=C(`row-sums`,`float32`,g),E=C(`s1-partials`,`float32`,g),D=C(`s2-partials`,`float32`,g),O=C(`symmetry-state`,`uint32`,g+1),k=i.createDataView(O.buffer,{format:`uint32`,length:g,byteOffset:4}),A=C(`isolates`,`uint32`,g),j=c.output.cardinality??C(`cardinality`,`uint32`,g),M=C(`chunk-slot-counts`,`uint32`,p.length),N=`const ROWS: u32 = ${g}u;`,P=m?this.getChunkedRowNodes(i,{dispatches:p,rows:g,tolerance:S,symmetryState:O,view:C,columnSums:w,rowSums:T,s1Partials:E,s2Partials:D,asymmetric:k,isolates:A,cardinality:j,chunkSlotCounts:M}):(()=>{let e=C(`slot-keys`,`uint32`,_),t=C(`slot-indices`,`uint32`,_),r=C(`column-offsets`,`uint32`,g+1),a=d(i,{id:`${s}-columns`,operation:F,slotKeys:e,slotIndices:t,columns:g,columnOffsets:r});return[n(i,{id:`${s}-slot-keys`,operation:F,variant:`slot-keys`,bindings:[{name:`offsets`,view:h.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:h.neighbors,type:`u32`,access:`read`},{name:`slotKeys`,view:e,type:`u32`,access:`read_write`},{name:`slotIndices`,view:t,type:`u32`,access:`read_write`}],invocationCount:_,declarations:N,body:`let neighbor = neighbors[neighborsOffset + index];
  let used = index < offsets[offsetsOffset + ROWS] && neighbor < ROWS;
  slotKeys[slotKeysOffset + index] = select(ROWS, neighbor, used);
  slotIndices[slotIndicesOffset + index] = index;`}),...a.nodes,n(i,{id:`${s}-column-sums`,operation:F,variant:`column-sums`,bindings:[{name:`columnOffsets`,view:r,type:`u32`,access:`read`},{name:`sortedSlots`,view:a.sortedSlots,type:`u32`,access:`read`},{name:`weights`,view:h.weights,type:`f32`,access:`read`},{name:`columnSums`,view:w,type:`f32`,access:`read_write`}],invocationCount:g,body:`var sum = 0.0;
  for (var position = columnOffsets[columnOffsetsOffset + index];
      position < columnOffsets[columnOffsetsOffset + index + 1u]; position++) {
    sum += weights[weightsOffset + sortedSlots[sortedSlotsOffset + position]];
  }
  columnSums[columnSumsOffset + index] = sum;`}),n(i,{id:`${s}-rows`,operation:F,variant:`rows`,bindings:[{name:`offsets`,view:h.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:h.neighbors,type:`u32`,access:`read`},{name:`weights`,view:h.weights,type:`f32`,access:`read`},{name:`rowSums`,view:T,type:`f32`,access:`read_write`},{name:`s1Partials`,view:E,type:`f32`,access:`read_write`},{name:`asymmetric`,view:k,type:`u32`,access:`read_write`},{name:`cardinality`,view:j,type:`u32`,access:`read_write`},{name:`tolerance`,view:S,type:`f32`,access:`read`}],invocationCount:g,declarations:`${N}
const CAPACITY: u32 = ${_}u;
const MISSING: f32 = -1.0;

// Weight w_row,column by binary search of the ascending neighbor IDs of row, or MISSING.
fn findWeight(row: u32, column: u32) -> f32 {
  var low = offsets[offsetsOffset + row];
  let end = offsets[offsetsOffset + row + 1u];
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (neighbors[neighborsOffset + middle] < column) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && neighbors[neighborsOffset + low] == column) {
    return weights[weightsOffset + low];
  }
  return MISSING;
}`,body:`var sum = 0.0;
  var s1 = 0.0;
  var unmatched = 0u;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    sum += weight;
    var reverse = MISSING;
    if (neighbor < ROWS) {
      reverse = findWeight(neighbor, index);
    }
    if (reverse == MISSING) {
      s1 += 2.0 * weight * weight;
      unmatched++;
    } else {
      s1 += (weight + reverse) * (weight + reverse);
      if (abs(weight - reverse) > tolerance[toleranceOffset]) {
        unmatched++;
      }
    }
  }
  // Cardinality counts active slots only (the shared neighbor definition).
  var activeCount = 0u;
  ${v(`true`,`activeCount++;`)}
  cardinality[cardinalityOffset + index] = activeCount;
  rowSums[rowSumsOffset + index] = sum;
  s1Partials[s1PartialsOffset + index] = s1;
  asymmetric[asymmetricOffset + index] = unmatched;`}),n(i,{id:`${s}-rows-final`,operation:F,variant:`rows-final`,bindings:[{name:`offsets`,view:h.offsets,type:`u32`,access:`read`},{name:`rowSums`,view:T,type:`f32`,access:`read`},{name:`columnSums`,view:w,type:`f32`,access:`read`},{name:`s2Partials`,view:D,type:`f32`,access:`read_write`},{name:`cardinality`,view:j,type:`u32`,access:`read`},{name:`isolates`,view:A,type:`u32`,access:`read_write`}],invocationCount:g,body:`let count = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];
  let total = rowSums[rowSumsOffset + index] + columnSums[columnSumsOffset + index];
  s2Partials[s2PartialsOffset + index] = total * total;
  // 0: has an active slot, 1: isolate that lists slots, 2: empty row (no slot at all).
  let isolate = cardinality[cardinalityOffset + index] == 0u;
  isolates[isolatesOffset + index] = select(0u, select(1u, 2u, count == 0u), isolate);`})]})(),z=Math.ceil(g/I),B=C(`float-partials`,`float32`,3*z),V=C(`count-partials`,`uint32`,5*z),H=[...b.nodes,...P];return H.push(n(i,{id:`${s}-blocks`,operation:F,variant:`blocks`,bindings:[{name:`rowSums`,view:T,type:`f32`,access:`read`},{name:`s1Partials`,view:E,type:`f32`,access:`read`},{name:`s2Partials`,view:D,type:`f32`,access:`read`},{name:`asymmetric`,view:k,type:`u32`,access:`read`},{name:`isolates`,view:A,type:`u32`,access:`read`},{name:`cardinality`,view:j,type:`u32`,access:`read`},{name:`floatPartials`,view:B,type:`f32`,access:`read_write`},{name:`countPartials`,view:V,type:`u32`,access:`read_write`}],workgroupSize:L,invocationCount:z*L,guardIndex:!1,declarations:`${N}
const BLOCK_ROWS: u32 = ${I}u;
const BLOCK_COUNT: u32 = ${z}u;
const WORKGROUP_SIZE: u32 = ${L}u;
var<workgroup> partialS0: array<f32, ${L}>;
var<workgroup> partialS1: array<f32, ${L}>;
var<workgroup> partialS2: array<f32, ${L}>;
var<workgroup> partialAsymmetric: array<u32, ${L}>;
var<workgroup> partialIsolates: array<u32, ${L}>;
var<workgroup> partialEmpty: array<u32, ${L}>;
var<workgroup> partialMinimum: array<u32, ${L}>;
var<workgroup> partialMaximum: array<u32, ${L}>;`,body:`let block = index / WORKGROUP_SIZE;
  let local = localInvocationIndex;
  let isInRange = index < INVOCATION_COUNT;
  var s0 = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  var asymmetricCount = 0u;
  var isolateCount = 0u;
  var emptyCount = 0u;
  var minimum = 0xffffffffu;
  var maximum = 0u;
  if (isInRange) {
    let end = min((block + 1u) * BLOCK_ROWS, ROWS);
    for (var row = block * BLOCK_ROWS + local; row < end; row += WORKGROUP_SIZE) {
      s0 += rowSums[rowSumsOffset + row];
      s1 += s1Partials[s1PartialsOffset + row];
      s2 += s2Partials[s2PartialsOffset + row];
      asymmetricCount += asymmetric[asymmetricOffset + row];
      let isolateCode = isolates[isolatesOffset + row];
      isolateCount += select(0u, 1u, isolateCode != 0u);
      emptyCount += select(0u, 1u, isolateCode == 2u);
      let degree = cardinality[cardinalityOffset + row];
      minimum = min(minimum, degree);
      maximum = max(maximum, degree);
    }
  }
  partialS0[local] = s0;
  partialS1[local] = s1;
  partialS2[local] = s2;
  partialAsymmetric[local] = asymmetricCount;
  partialIsolates[local] = isolateCount;
  partialEmpty[local] = emptyCount;
  partialMinimum[local] = minimum;
  partialMaximum[local] = maximum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (local < stride) {
      partialS0[local] += partialS0[local + stride];
      partialS1[local] += partialS1[local + stride];
      partialS2[local] += partialS2[local + stride];
      partialAsymmetric[local] += partialAsymmetric[local + stride];
      partialIsolates[local] += partialIsolates[local + stride];
      partialEmpty[local] += partialEmpty[local + stride];
      partialMinimum[local] = min(partialMinimum[local], partialMinimum[local + stride]);
      partialMaximum[local] = max(partialMaximum[local], partialMaximum[local + stride]);
    }
    workgroupBarrier();
  }
  if (isInRange && local == 0u) {
    floatPartials[floatPartialsOffset + block] = partialS0[0];
    floatPartials[floatPartialsOffset + BLOCK_COUNT + block] = partialS1[0];
    floatPartials[floatPartialsOffset + 2u * BLOCK_COUNT + block] = partialS2[0];
    countPartials[countPartialsOffset + block] = partialAsymmetric[0];
    countPartials[countPartialsOffset + BLOCK_COUNT + block] = partialIsolates[0];
    countPartials[countPartialsOffset + 2u * BLOCK_COUNT + block] = partialMinimum[0];
    countPartials[countPartialsOffset + 3u * BLOCK_COUNT + block] = partialMaximum[0];
    countPartials[countPartialsOffset + 4u * BLOCK_COUNT + block] = partialEmpty[0];
  }`}),n(i,{id:`${s}-totals`,operation:F,variant:`totals`,bindings:[m?{name:`chunkSlotCounts`,view:M,type:`u32`,access:`read`}:{name:`offsets`,view:h.offsets,type:`u32`,access:`read`},{name:`floatPartials`,view:B,type:`f32`,access:`read`},{name:`countPartials`,view:V,type:`u32`,access:`read`},{name:`statistics`,view:l,type:`f32`,access:`read_write`},{name:`counts`,view:u,type:`u32`,access:`read_write`}],workgroupSize:L,invocationCount:L,guardIndex:!1,declarations:`${N}
const BLOCK_COUNT: u32 = ${z}u;
const WORKGROUP_SIZE: u32 = ${L}u;
var<workgroup> partialS0: array<f32, ${L}>;
var<workgroup> partialS1: array<f32, ${L}>;
var<workgroup> partialS2: array<f32, ${L}>;
var<workgroup> partialAsymmetric: array<u32, ${L}>;
var<workgroup> partialIsolates: array<u32, ${L}>;
var<workgroup> partialEmpty: array<u32, ${L}>;
var<workgroup> partialMinimum: array<u32, ${L}>;
var<workgroup> partialMaximum: array<u32, ${L}>;`,body:`let local = localInvocationIndex;
  var s0 = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  var asymmetricCount = 0u;
  var isolateCount = 0u;
  var emptyCount = 0u;
  var minimum = 0xffffffffu;
  var maximum = 0u;
  for (var block = local; block < BLOCK_COUNT; block += WORKGROUP_SIZE) {
    s0 += floatPartials[floatPartialsOffset + block];
    s1 += floatPartials[floatPartialsOffset + BLOCK_COUNT + block];
    s2 += floatPartials[floatPartialsOffset + 2u * BLOCK_COUNT + block];
    asymmetricCount += countPartials[countPartialsOffset + block];
    isolateCount += countPartials[countPartialsOffset + BLOCK_COUNT + block];
    minimum = min(minimum, countPartials[countPartialsOffset + 2u * BLOCK_COUNT + block]);
    maximum = max(maximum, countPartials[countPartialsOffset + 3u * BLOCK_COUNT + block]);
    emptyCount += countPartials[countPartialsOffset + 4u * BLOCK_COUNT + block];
  }
  partialS0[local] = s0;
  partialS1[local] = s1;
  partialS2[local] = s2;
  partialAsymmetric[local] = asymmetricCount;
  partialIsolates[local] = isolateCount;
  partialEmpty[local] = emptyCount;
  partialMinimum[local] = minimum;
  partialMaximum[local] = maximum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (local < stride) {
      partialS0[local] += partialS0[local + stride];
      partialS1[local] += partialS1[local + stride];
      partialS2[local] += partialS2[local + stride];
      partialAsymmetric[local] += partialAsymmetric[local + stride];
      partialIsolates[local] += partialIsolates[local + stride];
      partialEmpty[local] += partialEmpty[local + stride];
      partialMinimum[local] = min(partialMinimum[local], partialMinimum[local + stride]);
      partialMaximum[local] = max(partialMaximum[local], partialMaximum[local + stride]);
    }
    workgroupBarrier();
  }
  if (local == 0u) {
    statistics[statisticsOffset] = partialS0[0];
    statistics[statisticsOffset + 1u] = 0.5 * partialS1[0];
    statistics[statisticsOffset + 2u] = partialS2[0];
    ${m?`var slotTotal = 0u;
    for (var chunk = 0u; chunk < ${p.length}u; chunk++) {
      slotTotal += chunkSlotCounts[chunkSlotCountsOffset + chunk];
    }
    counts[countsOffset] = slotTotal;`:`counts[countsOffset] = offsets[offsetsOffset + ROWS];`}
    counts[countsOffset + 1u] = partialAsymmetric[0];
    counts[countsOffset + 2u] = partialIsolates[0];
    counts[countsOffset + 3u] = partialMinimum[0];
    counts[countsOffset + 4u] = partialMaximum[0];
    counts[countsOffset + 5u] = partialEmpty[0];
  }`})),[...H,...[`statistics`,`counts`,`cardinality`].flatMap(e=>c.output[e]?f(i,`${s}-${e}`,F,c.weights,{[e]:c.output[e]},{statistics:R.statistics.length,counts:R.counts.length,cardinality:g}):[])]}getChunkedRowNodes(e,t){let{id:r}=this,{dispatches:i,rows:a,tolerance:o,symmetryState:s,view:c}=t,{columnSums:l,rowSums:u,s1Partials:f,s2Partials:p}=t,{asymmetric:m,isolates:h,cardinality:g,chunkSlotCounts:_}=t,y=[n(e,{id:`${r}-stage-tolerance`,operation:F,variant:`stage-tolerance`,invocationCount:1,bindings:[{name:`tolerance`,view:o,type:`f32`,access:`read`},{name:`symmetryState`,view:s,type:`u32`,access:`read_write`}],body:`symmetryState[symmetryStateOffset] = bitcast<u32>(tolerance[toleranceOffset]);`})],b=[];for(let t of i){let i=t.weights,o=i.neighbors.length,s=c(`slot-keys${t.idSuffix}`,`uint32`,o),x=c(`slot-indices${t.idSuffix}`,`uint32`,o),S=c(`column-offsets${t.idSuffix}`,`uint32`,a+1),C=d(e,{id:`${r}-columns${t.idSuffix}`,operation:F,slotKeys:s,slotIndices:x,columns:a,columnOffsets:S}),w=`const ROWS: u32 = ${a}u;
const CHUNK_ROWS: u32 = ${t.rowCount}u;
const CHUNK_INDEX: u32 = ${t.chunkIndex}u;
${t.constantsWGSL}`;b.push(n(e,{id:`${r}-rows-final${t.idSuffix}`,operation:F,variant:`rows-final-chunk`,bindings:[{name:`offsets`,view:i.offsets,type:`u32`,access:`read`},{name:`rowSums`,view:u,type:`f32`,access:`read`},{name:`columnSums`,view:l,type:`f32`,access:`read`},{name:`s2Partials`,view:p,type:`f32`,access:`read_write`},{name:`cardinality`,view:g,type:`u32`,access:`read`},{name:`isolates`,view:h,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:w,body:`let globalRow = index + WEIGHTS_ROW_START;
  let count = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];
  let total = rowSums[rowSumsOffset + globalRow] + columnSums[columnSumsOffset + globalRow];
  s2Partials[s2PartialsOffset + globalRow] = total * total;
  let isolate = cardinality[cardinalityOffset + globalRow] == 0u;
  isolates[isolatesOffset + globalRow] = select(0u, select(1u, 2u, count == 0u), isolate);`})),y.push(n(e,{id:`${r}-slot-keys${t.idSuffix}`,operation:F,variant:`slot-keys`,bindings:[{name:`offsets`,view:i.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:i.neighbors,type:`u32`,access:`read`},{name:`slotKeys`,view:s,type:`u32`,access:`read_write`},{name:`slotIndices`,view:x,type:`u32`,access:`read_write`}],invocationCount:o,declarations:w,body:`let neighbor = neighbors[neighborsOffset + index];
  let used = index < offsets[offsetsOffset + CHUNK_ROWS] && neighbor < ROWS;
  slotKeys[slotKeysOffset + index] = select(ROWS, neighbor, used);
  slotIndices[slotIndicesOffset + index] = index;`}),...C.nodes,n(e,{id:`${r}-column-sums${t.idSuffix}`,operation:F,variant:`column-sums-chunk`,bindings:[{name:`columnOffsets`,view:S,type:`u32`,access:`read`},{name:`sortedSlots`,view:C.sortedSlots,type:`u32`,access:`read`},{name:`weights`,view:i.weights,type:`f32`,access:`read`},{name:`columnSums`,view:l,type:`f32`,access:`read_write`}],invocationCount:a,declarations:`const CHUNK_INDEX: u32 = ${t.chunkIndex}u;`,body:`var sum = 0.0;
  if (CHUNK_INDEX > 0u) {
    sum = columnSums[columnSumsOffset + index];
  }
  for (var position = columnOffsets[columnOffsetsOffset + index];
      position < columnOffsets[columnOffsetsOffset + index + 1u]; position++) {
    sum += weights[weightsOffset + sortedSlots[sortedSlotsOffset + position]];
  }
  columnSums[columnSumsOffset + index] = sum;`}),n(e,{id:`${r}-rows${t.idSuffix}`,operation:F,variant:`rows-chunk`,bindings:[{name:`offsets`,view:i.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:i.neighbors,type:`u32`,access:`read`},{name:`weights`,view:i.weights,type:`f32`,access:`read`},{name:`rowSums`,view:u,type:`f32`,access:`read_write`},{name:`s1Partials`,view:f,type:`f32`,access:`read_write`},{name:`asymmetric`,view:m,type:`u32`,access:`read_write`},{name:`cardinality`,view:g,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:`${w}
const CAPACITY: u32 = ${o}u;`,body:`let globalRow = index + WEIGHTS_ROW_START;
  var sum = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    sum += weights[weightsOffset + slot];
  }
  var activeCount = 0u;
  ${v(`true`,`activeCount++;`,`globalRow`,`WEIGHTS_ROW_START`)}
  cardinality[cardinalityOffset + globalRow] = activeCount;
  rowSums[rowSumsOffset + globalRow] = sum;
  s1Partials[s1PartialsOffset + globalRow] = 0.0;
  asymmetric[asymmetricOffset + globalRow] = 0u;`}),n(e,{id:`${r}-slot-count${t.idSuffix}`,operation:F,variant:`slot-count-chunk`,bindings:[{name:`offsets`,view:i.offsets,type:`u32`,access:`read`},{name:`chunkSlotCounts`,view:_,type:`u32`,access:`read_write`}],invocationCount:1,declarations:w,body:`chunkSlotCounts[chunkSlotCountsOffset + CHUNK_INDEX] = offsets[offsetsOffset + CHUNK_ROWS];`}))}y.push(...b);for(let t of i)for(let o of i){let c=o.chunkIndex===i.length-1,l=t.weights,u=o.weights;y.push(n(e,{id:`${r}-reverse-${t.chunkIndex}-${o.chunkIndex}`,operation:F,variant:`reverse-chunk`,bindings:[{name:`offsets`,view:l.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:l.neighbors,type:`u32`,access:`read`},{name:`weights`,view:l.weights,type:`f32`,access:`read`},{name:`targetOffsets`,view:u.offsets,type:`u32`,access:`read`},{name:`targetNeighbors`,view:u.neighbors,type:`u32`,access:`read`},{name:`targetWeights`,view:u.weights,type:`f32`,access:`read`},{name:`s1Partials`,view:f,type:`f32`,access:`read_write`},{name:`symmetryState`,view:s,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:`const ROWS: u32 = ${a}u;
const ROW_START: u32 = ${t.rowStart}u;
const TARGET_START: u32 = ${o.rowStart}u;
const TARGET_END: u32 = ${o.rowStart+o.rowCount}u;
const IS_LAST_TARGET: bool = ${c};
const MISSING: f32 = -1.0;

fn findWeight(row: u32, column: u32) -> f32 {
  var low = targetOffsets[targetOffsetsOffset + row];
  let end = targetOffsets[targetOffsetsOffset + row + 1u];
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (targetNeighbors[targetNeighborsOffset + middle] < column) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && targetNeighbors[targetNeighborsOffset + low] == column) {
    return targetWeights[targetWeightsOffset + low];
  }
  return MISSING;
}`,body:`let globalRow = index + ROW_START;
  var s1 = s1Partials[s1PartialsOffset + globalRow];
  var unmatched = 0u;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < TARGET_START || (neighbor >= TARGET_END && !IS_LAST_TARGET)) {
      continue;
    }
    let weight = weights[weightsOffset + slot];
    var reverse = MISSING;
    if (neighbor < ROWS) {
      reverse = findWeight(neighbor - TARGET_START, globalRow);
    }
    if (reverse == MISSING) {
      s1 += 2.0 * weight * weight;
      unmatched++;
    } else {
      s1 += (weight + reverse) * (weight + reverse);
      if (abs(weight - reverse) > bitcast<f32>(symmetryState[symmetryStateOffset])) {
        unmatched++;
      }
    }
  }
  s1Partials[s1PartialsOffset + globalRow] = s1;
  symmetryState[symmetryStateOffset + 1u + globalRow] += unmatched;`}))}return y}},B=[.64,.14,.96,.86],V=[`slots`,`asymmetric`,`isolates`,`min degree`,`max degree`,`empty rows`];function H(e,t){let n=Math.sin(e*12.9898)*43758.5453;return 1+(n-Math.floor(n)-.5)*t}var U=S({parameters:O,caption:`Cardinality per point (left) and the summary counts (right, log(1 + count)).`,createInputs:({random:e,world:t})=>{let n={width:t.width*.55,height:t.height},r=P(C(e,n,200,.1),n);return{...r,csr:w(r.positions,.09),index:D(r.positions),focus:{row:-1}}},build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),{csr:i}=t,a=N(e,`band`,i),o=e.allocate(`statistics`,`float32`,R.statistics.length),s=e.allocate(`counts`,`uint32`,R.counts.length),c=e.allocate(`cardinality`,`uint32`,t.count);return e.graph.add(new z({weights:a.input,symmetryTolerance:n.symmetryTolerance,output:{statistics:o.view,counts:s.view,cardinality:c.view}})),{outputs:{positions:r,counts:s,loggedCounts:M(e,`summary`,s),cardinality:c,links:j(e,`band`,a,r)},update:e=>a.weights.write(Float32Array.from({length:a.capacity},(t,n)=>H(n,e.noise)))}},rebuildOn:[`symmetryTolerance`],async afterRun({outputs:e}){let t=await e.counts.buffer.readAsync();return new Uint32Array(t.slice().buffer)},interaction:{kind:`probe`,hint:`hover a point`,rest:[.25,.5],resolve(e,{inputs:t,values:n}){let r=E(t.index,e.x,e.y,t.focus.row);if(t.focus.row=r,r<0)return{};let{csr:i}=t,a=[t.positions[r*2],t.positions[r*2+1]],o=[{shape:`ring`,at:a,radius:.012}],s=0;for(let e=i.offsets[r];e<i.offsets[r+1];e++){let c=i.neighbors[e],l=i.offsets[c];for(;l<i.offsets[c+1]&&i.neighbors[l]!==r;)l++;let u=Math.abs(H(e,n.noise)-H(l,n.noise))>n.symmetryTolerance;u&&s++;let[d]=A(t.positions,[c]);o.push({shape:`line`,from:a,to:d,dashed:!u},{shape:`dot`,at:d})}return{focus:r,glyphs:o,readout:`cardinality ${i.offsets[r+1]-i.offsets[r]} · ${s} asymmetric at tolerance ${n.symmetryTolerance}`}}},draw:({outputs:e,extra:t,world:n})=>[{layer:`lines`,context:!0,segments:e.links},{layer:`dots`,positions:e.positions,values:e.cardinality,ramp:`sequential`,radius:3.6},{layer:`chart`,kind:`bars`,values:e.loggedCounts,color:[.55,.65,.95,.9],rectangle:B},{layer:`text`,...k(T(n,B),V.map((e,n)=>t?`${e} ${t[n]}`:e))}]});export{U as default};