import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{i,r as a}from"./cell-dispatch-validation--MeYF3T2.js";import{t as o}from"./gpu-gather-B0Pk5qPs.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{t as c}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as l}from"./sorted-segment-sums-CXGMYNg_.js";import{s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,D as p,_ as m,j as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as _}from"./healpix-map-0eAKwGL3.js";var v=`GPUHealpixCellAggregation`,y=2147483647,b=class{id;props;constructor(t){let a=n(t,[`id`,`order`,`scheme`,`cells`,`mask`,`values`,`cellCapacity`,`output`]),o=a.id??`healpix-cell-aggregation`;for(let[t,n]of[[`counts`,`rowCount`],[`sums`,`sum`],[`minimums`,`minimum`],[`maximums`,`maximum`]])e(o,!(t in a.output),`output.${t} was renamed to output.${n}`);let s=n(a.output,[`cells`,`rowCount`,`sum`,`minimum`,`maximum`,`status`]),c=s.status&&r(o,s.status,[`count`,`requiredCount`,`overflow`,`invalidCount`]);for(let t of[`count`,`overflow`])e(o,!!c?.[t],`output.status.${t} is required`);t=Object.freeze({...a,output:Object.freeze({...s,status:c})}),this.id=o,this.props=t;let{output:l}=t;m(o,`order`,t.order,0,29),m(o,`cellCapacity`,t.cellCapacity,1,y),_(o,t.scheme),h(t.cells,[`uint32x2`],`${o} cells`);let u=t.cells.length;m(o,`cells.length`,u,1,y);for(let[n,r]of[[`mask`,t.mask],[`values`,t.values]])r&&(h(r,[n===`mask`?`uint32`:`float32`],`${o} ${n}`),e(o,r.length===u,`${n} length must equal the row count`));h(l.cells,[`uint32x2`],`${o} output.cells`),h(l.rowCount,[`uint32`],`${o} output.rowCount`),e(o,l.cells.length===t.cellCapacity&&l.rowCount.length===t.cellCapacity,`output.cells and output.rowCount must have cellCapacity rows`);for(let n of[`sum`,`minimum`,`maximum`]){let r=l[n];r&&(e(o,!!t.values,`output.${n} needs values`),h(r,[`float32`],`${o} output.${n}`),e(o,r.length===t.cellCapacity,`output.${n} must have cellCapacity rows`))}for(let[t,n]of Object.entries(l.status))n&&(h(n,[`uint32`],`${o} output.status.${t}`),e(o,n.length===1,`output.status.${t} must hold exactly one row`));i(o,{cells:l.cells,rowCount:l.rowCount,sum:l.sum,minimum:l.minimum,maximum:l.maximum,...l.status},[{cells:l.cells,rowCount:l.rowCount},{...l.status}]),g(o,[l.cells,l.rowCount,l.sum,l.minimum,l.maximum,...Object.values(l.status)],[t.cells,t.mask,t.values])}getCommandNodes(e){let{id:n,props:r}=this,{output:i}=r;a(e,n,{cells:r.cells,values:r.values,mask:r.mask,outputCells:i.cells,rowCount:i.rowCount,sum:i.sum,minimum:i.minimum,maximum:i.maximum,...i.status},[[`row sort scratch`,2**Math.ceil(Math.log2(Math.max(r.cells.length,1)))*4],[`run offsets scratch`,(r.cellCapacity+1)*4],[`status scratch`,8]]),p(n,e,[r.cells,r.mask,r.values,i.cells,i.rowCount,i.sum,i.minimum,i.maximum,...Object.values(i.status)]);let m=r.cells.length,h=r.cellCapacity;f(e.device,n,`output.cells`,h*8,`reduce cellCapacity`),f(e.device,n,`cells`,m*8,`aggregate the rows in several calls`);let g=2*r.order+4+ +(r.scheme===`uniq`),_=Math.max(1,Math.min(32,g-32)),y=(r,i,a)=>t(e,`${n}-${r}`,i,a),b=y(`low-keys`,`uint32`,m),x=y(`high-keys`,`uint32`,m),S=y(`left-out`,`uint32`,m),C=y(`row-ids`,`uint32`,m),w=y(`run-starts-flag`,`uint32`,m),T=y(`run-rank`,`uint32`,m),E=y(`run-start`,`uint32`,h+1),D=y(`totals`,`uint32`,2),O=y(`offsets`,`uint32`,h+1),k=c(e,{id:`${n}-sort`,operation:v,indices:C,keys:[{view:S,keyBits:1},...g>32?[{view:x,keyBits:_}]:[],{view:b,keyBits:Math.min(32,g)}]}),A=`const ROWS: u32 = ${m}u;
const CAPACITY: u32 = ${h}u;`,j=[u(e,{id:`${n}-split`,operation:v,variant:`split-keys`,bindings:[{name:`cells`,view:r.cells,type:`u32`,access:`read`},...r.mask?[{name:`rowMask`,view:r.mask,type:`u32`,access:`read`}]:[],...r.values?[{name:`values`,view:r.values,type:`f32`,access:`read`}]:[],{name:`lowKeys`,view:b,type:`u32`,access:`read_write`},{name:`highKeys`,view:x,type:`u32`,access:`read_write`},{name:`leftOut`,view:S,type:`u32`,access:`read_write`},{name:`rowIds`,view:C,type:`u32`,access:`read_write`}],invocationCount:m,declarations:A,body:`var keep = true;
  ${r.mask?`keep = rowMask[rowMaskOffset + index] != 0u;`:``}
  ${r.scheme===`uniq`?`keep = keep && (cells[cellsOffset + 2u * index] != 0u || cells[cellsOffset + 2u * index + 1u] != 0u);`:``}
  ${r.values?`keep = keep && (bitcast<u32>(values[valuesOffset + index]) & 0x7fffffffu) < 0x7f800000u;`:``}
  lowKeys[lowKeysOffset + index] = cells[cellsOffset + 2u * index];
  highKeys[highKeysOffset + index] = cells[cellsOffset + 2u * index + 1u];
  leftOut[leftOutOffset + index] = select(1u, 0u, keep);
  rowIds[rowIdsOffset + index] = index;`}),...k.nodes,u(e,{id:`${n}-run-starts`,operation:v,variant:`run-starts`,bindings:[{name:`sortedIndices`,view:k.sortedIndices,type:`u32`,access:`read`},{name:`lowKeys`,view:b,type:`u32`,access:`read`},{name:`highKeys`,view:x,type:`u32`,access:`read`},{name:`leftOut`,view:S,type:`u32`,access:`read`},{name:`starts`,view:w,type:`u32`,access:`read_write`}],invocationCount:m,declarations:A,body:`let row = sortedIndices[sortedIndicesOffset + index];
  var isStart = leftOut[leftOutOffset + row] == 0u;
  if (isStart && index > 0u) {
    let previous = sortedIndices[sortedIndicesOffset + index - 1u];
    isStart = leftOut[leftOutOffset + previous] != 0u ||
      lowKeys[lowKeysOffset + previous] != lowKeys[lowKeysOffset + row] ||
      highKeys[highKeysOffset + previous] != highKeys[highKeysOffset + row];
  }
  starts[startsOffset + index] = select(0u, 1u, isStart);`}),...new s({id:`${n}-scan`,input:w,output:T,mode:`inclusive`}).getCommandNodes(e),d(e,{id:`${n}-clear-totals`,operation:v,view:D,type:`u32`,value:`0u`}),u(e,{id:`${n}-run-table`,operation:v,variant:`run-table`,bindings:[{name:`sortedIndices`,view:k.sortedIndices,type:`u32`,access:`read`},{name:`leftOut`,view:S,type:`u32`,access:`read`},{name:`starts`,view:w,type:`u32`,access:`read`},{name:`inclusive`,view:T,type:`u32`,access:`read`},{name:`runStart`,view:E,type:`u32`,access:`read_write`},{name:`totals`,view:D,type:`u32`,access:`read_write`}],invocationCount:m,declarations:A,body:`let rank = inclusive[inclusiveOffset + index];
  if (starts[startsOffset + index] != 0u && rank - 1u <= CAPACITY) {
    runStart[runStartOffset + rank - 1u] = index;
  }
  let isKept = leftOut[leftOutOffset + sortedIndices[sortedIndicesOffset + index]] == 0u;
  var isLastKept = isKept;
  if (isKept && index + 1u < ROWS) {
    isLastKept = leftOut[leftOutOffset + sortedIndices[sortedIndicesOffset + index + 1u]] != 0u;
  }
  if (isLastKept) {
    totals[totalsOffset] = index + 1u;
    totals[totalsOffset + 1u] = rank;
  }`}),u(e,{id:`${n}-table`,operation:v,variant:`cell-table`,bindings:[{name:`sortedIndices`,view:k.sortedIndices,type:`u32`,access:`read`},{name:`lowKeys`,view:b,type:`u32`,access:`read`},{name:`highKeys`,view:x,type:`u32`,access:`read`},{name:`runStart`,view:E,type:`u32`,access:`read`},{name:`totals`,view:D,type:`u32`,access:`read`},{name:`offsets`,view:O,type:`u32`,access:`read_write`},{name:`cellsOut`,view:i.cells,type:`u32`,access:`read_write`},{name:`rowCount`,view:i.rowCount,type:`u32`,access:`read_write`}],invocationCount:h+1,declarations:A,body:`let keptRows = totals[totalsOffset];
  let cellTotal = totals[totalsOffset + 1u];
  let isCell = index < cellTotal;
  let begin = select(keptRows, runStart[runStartOffset + index], isCell);
  offsets[offsetsOffset + index] = begin;
  if (index < CAPACITY) {
    var key = vec2u(0u);
    var end = keptRows;
    if (isCell) {
      let row = sortedIndices[sortedIndicesOffset + begin];
      key = vec2u(lowKeys[lowKeysOffset + row], highKeys[highKeysOffset + row]);
      end = select(keptRows, runStart[runStartOffset + index + 1u], index + 1u < cellTotal);
    }
    cellsOut[cellsOutOffset + 2u * index] = key.x;
    cellsOut[cellsOutOffset + 2u * index + 1u] = key.y;
    rowCount[rowCountOffset + index] = select(0u, end - begin, isCell);
  }`})];if(r.values){let t=y(`sorted-values`,`float32`,m);j.push(...new o({id:`${n}-gather-values`,source:r.values,indices:k.sortedIndices,output:t}).getCommandNodes(e));for(let[r,a]of[[`sum`,`sum`],[`minimum`,`min`],[`maximum`,`max`]]){let o=i[r];o&&j.push(l(e,{id:`${n}-${r}`,operation:v,segmentCount:h,input:t,segmentOffsets:O,output:o,reduction:a}))}}return j.push(u(e,{id:`${n}-status`,operation:v,variant:`status`,bindings:[{name:`totals`,view:D,type:`u32`,access:`read`},...i.status.count?[{name:`count`,view:i.status.count,type:`u32`,access:`read_write`}]:[],...i.status.requiredCount?[{name:`requiredCount`,view:i.status.requiredCount,type:`u32`,access:`read_write`}]:[],...i.status.overflow?[{name:`overflow`,view:i.status.overflow,type:`u32`,access:`read_write`}]:[],...i.status.invalidCount?[{name:`invalidCount`,view:i.status.invalidCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:A,body:`let cellTotal = totals[totalsOffset + 1u];
  ${i.status.count?`count[countOffset] = min(cellTotal, CAPACITY);`:``}
  ${i.status.requiredCount?`requiredCount[requiredCountOffset] = cellTotal;`:``}
  ${i.status.overflow?`overflow[overflowOffset] = select(0u, 1u, cellTotal > CAPACITY);`:``}
  ${i.status.invalidCount?`invalidCount[invalidCountOffset] = ROWS - totals[totalsOffset];`:``}`})),j}};export{b as t};