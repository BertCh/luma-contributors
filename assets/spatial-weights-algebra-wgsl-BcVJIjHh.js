import{r as e}from"./scan-total-B7xJNn_n.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";var r=`0xffffffffu`;function i(i,a){let{id:o,operation:s,rows:c,capacity:l}=a,u=t(i,`${o}-counts`,`uint32`,c),d=t(i,`${o}-starts`,`uint32`,c),f=t(i,`${o}-scan-total`,`uint32`,1),{chunk:p}=a,m=p?`CHUNK_ROWS`:`ROWS`,h=`const ROWS: u32 = ${p?p.totalRows:c}u;
${p?`const CHUNK_ROWS: u32 = ${c}u;\nconst WEIGHTS_ROW_START: u32 = ${p.rowStart}u;\n`:``}const CAPACITY: u32 = ${l}u;
const NO_SLOT: u32 = ${r};`,g=p?e=>`{ let index = index + WEIGHTS_ROW_START;\n${a.visit(e)}\n}`:a.visit,_=`${h}\n${a.declarations??``}`,v=[];v.push(n(i,{id:`${o}-counts`,operation:s,variant:`counts`,bindings:[...a.bindings,{name:`counts`,view:u,type:`u32`,access:`read_write`}],invocationCount:c,declarations:_,body:`var count = 0u;
  ${g(`count++;`)}
  counts[countsOffset + index] = count;`})),v.push(...e(i,{id:`${o}-scan`,operation:s,counts:u,offsets:d,rowCount:c,total:f}),n(i,{id:`${o}-offsets`,operation:s,variant:`offsets`,bindings:[{name:`scanTotal`,view:f,type:`u32`,access:`read`},{name:`starts`,view:d,type:`u32`,access:`read`},{name:`outOffsets`,view:a.targetOffsets,type:`u32`,access:`read_write`},{name:`overflow`,view:a.overflow,type:`u32`,access:`read_write`},...a.totalNeighbors?[{name:`totalNeighbors`,view:a.totalNeighbors,type:`u32`,access:`read_write`}]:[]],invocationCount:c+1,declarations:h,body:`if (index < ${m}) {
    outOffsets[outOffsetsOffset + index] = min(starts[startsOffset + index], CAPACITY);
  } else {
    let total = scanTotal[scanTotalOffset];
    outOffsets[outOffsetsOffset + ${m}] = min(total, CAPACITY);
    ${a.initializesOverflow?`overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);`:`if (total > CAPACITY) {
      overflow[overflowOffset] = 1u;
    }`}
    ${a.totalNeighbors?`totalNeighbors[totalNeighborsOffset] = total;`:``}
  }`}));for(let e of a.attributes)v.push(n(i,{id:`${o}-emit-${e.name}`,operation:s,variant:`emit-${e.name}`,bindings:[...a.bindings,...e.bindings??[],{name:`outOffsets`,view:a.targetOffsets,type:`u32`,access:`read`},{name:`outValues`,view:e.output,type:e.type,access:`read_write`}],invocationCount:c,declarations:`${_}\n${e.declarations??``}`,body:`var next = outOffsets[outOffsetsOffset + index];
  let end = outOffsets[outOffsetsOffset + index + 1u];
  ${g(`if (next < end) {
    outValues[outValuesOffset + next] = ${e.value};
    next++;
  }`)}`}));if(a.sortRows){let e=a.attributes[0];v.push(n(i,{id:`${o}-sort-rows`,operation:s,variant:`sort-rows`,bindings:[{name:`outOffsets`,view:a.targetOffsets,type:`u32`,access:`read`},{name:`outValues`,view:e.output,type:`u32`,access:`read_write`}],invocationCount:c,body:`let begin = outOffsets[outOffsetsOffset + index];
  let end = outOffsets[outOffsetsOffset + index + 1u];
  for (var slot = begin + 1u; slot < end; slot++) {
    let key = outValues[outValuesOffset + slot];
    var position = slot;
    while (position > begin && outValues[outValuesOffset + position - 1u] > key) {
      outValues[outValuesOffset + position] = outValues[outValuesOffset + position - 1u];
      position--;
    }
    outValues[outValuesOffset + position] = key;
  }`}))}return v}function a(e,t){return`fn ${e}(begin: u32, end: u32, value: u32) -> bool {
  var low = begin;
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (${t}[${t}Offset + middle] < value) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low < end && ${t}[${t}Offset + low] == value;
}`}function o(e,t,n=`index`){return`var leftNext = leftOffsets[leftOffsetsOffset + ${n}];
  let leftEnd = leftOffsets[leftOffsetsOffset + ${n} + 1u];
  var rightNext = rightOffsets[rightOffsetsOffset + ${n}];
  let rightEnd = rightOffsets[rightOffsetsOffset + ${n} + 1u];
  loop {
    let hasLeft = leftNext < leftEnd;
    let hasRight = rightNext < rightEnd;
    if (!hasLeft && !hasRight) {
      break;
    }
    let leftId = select(NO_SLOT, leftNeighbors[leftNeighborsOffset + leftNext], hasLeft);
    let rightId = select(NO_SLOT, rightNeighbors[rightNeighborsOffset + rightNext], hasRight);
    let id = min(leftId, rightId);
    var leftSlot = NO_SLOT;
    var rightSlot = NO_SLOT;
    if (leftId == id) {
      leftSlot = leftNext;
      leftNext++;
    }
    if (rightId == id) {
      rightSlot = rightNext;
      rightNext++;
    }
    if (${{union:`true`,intersection:`leftSlot != NO_SLOT && rightSlot != NO_SLOT`,difference:`leftSlot != NO_SLOT && rightSlot == NO_SLOT`,"symmetric-difference":`(leftSlot == NO_SLOT) != (rightSlot == NO_SLOT)`}[e]}) {
      ${t}
    }
  }`}export{a as n,o as r,i as t};