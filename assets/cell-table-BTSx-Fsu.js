import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-scan-DYqXBYCv.js";import{t as o}from"./gpu-sort-DJW-ayr2.js";import{t as s}from"./gpu-uint32-gather-BYA6opaB.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{j as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,r as ee}from"./s2-hilbert-tables-D0rMRerU.js";import{o as te}from"./cell-validation-C5z-kXMO.js";import{n as d,r as f}from"./cell-key-wgsl-ZjNTwhE5.js";import{t as ne}from"./scaled-quotient-wgsl-UDyhQag6.js";var p=[`count`,`overflow`,`candidateOverflow`,`requiredCount`,`sumOverflow`];function m(t,{id:i,path:a,access:o}){let s=n(t,[`cells`,`rowCount`,`fixedPointSum`,`sum`,`minimum`,`maximum`,`status`]);e(i,s.status!==null&&typeof s.status==`object`,`${a}.status must supply count and overflow`);let c=s.status;if(o===`write`){let t=r(i,c,p,`${a}.status`);return e(i,c.complete===void 0,`${a}.status.complete has no writer`),Object.freeze({...s,status:t})}return e(i,c.complete===void 0,`${a}.status.complete is unsupported. Report source loss with overflow and candidateOverflow`),Object.freeze({...s,status:n(s.status,p)})}function h(e){return[e.cells,e.rowCount,e.fixedPointSum,e.sum,e.minimum,e.maximum,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.requiredCount,e.status.sumOverflow]}function g(t){let{byteOffset:n,rowByteLength:r}=t.cells,i=n/r;return e(`getCellTableFirstRow`,Number.isInteger(i),`cells.byteOffset must be a multiple of the cell row size (${r} bytes) for drawing from the buffer origin`),i}function _(t,n,r){l(r.cells,[`uint32x2`],`${t} ${n}.cells`);let a=r.cells.length;if(a<1)throw Error(`${t} ${n}.cells must hold at least one row`);i(r.rowCount,`${t} ${n}.rowCount`),r.fixedPointSum&&l(r.fixedPointSum,[`uint32x2`],`${t} ${n}.fixedPointSum`);for(let e of[`sum`,`minimum`,`maximum`]){let i=r[e];i&&l(i,[`float32`],`${t} ${n}.${e}`)}for(let e of[`rowCount`,`fixedPointSum`,`sum`,`minimum`,`maximum`]){let i=r[e];if(i&&i.length!==a)throw Error(`${t} ${n}.${e} must have the same length as ${n}.cells`)}for(let a of p){let o=r.status[a],s=`${n}.status.${a}`;(o!==void 0||a===`count`||a===`overflow`)&&(e(t,o!=null,`${s} must supply one uint32 row`),i(o,`${t} ${s}`),e(t,o.length===1,`${s} must contain exactly one uint32 row`))}}var v=256,y=`
fn cellGetSignWord(high: u32) -> u32 {
  return select(0u, 0xffffffffu, (high & 0x80000000u) != 0u);
}

/** Sign-extends a two's-complement 64-bit \`vec2u(high, low)\` to \`vec3u(guard, high, low)\`. */
fn cellExtendI64(value: vec2u) -> vec3u {
  return vec3u(cellGetSignWord(value.x), value.x, value.y);
}

/** \`left + right\` modulo 2^96. */
fn cellAddI96(left: vec3u, right: vec3u) -> vec3u {
  let low = left.z + right.z;
  let partialHigh = left.y + right.y;
  let high = partialHigh + select(0u, 1u, low < left.z);
  let highCarry = select(0u, 1u, partialHigh < left.y) + select(0u, 1u, high < partialHigh);
  return vec3u(left.x + right.x + highCarry, high, low);
}

/** Whether a 96-bit sum is outside the signed 64-bit range. */
fn cellIsI64Overflow(guardWord: u32, high: u32) -> bool {
  return guardWord != cellGetSignWord(high);
}

/** \`2^63 - 1\` or \`-(2^63 - 1)\` as \`vec2u(high, low)\`, by the sign of the 96-bit guard. */
fn cellGetSaturatedI64(guardWord: u32) -> vec2u {
  let isNegative = (guardWord & 0x80000000u) != 0u;
  return select(vec2u(0x7fffffffu, 0xffffffffu), vec2u(0x80000000u, 1u), isNegative);
}
`;function b(e){return e.width+1>32}function x(e,t,n){return b(e)?`(${t} >> (CELL_WIDTH - 32u)) != 0u`:`(${n} >> CELL_WIDTH) != 0u`}function S(e,n){let{id:r,operation:i,layout:l,output:p,source:m}=n,h=n.keyLow.length,g=p.cells.length,_=b(l),S=(n,i)=>t(e,`${r}-${n}`,`uint32`,i),C=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),w=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),T=[],E=t=>{let n=te(e,t,{ROW_COUNT:h,CAPACITY:g,CELL_WIDTH:l.width,CELL_LOW_BIT:l.lowBit,CELL_HEADER:l.headerHigh,CELL_RESOLUTION:l.resolution});return T.push(...n.uploads),n.node},D=n.keyLow,O=n.keyHigh,k;if(!n.sorted){if(!n.rowIds)throw Error(`${r} needs row IDs to sort`);let t=_?32:l.width+1,i=S(`sorted-low-first`,h),a=S(`sorted-rows-first`,h);if(T.push(...new o({id:`${r}-sort-low`,keys:n.keyLow,values:n.rowIds,outputKeys:i,outputValues:a,keyBits:t}).getCommandNodes(e)),_&&n.keyHigh){let t=S(`high-by-low-order`,h);T.push(...new s({id:`${r}-gather-high`,source:n.keyHigh,indices:a,output:t}).getCommandNodes(e)),O=S(`sorted-high`,h),k=S(`permutation`,h),T.push(...new o({id:`${r}-sort-high`,keys:t,values:a,outputKeys:O,outputValues:k,keyBits:l.width+1-32}).getCommandNodes(e)),D=S(`sorted-low`,h),T.push(...new s({id:`${r}-gather-low`,source:n.keyLow,indices:k,output:D}).getCommandNodes(e))}else D=i,k=a}let A=()=>[C(`sortedLow`,D),..._&&O?[C(`sortedHigh`,O)]:[]],j=e=>_?`vec2u(sortedHigh[sortedHighOffset + ${e}], sortedLow[sortedLowOffset + ${e}])`:`vec2u(0u, sortedLow[sortedLowOffset + ${e}])`,M=S(`heads`,h),N=S(`valid-count`,1);T.push(E({id:`${r}-heads`,operation:i,variant:`heads`,bindings:[...A(),w(`heads`,M),w(`validCount`,N)],invocationCount:h,declarations:`fn isInvalidKey(key: vec2u) -> bool {
  return ${x(l,`key.x`,`key.y`)};
}`,body:`let key = ${j(`index`)};
  let isValid = !isInvalidKey(key);
  var isHead = isValid;
  if (isValid && index > 0u) {
    isHead = any(key != ${j(`index - 1u`)});
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);
  let isLastValid = isValid && (index + 1u == ROW_COUNT || isInvalidKey(${j(`index + 1u`)}));
  if (isLastValid) {
    validCount[validCountOffset] = index + 1u;
  } else if (index == 0u && !isValid) {
    validCount[validCountOffset] = 0u;
  }`}));let P=S(`cell-indices`,h);T.push(...new a({id:`${r}-scan`,input:M,output:P,mode:`exclusive`}).getCommandNodes(e));let F=S(`offsets`,g+1),I=S(`cell-total`,1),L=S(`row-cells`,h);T.push(E({id:`${r}-offsets`,operation:i,variant:`offsets`,bindings:[C(`heads`,M),C(`cellIndices`,P),C(`validCount`,N),w(`offsets`,F),w(`cellTotal`,I),w(`rowCells`,L)],invocationCount:h,body:`let isHead = heads[headsOffset + index] != 0u;
  let cell = cellIndices[cellIndicesOffset + index] + select(0u, 1u, isHead) - 1u;
  let isValid = index < validCount[validCountOffset];
  rowCells[rowCellsOffset + index] = select(0xffffffffu, cell, isValid && cell < CAPACITY);
  if (isHead && cell <= CAPACITY) {
    offsets[offsetsOffset + cell] = index;
  }
  if (index == 0u) {
    let last = ROW_COUNT - 1u;
    let total = cellIndices[cellIndicesOffset + last] + heads[headsOffset + last];
    cellTotal[cellTotalOffset] = total;
    if (total <= CAPACITY) {
      offsets[offsetsOffset + total] = validCount[validCountOffset];
    }
  }`}));let R=`fn getCellCount() -> u32 {
  return min(cellTotal[cellTotalOffset], CAPACITY);
}`,z=m.kind===`cells`?m.table:void 0,B=j(`begin`),V=l.family===`s2`?`cellGetS2Key(${B}, CELL_LOW_BIT, CELL_RESOLUTION)`:`cellGetKey(${B}, CELL_HEADER, CELL_RESOLUTION, CELL_LOW_BIT)`;T.push(E({id:`${r}-cells`,operation:i,variant:`cells`,bindings:[C(`offsets`,F),C(`cellTotal`,I),...A(),w(`cellsOut`,p.cells),w(`countsOut`,p.rowCount)],invocationCount:g,declarations:`${R}
${l.family===`s2`?u:ee}`,body:`if (index >= getCellCount()) {
    cellsOut[cellsOutOffset + 2u * index] = 0xffffffffu;
    cellsOut[cellsOutOffset + 2u * index + 1u] = 0xffffffffu;
    countsOut[countsOutOffset + index] = 0u;
    return;
  }
  let begin = offsets[offsetsOffset + index];
  let key = ${V};
  cellsOut[cellsOutOffset + 2u * index] = key.y;
  cellsOut[cellsOutOffset + 2u * index + 1u] = key.x;
  // Roll-ups sum the child counts in the accumulation pass.
  countsOut[countsOutOffset + index] = ${z?`0u`:`offsets[offsetsOffset + index + 1u] - begin`};`}));let H=!!(p.fixedPointSum||p.sum),U=!!(p.minimum||p.maximum),W=m.kind===`rows`?m.values:void 0;if((H||U)&&m.kind===`rows`&&!W)throw Error(`${r} needs values to compute sums and extremes`);if(H&&z&&!z.fixedPointSum)throw Error(`${r} source table needs fixedPointSum to roll up sums`);if(z&&(p.minimum&&!z.minimum||p.maximum&&!z.maximum))throw Error(`${r} source table needs the extremes it rolls up`);let G=H?p.fixedPointSum??t(e,`${r}-sums-scratch`,`uint32x2`,g):void 0,K=G?n.sumAccumulator?.guards??S(`sum-guards`,g):void 0,q=G?S(`sum-overflow-flag`,1):void 0,J=p.minimum?S(`minimum-keys`,g):void 0,Y=p.maximum?S(`maximum-keys`,g):void 0,X=k?`permutation[permutationOffset + index]`:`index`,Z=()=>W?[...k?[C(`permutation`,k)]:[],C(`values`,W,`f32`)]:[];if((G||J||Y)&&T.push(E({id:`${r}-clear`,operation:i,variant:`clear`,bindings:[...G&&K&&q?[w(`sums`,G),w(`guards`,K),w(`sumFlag`,q)]:[],...J?[w(`minimumKeys`,J)]:[],...Y?[w(`maximumKeys`,Y)]:[]],invocationCount:g,body:`${G?`sums[sumsOffset + 2u * index] = 0u;
  sums[sumsOffset + 2u * index + 1u] = 0u;
  guards[guardsOffset + index] = 0u;
  if (index == 0u) { sumFlag[sumFlagOffset] = 0u; }`:``}
  ${J?`minimumKeys[minimumKeysOffset + index] = 0xffffffffu;`:``}
  ${Y?`maximumKeys[maximumKeysOffset + index] = 0u;`:``}`})),G||z){let e=W?`cellExtendI64(cellScaleValue(rowValue))`:`cellExtendI64(vec2u(childSums[childSumsOffset + 2u * index + 1u], childSums[childSumsOffset + 2u * index]))`,t=W?`let rowValue = values[valuesOffset + ${X}];
      if (abs(round(rowValue * SUM_SCALE)) > MAXIMUM_SCALED_VALUE) {
        atomicOr(&sumFlag[sumFlagOffset], 1u);
      }`:``;T.push(E({id:`${r}-accumulate-sums`,operation:i,variant:`accumulate-sums`,bindings:[C(`rowCells`,L),...Z(),...z&&G?[C(`childSums`,z.fixedPointSum)]:[],...z?[C(`childCounts`,z.rowCount),{name:`countsOut`,view:p.rowCount,type:`atomic<u32>`,access:`read_write`}]:[],...G&&K?[{name:`sums`,view:G,type:`atomic<u32>`,access:`read_write`},{name:`guards`,view:K,type:`atomic<u32>`,access:`read_write`}]:[],...G&&q&&W?[{name:`sumFlag`,view:q,type:`atomic<u32>`,access:`read_write`}]:[]],workgroupSize:v,invocationCount:h,guardIndex:!1,declarations:`${f(n.sumScale)}
${y}
const TILE_SIZE: u32 = ${v}u;
const NO_CELL: u32 = 0xffffffffu;
var<workgroup> tileCells: array<u32, ${v}>;
${G?`var<workgroup> tileGuard: array<u32, ${v}>;\nvar<workgroup> tileHigh: array<u32, ${v}>;\nvar<workgroup> tileLow: array<u32, ${v}>;`:``}
${z?`var<workgroup> tileCounts: array<u32, ${v}>;`:``}`,body:`let lane = localInvocationIndex;
  var cell = NO_CELL;
  ${G?`var value = vec3u(0u, 0u, 0u);`:``}
  ${z?`var childCount = 0u;`:``}
  if (index < INVOCATION_COUNT) {
    cell = rowCells[rowCellsOffset + index];
    if (cell != NO_CELL) {
      ${G?`${t}\n      value = ${e};`:``}
      ${z?`childCount = childCounts[childCountsOffset + index];`:``}
    }
  }
  tileCells[lane] = cell;
  ${G?`tileGuard[lane] = value.x;
  tileHigh[lane] = value.y;
  tileLow[lane] = value.z;`:``}
  ${z?`tileCounts[lane] = childCount;`:``}
  workgroupBarrier();
  for (var stride = 1u; stride < TILE_SIZE; stride = stride << 1u) {
    ${G?`var addValue = vec3u(0u, 0u, 0u);`:``}
    ${z?`var addCount = 0u;`:``}
    if (lane >= stride && tileCells[lane - stride] == cell) {
      ${G?`addValue = vec3u(tileGuard[lane - stride], tileHigh[lane - stride], tileLow[lane - stride]);`:``}
      ${z?`addCount = tileCounts[lane - stride];`:``}
    }
    workgroupBarrier();
    ${G?`value = cellAddI96(value, addValue);
    tileGuard[lane] = value.x;
    tileHigh[lane] = value.y;
    tileLow[lane] = value.z;`:``}
    ${z?`childCount += addCount;
    tileCounts[lane] = childCount;`:``}
    workgroupBarrier();
  }
  let isRunEnd = lane == TILE_SIZE - 1u || tileCells[lane + 1u] != cell;
  if (cell == NO_CELL || !isRunEnd) {
    return;
  }
  ${z?`atomicAdd(&countsOut[countsOutOffset + cell], childCount);`:``}
  ${G?`let previousLow = atomicAdd(&sums[sumsOffset + 2u * cell], value.z);
  let high = value.y + select(0u, 1u, previousLow + value.z < previousLow);
  var guardCarry = value.x + select(0u, 1u, high < value.y);
  if (high != 0u) {
    let previousHigh = atomicAdd(&sums[sumsOffset + 2u * cell + 1u], high);
    guardCarry += select(0u, 1u, previousHigh + high < previousHigh);
  }
  if (guardCarry != 0u) {
    atomicAdd(&guards[guardsOffset + cell], guardCarry);
  }`:``}`}))}if(n.sumAccumulator&&W){let e=n.sumAccumulator.rowOverflow;T.push(E({id:`${r}-row-overflow-clear`,operation:i,variant:`row-overflow-clear`,invocationCount:g,bindings:[w(`rowOverflow`,e)],body:`rowOverflow[rowOverflowOffset + index] = 0u;`}),E({id:`${r}-row-overflow`,operation:i,variant:`row-overflow`,invocationCount:h,bindings:[C(`rowCells`,L),...Z(),{name:`rowOverflow`,view:e,type:`atomic<u32>`,access:`read_write`}],declarations:f(n.sumScale),body:`let cell = rowCells[rowCellsOffset + index];
  if (cell == 0xffffffffu) { return; }
  let value = values[valuesOffset + ${X}];
  if (abs(round(value * SUM_SCALE)) > MAXIMUM_SCALED_VALUE) {
    atomicOr(&rowOverflow[rowOverflowOffset + cell], 1u);
  }`}))}if(G&&K&&q&&!n.sumAccumulator&&T.push(E({id:`${r}-saturate-sums`,operation:i,variant:`saturate-sums`,bindings:[C(`guards`,K),w(`sums`,G),{name:`sumFlag`,view:q,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:y,body:`let guardWord = guards[guardsOffset + index];
  if (cellIsI64Overflow(guardWord, sums[sumsOffset + 2u * index + 1u])) {
    let saturated = cellGetSaturatedI64(guardWord);
    sums[sumsOffset + 2u * index] = saturated.y;
    sums[sumsOffset + 2u * index + 1u] = saturated.x;
    atomicOr(&sumFlag[sumFlagOffset], 1u);
  }`})),J||Y){let e=W?`values[valuesOffset + ${X}]`:`childMinimums[childMinimumsOffset + index]`,t=W?`values[valuesOffset + ${X}]`:`childMaximums[childMaximumsOffset + index]`;T.push(E({id:`${r}-accumulate-extremes`,operation:i,variant:`accumulate-extremes`,bindings:[C(`rowCells`,L),...Z(),...z&&J?[C(`childMinimums`,z.minimum,`f32`)]:[],...z&&Y?[C(`childMaximums`,z.maximum,`f32`)]:[],...J?[{name:`minimumKeys`,view:J,type:`atomic<u32>`,access:`read_write`}]:[],...Y?[{name:`maximumKeys`,view:Y,type:`atomic<u32>`,access:`read_write`}]:[]],workgroupSize:v,invocationCount:h,guardIndex:!1,declarations:`${d}
const TILE_SIZE: u32 = ${v}u;
const NO_CELL: u32 = 0xffffffffu;
var<workgroup> tileCells: array<u32, ${v}>;
${J?`var<workgroup> tileMinimums: array<u32, ${v}>;`:``}
${Y?`var<workgroup> tileMaximums: array<u32, ${v}>;`:``}`,body:`let lane = localInvocationIndex;
  var cell = NO_CELL;
  ${J?`var minimumKey = 0xffffffffu;`:``}
  ${Y?`var maximumKey = 0u;`:``}
  if (index < INVOCATION_COUNT) {
    cell = rowCells[rowCellsOffset + index];
    if (cell != NO_CELL) {
      ${J?`minimumKey = getOrderedKey(${e});`:``}
      ${Y?`maximumKey = getOrderedKey(${t});`:``}
    }
  }
  tileCells[lane] = cell;
  ${J?`tileMinimums[lane] = minimumKey;`:``}
  ${Y?`tileMaximums[lane] = maximumKey;`:``}
  workgroupBarrier();
  for (var stride = 1u; stride < TILE_SIZE; stride = stride << 1u) {
    ${J?`var otherMinimum = 0xffffffffu;`:``}
    ${Y?`var otherMaximum = 0u;`:``}
    if (lane >= stride && tileCells[lane - stride] == cell) {
      ${J?`otherMinimum = tileMinimums[lane - stride];`:``}
      ${Y?`otherMaximum = tileMaximums[lane - stride];`:``}
    }
    workgroupBarrier();
    ${J?`minimumKey = min(minimumKey, otherMinimum);
    tileMinimums[lane] = minimumKey;`:``}
    ${Y?`maximumKey = max(maximumKey, otherMaximum);
    tileMaximums[lane] = maximumKey;`:``}
    workgroupBarrier();
  }
  let isRunEnd = lane == TILE_SIZE - 1u || tileCells[lane + 1u] != cell;
  if (cell == NO_CELL || !isRunEnd) {
    return;
  }
  ${J?`atomicMin(&minimumKeys[minimumKeysOffset + cell], minimumKey);`:``}
  ${Y?`atomicMax(&maximumKeys[maximumKeysOffset + cell], maximumKey);`:``}`}))}(p.sum||J||Y)&&T.push(E({id:`${r}-finish`,operation:i,variant:`finish`,bindings:[C(`cellTotal`,I),...p.sum&&G?[C(`sums`,G)]:[],...J?[C(`minimumKeys`,J)]:[],...Y?[C(`maximumKeys`,Y)]:[],...p.sum?[w(`sumValuesOut`,p.sum,`f32`)]:[],...p.minimum&&J?[w(`minimumsOut`,p.minimum,`f32`)]:[],...p.maximum&&Y?[w(`maximumsOut`,p.maximum,`f32`)]:[]],invocationCount:g,declarations:`${R}
${d}
${f(n.sumScale)}
${ne}`,body:`let isOccupied = index < getCellCount();
  let nan = getNaN();
  ${p.sum?`let total = vec2u(sums[sumsOffset + 2u * index + 1u], sums[sumsOffset + 2u * index]);
  // Exponent-scaled quotient: a division by SUM_SCALE may compile as a multiplication by the
  // reciprocal, which is subnormal (and flushed to zero) for scales above 2^126.
  sumValuesOut[sumValuesOutOffset + index] = getScaledQuotient(cellI64ToF32(total), SUM_SCALE, 1.0, 0);`:``}
  ${p.minimum&&J?`minimumsOut[minimumsOutOffset + index] = select(nan, decodeOrderedKey(minimumKeys[minimumKeysOffset + index]), isOccupied);`:``}
  ${p.maximum&&Y?`maximumsOut[maximumsOutOffset + index] = select(nan, decodeOrderedKey(maximumKeys[maximumKeysOffset + index]), isOccupied);`:``}`}));let Q=n.candidateSources??[],$=n.extraCounts??[];if(T.push(E({id:`${r}-publish`,operation:i,variant:`publish`,invocationCount:1,bindings:[C(`cellTotal`,I),w(`countOut`,p.status.count),w(`overflowOut`,p.status.overflow),...p.status.requiredCount?[w(`totalOut`,p.status.requiredCount)]:[],...$.map((e,t)=>w(`extraOut${t}`,e))],body:`let total = cellTotal[cellTotalOffset];
  let count = min(total, CAPACITY);
  countOut[countOutOffset] = count;
  overflowOut[overflowOutOffset] = select(0u, 1u, total > CAPACITY);
  ${p.status.requiredCount?`totalOut[totalOutOffset] = total;`:``}
  ${$.map((e,t)=>`extraOut${t}[extraOut${t}Offset] = count;`).join(`
  `)}`})),p.status.sumOverflow){let t=n.sumOverflowSources??[];T.push(c(e,{id:`${r}-sum-status`,operation:i,variant:`sum-status`,invocationCount:1,bindings:[...q?[C(`sumFlag`,q)]:[],...t.map((e,t)=>C(`sumOverflowIn${t}`,e)),w(`sumOverflowOut`,p.status.sumOverflow)],body:`sumOverflowOut[sumOverflowOutOffset] = select(0u, 1u, ${q?`sumFlag[sumFlagOffset] != 0u`:`false`}${t.map((e,t)=>` || sumOverflowIn${t}[sumOverflowIn${t}Offset] != 0u`).join(``)});`}))}return p.status.candidateOverflow&&T.push(c(e,{id:`${r}-candidate-status`,operation:i,variant:`candidate-status`,invocationCount:1,bindings:[...Q.map((e,t)=>C(`candidateIn${t}`,e)),w(`candidateOverflowOut`,p.status.candidateOverflow)],body:`candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, false${Q.map((e,t)=>` || candidateIn${t}[candidateIn${t}Offset] != 0u`).join(``)});`})),T}export{b as a,h as i,g as n,m as o,S as r,_ as s,y as t};