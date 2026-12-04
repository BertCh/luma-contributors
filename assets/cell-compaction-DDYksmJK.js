import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n,t as r}from"./counted-cell-source-BbJPxKvA.js";import{t as i}from"./cell-construction-snapshot-BWI0c0_F.js";import{t as a}from"./dggs-DHUGOOTR.js";import{r as o}from"./scan-total-B7xJNn_n.js";import{d as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-scan-DYqXBYCv.js";import{t as l}from"./gpu-sort-DJW-ayr2.js";import{s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,D as p,_ as m,j as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as _,o as v,r as y}from"./s2-hilbert-tables-D0rMRerU.js";import{a as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as x}from"./cell-dispatch-validation--MeYF3T2.js";import{a as S,r as C}from"./cell-table-BTSx-Fsu.js";import{t as w}from"./gpu-cell-topology-DSXGE_uU.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./point-observations-CeqP-hIo.js";import{n as D,o as O,r as k,s as A}from"./cells-CRsd45TB.js";import{a as j,o as M}from"./kernels-dkC2Ti97.js";import{Jg as N}from"./entry-preview-BpX85BBF.js";function P(e,t){let{id:n,layout:r}=t,i=t.keyLow.length,a=t=>s(e,`${n}-${t}`,`uint32`,i),o=[],d=t.keyLow,f=t.keyHigh;if(!t.sorted){let r=a(`sorted-low`),i=a(`paired-high`);d=a(`ordered-low`),f=a(`ordered-high`),o.push(...new l({id:`${n}-sort-low`,keys:t.keyLow,values:t.keyHigh,outputKeys:r,outputValues:i}).getCommandNodes(e),...new l({id:`${n}-sort-high`,keys:i,values:r,outputKeys:f,outputValues:d}).getCommandNodes(e))}let p=a(`flags`),m=a(`positions`);return o.push(u(e,{id:`${n}-boundaries`,operation:`GPUCellCompaction`,variant:`s2-boundaries`,invocationCount:i,bindings:[{name:`keyLow`,view:d,type:`u32`,access:`read`},{name:`keyHigh`,view:f,type:`u32`,access:`read`},{name:`flags`,view:p,type:`u32`,access:`read_write`}],declarations:y,body:`let key = vec2u(keyHigh[keyHighOffset + index], keyLow[keyLowOffset + index]);
  let valid = all(cellShiftRight(key, ${r.width}u) == vec2u(0u));
  var boundary = index == 0u;
  if (index > 0u) {
    boundary = any(key != vec2u(keyHigh[keyHighOffset + index - 1u], keyLow[keyLowOffset + index - 1u]));
  }
  flags[flagsOffset + index] = select(0u, 1u, valid && boundary);`}),...new c({id:`${n}-scan`,input:p,output:m,mode:`exclusive`}).getCommandNodes(e),u(e,{id:`${n}-emit`,operation:`GPUCellCompaction`,variant:`s2-unique`,invocationCount:i,bindings:[{name:`keyLow`,view:d,type:`u32`,access:`read`},{name:`keyHigh`,view:f,type:`u32`,access:`read`},{name:`flags`,view:p,type:`u32`,access:`read`},{name:`positions`,view:m,type:`u32`,access:`read`},{name:`cells`,view:t.cells,type:`u32`,access:`read_write`},{name:`count`,view:t.count,type:`u32`,access:`read_write`}],declarations:y,body:`if (index == 0u) {
    count[countOffset] = positions[positionsOffset + ${i-1}u] + flags[flagsOffset + ${i-1}u];
  }
  if (flags[flagsOffset + index] != 0u) {
    let compact = vec2u(keyHigh[keyHighOffset + index], keyLow[keyLowOffset + index]);
    let key = cellShiftLeft(compact, ${r.lowBit}u) | cellShiftLeft(vec2u(0u, 1u), ${r.lowBit-1}u);
    let slot = positions[positionsOffset + index];
    cells[cellsOffset + 2u * slot] = key.y;
    cells[cellsOffset + 2u * slot + 1u] = key.x;
  }`})),o}var F=`GPUCellCompaction`,I=2147483647,L=15,R=11;function z(){let e=[1],t=[1];for(let n=1;n<=R;n++)e.push(e[n-1]*7),t.push(t[n-1]*7-1);return{hexagon:e,pentagon:t}}function B(e,t){let n=z(),r=(e,t)=>`const ${e} = array<u32, ${t.length}>(${t.map(e=>`${e}u`).join(`, `)});`;return`
${e===`quadbin`?``:a.source}
${y}
const BITS_PER_LEVEL: u32 = ${e===`h3`?3:2}u;
const HEADER_HIGH: u32 = ${e===`s2`?0:v(e,0).headerHigh}u;
${e===`h3`?r(`H3_HEXAGON_SIZES`,n.hexagon):``}
${e===`h3`?r(`H3_PENTAGON_SIZES`,n.pentagon):``}

fn getLowBit(resolution: u32) -> u32 {
  return ${e===`s2`?`61u - 2u * resolution`:e===`quadbin`?`52u - 2u * resolution`:`45u - 3u * resolution`};
}

fn getInputKey(words: vec2u) -> vec2u {
  return ${t===`high-low`?`words`:`words.yx`};
}

fn getCanonicalKey(compact: vec2u, resolution: u32) -> vec2u {
  ${e===`s2`?`return cellShiftLeft(compact, getLowBit(resolution)) | cellShiftLeft(vec2u(0u, 1u), getLowBit(resolution) - 1u);`:`return cellGetKey(compact, HEADER_HIGH, resolution, getLowBit(resolution));`}
}

fn getKeyResolution(key: vec2u) -> u32 {
  return ${e===`s2`?`dggs_s2_get_level(key)`:e===`quadbin`?`(key.x >> 20u) & 0x1fu`:`dggs_h3_get_resolution(key)`};
}

fn isValidKey(key: vec2u) -> bool {
  return ${e===`s2`?`dggs_s2_is_valid_cell_id(key)`:e===`quadbin`?`cellIsValidQuadbin(key)`:`dggs_h3_is_valid_cell_id(key)`};
}

/** Number of descendants of a cell with this compact key, \`depth\` levels down; saturates. */
fn getDescendantCount(compact: vec2u, resolution: u32, depth: u32) -> u32 {
  ${e===`h3`?`if (depth > ${R}u) {
    return 0xffffffffu;
  }
  let pathBits = 3u * resolution;
  let baseCell = cellShiftRight(compact, pathBits).y;
  let isPentagon = dggs_h3_is_base_cell_pentagon(baseCell) &&
    all((compact & cellMaskLow(pathBits)) == vec2u(0u));
  return select(H3_HEXAGON_SIZES[depth], H3_PENTAGON_SIZES[depth], isPentagon);`:`return select(0xffffffffu, 1u << (2u * depth), depth < 16u);`}
}
`}var V=class{id;props;layout;constructor(r){let a=i(r,[`id`,`family`,[`operation`,[`type`,`resolution`,`minimumResolution`,`sorted`,`maximumDepth`]],`cells`,`wordOrder`,`mask`,`count`,`source`,[`output`,[`cells`,[`status`,[`count`,`requiredCount`,`overflow`,`droppedCount`,`candidateOverflow`]]]]]),o=t(a.id??`cell-compaction`,a);this.id=o.id??`cell-compaction`,this.props=o;let{id:s}=this,{operation:c,output:l}=o;if(e(s,[`quadbin`,`h3`,`s2`].includes(o.family),`family must be 'quadbin', 'h3' or 's2'`),_(s,o.family,c.resolution),this.layout=o.family===`s2`?{family:`s2`,resolution:c.resolution,lowBit:61-2*c.resolution,width:3+2*c.resolution,bitsPerLevel:2,headerHigh:0}:v(o.family,c.resolution),c.type===`compact`){let e=c.minimumResolution??0;m(s,`minimumResolution`,e,0,c.resolution)}else if(c.type===`uncompact`){let e=o.family===`h3`?R:L,t=c.maximumDepth??8;m(s,`maximumDepth`,t,0,e)}else throw Error(`${s} operation.type must be 'compact' or 'uncompact'`);if(o.wordOrder&&o.wordOrder!==`little-endian`&&o.wordOrder!==`high-low`)throw Error(`${s} wordOrder must be 'little-endian' or 'high-low'`);if(h(o.cells,[`uint32x2`],`${s} cells`),m(s,`cells.length`,o.cells.length,1,I),o.mask&&(h(o.mask,[`uint32`],`${s} mask`),o.mask.length!==o.cells.length))throw Error(`${s} mask must have the same length as cells`);for(let[e,t]of[[`count`,o.count],[`source.status.overflow`,o.source?.status.overflow],[`source.status.candidateOverflow`,o.source?.status.candidateOverflow],[`source.status.complete`,o.source?.status.complete],[`output.status.candidateOverflow`,l.status.candidateOverflow],[`output.status.count`,l.status.count],[`output.status.overflow`,l.status.overflow],[`output.status.requiredCount`,l.status.requiredCount],[`output.status.droppedCount`,l.status.droppedCount]])if(t&&(h(t,[`uint32`],`${s} ${e}`),t.length<1))throw Error(`${s} ${e} must contain one uint32 row`);h(l.cells,[`uint32x2`],`${s} output.cells`),m(s,`output.cells.length`,l.cells.length,1,I),n(s,o.source,l.status),g(s,[l.cells,l.status.count,l.status.overflow,l.status.requiredCount,l.status.droppedCount,l.status.candidateOverflow],[o.cells,o.mask,o.count,o.source?.status.overflow,o.source?.status.candidateOverflow,o.source?.status.complete]),x(s,{cells:l.cells,count:l.status.count,overflow:l.status.overflow,requiredCount:l.status.requiredCount,candidateOverflow:l.status.candidateOverflow,droppedCount:l.status.droppedCount},[{cells:l.cells,count:l.status.count,overflow:l.status.overflow,requiredCount:l.status.requiredCount}])}getCommandNodes(e){let{props:t,id:n}=this;return b(e,n,{cells:t.cells,mask:t.mask,inputCount:t.count,sourceOverflow:t.source?.status.overflow,sourceCandidateOverflow:t.source?.status.candidateOverflow,sourceComplete:t.source?.status.complete,outputCells:t.output.cells,...t.output.status}),f(e.device,n,`cell scratch`,t.cells.length*8,`reduce cells.length or use a device with larger bindings`),m(n,`cell scratch byteLength`,t.cells.length*8,0,e.device.limits.maxBufferSize),t.operation.type===`compact`&&t.family!==`s2`&&(m(n,`cell table parameter byteLength`,128,0,e.device.limits.maxBufferSize),f(e.device,n,`cell table parameters`,128,`use a device with larger bindings`)),p(this.id,e,[t.cells,t.mask,t.count,t.source?.status.overflow,t.source?.status.candidateOverflow,t.source?.status.complete,t.output.cells,t.output.status.count,t.output.status.overflow,t.output.status.requiredCount,t.output.status.droppedCount,t.output.status.candidateOverflow]),[...t.operation.type===`compact`?this.getCompactNodes(e,t.operation):this.getUncompactNodes(e,t.operation),...r(e,n,F,t.source,t.output.status)]}getInputBindings(){let{props:e}=this,t=[{name:`cells`,view:e.cells,type:`u32`,access:`read`}];return e.mask&&t.push({name:`mask`,view:e.mask,type:`u32`,access:`read`}),e.count&&t.push({name:`rowCount`,view:e.count,type:`u32`,access:`read`}),{bindings:t,rowCountWGSL:e.count?`rowCount[rowCountOffset]`:`${e.cells.length}u`,maskWGSL:e.mask?`mask[maskOffset + index] != 0u`:`true`}}getCompactNodes(e,t){let{id:n,props:r,layout:i}=this,{output:a}=r,o=r.cells.length,f=t.minimumResolution??0,p=t.resolution-f,m=t.sorted??!1,h=i.family===`s2`||S(i),g=(t,r=o)=>s(e,`${n}-${t}`,`uint32`,r),_=[],v=this.getInputBindings(),y=B(r.family,r.wordOrder??`little-endian`);a.status.droppedCount&&_.push(d(e,{id:`${n}-clear-dropped`,operation:F,view:a.status.droppedCount,type:`u32`,value:`0u`,componentCount:1}));let b=g(`key-low`),x=h?g(`key-high`):void 0,w=m||r.family===`s2`?void 0:g(`row-ids`);_.push(u(e,{id:`${n}-keys`,operation:F,variant:`compact-keys`,bindings:[...v.bindings,{name:`keyLow`,view:b,type:`u32`,access:`read_write`},...x?[{name:`keyHigh`,view:x,type:`u32`,access:`read_write`}]:[],...w?[{name:`rowIds`,view:w,type:`u32`,access:`read_write`}]:[],...a.status.droppedCount?[{name:`droppedCount`,view:a.status.droppedCount,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:o,declarations:`const RESOLUTION: u32 = ${t.resolution}u;
${y}`,body:`var compact = cellShiftLeft(vec2u(0u, 1u), ${i.width}u);
  if (index < ${v.rowCountWGSL}) {
    let key = getInputKey(vec2u(cells[cellsOffset + 2u * index], cells[cellsOffset + 2u * index + 1u]));
    if (${v.maskWGSL} && isValidKey(key) && getKeyResolution(key) == RESOLUTION) {
      compact = cellGetCompactKey(key, ${i.lowBit}u, ${i.width}u);
    } else {
      ${a.status.droppedCount?`atomicAdd(&droppedCount[droppedCountOffset], 1u);`:``}
    }
  }
  keyLow[keyLowOffset + index] = compact.y;
  ${x?`keyHigh[keyHighOffset + index] = compact.x;`:``}
  ${w?`rowIds[rowIdsOffset + index] = index;`:``}`}));let T=s(e,`${n}-unique-table`,`uint32x2`,o),E=g(`unique-count`,1);_.push(...i.family===`s2`?P(e,{id:`${n}-table`,layout:i,keyLow:b,keyHigh:x,sorted:m,cells:T,count:E}):C(e,{id:`${n}-table`,operation:F,layout:i,keyLow:b,keyHigh:x,rowIds:w,sorted:m,source:{kind:`rows`},sumScale:65536,output:{cells:T,rowCount:g(`unique-counts`),status:{count:E,overflow:g(`unique-overflow`,1)}}}));let D=g(`flags`),O=g(`depths`);_.push(u(e,{id:`${n}-analyze`,operation:F,variant:`analyze`,bindings:[{name:`cells`,view:T,type:`u32`,access:`read`},{name:`uniqueCount`,view:E,type:`u32`,access:`read`},{name:`flags`,view:D,type:`u32`,access:`read_write`},{name:`depths`,view:O,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`const RESOLUTION: u32 = ${t.resolution}u;
const MAXIMUM_DEPTH: u32 = ${p}u;
${y}

fn getCompactAt(row: u32) -> vec2u {
  return cellGetCompactKey(
    vec2u(cells[cellsOffset + 2u * row + 1u], cells[cellsOffset + 2u * row]), ${i.lowBit}u, ${i.width}u);
}

fn getAncestor(compact: vec2u, depth: u32) -> vec2u {
  return cellShiftRight(compact, BITS_PER_LEVEL * depth);
}

fn isLess(a: vec2u, b: vec2u) -> bool {
  return a.x < b.x || (a.x == b.x && a.y < b.y);
}

/** First row whose ancestor is >= (or, for upper bounds, > ) \`ancestor\`. */
fn findBound(ancestor: vec2u, depth: u32, rowCount: u32, isUpper: bool) -> u32 {
  var low = 0u;
  var high = rowCount;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) >> 1u;
    let value = getAncestor(getCompactAt(middle), depth);
    let goRight = select(isLess(value, ancestor), !isLess(ancestor, value), isUpper);
    if (goRight) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`,body:`let rowCount = uniqueCount[uniqueCountOffset];
  if (index >= rowCount) {
    flags[flagsOffset + index] = 0u;
    depths[depthsOffset + index] = 0u;
    return;
  }
  let compact = getCompactAt(index);
  var bestDepth = 0u;
  var bestStart = index;
  // Completeness is monotone: a complete ancestor implies complete descendants.
  for (var depth = 1u; depth <= MAXIMUM_DEPTH; depth++) {
    let ancestor = getAncestor(compact, depth);
    let lower = findBound(ancestor, depth, rowCount, false);
    let upper = findBound(ancestor, depth, rowCount, true);
    if (upper - lower != getDescendantCount(ancestor, RESOLUTION - depth, depth)) {
      break;
    }
    bestDepth = depth;
    bestStart = lower;
  }
  flags[flagsOffset + index] = select(0u, 1u, bestStart == index);
  depths[depthsOffset + index] = bestDepth;`}));let k=g(`positions`);_.push(...new c({id:`${n}-scan`,input:D,output:k,mode:`exclusive`}).getCommandNodes(e));let A=s(e,`${n}-emitted`,`uint32x2`,o),j=g(`sort-keys`),M=g(`sort-ids`),N=g(`total`,1);_.push(u(e,{id:`${n}-scatter`,operation:F,variant:`scatter`,bindings:[{name:`cells`,view:T,type:`u32`,access:`read`},{name:`flags`,view:D,type:`u32`,access:`read`},{name:`depths`,view:O,type:`u32`,access:`read`},{name:`positions`,view:k,type:`u32`,access:`read`},{name:`emitted`,view:A,type:`u32`,access:`read_write`},{name:`sortKeys`,view:j,type:`u32`,access:`read_write`},{name:`sortIds`,view:M,type:`u32`,access:`read_write`},{name:`total`,view:N,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`const RESOLUTION: u32 = ${t.resolution}u;
const ROW_COUNT: u32 = ${o}u;
${y}`,body:`let emitCount = positions[positionsOffset + ROW_COUNT - 1u] + flags[flagsOffset + ROW_COUNT - 1u];
  if (index == 0u) {
    total[totalOffset] = emitCount;
  }
  if (index >= emitCount) {
    // Padding rows sort last (resolutions are below 31).
    sortKeys[sortKeysOffset + index] = 31u;
    sortIds[sortIdsOffset + index] = index;
  }
  if (flags[flagsOffset + index] != 0u) {
    let depth = depths[depthsOffset + index];
    let compact = cellGetCompactKey(
      vec2u(cells[cellsOffset + 2u * index + 1u], cells[cellsOffset + 2u * index]), ${i.lowBit}u, ${i.width}u);
    let resolution = RESOLUTION - depth;
    let key = getCanonicalKey(cellShiftRight(compact, BITS_PER_LEVEL * depth), resolution);
    let slot = positions[positionsOffset + index];
    emitted[emittedOffset + 2u * slot] = key.y;
    emitted[emittedOffset + 2u * slot + 1u] = key.x;
    sortKeys[sortKeysOffset + slot] = resolution;
    sortIds[sortIdsOffset + slot] = slot;
  }`}));let I=r.family===`s2`?M:g(`ordered-ids`);return r.family!==`s2`&&_.push(...new l({id:`${n}-sort-resolution`,keys:j,values:M,outputKeys:g(`ordered-keys`),outputValues:I,keyBits:5}).getCommandNodes(e)),_.push(u(e,{id:`${n}-emit`,operation:F,variant:`emit`,bindings:[{name:`total`,view:N,type:`u32`,access:`read`},{name:`orderedIds`,view:I,type:`u32`,access:`read`},{name:`emitted`,view:A,type:`u32`,access:`read`},{name:`cellsOut`,view:a.cells,type:`u32`,access:`read_write`},{name:`countOut`,view:a.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:a.status.overflow,type:`u32`,access:`read_write`},...a.status.requiredCount?[{name:`totalOut`,view:a.status.requiredCount,type:`u32`,access:`read_write`}]:[]],invocationCount:a.cells.length,declarations:`const CAPACITY: u32 = ${a.cells.length}u;`,body:`let totalCells = total[totalOffset];
  let count = min(totalCells, CAPACITY);
  if (index == 0u) {
    countOut[countOutOffset] = count;
    overflowOut[overflowOutOffset] = select(0u, 1u, totalCells > CAPACITY);
    ${a.status.requiredCount?`totalOut[totalOutOffset] = totalCells;`:``}
  }
  var low = 0u;
  var high = 0u;
  if (index < count) {
    let slot = orderedIds[orderedIdsOffset + index];
    low = emitted[emittedOffset + 2u * slot];
    high = emitted[emittedOffset + 2u * slot + 1u];
  }
  cellsOut[cellsOutOffset + 2u * index] = low;
  cellsOut[cellsOutOffset + 2u * index + 1u] = high;`})),_}getUncompactNodes(e,t){let{id:n,props:r}=this,{output:i}=r,a=r.cells.length,c=t.maximumDepth??8,l=(t,r=a)=>s(e,`${n}-${t}`,`uint32`,r),f=[],p=this.getInputBindings(),m=B(r.family,r.wordOrder??`little-endian`),h=`const RESOLUTION: u32 = ${t.resolution}u;
const MAXIMUM_DEPTH: u32 = ${c}u;
${m}

fn getCompact(key: vec2u, resolution: u32) -> vec2u {
  let lowBit = getLowBit(resolution);
  return cellGetCompactKey(key, lowBit, ${r.family===`s2`?64:52}u - lowBit);
}`;i.status.droppedCount&&f.push(d(e,{id:`${n}-clear-dropped`,operation:F,view:i.status.droppedCount,type:`u32`,value:`0u`,componentCount:1}));let g=l(`counts`);f.push(u(e,{id:`${n}-count`,operation:F,variant:`uncompact-count`,bindings:[...p.bindings,{name:`counts`,view:g,type:`u32`,access:`read_write`},...i.status.droppedCount?[{name:`droppedCount`,view:i.status.droppedCount,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:a,declarations:h,body:`var descendants = 0u;
  if (index < ${p.rowCountWGSL}) {
    let key = getInputKey(vec2u(cells[cellsOffset + 2u * index], cells[cellsOffset + 2u * index + 1u]));
    var keep = false;
    if (${p.maskWGSL} && isValidKey(key)) {
      let resolution = getKeyResolution(key);
      if (resolution <= RESOLUTION && RESOLUTION - resolution <= MAXIMUM_DEPTH) {
        keep = true;
        descendants = getDescendantCount(getCompact(key, resolution), resolution, RESOLUTION - resolution);
      }
    }
    if (!keep) {
      ${i.status.droppedCount?`atomicAdd(&droppedCount[droppedCountOffset], 1u);`:``}
    }
  }
  counts[countsOffset + index] = descendants;`}));let _=l(`offsets`),v=l(`scan-total`,1);return f.push(...o(e,{id:`${n}-scan`,operation:F,counts:g,offsets:_,rowCount:a,total:v})),f.push(u(e,{id:`${n}-expand`,operation:F,variant:`uncompact-expand`,bindings:[{name:`cells`,view:r.cells,type:`u32`,access:`read`},{name:`scanTotal`,view:v,type:`u32`,access:`read`},{name:`offsets`,view:_,type:`u32`,access:`read`},{name:`cellsOut`,view:i.cells,type:`u32`,access:`read_write`},{name:`countOut`,view:i.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:i.status.overflow,type:`u32`,access:`read_write`},...i.status.requiredCount?[{name:`totalOut`,view:i.status.requiredCount,type:`u32`,access:`read_write`}]:[]],invocationCount:i.cells.length,declarations:`const CAPACITY: u32 = ${i.cells.length}u;
const ROW_COUNT: u32 = ${a}u;
${h}

/** The \`rank\`-th (ascending) descendant path \`depth\` levels below \`compact\`. */
fn getDescendant(compact: vec2u, resolution: u32, depth: u32, rankIn: u32) -> vec2u {
  ${r.family===`h3`?`var rank = rankIn;
  var digits = vec2u(0u);
  var isChain = dggs_h3_is_base_cell_pentagon(cellShiftRight(compact, 3u * resolution).y) &&
    all((compact & cellMaskLow(3u * resolution)) == vec2u(0u));
  for (var step = 0u; step < depth; step++) {
    let remaining = depth - 1u - step;
    var digit = 0u;
    if (isChain) {
      // Pentagon: digit 0 keeps the pentagon, digit 1 is deleted, digits 2..6 are hexagons.
      if (rank >= H3_PENTAGON_SIZES[remaining]) {
        rank = rank - H3_PENTAGON_SIZES[remaining];
        digit = 2u + rank / H3_HEXAGON_SIZES[remaining];
        rank = rank % H3_HEXAGON_SIZES[remaining];
        isChain = false;
      }
    } else {
      digit = rank / H3_HEXAGON_SIZES[remaining];
      rank = rank % H3_HEXAGON_SIZES[remaining];
    }
    digits = cellShiftLeft(digits, 3u) | vec2u(0u, digit);
  }
  return cellShiftLeft(compact, 3u * depth) | digits;`:`return cellShiftLeft(compact, 2u * depth) | vec2u(0u, rankIn);`}
}`,body:`let totalCells = scanTotal[scanTotalOffset];
  let count = min(totalCells, CAPACITY);
  if (index == 0u) {
    countOut[countOutOffset] = count;
    overflowOut[overflowOutOffset] = select(0u, 1u, totalCells > CAPACITY);
    ${i.status.requiredCount?`totalOut[totalOutOffset] = totalCells;`:``}
  }
  var result = vec2u(0u);
  if (index < count) {
    // Last row whose offset is <= index; zero-count rows share the next row's offset.
    var low = 0u;
    var high = ROW_COUNT;
    loop {
      if (low >= high) {
        break;
      }
      let middle = (low + high) >> 1u;
      if (offsets[offsetsOffset + middle] <= index) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    let row = low - 1u;
    let key = getInputKey(vec2u(cells[cellsOffset + 2u * row], cells[cellsOffset + 2u * row + 1u]));
    let resolution = getKeyResolution(key);
    let depth = RESOLUTION - resolution;
    let compact = getDescendant(getCompact(key, resolution), resolution, depth, index - offsets[offsetsOffset + row]);
    result = getCanonicalKey(compact, RESOLUTION);
  }
  cellsOut[cellsOutOffset + 2u * index] = result.y;
  cellsOut[cellsOutOffset + 2u * index + 1u] = result.x;`})),f}},H=[140.6,37.1,142.6,38.3],U=7,W=343,G=.1,K=Math.cos((H[1]+H[3])/2*Math.PI/180);function q(e){let t=Math.sin(e*12.9898+4.1)*43758.5453;return t-Math.floor(t)}var J=T({parameters:N,geographicWindow:H,caption:`Compact a masked H3 disk around the M7.3 Honshu earthquake in March 2022.`,createInputs:()=>({center:Float32Array.from(E()),pointer:[(H[0]+H[2])/2,(H[1]+H[3])/2]}),build(e,t,n){let r=e.upload(`center`,`float32x2`,t.center),i=k(e,`h3`,4,r),a=e.allocate(`disk`,`uint32x2`,U);e.graph.add(new w({id:`disk-topology`,family:`h3`,operation:{type:`disk`,k:1},cells:i.view,output:{cells:a.view}}));let o=e.allocate(`children`,`uint32x2`,W);e.graph.add(new w({id:`children-topology`,family:`h3`,operation:{type:`children`,resolution:6,inputResolution:4},cells:a.view,output:{cells:o.view}}));let s=D(e,`h3`,o,`input-geometry`),c=e.upload(`row-hashes`,`float32`,Float32Array.from({length:W},(e,t)=>q(t))),l=e.allocate(`mask-control`,`float32`,4),u=e.allocate(`mask`,`uint32`,W);M(e,{id:`mask-eraser`,invocationCount:W,bindings:[{name:`centers`,buffer:s.centers,access:`read`},{name:`hashes`,buffer:c,access:`read`},{name:`control`,buffer:l,access:`read`},{name:`mask`,buffer:u,access:`read_write`}],body:`let base = centersOffset + index * 2u;
  let offset = vec2<f32>(
    (centers[base] - control[controlOffset + 1u]) * ${K},
    centers[base + 1u] - control[controlOffset + 2u]
  );
  let isErased = length(offset) < control[controlOffset + 3u];
  let isKept = hashes[hashesOffset + index] < control[controlOffset];
  mask[maskOffset + index] = select(0u, 1u, isKept && !isErased);`});let d=e.allocate(`compacted`,`uint32x2`,W),f=e.allocate(`count`,`uint32`,1),p=e.allocate(`overflow`,`uint32`,1);e.graph.add(new V({family:`h3`,operation:{type:`compact`,resolution:6,minimumResolution:n.minimumResolution},cells:o.view,mask:u.view,output:{cells:d.view,status:{count:f.view,overflow:p.view}}}));let m=D(e,`h3`,d,`output-geometry`),h=O(W,10,6),g=A(W,10,6);return{outputs:{inputBoundaries:s.boundaries,boundaries:m.boundaries,mask:u,count:f,indices:e.upload(`fill-indices`,`uint32`,h.indices),owners:e.upload(`fill-owners`,`uint32`,h.owners),triangleCount:h.triangleCount,wireframe:e.upload(`wireframe`,`uint32`,g),wireframeCount:g.length/3,resolutions:j(e,`compacted-resolution`,d,20)},update:e=>l.write(Float32Array.of(e.keep,t.pointer[0],t.pointer[1],G))}},rebuildOn:[`minimumResolution`],interaction:{kind:`window`,hint:`erase cells`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){t.pointer=[e.x,e.y];let i=r(n.mask),a=r(n.count),o=0;if(i)for(let e of i)e===0&&o++;return{rerun:!0,glyphs:[{shape:`ring`,at:t.pointer,radius:G,dashed:!0}],readout:`${o} of ${W} inputs masked · ${a?a[0]:`…`} cells out`}}},draw:({outputs:e})=>[{layer:`triangles`,context:!0,positions:e.inputBoundaries,triangles:e.wireframe,count:e.wireframeCount,radius:.8,alpha:.5},{layer:`polygons`,positions:e.boundaries,indices:e.indices,owners:e.owners,values:e.resolutions,triangleCount:e.triangleCount,ramp:`categorical`,alpha:.8},{layer:`triangles`,positions:e.boundaries,triangles:e.wireframe,count:e.wireframeCount,radius:1.6}]});export{J as default};