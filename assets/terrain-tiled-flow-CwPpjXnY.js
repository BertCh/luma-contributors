import{t as e}from"./common-BvC4CAOY.js";import{a as t,n}from"./raster-grid-metadata-DO6MhI3g.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{C as o,N as s,O as c,_ as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as d,t as f}from"./graph-chunk-groups-Dy8Uitqd.js";import{i as p,r as m}from"./terrain-flow-tracing-Cf_CPa6a.js";import{c as h,l as g,n as _,r as v,t as y}from"./terrain-processing-utils-CjmoxC_q.js";import{s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as x,i as S,r as C}from"./gpu-terrain-branching-flow-MrCPne2S.js";import{n as w,t as T}from"./terrain-resolution-status-B6nm5SEk.js";import{u as E}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as D}from"./binary-search-wgsl-KqEjkes6.js";import{t as O}from"./gpu-sort-DJW-ayr2.js";import{s as k}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as A,r as j}from"./analysis-validation-error-CvcPbFHS.js";import{n as M}from"./define-run-CmSjKmXo.js";import{ut as N}from"./entry-preview-BpX85BBF.js";import{d as P,f as F,l as I,m as ee,o as te,r as ne,u as re}from"./terrain-Dz9o1NHX.js";function ie(t,n,i){let a=n.grid.width*n.grid.height,o=r(t,`${i}-fractions`,`float32`,a*8),s=r(t,`${i}-runoff`,`float32`,a),c=r(t,`${i}-streams`,`uint32`,a),l=r(t,`${i}-accumulation`,`float32`,a),u=r(t,`${i}-status`,`uint32`,a),d=r(t,`${i}-unresolved`,`uint32`,1),p=[0,1].map(e=>r(t,`${i}-reach-${e}`,`uint32`,a)),g=`${m(n.grid.width,n.grid.height,n.directionEncoding)}\n${y}
fn isStreamWord(word: u32) -> bool { return word != 0u && word < UNRESOLVED_DIRECTION; }`,_=`${g}
fn getTileParameter(word: u32) -> u32 { return getChunkParameter(36u + word); }`,v=[];n.tiles.forEach((e,n)=>{let[r,a,l,u]=e.owned;v.push(f(t,{id:`${i}-exchange-owned-${n}`,pipelineId:`${i}-exchange-owned`,operation:`GPUTerrainTiledFlow`,invocationCount:l*u,declarations:_,parameterValues:[e.width,r,a,l,u,e.column+r,e.row+a],bindings:[h(`directions`,e.flowDirections),...e.fractions?[h(`inputFractions`,e.fractions)]:[],h(`inputRunoff`,e.runoff),h(`inputStreams`,e.streams),h(`fractions`,o,`read_write`),h(`runoff`,s,`read_write`),h(`streams`,c,`read_write`)],body:`let ownedWidth = getTileParameter(3u);
let local = (index / ownedWidth + getTileParameter(2u)) * getTileParameter(0u) + index % ownedWidth + getTileParameter(1u);
let cell = (index / ownedWidth + getTileParameter(6u)) * GRID_WIDTH + index % ownedWidth + getTileParameter(5u);
let stream = inputStreams[inputStreamsOffset + local];
let code = getFlowDirectionCode(directions[directionsOffset + local]);
var valid = stream < UNRESOLVED_DIRECTION;
${e.fractions?`valid = valid && code != NO_CELL;`:`valid = valid && (code == 0u || (code <= 128u && (code & (code - 1u)) == 0u && getFlowReceiver(cell, code) != NO_CELL));`}
runoff[runoffOffset + cell] = select(getNaN(), inputRunoff[inputRunoffOffset + local], valid);
streams[streamsOffset + cell] = stream;
for (var direction = 0u; direction < 8u; direction++) { fractions[fractionsOffset + cell * 8u + direction] = ${e.fractions?`inputFractions[inputFractionsOffset + local * 8u + direction]`:`select(0.0, 1.0, code == (1u << direction))`}; }`}))});let x=n.maximumIterations??e(n.grid.width+n.grid.height,128,1024),S=C(t,{id:`${i}-dag`,grid:n.grid,fractions:o,values:s,mode:`transport`,maximumIterations:x,output:{values:l,status:u,unresolvedCount:d}});v.push(...S.nodes),v.push(b(t,{id:`${i}-reach-seeds`,operation:`GPUTerrainTiledFlow`,invocationCount:a,declarations:g,bindings:[h(`fractions`,o),h(`streams`,c),h(`status`,u),h(`reach`,p[0],`read_write`)],body:`var parent = NO_CELL;
if (status[statusOffset + index] == 1u && isStreamWord(streams[streamsOffset + index])) {
 var donors = 0u; var inherited = index;
 for (var direction = 0u; direction < 8u; direction++) {
  let neighbor = getFlowReceiver(index, 1u << direction);
  if (neighbor == NO_CELL || !isStreamWord(streams[streamsOffset + neighbor]) || !(fractions[fractionsOffset + neighbor * 8u + (direction + 4u) % 8u] > 0.0)) { continue; }
  donors++;
  var receiverCount = 0u;
  for (var receiverDirection = 0u; receiverDirection < 8u; receiverDirection++) { receiverCount += u32(fractions[fractionsOffset + neighbor * 8u + receiverDirection] > 0.0); }
  inherited = select(neighbor, index, receiverCount > 1u);
 }
 parent = select(index, inherited, donors == 1u);
}
reach[reachOffset + index] = parent;`}));let w=Math.ceil(Math.log2(Math.max(a,1)));for(let e=0;e<w;e++)v.push(b(t,{id:`${i}-reach-jump-${e}`,operation:`GPUTerrainTiledFlow`,invocationCount:a,bindings:[h(`previous`,p[e%2]),h(`next`,p[(e+1)%2],`read_write`)],body:`let parent = previous[previousOffset + index]; var ancestor = parent; if (parent != 0xffffffffu) { ancestor = previous[previousOffset + parent]; } next[nextOffset + index] = ancestor;`}));return n.tiles.forEach((e,n)=>{let[r,a,o,s]=e.owned;v.push(f(t,{id:`${i}-publish-${n}`,pipelineId:`${i}-publish`,operation:`GPUTerrainTiledFlow`,invocationCount:e.width*e.height,declarations:_,parameterValues:[e.width,r,a,o,s,e.column+r,e.row+a],bindings:[h(`values`,l),h(`globalStatus`,u),h(`globalReach`,p[w%2]),h(`accumulation`,e.output.accumulation,`read_write`),h(`status`,e.output.status,`read_write`),h(`reachIds`,e.output.reachIds,`read_write`)],body:`let column = index % getTileParameter(0u); let row = index / getTileParameter(0u);
let ownedColumn = getTileParameter(1u); let ownedRow = getTileParameter(2u);
let owned = column >= ownedColumn && column - ownedColumn < getTileParameter(3u) && row >= ownedRow && row - ownedRow < getTileParameter(4u);
var value = getNaN(); var state = 0u; var reach = NO_CELL;
if (owned) {
 let cell = (row - ownedRow + getTileParameter(6u)) * GRID_WIDTH + column - ownedColumn + getTileParameter(5u);
 value = values[valuesOffset + cell]; state = globalStatus[globalStatusOffset + cell]; reach = globalReach[globalReachOffset + cell];
}
accumulation[accumulationOffset + index] = value; status[statusOffset + index] = state; reachIds[reachIdsOffset + index] = reach;`}))}),v.push(...T(t,{id:i,operation:`GPUTerrainTiledFlow`,states:u,status:n.output?.status,iterationLimitReached:{source:S.iterationStatus,expression:`u32(source[sourceOffset + 2u] >= ${x}u && source[sourceOffset + 3u] == 0u)`}})),v}var L=536870911,ae=4294967295,oe=512,se=5,R=2147483646,z=536870911,ce=4294967295,le=6;function ue(e,t){let n=e.id??`terrain-tiled-flow`;j(n,[`auto`,`resident`,`tiled`].includes(e.execution??`auto`),`execution must be 'auto', 'resident' or 'tiled'`),j(n,[`d8`,`branching`].includes(e.routing??`d8`),`routing must be 'd8' or 'branching'`),j(n,e.execution!==`tiled`||e.routing!==`branching`,`execution 'tiled' requires routing 'd8'`);let r=e.grid.width*e.grid.height,i=e.maximumIterations??Math.max(128,Math.min(1024,e.grid.width+e.grid.height)),a=e.routing!==`branching`&&e.execution!==`resident`&&(e.execution===`tiled`||r>536870911||r*32>Math.min(t.limits.maxStorageBufferBindingSize,t.limits.maxBufferSize))?`tiled`:`resident`,o=S(i)+e.tiles.length*2+1+Math.ceil(Math.log2(r))+le,s=B(e.tiles.length);return{requestedExecution:e.execution??`auto`,selectedExecution:a,residentFractionsByteLength:r*32,estimatedCommandNodeCount:a===`tiled`?s:o,worstCaseCommandNodeCount:e.routing===`branching`||e.execution===`resident`?o:e.execution===`tiled`?s:Math.max(o,s)}}function B(e){return e*se+oe}function de(e,t){c(e,`grid.width`,t.grid.width,R),c(e,`grid.height`,t.grid.height,R);let n=0,r=0,i=[],a=t.tiles.map(e=>{let[t,a,o,s]=e.owned,c=o*s,l=o===1||s===1?c:o*2+(s-2)*2,u=n;return n+=l,r=Math.max(r,c),i.push(e.column+t,e.row+a,o,s,u),{column:e.column+t,row:e.row+a,width:o,height:s,boundaryBase:u,boundaryCount:l}});l(e,`tile owned cell count`,r,1,L),l(e,`coarse boundary cell count`,n,1,L);let o=[...new Set(a.flatMap(e=>[e.row,e.row+e.height]))].sort((e,t)=>e-t),s=[],u=[];for(let t of o.slice(0,-1)){let n=a.map((e,t)=>({...e,index:t})).filter(e=>e.row<=t&&t<e.row+e.height).sort((e,t)=>e.column-t.column);s.push(u.length/2,t);for(let e of n)u.push(e.index,e.column);c(e,`tile index words`,u.length,ae)}return{tiles:a,boundaryCount:n,maximumCellCount:r,rectangles:Uint32Array.from(i),rowBands:Uint32Array.from(s),columnBands:Uint32Array.from(u),estimatedCommandNodeCount:B(t.tiles.length)}}function V(e,t,n){for(let[r,i]of[[`tile tour sums scratch`,n.maximumCellCount*32],[`boundary tour sums scratch`,n.boundaryCount*32],[`tile index rectangles`,n.rectangles.byteLength],[`tile index row bands`,n.rowBands.byteLength],[`tile index column bands`,n.columnBands.byteLength]])o(e.device,t,r,i,`use fewer, larger tiles or reduce the largest tile dimensions`),l(t,`${r} buffer bytes`,i,1,e.device.limits.maxBufferSize)}var fe=`
const TILE_NONE: u32 = 0xffffffffu;
fn tileParameter(word: u32) -> u32 { return getChunkParameter(36u + word); }
fn tileWidth() -> u32 { return tileParameter(4u); }
fn tileHeight() -> u32 { return tileParameter(5u); }
fn localInput(cell: u32) -> u32 { return (cell / tileWidth() + tileParameter(3u)) * tileParameter(0u) + cell % tileWidth() + tileParameter(2u); }
fn globalCell(cell: u32) -> u32 { return (cell / tileWidth() + tileParameter(7u)) * GRID_WIDTH + cell % tileWidth() + tileParameter(6u); }
fn localCell(cell: u32) -> u32 {
 let column = cell % GRID_WIDTH; let row = cell / GRID_WIDTH;
 if (column < tileParameter(6u) || row < tileParameter(7u) || column - tileParameter(6u) >= tileWidth() || row - tileParameter(7u) >= tileHeight()) { return TILE_NONE; }
 return (row - tileParameter(7u)) * tileWidth() + column - tileParameter(6u);
}
fn isBoundary(cell: u32) -> bool { let column = cell % tileWidth(); let row = cell / tileWidth(); return column == 0u || row == 0u || column + 1u == tileWidth() || row + 1u == tileHeight(); }
fn boundaryLocal(slot: u32, width: u32, height: u32) -> u32 {
 if (width == 1u || height == 1u) { return slot; }
 if (slot < width) { return slot; }
 let middle = (height - 2u) * 2u;
 if (slot < width + middle) { let edge = slot - width; return (edge / 2u + 1u) * width + (edge % 2u) * (width - 1u); }
 return (height - 1u) * width + slot - width - middle;
}
fn boundarySlot(cell: u32, width: u32, height: u32) -> u32 {
 if (width == 1u || height == 1u) { return cell; }
 let column = cell % width; let row = cell / width;
 if (row == 0u) { return column; }
 if (row + 1u == height) { return width + (height - 2u) * 2u + column; }
 return width + (row - 1u) * 2u + u32(column != 0u);
}
fn localNeighbor(cell: u32, direction: u32) -> u32 {
 let global = getFlowReceiver(globalCell(cell), 1u << direction);
 if (global == NO_CELL) { return TILE_NONE; }
 return localCell(global);
}
fn isStream(word: u32) -> bool { return word != 0u && word < UNRESOLVED_DIRECTION; }
`,H=`${D(`rowBands`,`u64`)}
${D(`columnBands`,`u64`)}
fn globalBoundary(cell: u32) -> u32 {
 let column = cell % GRID_WIDTH; let row = cell / GRID_WIDTH;
 let bandCount = (arrayLength(&rowBands) - rowBandsOffset) / 2u;
 let band = upperBoundRowBands(0u, bandCount, vec2<u32>(row, TILE_NONE)) - 1u;
 let first = rowBands[rowBandsOffset + band * 2u];
 var last = (arrayLength(&columnBands) - columnBandsOffset) / 2u;
 if (band + 1u < bandCount) { last = rowBands[rowBandsOffset + (band + 1u) * 2u]; }
 let interval = upperBoundColumnBands(first, last, vec2<u32>(column, TILE_NONE)) - 1u;
 let tile = columnBands[columnBandsOffset + interval * 2u] * 5u + rectanglesOffset;
 let width = rectangles[tile + 2u]; let height = rectangles[tile + 3u];
 let local = (row - rectangles[tile + 1u]) * width + column - rectangles[tile];
 return rectangles[tile + 4u] + boundarySlot(local, width, height);
}
`;function U(e,t){let n=new Map,r=0,i=0,a=0;for(let o of t)for(let t of o.nodes){r+=(t.workload?.commandCount??1)*o.repetitions,i+=(t.workload?.maximumInvocationCount??0)*o.repetitions,a+=(t.workload?.maximumWorkgroupCount??0)*o.repetitions;for(let r of t.resources??[]){if(!(`buffer`in r))throw Error(`${e} terrain tile sequences require buffer-only compute passes`);let t=r.buffer,i=t.buffer,a=n.get(i),o=a?.buffer,s=Math.min(t.byteOffset,o?.byteOffset??t.byteOffset),c=Math.max(t.byteOffset+(t.length-1)*t.byteStride+t.rowByteLength,o?o.byteOffset+(o.length-1)*o.byteStride+o.rowByteLength:0);n.set(i,{buffer:i.graph.createDataView(i,{format:`uint32`,byteOffset:s,length:(c-s)/4}),usage:a?.usage===`storage-read-write`||r.usage===`storage-read-write`?`storage-read-write`:`storage-read`})}}return A({id:e,resources:[...n.values()],workload:{operation:`GPUTerrainTiledFlow`,commandCount:r,maximumInvocationCount:i,maximumWorkgroupCount:a},compile:n=>{let r=new Map;try{for(let i of t)for(let t of i.nodes){if(t.type!==`compute`)throw Error(`${e} terrain tile sequences require compute passes`);r.has(t)||r.set(t,t.compile(n))}}catch(e){for(let e of r.values())e.destroy?.();throw e}return{encode:e=>{for(let n of t)for(let t=0;t<n.repetitions;t++)for(let t of n.nodes)r.get(t).encode(e)},destroy:()=>{for(let e of r.values())e.destroy?.()}}}})}function W(e,t,n){n>=2&&e.push({nodes:t,repetitions:Math.floor(n/2)}),n%2&&e.push({nodes:[t[0]],repetitions:1})}var G=`
alias TerrainRunoffSum = array<u32, 11>;
fn terrainZeroSum() -> TerrainRunoffSum { return TerrainRunoffSum(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u); }
fn terrainEncodeRunoff(value: f32, state: u32) -> TerrainRunoffSum {
 var result = TerrainRunoffSum(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
 if (state != 1u) { result[10] = 1u; return result; }
 let bits = bitcast<u32>(value); let exponent = (bits >> 23u) & 255u;
 var significand = bits & 0x7fffffu; var shift = 0u;
 if (exponent != 0u) { significand |= 0x800000u; shift = exponent - 1u; }
 let word = shift / 32u; let bit = shift % 32u;
 result[word] = significand << bit; result[word + 1u] = (significand >> 1u) >> (31u - bit);
 return result;
}
fn terrainAddRunoff(first: TerrainRunoffSum, second: TerrainRunoffSum) -> TerrainRunoffSum {
 var result = TerrainRunoffSum(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u); var carry = 0u;
 var firstWords = first; var secondWords = second;
 for (var word = 0u; word < 10u; word++) {
  let partial = firstWords[word] + secondWords[word]; let total = partial + carry;
  carry = u32(partial < firstWords[word]) | u32(total < partial); result[word] = total;
 }
 result[10] = first[10] + second[10]; return result;
}
fn terrainSubtractRunoff(first: TerrainRunoffSum, second: TerrainRunoffSum) -> TerrainRunoffSum {
 var result = TerrainRunoffSum(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u); var borrow = 0u;
 var firstWords = first; var secondWords = second;
 for (var word = 0u; word < 10u; word++) {
  let partial = firstWords[word] - secondWords[word]; let total = partial - borrow;
  borrow = u32(firstWords[word] < secondWords[word]) | u32(partial < borrow); result[word] = total;
 }
 result[10] = first[10] - second[10]; return result;
}
fn terrainRunoffBitsBelow(value: TerrainRunoffSum, count: u32) -> bool {
 var words = value;
 let whole = count / 32u; let remainder = count % 32u; var found = false;
 for (var word = 0u; word < 10u; word++) {
  if (word < whole) { found = found || words[word] != 0u; }
  else if (word == whole) { found = found || (words[word] & ((1u << remainder) - 1u)) != 0u; }
 }
 return found;
}
fn terrainDecodeRunoff(value: TerrainRunoffSum) -> f32 {
 var words = value;
 var leading = 0u; var found = false;
 for (var reverse = 10u; reverse > 0u; reverse--) {
  let word = reverse - 1u;
  if (!found && words[word] != 0u) { leading = word * 32u + firstLeadingBit(words[word]); found = true; }
 }
 if (!found) { return 0.0; }
 if (leading < 23u) { return bitcast<f32>(value[0]); }
 let shift = leading - 23u; let word = shift / 32u; let bit = shift % 32u;
 var significand = words[word] >> bit;
 if (word + 1u < 10u) { significand |= (words[word + 1u] << 1u) << (31u - bit); }
 if (shift > 0u) {
  let position = shift - 1u; let roundBit = (words[position / 32u] >> (position % 32u)) & 1u;
  if (roundBit != 0u && (terrainRunoffBitsBelow(value, position) || (significand & 1u) != 0u)) { significand++; }
 }
 var exponent = leading - 22u;
 if (significand == 0x1000000u) { significand >>= 1u; exponent++; }
 if (exponent >= 255u) { var infinityBits = 0x7f800000u; return bitcast<f32>(infinityBits); }
 return bitcast<f32>((exponent << 23u) | (significand & 0x7fffffu));
}
`,K=`
fn terrainLoadRunoff(edge: u32) -> TerrainRunoffSum {
 let first = firstPlaneOffset + edge * 4u; let second = secondPlaneOffset + edge * 4u; let third = thirdPlaneOffset + edge * 4u;
 return TerrainRunoffSum(firstPlane[first], firstPlane[first + 1u], firstPlane[first + 2u], firstPlane[first + 3u], secondPlane[second], secondPlane[second + 1u], secondPlane[second + 2u], secondPlane[second + 3u], thirdPlane[third], thirdPlane[third + 1u], thirdPlane[third + 2u]);
}
`,q=`
fn terrainStoreRunoff(edge: u32, value: TerrainRunoffSum) {
 let first = firstOutputOffset + edge * 4u; let second = secondOutputOffset + edge * 4u; let third = thirdOutputOffset + edge * 4u;
 firstOutput[first] = value[0]; firstOutput[first + 1u] = value[1]; firstOutput[first + 2u] = value[2]; firstOutput[first + 3u] = value[3];
 secondOutput[second] = value[4]; secondOutput[second + 1u] = value[5]; secondOutput[second + 2u] = value[6]; secondOutput[second + 3u] = value[7];
 thirdOutput[third] = value[8]; thirdOutput[third + 1u] = value[9]; thirdOutput[third + 2u] = value[10]; thirdOutput[third + 3u] = 0u;
}
`;function J(e,t,n){let i=(i,a=n)=>r(e,`${t}-${i}`,`uint32`,a),a=[0,1].map(e=>[i(`sums-${e}-0`,n*8),i(`sums-${e}-1`,n*8),i(`sums-${e}-2`,n*8)]);return{parents:i(`parents`),firstChildren:i(`first-children`),nextSiblings:i(`next-siblings`),weights:r(e,`${t}-weights`,`float32`,n),states:i(`states`),successors:[i(`successors-0`,n*2),i(`successors-1`,n*2)],sumPlanes:a,values:r(e,`${t}-values`,`float32`,n),resolved:i(`resolved`)}}function pe(e,t,n){let r=(t,r=n)=>e.createDataView(t.buffer,{format:t.format,length:r});return{parents:r(t.parents),firstChildren:r(t.firstChildren),nextSiblings:r(t.nextSiblings),weights:r(t.weights),states:r(t.states),successors:[r(t.successors[0],n*2),r(t.successors[1],n*2)],sumPlanes:t.sumPlanes.map(e=>[r(e[0],n*8),r(e[1],n*8),r(e[2],n*8)]),values:r(t.values),resolved:r(t.resolved)}}function Y(e,t,n,r){let i=r.parents.length,a=(t,r,i,a,o=``)=>f(e,{id:`${n}-${t}`,pipelineId:`terrain-tiled-forest-${t}`,operation:`GPUTerrainTiledFlow`,invocationCount:r,bindings:i,body:a,declarations:o}),o=e=>[`firstPlane`,`secondPlane`,`thirdPlane`].map((t,n)=>h(t,r.sumPlanes[e][n])),s=e=>[`firstOutput`,`secondOutput`,`thirdOutput`].map((t,n)=>h(t,r.sumPlanes[e][n],`read_write`));t.push({repetitions:1,nodes:[a(`link`,i,[h(`parents`,r.parents),h(`children`,r.firstChildren),h(`siblings`,r.nextSiblings),h(`successors`,r.successors[0],`read_write`)],`
let parent = parents[parentsOffset + index]; let child = children[childrenOffset + index]; let sibling = siblings[siblingsOffset + index];
let enter = index * 2u; let exitEdge = enter + 1u;
successors[successorsOffset + enter] = select(child * 2u, exitEdge, child == 0xffffffffu);
var next = exitEdge; if (parent != 0xffffffffu) { next = select(parent * 2u + 1u, sibling * 2u, sibling != 0xffffffffu); }
successors[successorsOffset + exitEdge] = next;`),a(`weights`,i*2,[h(`weights`,r.weights),h(`states`,r.states),...s(0)],`
var value = terrainZeroSum(); if ((index & 1u) == 0u) { value = terrainEncodeRunoff(weights[weightsOffset + index / 2u], states[statesOffset + index / 2u]); }
terrainStoreRunoff(index, value);`,`${G}\n${q}`)]});let c=Math.ceil(Math.log2(Math.max(i*2,2)))+1;W(t,[0,1].map(e=>a(`jump`,i*2,[h(`previous`,r.successors[e]),...o(e),h(`next`,r.successors[1-e],`read_write`),...s(1-e)],`
let following = previous[previousOffset + index]; var value = terrainLoadRunoff(index);
if (following != index) { value = terrainAddRunoff(value, terrainLoadRunoff(following)); }
next[nextOffset + index] = previous[previousOffset + following]; terrainStoreRunoff(index, value);`,`${G}\n${K}\n${q}`)),c),t.push({repetitions:1,nodes:[a(`resolve`,i,[h(`parents`,r.parents),h(`successors`,r.successors[c%2]),...o(c%2),h(`states`,r.states),h(`values`,r.values,`read_write`),h(`resolved`,r.resolved,`read_write`)],`
let terminal = successors[successorsOffset + index * 2u];
let finiteTree = (terminal & 1u) != 0u && parents[parentsOffset + terminal / 2u] == 0xffffffffu;
let total = terrainSubtractRunoff(terrainLoadRunoff(index * 2u), terrainLoadRunoff(index * 2u + 1u));
let value = terrainDecodeRunoff(total); let original = states[statesOffset + index];
let state = select(select(2u, 1u, finiteTree && total[10] == 0u && isFiniteValue(value)), 0u, original == 0u);
values[valuesOffset + index] = select(getNaN(), value, state == 1u); resolved[resolvedOffset + index] = state;`,`${G}\n${K}\n${y}`)]})}function X(e,t,n,r){let i=r.parents.length,a=r.successors.map(t=>e.createDataView(t.buffer,{format:`uint32`,length:i})),o=(t,r,a)=>f(e,{id:`${n}-${t}`,pipelineId:`terrain-tiled-cycle-${t}`,operation:`GPUTerrainTiledFlow`,invocationCount:i,bindings:r,body:a});t.push({repetitions:1,nodes:[o(`initialize`,[h(`parents`,r.parents),h(`pointers`,a[0],`read_write`),h(`flags`,r.firstChildren,`read_write`)],`let parent = parents[parentsOffset + index]; pointers[pointersOffset + index] = select(parent, index, parent == 0xffffffffu); flags[flagsOffset + index] = 0u;`)]});let s=[0,1].map(e=>o(`jump`,[h(`previous`,a[e]),h(`next`,a[1-e],`read_write`)],`next[nextOffset + index] = previous[previousOffset + previous[previousOffset + index]];`)),c=Math.ceil(Math.log2(Math.max(i,1)));W(t,s,c),t.push({repetitions:1,nodes:[o(`mark`,[h(`parents`,r.parents),h(`pointers`,a[c%2]),{name:`flags`,view:r.firstChildren,type:`atomic<u32>`,access:`read_write`}],`let image = pointers[pointersOffset + index]; if (parents[parentsOffset + image] != 0xffffffffu) { atomicOr(&flags[flagsOffset + image], 1u); }`),o(`cut`,[h(`flags`,r.firstChildren),h(`parents`,r.parents,`read_write`),h(`states`,r.states,`read_write`)],`if (flags[flagsOffset + index] != 0u) { parents[parentsOffset + index] = 0xffffffffu; if (states[statesOffset + index] != 0u) { states[statesOffset + index] = 2u; } }`)]})}var Z=256;function me(e,t,n,i){let a=[],o=(t,r)=>{let i=k(e,`${n}-${t}`,r);return a.push(...i.nodes),i.parameters},s=o(`tile-rectangles`,i.rectangles),c=o(`tile-row-bands`,i.rowBands),l=o(`tile-column-bands`,i.columnBands),u=[h(`rectangles`,s),h(`rowBands`,c),h(`columnBands`,l)],d=r(e,`${n}-boundary-words`,`uint32`,i.boundaryCount*2),p=[0,1].map(t=>r(e,`${n}-boundary-reach-${t}`,`uint32`,i.boundaryCount*2)),g=J(e,`${n}-boundary-forest`,i.boundaryCount),_=J(e,`${n}-tile-forest`,i.maximumCellCount),v=[0,1].map(t=>r(e,`${n}-tile-pointers-${t}`,`uint32`,i.maximumCellCount)),b=[0,1].map(t=>r(e,`${n}-tile-reach-${t}`,`uint32`,i.maximumCellCount)),x=r(e,`${n}-totals`,`uint32`,2),S=`${m(t.grid.width,t.grid.height,t.directionEncoding)}\n${y}\n${fe}`,C=(t,r,i,a,o=[],s=S)=>f(e,{id:`${n}-${t}`,pipelineId:`terrain-tiled-${t.replace(/-\d+/g,``)}`,operation:`GPUTerrainTiledFlow`,invocationCount:r,bindings:i,body:a,declarations:s,parameterValues:o});a.push(C(`initialize`,1,[h(`totals`,x,`read_write`)],`totals[totalsOffset] = 0u; totals[totalsOffset + 1u] = 0u;`,[],``));let w=(e,n=0)=>{let r=t.tiles[e],a=i.tiles[e];return[r.width,r.height,...r.owned,a.column,a.row,a.boundaryBase,a.boundaryCount,n]};for(let[e,n]of t.tiles.entries()){let t=i.tiles[e],r=w(e);a.push(C(`boundary-words-${e}`,t.boundaryCount,[h(`directions`,n.flowDirections),h(`streams`,n.streams),h(`words`,d,`read_write`)],`
let local = boundaryLocal(index, tileWidth(), tileHeight()); let source = localInput(local);
let destination = (tileParameter(8u) + index) * 2u + wordsOffset;
words[destination] = getFlowDirectionCode(directions[directionsOffset + source]); words[destination + 1u] = streams[streamsOffset + source];`,r))}let T=`${S}\n${H}
fn streamPredecessor(cell: u32) -> vec2<u32> {
 var donor = TILE_NONE; var count = 0u; let global = globalCell(cell);
 for (var direction = 0u; direction < 8u; direction++) {
  let neighbor = getFlowReceiver(global, 1u << direction); if (neighbor == NO_CELL) { continue; }
  let local = localCell(neighbor); var code = 0u; var stream = 0u;
  if (local != TILE_NONE) { let source = localInput(local); code = getFlowDirectionCode(directions[directionsOffset + source]); stream = streams[streamsOffset + source]; }
  else { let source = wordsOffset + globalBoundary(neighbor) * 2u; code = words[source]; stream = words[source + 1u]; }
  if (isStream(stream) && getFlowReceiver(neighbor, code) == global) { donor = neighbor; count++; }
 }
 return vec2<u32>(donor, count);
}`,E=(r,o)=>{let s=t.tiles[r],c=i.tiles[r],l=c.width*c.height,f=w(r,o),m=pe(e,_,l),y=v.map(t=>e.createDataView(t.buffer,{format:`uint32`,length:l})),x=b.map(t=>e.createDataView(t.buffer,{format:`uint32`,length:l})),E=[];E.push({repetitions:1,nodes:[C(`prepare-${o}-${r}`,l,[h(`directions`,s.flowDirections),h(`runoff`,s.runoff),h(`streams`,s.streams),h(`boundaryValues`,g.values),h(`boundaryStates`,g.resolved),h(`parents`,m.parents,`read_write`),h(`weights`,m.weights,`read_write`),h(`states`,m.states,`read_write`)],`
let source = localInput(index); let global = globalCell(index);
let code = getFlowDirectionCode(directions[directionsOffset + source]); let receiver = getFlowReceiver(global, code);
let validCode = code == 0u || (code <= 128u && (code & (code - 1u)) == 0u && receiver != NO_CELL);
var weight = runoff[runoffOffset + source]; var state = u32(validCode && streams[streamsOffset + source] < UNRESOLVED_DIRECTION && isFiniteValue(weight) && weight >= 0.0);
var parent = TILE_NONE; if (receiver != NO_CELL) { parent = localCell(receiver); }
if (tileParameter(10u) == 0u) { if (isBoundary(index)) { parent = TILE_NONE; } }
else {
 if (parent != TILE_NONE && isBoundary(parent)) { parent = TILE_NONE; }
 if (isBoundary(index)) { let slot = tileParameter(8u) + boundarySlot(index, tileWidth(), tileHeight()); weight = boundaryValues[boundaryValuesOffset + slot]; state = boundaryStates[boundaryStatesOffset + slot]; }
}
parents[parentsOffset + index] = parent; weights[weightsOffset + index] = weight; states[statesOffset + index] = state;`,f)]}),o===0&&E.push({repetitions:1,nodes:[C(`downstream-seeds-${r}`,l,[h(`directions`,s.flowDirections),h(`pointers`,y[0],`read_write`)],`
let code = getFlowDirectionCode(directions[directionsOffset + localInput(index)]); let receiver = getFlowReceiver(globalCell(index), code);
var parent = index; if (!isBoundary(index) && receiver != NO_CELL) { let local = localCell(receiver); if (local != TILE_NONE) { parent = local; } }
pointers[pointersOffset + index] = parent;`,f)]}),E.push({repetitions:1,nodes:[C(`reach-seeds-${r}`,l,[h(`directions`,s.flowDirections),h(`streams`,s.streams),h(`words`,d),...u,h(`reach`,x[0],`read_write`)],`
var parent = index;
if (!isBoundary(index) && isStream(streams[streamsOffset + localInput(index)])) {
 let donor = streamPredecessor(index); if (donor.y == 1u) { let local = localCell(donor.x); if (local != TILE_NONE) { parent = local; } }
}
reach[reachOffset + index] = parent;`,f,T)]});let D=Math.ceil(Math.log2(Math.max(l,1))),O=(e,t)=>{let n=[0,1].map(n=>C(`${t}-${r}-${n}`,l,[h(`previous`,e[n]),h(`next`,e[1-n],`read_write`)],`next[nextOffset + index] = previous[previousOffset + previous[previousOffset + index]];`,[],``));return W(E,n,D),e[D%2]},k=o===0?O(y,`pointer-jump`):y[0],A=O(x,`pointer-jump`);return X(e,E,`${n}-tile-${r}-phase-${o}-cycles`,m),E.push({repetitions:1,nodes:[C(`topology-${r}`,l,[h(`parents`,m.parents),h(`children`,m.firstChildren,`read_write`),h(`siblings`,m.nextSiblings,`read_write`)],`
var child = TILE_NONE;
for (var direction = 0u; direction < 8u; direction++) { let neighbor = localNeighbor(index, direction); if (neighbor != TILE_NONE && parents[parentsOffset + neighbor] == index && child == TILE_NONE) { child = neighbor; } }
children[childrenOffset + index] = child;
let parent = parents[parentsOffset + index]; var sibling = TILE_NONE; var passed = false;
if (parent != TILE_NONE) { for (var direction = 0u; direction < 8u; direction++) {
 let neighbor = localNeighbor(parent, direction); if (neighbor == index) { passed = true; continue; }
 if (neighbor != TILE_NONE && passed && sibling == TILE_NONE && parents[parentsOffset + neighbor] == parent) { sibling = neighbor; }
} }
siblings[siblingsOffset + index] = sibling;`,f)]}),Y(e,E,`${n}-tile-${r}-phase-${o}`,m),o===0&&E.push({repetitions:1,nodes:[C(`boundary-seeds-${r}`,c.boundaryCount,[h(`values`,m.values),h(`resolved`,m.resolved),h(`weights`,g.weights,`read_write`),h(`states`,g.states,`read_write`)],`
let local = boundaryLocal(index, tileWidth(), tileHeight()); let destination = tileParameter(8u) + index;
weights[weightsOffset + destination] = values[valuesOffset + local]; states[statesOffset + destination] = resolved[resolvedOffset + local];`,f),C(`boundary-parents-${r}`,c.boundaryCount,[h(`directions`,s.flowDirections),h(`pointers`,k),...u,h(`parents`,g.parents,`read_write`)],`
let local = boundaryLocal(index, tileWidth(), tileHeight()); let receiver = getFlowReceiver(globalCell(local), getFlowDirectionCode(directions[directionsOffset + localInput(local)]));
var parent = TILE_NONE;
if (receiver != NO_CELL) {
 let receiverLocal = localCell(receiver);
 if (receiverLocal == TILE_NONE) { parent = globalBoundary(receiver); }
 else { let terminal = pointers[pointersOffset + receiverLocal]; if (isBoundary(terminal)) { parent = tileParameter(8u) + boundarySlot(terminal, tileWidth(), tileHeight()); } }
}
parents[parentsOffset + tileParameter(8u) + index] = parent;`,f,`${S}\n${H}`),C(`boundary-reach-seeds-${r}`,c.boundaryCount,[h(`directions`,s.flowDirections),h(`streams`,s.streams),h(`words`,d),...u,h(`pointers`,A),h(`reach`,p[0],`read_write`)],`
let local = boundaryLocal(index, tileWidth(), tileHeight()); var parent = TILE_NONE; var source = TILE_NONE;
if (isStream(streams[streamsOffset + localInput(local)])) {
 let donor = streamPredecessor(local);
 if (donor.y != 1u) { source = globalCell(local); }
 else {
  let donorLocal = localCell(donor.x);
  if (donorLocal == TILE_NONE) { parent = globalBoundary(donor.x); }
  else { let terminal = pointers[pointersOffset + donorLocal]; if (isBoundary(terminal)) { parent = tileParameter(8u) + boundarySlot(terminal, tileWidth(), tileHeight()); } else { source = globalCell(terminal); } }
 }
}
let destination = reachOffset + (tileParameter(8u) + index) * 2u; reach[destination] = parent; reach[destination + 1u] = source;`,f,T)]}),a.push(U(`${n}-tile-${r}-phase-${o}`,E)),{local:m,reachRoots:A,parameters:f}};for(let e=0;e<t.tiles.length;e++)E(e,0);let A=[];X(e,A,`${n}-boundary-cycles`,g),a.push(U(`${n}-boundary-cycles`,A));let j=r(e,`${n}-boundary-identifiers`,`uint32`,i.boundaryCount),M=r(e,`${n}-boundary-sorted-parents`,`uint32`,i.boundaryCount),N=r(e,`${n}-boundary-sorted-children`,`uint32`,i.boundaryCount);a.push(C(`boundary-identifiers`,i.boundaryCount,[h(`identifiers`,j,`read_write`)],`identifiers[identifiersOffset + index] = index;`,[],``),...new O({id:`${n}-boundary-order`,keys:g.parents,values:j,outputKeys:M,outputValues:N}).getCommandNodes(e)),a.push(C(`boundary-topology`,i.boundaryCount,[h(`parents`,g.parents),h(`sortedParents`,M),h(`sortedChildren`,N),h(`children`,g.firstChildren,`read_write`),h(`siblings`,g.nextSiblings,`read_write`)],`
let count = getChunkParameter(1u); let first = lowerBoundSortedParents(0u, count, index);
var child = 0xffffffffu; if (first < count && sortedParents[sortedParentsOffset + first] == index) { child = sortedChildren[sortedChildrenOffset + first]; }
children[childrenOffset + index] = child;
let parent = parents[parentsOffset + index]; var sibling = 0xffffffffu;
if (parent != 0xffffffffu) {
 let firstSibling = lowerBoundSortedParents(0u, count, parent); let end = upperBoundSortedParents(firstSibling, count, parent);
 // Stable radix sorting preserves ascending child IDs within one parent segment.
 let position = lowerBoundSortedChildren(firstSibling, end, index);
 if (position + 1u < end) { sibling = sortedChildren[sortedChildrenOffset + position + 1u]; }
}
siblings[siblingsOffset + index] = sibling;`,[],`${D(`sortedParents`)}\n${D(`sortedChildren`)}`));let P=[];Y(e,P,`${n}-boundary`,g),a.push(U(`${n}-boundary-solve`,P));let F=Math.ceil(Math.log2(Math.max(i.boundaryCount,1))),I=[];W(I,[0,1].map(e=>C(`boundary-reach-jump-${e}`,i.boundaryCount,[h(`previous`,p[e]),h(`next`,p[1-e],`read_write`)],`
let base = previousOffset + index * 2u; let parent = previous[base];
var following = parent; var source = previous[base + 1u];
if (parent != 0xffffffffu) { following = previous[previousOffset + parent * 2u]; source = previous[previousOffset + parent * 2u + 1u]; }
next[nextOffset + index * 2u] = following; next[nextOffset + index * 2u + 1u] = source;`,[],``)),F),I.length&&a.push(U(`${n}-boundary-reaches`,I));for(let[e,n]of t.tiles.entries()){let{local:t,reachRoots:r,parameters:i}=E(e,1);a.push(C(`publish-bounded-${e}`,n.width*n.height,[h(`values`,t.values),h(`resolved`,t.resolved),h(`pointers`,r),h(`reach`,p[F%2]),h(`streams`,n.streams),h(`accumulation`,n.output.accumulation,`read_write`),h(`status`,n.output.status,`read_write`),h(`reachIds`,n.output.reachIds,`read_write`)],`
let column = index % tileParameter(0u); let row = index / tileParameter(0u);
var value = getNaN(); var state = 0u; var source = TILE_NONE;
if (column >= tileParameter(2u) && row >= tileParameter(3u) && column - tileParameter(2u) < tileWidth() && row - tileParameter(3u) < tileHeight()) {
 let local = (row - tileParameter(3u)) * tileWidth() + column - tileParameter(2u);
 state = resolved[resolvedOffset + local]; value = values[valuesOffset + local];
 if (state == 1u && isStream(streams[streamsOffset + index])) {
  let terminal = pointers[pointersOffset + local];
  if (isBoundary(terminal)) { source = reach[reachOffset + (tileParameter(8u) + boundarySlot(terminal, tileWidth(), tileHeight())) * 2u + 1u]; }
  else { source = globalCell(terminal); }
 }
}
accumulation[accumulationOffset + index] = value; status[statusOffset + index] = state; reachIds[reachIdsOffset + index] = source;`,i)),a.push(C(`tally-${e}`,Math.ceil(t.parents.length/Z),[h(`states`,n.output.status),{name:`totals`,view:x,type:`atomic<u32>`,access:`read_write`}],`
var invalid = 0u; var unresolved = 0u;
for (var position = index * ${Z}u; position < min((index + 1u) * ${Z}u, tileWidth() * tileHeight()); position++) {
 let state = states[statesOffset + localInput(position)]; invalid += u32(state == 0u); unresolved += u32(state == 2u);
}
atomicAdd(&totals[totalsOffset], invalid); atomicAdd(&totals[totalsOffset + 1u], unresolved);`,i))}for(let[e,n]of[t.output?.status.invalidCount,t.output?.status.converged,t.output?.status.iterationLimitReached].entries())n&&a.push(C(`aggregate-${e}`,1,[h(`totals`,x),h(`port`,n,`read_write`)],`
var value = 0u; let kind = getChunkParameter(36u);
if (kind == 0u) { value = totals[totalsOffset]; } else if (kind == 1u) { value = u32(totals[totalsOffset + 1u] == 0u); }
port[portOffset] = value;`,[e],``));return a}var he=[`id`,`grid`,`routing`,`execution`,`directionEncoding`,`tiles`,`maximumIterations`,`output`],ge=[`column`,`row`,`width`,`height`,`owned`,`flowDirections`,`fractions`,`runoff`,`streams`,`output`],_e=[`accumulation`,`status`,`reachIds`],ve=[`converged`,`iterationLimitReached`,`invalidCount`];function ye(e,t){return j(e,typeof t==`object`&&!!t,`output.status must be an object`),a(e,t,ve)}var be=class{id;estimatedCommandNodeCount;selectedExecution;worstCaseCommandNodeCount;props;tiledPlan;constructor(r){let a=i(r,he);this.id=a.id??`terrain-tiled-flow`;let o=a.output&&{status:ye(this.id,a.output.status)},c={...a,grid:n(a.grid),tiles:a.tiles.map(e=>{let t=i(e,ge);return{...t,owned:[...t.owned],output:i(t.output,_e)}}),...o&&{output:o}};this.props=c;let d=t(this.id,c.grid);c.execution===`resident`||c.routing===`branching`?l(this.id,`resident grid cell count`,d,1,z):l(this.id,`D8 grid cell count`,d,1,ce),j(this.id,c.execution===void 0||[`auto`,`resident`,`tiled`].includes(c.execution),`execution must be 'auto', 'resident' or 'tiled'`),j(this.id,c.execution!==`tiled`||c.routing!==`branching`,`execution 'tiled' requires routing 'd8'`),j(this.id,c.routing===void 0||c.routing===`d8`||c.routing===`branching`,`routing must be 'd8' or 'branching'`),p(this.id,c.directionEncoding);let f=c.maximumIterations??e(c.grid.width+c.grid.height,128,1024);E(this.id,`maximumIterations`,f),j(this.id,c.tiles.length>0,`tiles must contain at least one tile`);for(let[e,t]of c.tiles.entries())for(let[n,r,i]of[[`flowDirections`,t.flowDirections,`uint32`],[`runoff`,t.runoff,`float32`],[`streams`,t.streams,`uint32`],[`fractions`,t.fractions,`float32`],[`output.accumulation`,t.output.accumulation,`float32`],[`output.status`,t.output.status,`uint32`],[`output.reachIds`,t.output.reachIds,`uint32`]])(n!==`fractions`||r)&&j(this.id,r?.format===i,`tiles[${e}].${n} must have format ${i}`);let m=this.getExecutionPlan(c.tiles[0].streams.buffer.graph.device);this.selectedExecution=m.selectedExecution,this.estimatedCommandNodeCount=m.estimatedCommandNodeCount,this.worstCaseCommandNodeCount=m.worstCaseCommandNodeCount,u(this.id,this.estimatedCommandNodeCount),c.output&&g(this.id,c.output.status);let h=0,_=[],y=[],b=[];for(let[e,t]of c.tiles.entries()){let n=`tiles[${e}]`,[r,i,a,o]=t.owned;j(this.id,[t.column,t.row,t.width,t.height,...t.owned].every(Number.isSafeInteger),`${n} column, row, width, height and owned must be integers`),l(this.id,`${n} cell count`,t.width*t.height),j(this.id,t.width>0&&t.height>0&&r>=0&&i>=0&&a>0&&o>0&&r+a<=t.width&&i+o<=t.height,`${n} owned rectangle must be non-empty and inside the tile`);let u=[t.column+r,t.row+i,a,o];j(this.id,u[0]>=0&&u[1]>=0&&u[0]+a<=c.grid.width&&u[1]+o<=c.grid.height,`${n} owned rectangle must be inside the grid`);for(let e of _)j(this.id,u[0]>=e[0]+e[2]||e[0]>=u[0]+a||u[1]>=e[1]+e[3]||e[1]>=u[1]+o,`${n} owned rectangle must not overlap another tile's`);_.push(u),h+=a*o,c.routing===`branching`?(l(this.id,`${n} cell count with routing 'branching'`,t.width*t.height,1,z),j(this.id,!!t.fractions,`${n} fractions are required with routing 'branching'`),s(this.id,`${n} fractions`,t.fractions,t.width*t.height*8),y.push(t.fractions)):j(this.id,!t.fractions,`${n} fractions need routing 'branching'`),y.push(t.flowDirections,t.runoff,t.streams),b.push(...Object.values(t.output));for(let[e,r]of[[`flowDirections`,t.flowDirections],[`runoff`,t.runoff],[`streams`,t.streams],...Object.entries(t.output).map(([e,t])=>[`output.${e}`,t])])s(this.id,`${n} ${e}`,r,t.width*t.height)}j(this.id,h===c.grid.width*c.grid.height,`owned rectangles must cover every grid cell exactly once`);let x=[...b,...w(c.output?.status)],S=this.selectedExecution===`tiled`;v(this.id,y,x,[...c.tiles.map(e=>({reads:S?[e.streams]:[],writes:Object.values(e.output)})),...w(c.output?.status).map(e=>({writes:[e]}))]),this.selectedExecution===`tiled`&&(this.tiledPlan=de(this.id,c))}getExecutionPlan(e){return ue(this.props,e)}getCommandNodes(t){let{id:n,props:r}=this;_(n,t,[...r.tiles.flatMap(e=>[e.flowDirections,e.runoff,e.streams,...e.fractions?[e.fractions]:[],...Object.values(e.output)]),...w(r.output?.status)]);let i=r.grid.width*r.grid.height;return this.getExecutionPlan(t.device).selectedExecution===`tiled`?(V(t,n,this.tiledPlan),d(t,n,8),me(t,r,n,this.tiledPlan)):(o(t.device,n,`resident fractions scratch`,i*8*4,`reduce grid dimensions`),x(t,n,i,r.maximumIterations??e(r.grid.width+r.grid.height,128,1024)),d(t,n,r.routing===`branching`?7:6),ie(t,r,n))}},xe=128,Q=72,Se=4,Ce=4294967295;function we(e,t){return e!==null&&e.length===t.length&&e.every((e,n)=>e===t[n])}function $(e,t,n){let r=new e(n),i=0;for(let e of t)r.set(e,i),i+=e.length;return r}var Te=M({parameters:N,caption:`Streams stay continuous across tile seams.`,createInputs:async e=>({...await te(e,Q,xe),focus:{reach:-1,key:``,source:null}}),build(e,t,n){let r=Math.round(n.tiles),i=ne(e,t),a=e.upload(`runoff`,`float32`,new Float32Array(t.cellCount).fill(1)),o=t.rows/r,s=o*t.columns,c=(t,n)=>e.graph.createDataView(t.view.buffer,{format:t.format,length:s,byteOffset:n*s*4}),l=Array.from({length:r},(n,r)=>({column:0,row:r*o,width:t.columns,height:o,owned:[0,0,t.columns,o],flowDirections:c(i.flowDirections,r),runoff:c(a,r),streams:c(i.streams,r),accumulation:e.allocate(`tile-${r}-accumulation`,`float32`,s),reachIds:e.allocate(`tile-${r}-reach-ids`,`uint32`,s),status:e.allocate(`tile-${r}-status`,`uint32`,s)}));e.graph.add(new be({grid:t.grid,routing:`d8`,tiles:l.map(e=>({...e,output:{accumulation:e.accumulation.view,status:e.status.view,reachIds:e.reachIds.view}}))}));let u=e.allocate(`assembled-accumulation`,`float32`,t.cellCount),d=e.allocate(`assembled-reach-ids`,`uint32`,t.cellCount),f=()=>{let t=e.device.createCommandEncoder();l.forEach((e,n)=>{for(let[r,i]of[[e.accumulation,u],[e.reachIds,d]])t.copyBufferToBuffer({sourceBuffer:r.buffer,destinationBuffer:i.buffer,destinationOffset:n*s*4,size:s*4})}),e.device.submit(t.finish())},p=e.allocate(`seams`,`float32x4`,Se),m=e.allocate(`tile-tint`,`uint32`,t.cellCount),h=e.allocate(`focus-mask`,`uint32`,t.cellCount);return{outputs:{filledElevation:i.filledElevation,flowDirections:i.flowDirections,accumulation:u,reachIds:d,seams:p,tileTint:m,focusMask:h,tiles:l,assembleTiles:f},update:e=>{i.writeStreamThreshold(e.streamThreshold),m.write(Uint32Array.from({length:t.cellCount},(e,n)=>+(Math.floor(Math.floor(n/t.columns)/o)%2==1)));let n=new Float32Array(16);for(let e=1;e<r;e++){let i=1-e/r;n.set([0,i,t.columns*t.cellSize,i],(e-1)*4)}p.write(n)}}},rebuildOn:[`tiles`],interaction:{kind:`probe`,hint:`hover a reach`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=n.tiles.map(e=>a(e.reachIds)),s=n.tiles.map(e=>a(e.accumulation));if(o.some(e=>!e)||s.some(e=>!e))return{};let c=$(Uint32Array,o,t.cellCount),l=$(Float32Array,s,t.cellCount),u=re(t,i,e.x,e.y),d=-1,f=6;for(let e=-5;e<=5;e++)for(let n=-5;n<=5;n++){let r=u.column+n,i=u.row+e;if(r<0||i<0||r>=t.columns||i>=t.rows)continue;let a=i*t.columns+r,o=Math.hypot(n,e);c[a]!==Ce&&o<f&&(d=a,f=o)}let p=Math.hypot(e.unitX-.5,e.unitY-.5)<.003;p&&(d=-1);let m=d<0?-1:c[d],h=Math.round(r.tiles),g=t.rows/h,_=Math.min(h-1,Math.floor(u.row/g)),v=`${m}:${_}:${h}`;t.focus.key===v&&we(t.focus.source,c)||(n.focusMask.write(Uint32Array.from(c,(e,n)=>m>=0&&e===m?1:!p&&Math.floor(Math.floor(n/t.columns)/g)===_?2:0)),t.focus={reach:m,key:v,source:c});let y=1-_*g/t.rows,b=1-(_+1)*g/t.rows;if(p)return{focus:-1,spotlight:null,readout:`${h} tiles`};let x=[{shape:`box`,minimum:[0,b*i.height],maximum:[i.width,y*i.height],dashed:!0}];if(m<0)return{focus:-1,spotlight:null,glyphs:x,readout:`tile ${_+1} of ${h}`};let S=a(n.flowDirections);if(S){let e=ee(t,S,d);x.push({shape:`polyline`,points:I(t,i,e)},{shape:`dot`,at:P(t,i,d)})}let C=1/0,w=-1/0;return c.forEach((e,n)=>{if(e!==m)return;let r=Math.floor(Math.floor(n/t.columns)/g)+1;C=Math.min(C,r),w=Math.max(w,r)}),{focus:m,spotlight:null,glyphs:x,readout:`reach ${m} · ${C===w?`tile ${C}`:`tiles ${C}-${w}`} · accumulation ${Math.round(l[d])}`}}},draw:({inputs:e,outputs:t,values:n,interaction:r})=>{t.assembleTiles();let i=r.focus!==void 0&&r.focus!==-1;return[F(e,t.filledElevation),{layer:`raster`,values:t.tileTint,columns:e.columns,rows:e.rows,categories:[[0,0,0,0],[1,1,1,.1]]},{layer:`raster`,values:t.accumulation,columns:e.columns,rows:e.rows,ramp:`sequential`,range:[0,150],fade:!0,alpha:.7,smoothing:!0},{layer:`raster`,values:t.reachIds,columns:e.columns,rows:e.rows,alpha:i?.35:.9},{layer:`raster`,values:t.focusMask,columns:e.columns,rows:e.rows,categories:[[0,0,0,0],[1,1,1,1],[1,1,1,.14]]},{layer:`lines`,context:!0,segments:t.seams,count:Math.round(n.tiles)-1,radius:1.5,color:[1,1,1,.8]}]}});export{Te as default};