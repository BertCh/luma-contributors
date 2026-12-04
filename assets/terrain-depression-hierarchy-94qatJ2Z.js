import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-sort-DJW-ayr2.js";import{p as a}from"./raster-band-utils-CSuUYOxG.js";import{C as o,N as s,O as c,T as l,_ as u,h as d,v as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as p}from"./raster-grid-004g_EJ0.js";import{c as m,r as h}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as g,r as _}from"./parallel-merge-tree-Btuof_LX.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{a as y}from"./raster-grid-metadata-DO6MhI3g.js";import{r as b}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as x,c as S,n as C,o as w,r as T,t as E,u as D}from"./terrain-processing-utils-CjmoxC_q.js";import{n as O}from"./define-run-CmSjKmXo.js";import{Nt as k}from"./entry-preview-BpX85BBF.js";import{a as A,f as j,u as M}from"./terrain-Dz9o1NHX.js";function N(e,n){let{id:i,hierarchy:a,elevation:o,sortedCells:s,tree:c,levels:l}=n,u=o.length,d=u*9,f=`GPUTerrainDepressionHierarchy`,p=`${b(a.grid.width,a.grid.height)}
${E}
fn activationRank(node: u32) -> u32 {
 if (node < ${u}u) { return node; }
 return (node - ${u}u) / 8u;
}`,m=r(e,`${i}-ranks`,`uint32`,u),{nodes:h,createWordView:g,appendKernel:y,appendJumpNodes:x,parents:C}=_(e,{id:`${i}-activation`,operation:f,nodeCount:d,boundedSplicing:!0,spliceMaximumWork:n.spliceMaximumWork,edgeCount:u*8,declarations:p,edgeBindings:[S(`order`,s),S(`ranks`,m),S(`elevation`,o)],edgeBody:`let rank = index / 8u; let cell = order[orderOffset + rank];
if (!isFiniteValue(elevation[elevationOffset + cell])) { return; }
let neighbor = getFlowReceiver(cell, 1u << (index % 8u));
if (neighbor == NO_CELL) { return; }
let neighborRank = ranks[ranksOffset + neighbor];
if (neighborRank >= rank) { return; }
let firstEndpoint = rank; let secondEndpoint = neighborRank; let node = ${u}u + index;`});h.unshift(t(e,{id:`${i}-activation-ranks`,operation:f,invocationCount:u,bindings:[S(`order`,s),S(`ranks`,m,`read_write`)],body:`ranks[ranksOffset + order[orderOffset + index]] = index;`}));let w=g(`tops`,d);y(`tops-init`,d,[S(`parents`,C),S(`tops`,w,`read_write`)],`let parent = parents[parentsOffset + index];
var next = index;
if (parent != NONE && activationRank(parent) == activationRank(index)) { next = parent; }
tops[topsOffset + index] = next;`,p),x(`tops`,d,1,Math.ceil(Math.log2(d))+1,w,`let next = table[tableOffset + index]; let jumped = table[tableOffset + next];
scratch[scratchOffset + index] = jumped;
if (jumped != next) { atomicOr(&pending[pendingOffset], 1u); }`);let T=g(`cell-parents`,u),D=g(`child-counts`,u),O=g(`first-children`,u);y(`cells-init`,u,[S(`tops`,w),S(`parents`,C),S(`cellParents`,T,`read_write`),S(`childCounts`,D,`read_write`),S(`firstChildren`,O,`read_write`)],`let parent = parents[parentsOffset + tops[topsOffset + index]];
var parentRank = NONE;
if (parent != NONE) { parentRank = activationRank(parent); }
cellParents[cellParentsOffset + index] = parentRank;
childCounts[childCountsOffset + index] = 0u; firstChildren[firstChildrenOffset + index] = NONE;`,p),y(`cell-children`,u,[S(`cellParents`,T),{name:`childCounts`,view:D,type:`atomic<u32>`,access:`read_write`},{name:`firstChildren`,view:O,type:`atomic<u32>`,access:`read_write`}],`let parent = cellParents[cellParentsOffset + index];
if (parent != NONE) {
 atomicAdd(&childCounts[childCountsOffset + parent], 1u);
 atomicMin(&firstChildren[firstChildrenOffset + parent], index);
}`);let k=g(`flags`,u),A=g(`offsets`,u),j=g(`links`,u*2);y(`links-init`,u,[S(`order`,s),S(`elevation`,o),S(`childCounts`,D),S(`firstChildren`,O),S(`cellParents`,T),S(`flags`,k,`read_write`),S(`links`,j,`read_write`)],`let valid = isFiniteValue(elevation[elevationOffset + order[orderOffset + index]]);
let event = valid && childCounts[childCountsOffset + index] != 1u;
flags[flagsOffset + index] = u32(event);
links[linksOffset + index * 2u] = select(firstChildren[firstChildrenOffset + index], index, event || !valid);
links[linksOffset + index * 2u + 1u] = cellParents[cellParentsOffset + index];`,p),x(`links`,u,2,Math.ceil(Math.log2(u))+1,j,`let owner = table[tableOffset + index * 2u];
let jumpedOwner = table[tableOffset + owner * 2u];
var parent = table[tableOffset + index * 2u + 1u];
if (parent != NONE && flags[flagsOffset + parent] == 0u) { parent = table[tableOffset + parent * 2u + 1u]; }
scratch[scratchOffset + index * 2u] = jumpedOwner;
scratch[scratchOffset + index * 2u + 1u] = parent;
if (jumpedOwner != owner || (parent != NONE && flags[flagsOffset + parent] == 0u)) { atomicOr(&pending[pendingOffset], 1u); }`,``,[S(`flags`,k)]),h.push(...new v({id:`${i}-activation-scan`,input:k,output:A,mode:`exclusive`}).getCommandNodes(e));let M=g(`metadata`,u*2),N=g(`ancestors`,u);y(`metadata-init`,u,[S(`metadata`,M,`read_write`),S(`ancestors`,N,`read_write`),S(`links`,j),S(`flags`,k)],`metadata[metadataOffset + index * 2u] = NONE; metadata[metadataOffset + index * 2u + 1u] = NONE;
ancestors[ancestorsOffset + index] = select(NONE, links[linksOffset + index * 2u + 1u], flags[flagsOffset + index] != 0u);`),y(`metadata-cells`,u,[S(`order`,s),S(`elevation`,o),S(`outlets`,a.outlets),S(`links`,j),{name:`metadata`,view:M,type:`atomic<u32>`,access:`read_write`}],`let cell = order[orderOffset + index]; if (!isFiniteValue(elevation[elevationOffset + cell])) { return; }
let owner = links[linksOffset + index * 2u];
atomicMin(&metadata[metadataOffset + owner * 2u], index);
if (outlets[outletsOffset + cell] != 0u) { atomicMin(&metadata[metadataOffset + owner * 2u + 1u], cell); }`,p),x(`metadata`,u,1,Math.ceil(Math.log2(u))+1,N,`var parent = table[tableOffset + index];
if (parent != NONE) {
 atomicMin(&metadata[metadataOffset + parent * 2u], atomicLoad(&metadata[metadataOffset + index * 2u]));
 atomicMin(&metadata[metadataOffset + parent * 2u + 1u], atomicLoad(&metadata[metadataOffset + index * 2u + 1u]));
 parent = table[tableOffset + parent];
}
scratch[scratchOffset + index] = parent;
if (parent != NONE) { atomicOr(&pending[pendingOffset], 1u); }`,``,[{name:`metadata`,view:M,type:`atomic<u32>`,access:`read_write`}]),y(`record`,u,[S(`order`,s),S(`elevation`,o),S(`flags`,k),S(`offsets`,A),S(`links`,j),S(`metadata`,M),S(`tree`,c,`read_write`),S(`levels`,l,`read_write`)],`if (flags[flagsOffset + index] == 0u) { return; }
let destination = offsets[offsetsOffset + index];
let parent = links[linksOffset + index * 2u + 1u];
var parentNode = NONE; var spill = infinity();
if (parent != NONE) { parentNode = offsets[offsetsOffset + parent]; spill = elevation[elevationOffset + order[orderOffset + parent]]; }
tree[treeOffset + destination * 4u] = parentNode;
tree[treeOffset + destination * 4u + 1u] = order[orderOffset + metadata[metadataOffset + index * 2u]];
tree[treeOffset + destination * 4u + 2u] = metadata[metadataOffset + index * 2u + 1u];
tree[treeOffset + destination * 4u + 3u] = 1u;
levels[levelsOffset + destination * 2u] = elevation[elevationOffset + order[orderOffset + index]];
levels[levelsOffset + destination * 2u + 1u] = spill;`,p),y(`ownership`,u,[S(`order`,s),S(`elevation`,o),S(`links`,j),S(`offsets`,A),S(`ownership`,a.output.cellNodes,`read_write`)],`let cell = order[orderOffset + index];
var owner = NONE;
if (isFiniteValue(elevation[elevationOffset + cell])) { owner = offsets[offsetsOffset + links[linksOffset + index * 2u]]; }
ownership[ownershipOffset + cell] = owner;`,p);let{status:P}=a.output;return y(`status`,1,[S(`offsets`,A),S(`flags`,k),S(`storedCount`,P.count,`read_write`),S(`requiredCount`,P.requiredCount,`read_write`),S(`overflow`,P.overflow,`read_write`)],`let last = ${u-1}u;
let required = offsets[offsetsOffset + last] + flags[flagsOffset + last];
storedCount[storedCountOffset] = min(required, ${a.nodeCapacity}u);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = u32(required > ${a.nodeCapacity}u);`),h}var P=238609294;function F(e){return[e.nodes,e.levels,e.cellNodes,e.curves,e.status.count,e.status.requiredCount,e.status.overflow]}var I=class{id;estimatedCommandNodeCount;props;constructor(t){this.id=t.id??`terrain-depression-hierarchy`,e(this.id,!d(t.output?.status),`output.status must be a map; supply output.status.count, output.status.requiredCount and output.status.overflow as one-row uint32 views`),l(this.id,t,{elevation:{required:!0,viewType:`data`,formats:[`float32`]},validity:{required:!1,viewType:`data`,formats:[`uint32`]},outlets:{required:!0,viewType:`data`,formats:[`uint32`]},stages:{required:!0,viewType:`data`,formats:[`float32`]},"output.nodes":{required:!0,viewType:`data`,formats:[`uint32`]},"output.levels":{required:!0,viewType:`data`,formats:[`float32`]},"output.cellNodes":{required:!0,viewType:`data`,formats:[`uint32`]},"output.curves":{required:!0,viewType:`data`,formats:[`float32`]},"output.status.count":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.requiredCount":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.overflow":{required:!0,viewType:`data`,formats:[`uint32`]}});let{output:n}=t,{count:r,requiredCount:i,overflow:o}=n.status,m=y(this.id,t.grid);c(this.id,`grid cell count`,m,P),this.estimatedCommandNodeCount=286+2*g(m*9)+3*(Math.ceil(Math.log2(m*9))+1)+6*(Math.ceil(Math.log2(m))+1),f(this.id,this.estimatedCommandNodeCount),p(this.id,t.cellSizeMode),a(this.id,t.grid,t.cellSizeMode),s(this.id,`elevation`,t.elevation,m),s(this.id,`outlets`,t.outlets,m),s(this.id,`output.cellNodes`,t.output.cellNodes,m),D(this.id,t.validity,m),u(this.id,`nodeCapacity`,t.nodeCapacity),s(this.id,`output.nodes`,t.output.nodes,t.nodeCapacity*4),s(this.id,`output.levels`,t.output.levels,t.nodeCapacity*2),s(this.id,`output.curves`,t.output.curves,t.nodeCapacity*t.stages.length*2),s(this.id,`output.status.count`,r,1),s(this.id,`output.status.requiredCount`,i,1),s(this.id,`output.status.overflow`,o,1),T(this.id,[t.elevation,t.outlets,t.stages,...t.validity?[t.validity]:[]],F(t.output),[{reads:t.validity?[]:[t.elevation],writes:[n.cellNodes]},{writes:[r,i,o]},{reads:[r,o],writes:[n.nodes,n.levels]},...t.stages.length?[{reads:[...t.validity?[]:[t.elevation],t.output.cellNodes,t.output.nodes,t.stages,r],writes:[t.output.curves]}]:[]]),this.props={...t,grid:{...t.grid,affine:[...t.grid.affine]},output:{...n,status:{count:r,requiredCount:i,overflow:o}}}}getCommandNodes(e){let{id:a,props:s}=this,c=s.elevation.length;C(a,e,[s.elevation,...s.validity?[s.validity]:[],s.outlets,s.stages,...F(s.output)]),o(e.device,a,`activation scratch`,c*18*4,`reduce grid dimensions`);let l=x(e,{id:a,operation:`GPUTerrainDepressionHierarchy`,values:s.elevation,validity:s.validity}),u=l.values,d=(s.cellSizeMode??`uniform`)===`uniform`,f=r(e,`${a}-tree`,`uint32`,c*4),p=r(e,`${a}-levels`,`float32`,c*2),g=r(e,`${a}-keys`,`uint32`,c),_=r(e,`${a}-cells`,`uint32`,c),v=r(e,`${a}-sorted-keys`,`uint32`,c),y=r(e,`${a}-sorted-cells`,`uint32`,c),T=Math.max(1,s.nodeCapacity*s.stages.length*2),D=r(e,`${a}-curve-sums-middle`,`uint32`,T),O=r(e,`${a}-curve-sums-high`,`uint32`,T),k=m(c),A=[...l.nodes,t(e,{id:`${a}-order-keys`,operation:`GPUTerrainDepressionHierarchy`,invocationCount:c,bindings:[S(`elevation`,u),S(`keys`,g,`read_write`),S(`cells`,_,`read_write`)],declarations:E,body:`let value = elevation[elevationOffset + index];
let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
keys[keysOffset + index] = select(0xffffffffu, select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u), isFiniteValue(value));
cells[cellsOffset + index] = index;`}),...new i({id:`${a}-order`,keys:g,values:_,outputKeys:v,outputValues:y}).getCommandNodes(e),...N(e,{id:a,hierarchy:s,elevation:u,sortedCells:y,tree:f,levels:p}),t(e,{id:`${a}-publish`,operation:`GPUTerrainDepressionHierarchy`,invocationCount:s.nodeCapacity,bindings:[S(`tree`,f),S(`sourceLevels`,p),S(`storedCount`,s.output.status.count),S(`overflow`,s.output.status.overflow),S(`nodes`,s.output.nodes,`read_write`),S(`levels`,s.output.levels,`read_write`)],declarations:E,body:`let valid = overflow[overflowOffset] == 0u && index < storedCount[storedCountOffset];
for (var component = 0u; component < 4u; component++) { nodes[nodesOffset + index * 4u + component] = 0xffffffffu; }
levels[levelsOffset + index * 2u] = getNaN(); levels[levelsOffset + index * 2u + 1u] = getNaN();
nodes[nodesOffset + index * 4u + 3u] = 0u;
if (valid) {
 for (var component = 0u; component < 4u; component++) { nodes[nodesOffset + index * 4u + component] = tree[treeOffset + index * 4u + component]; }
 levels[levelsOffset + index * 2u] = sourceLevels[sourceLevelsOffset + index * 2u]; levels[levelsOffset + index * 2u + 1u] = sourceLevels[sourceLevelsOffset + index * 2u + 1u];
}`})];return s.stages.length>0&&A.push(t(e,{id:`${a}-curves`,operation:`GPUTerrainDepressionHierarchy`,invocationCount:s.stages.length,declarations:`${E}
${d?``:`${b(s.grid.width,s.grid.height)}\n${w(s.grid,s.cellSizeMode)}`}
// Areas and volumes are fixed-point sums (fixed-point-accumulator.ts): integer additions in a
// unit set by the largest term of the stage, so no float32 partial sum rounds per cell and the
// compiler has no float identity to fold. A compensated float sum kept its correction in one
// float32 word, which itself rounds once a node holds a few hundred thousand cells.
// 'curves' is the float32 output bound as u32: it holds the low word of each sum until the value
// is decoded, then the bits of the float32 result.
${h}
const MISSING_BITS: u32 = 0x7fc00000u;
fn loadCurveSum(slot: u32) -> vec3<u32> {
 return vec3<u32>(curves[curvesOffset + slot], sumsMiddle[sumsMiddleOffset + slot], sumsHigh[sumsHighOffset + slot]);
}
fn addCurveSum(slot: u32, value: vec3<u32>) {
 let next = addFixedPoint(loadCurveSum(slot), value);
 curves[curvesOffset + slot] = next.x; sumsMiddle[sumsMiddleOffset + slot] = next.y; sumsHigh[sumsHighOffset + slot] = next.z;
}`,bindings:[S(`elevation`,u),S(`ownership`,s.output.cellNodes),S(`nodes`,s.output.nodes),S(`stages`,s.stages),S(`storedCount`,s.output.status.count),{name:`curves`,view:s.output.curves,type:`u32`,access:`read_write`},S(`sumsMiddle`,D,`read_write`),S(`sumsHigh`,O,`read_write`)],body:`let stage = stages[stagesOffset + index];
let nodeCount = storedCount[storedCountOffset];
// Publication clears all node validity on overflow. The first node's validity carries that
// gate without a ninth storage binding; an empty tree needs no valid node.
let valid = (nodeCount == 0u || nodes[nodesOffset + 3u] != 0u) && isFiniteValue(stage);
for (var node = 0u; node < ${s.nodeCapacity}u; node++) {
 let slot = (node * ${s.stages.length}u + index) * 2u;
 // A zero sum for the nodes that exist, NaN for the others and for an invalid hierarchy or stage.
 let initial = select(MISSING_BITS, 0u, valid && node < nodeCount);
 for (var component = 0u; component < 2u; component++) {
  curves[curvesOffset + slot + component] = initial;
  sumsMiddle[sumsMiddleOffset + slot + component] = 0u;
  sumsHigh[sumsHighOffset + slot + component] = 0u;
 }
}
if (!valid) { return; }
${d?`let uniformCellArea = ${n(Math.abs(s.grid.affine[0]*s.grid.affine[4]-s.grid.affine[1]*s.grid.affine[3]))};`:``}
// The largest area and volume term of this stage set the two fixed-point units.
var areaExponent = 0u; var volumeExponent = 0u;
for (var cell = 0u; cell < ${c}u; cell++) {
 ${d?`let cellArea = uniformCellArea;`:`let cellArea = getGroundCellArea(cell);`}
 let depth = stage - elevation[elevationOffset + cell];
 if (ownership[ownershipOffset + cell] < nodeCount && depth >= 0.0) {
  areaExponent = max(areaExponent, getFixedPointExponentBits(cellArea));
  volumeExponent = max(volumeExponent, getFixedPointExponentBits(depth * cellArea));
 }
}
let areaUnit = getFixedPointUnitExponent(areaExponent, ${k}u);
let volumeUnit = getFixedPointUnitExponent(volumeExponent, ${k}u);
for (var cell = 0u; cell < ${c}u; cell++) {
 ${d?`let cellArea = uniformCellArea;`:`let cellArea = getGroundCellArea(cell);`}
 let owner = ownership[ownershipOffset + cell];
 let depth = stage - elevation[elevationOffset + cell];
 if (owner < nodeCount && depth >= 0.0) {
  let slot = (owner * ${s.stages.length}u + index) * 2u;
  addCurveSum(slot, quantizeFixedPoint(cellArea, areaUnit));
  addCurveSum(slot + 1u, quantizeFixedPoint(depth * cellArea, volumeUnit));
 }
}
// Parents are created after their children. Each exclusive cell contribution moves once per edge,
// as an exact integer. A node is decoded once every child has been added to it and it has been
// added to its parent: decoding replaces its low word by the float32 bits.
for (var node = 0u; node < nodeCount; node++) {
 let slot = (node * ${s.stages.length}u + index) * 2u;
 let areaSum = loadCurveSum(slot);
 let volumeSum = loadCurveSum(slot + 1u);
 let parent = nodes[nodesOffset + node * 4u];
 if (parent < nodeCount) {
  let destination = (parent * ${s.stages.length}u + index) * 2u;
  addCurveSum(destination, areaSum);
  addCurveSum(destination + 1u, volumeSum);
 }
 curves[curvesOffset + slot] = bitcast<u32>(getFixedPointFloat(areaSum, areaUnit));
 curves[curvesOffset + slot + 1u] = bitcast<u32>(getFixedPointFloat(volumeSum, volumeUnit));
}`})),A}},L=4294967295,R=[.04,.04,.96,.3];function z(e){let t=A(e,40),n=new Uint32Array(t.cellCount);for(let e=0;e<t.cellCount;e++){let r=e%t.columns,i=Math.floor(e/t.columns),a=r===0||i===0||i===t.rows-1||r===t.columns-1;n[e]=+!!a}return{...t,borderMask:n,focus:{node:-2,source:null}}}function B(e,t){let[n,r]=e.subPitCenters[0];return t([n/e.columns*(e.columns*e.cellSize),(1-r/e.rows)*(e.rows*e.cellSize)])}var V=O({parameters:k,caption:`Water depth when each depression is filled to its spill level; the chart is the hovered depression over the stages.`,createInputs:e=>z(e),build(e,n,r){let i=Math.round(r.stages),a=Math.round(r.nodeCapacity),[o,s]=n.elevationRange,c=Float32Array.from({length:i},(e,t)=>o+(t+1)/i*(s-o)),l=e.upload(`dem`,`float32`,n.elevation),u=e.upload(`outlets`,`uint32`,n.borderMask),d=e.allocate(`nodes`,`uint32`,a*4),f=e.allocate(`levels`,`float32`,a*2),p=e.allocate(`cell-nodes`,`uint32`,n.cellCount),m=e.allocate(`curves`,`float32`,a*i*2),h=e.allocate(`count`,`uint32`,1),g=e.allocate(`required-count`,`uint32`,1),_=e.allocate(`overflow`,`uint32`,1);e.graph.add(new I({grid:n.grid,elevation:l.view,outlets:u.view,stages:e.upload(`stages`,`float32`,c).view,nodeCapacity:a,output:{nodes:d.view,levels:f.view,cellNodes:p.view,curves:m.view,status:{count:h.view,requiredCount:g.view,overflow:_.view}}}));let v=e.allocate(`fill-depth`,`float32`,n.cellCount);e.graph.add({getCommandNodes:e=>[t(e,{id:`fill-depth`,operation:`fill-depth`,bindings:[{name:`owners`,view:p.view,type:`u32`,access:`read`},{name:`levels`,view:f.view,type:`f32`,access:`read`},{name:`ground`,view:l.view,type:`f32`,access:`read`},{name:`storedCount`,view:h.view,type:`u32`,access:`read`},{name:`overflow`,view:_.view,type:`u32`,access:`read`},{name:`depth`,view:v.view,type:`f32`,access:`read_write`}],invocationCount:n.cellCount,body:`let node = owners[ownersOffset + index];
  let spill = levels[levelsOffset + min(node, ${a-1}u) * 2u + 1u];
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  let usable = overflow[overflowOffset] == 0u && node < storedCount[storedCountOffset];
  depth[depthOffset + index] = select(missing, spill - ground[groundOffset + index], usable && spill < 1.0e20);`})]});let y=e.allocate(`highlight`,`uint32`,n.cellCount),b=e.allocate(`curve`,`float32`,i*2),[x,S]=n.subPitCenters[0],C=Math.floor(S)*n.columns+Math.floor(x);return e.graph.add({getCommandNodes:e=>[t(e,{id:`default-curve`,operation:`default-curve`,bindings:[{name:`owners`,view:p.view,type:`u32`,access:`read`},{name:`nodes`,view:d.view,type:`u32`,access:`read`},{name:`curves`,view:m.view,type:`f32`,access:`read`},{name:`storedCount`,view:h.view,type:`u32`,access:`read`},{name:`overflow`,view:_.view,type:`u32`,access:`read`},{name:`chart`,view:b.view,type:`f32`,access:`read_write`}],invocationCount:i*2,body:`let kind = index / ${i}u;
  let stage = index % ${i}u;
  if (overflow[overflowOffset] != 0u) {
    chart[chartOffset + index] = 0.0;
    return;
  }
  let nodeCount = storedCount[storedCountOffset];
  var node = owners[ownersOffset + ${C}u];
  if (node < nodeCount) {
    let parent = nodes[nodesOffset + node * 4u];
    if (parent < nodeCount) { node = parent; }
  }
  var maximum = 1.0e-9;
  for (var entry = 0u; entry < nodeCount * ${i}u; entry++) {
    let value = curves[curvesOffset + entry * 2u + kind];
    if (value == value && value < 1.0e20) { maximum = max(maximum, value); }
  }
  var own = 0.0;
  if (node < nodeCount) {
    let value = curves[curvesOffset + (node * ${i}u + stage) * 2u + kind];
    if (value == value && value < 1.0e20) { own = value; }
  }
  chart[chartOffset + index] = own / maximum;`})]}),{outputs:{elevation:l,nodes:d,levels:f,cellNodes:p,curves:m,count:h,requiredCount:g,overflow:_,fillDepth:v,highlight:y,curve:b}}},rebuildOn:[`nodeCapacity`,`stages`],interaction:{kind:`probe`,hint:`hover a depression`,rest:({inputs:e,toUnit:t})=>B(e,t),resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a,toUnit:o}){let s=a(n.cellNodes),c=a(n.nodes),l=a(n.levels),u=a(n.curves);if(!s||!c||!l||!u)return{};let d=a(n.count)?.[0],f=a(n.requiredCount)?.[0],p=a(n.overflow)?.[0];if(d===void 0||f===void 0||p===void 0)return{};if(p)return{focus:-1,spotlight:null,readout:`Hierarchy capacity exceeded (${f} nodes needed)`};let m=Math.round(r.stages),h=M(t,i,e.x,e.y),[g,_]=B(t,o),v=Math.hypot(e.unitX-g,e.unitY-_)<.003,y=!v&&s[h.index]<d?s[h.index]:-1,b=s[h.index]<d?s[h.index]:-1;v&&b>=0&&c[b*4]<d&&(b=c[b*4]);let x=y*1e5+b*100+m;if(t.focus.node!==x||t.focus.source!==s){t.focus={node:x,source:s};let e=y<0?L:c[y*4],r=(e,t)=>{let n=e;for(let e=0;e<d&&n<d;e++){if(n===t)return!0;n=c[n*4]}return!1};n.highlight.write(Uint32Array.from(s,t=>y<0||t>=d?0:r(t,y)?2:e<d&&r(t,e)?1:0));let i=1e-9,a=1e-9;for(let e=0;e<d*m;e++)i=Math.max(i,u[e*2]||0),a=Math.max(a,u[e*2+1]||0);let o=new Float32Array(m*2);if(b>=0)for(let e=0;e<m;e++)o[e]=(u[(b*m+e)*2]||0)/i,o[m+e]=(u[(b*m+e)*2+1]||0)/a;n.curve.write(o)}if(y<0)return{focus:-1,spotlight:null};let S=l[y*2+1],C=c[y*4],w=u[(y*m+m-1)*2+1]||0;return{focus:y,spotlight:null,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`depression ${y} · spill ${Number.isFinite(S)?S.toFixed(3):`open`} · ${C<d?`parent ${C}`:`root`} · volume ${w.toFixed(2)}`}}},draw:({inputs:e,outputs:t})=>[j(e,t.elevation),{layer:`raster`,values:t.fillDepth,columns:e.columns,rows:e.rows,ramp:`sequential`,range:[0,.06],alpha:.85},{layer:`raster`,values:t.highlight,columns:e.columns,rows:e.rows,categories:[[0,0,0,0],[1,1,1,.22],[1,.92,.35,.5]]},{layer:`chart`,kind:`bars`,values:t.curve,ramp:`sequential`,range:[0,1],rectangle:R}]});export{V as default};