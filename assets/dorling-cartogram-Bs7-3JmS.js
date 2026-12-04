import{c as e,d as t,g as n,m as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-reduction-3lRYdrui.js";import{i as o,t as s}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{b as c,s as l}from"./spatial-context-DmS4L1rK.js";import{C as u,D as d,N as f,_ as p,j as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as v,s as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as x,r as S}from"./analysis-validation-error-CvcPbFHS.js";import{a as C,s as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as T}from"./spatial-output-validation-j0DABPkV.js";import{n as E}from"./point-neighbor-grid-index-VRPoS6gn.js";import{n as D,t as O}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{n as k}from"./define-run-CmSjKmXo.js";import{u as A}from"./inputs-whB07slW.js";import{o as j}from"./pointer-overlay-BrluZLp7.js";import{t as M}from"./kernel-C81WZCjN.js";import{cp as N}from"./entry-preview-BpX85BBF.js";var P=256;function F(e,t,n,r,i){let a=s(`Dorling keyed sort`,i,P,e.device.limits.maxComputeWorkgroupsPerDimension),o=n.map(e=>(S(t,e.type===`compute`&&!e.condition,`phase nodes must be unconditional compute nodes`),[(e.workload?.maximumWorkgroupCount??a.x*a.y*a.z)*2,2])),c=v(e,{id:`${t}-dispatch`,operation:`GPUDorlingCartogram`,shapes:o});return[y(e,{id:`${t}-phase-gate`,operation:`GPUDorlingCartogram`,variant:`phase-gate`,invocationCount:1,bindings:[{name:`status`,view:r,type:`u32`,access:`read`},c.binding],body:`if (status[statusOffset + 1u] == 0u) { ${c.armWGSL} }
else { ${c.disarmWGSL} }`}),...n.map((e,n)=>{S(t,e.type===`compute`,`phase nodes must be compute nodes`);let{condition:r,extraResources:i}=c.getGate(n);return{...e,condition:r,resources:[...e.resources??[],...i]}})]}var I=256;function L(e,t){let i=s(t.operation,t.invocationCount,I,e.device.limits.maxComputeWorkgroupsPerDimension),a=t.bindings,c=`${a.map((e,t)=>`
const ${e.name}Offset: u32 = ${n(e.view)}u;
@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
${t.declarations??``}
@compute @workgroup_size(${I})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u) {
  ${a.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex > 0x00ffffffu) { return; }
  let index = workgroupIndex * ${I}u + localInvocationIndex;
  ${t.body}
}`,l=Object.freeze(a.map((e,t)=>Object.freeze({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t})));return x({id:t.id,resources:a.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),kernel:Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([I,1,1]),bindings:l,source:c}),workload:{operation:t.operation,variant:t.variant,commandCount:1,maximumWorkgroupCount:i.x*i.y*i.z,maximumInvocationCount:t.invocationCount},compile:({device:e})=>{let n=new o(e,{id:t.id,source:c,shaderLayout:{bindings:[...l]}});return{encode:({computePass:e,getBuffer:t})=>n.dispatch(e,{bindings:Object.fromEntries(a.map(e=>[e.name,r(e.view,t)])),x:i.x,y:i.y,z:i.z}),destroy:()=>n.destroy()}}})}var R=256,z=256,B=0x38d7ea4c68000,V=64,H=1024,U=4.76837158203125e-7,W=1073741822,G=65536,K=32768;function q(t){let n=i(t,[`id`,`spatialContext`,`positions`,`values`,`sourceIds`,`areaScale`,`maximumIterations`,`overlapTolerance`,`attraction`,`rowTileSize`,`neighborGrid`,`output`]);return Object.freeze({...n,...n.spatialContext?{spatialContext:e(n.spatialContext)}:{},output:i(n.output,[`positions`,`radii`,`sourceIds`,`metrics`,`status`])})}var J=class{id;props;spatialContext;maximumIterations;areaScale;overlapTolerance;neighborGrid;estimatedCommandNodeCount;constructor(e){let t=q(e);this.props=t,this.id=t.id??`dorling-cartogram`,this.spatialContext=c(this.id,t.spatialContext,l),this.maximumIterations=t.maximumIterations??100,this.areaScale=t.areaScale??1,this.overlapTolerance=t.overlapTolerance??.001,S(this.id,t.neighborGrid===void 0||t.neighborGrid===`auto`||typeof t.neighborGrid==`boolean`,`neighborGrid must be true, false or 'auto'`),this.neighborGrid=t.neighborGrid===void 0||t.neighborGrid===`auto`?t.positions.length>=K:t.neighborGrid,p(this.id,`positions rows`,t.positions.length,0,this.neighborGrid?W:G),p(this.id,`maximumIterations`,this.maximumIterations,0,z);for(let[e,t]of[[`areaScale`,this.areaScale],[`overlapTolerance`,this.overlapTolerance]])_(this.id,e,t,0,B),S(this.id,t>=0&&t<=B&&(t===0||Math.fround(t)>0),`${e} must be zero or a positive float32 value at most ${B}`);_(this.id,`attraction`,t.attraction??.01,0,1),t.rowTileSize!==void 0&&p(this.id,`rowTileSize`,t.rowTileSize);let n=t.positions.length,r=[[`positions`,t.positions,`float32x2`,n],[`values`,t.values,`float32`,n],[`sourceIds`,t.sourceIds,`uint32`,n],[`output.positions`,t.output.positions,`float32x2`,n],[`output.radii`,t.output.radii,`float32`,n],[`output.sourceIds`,t.output.sourceIds,`uint32`,n],[`output.metrics`,t.output.metrics,`float32x2`,1],[`output.status`,t.output.status,`uint32`,4]];for(let[e,t,n,i]of r)t&&(m(t,[n],`${this.id} ${e}`),f(this.id,e,t,i));let i=Math.max(1,Math.ceil(Math.log(Math.max(n,1))/Math.log(R))),a=Math.ceil(Math.max(n,1)/(t.rowTileSize??Math.max(n,1))),o=4*(i+2)+1,s=this.neighborGrid?V+2*(i+2)+1:0;this.estimatedCommandNodeCount=n===0?1:3+(this.neighborGrid?i+2:0)+(this.maximumIterations+1)*(s+a*2+o+2)+this.maximumIterations,h(this.id,this.estimatedCommandNodeCount);let u=Object.values(t.output);g(this.id,u,[t.positions,t.values,t.sourceIds]),T(this.id,t.positions.length>0?t.output:{metrics:t.output.metrics,status:t.output.status},[...t.positions.length>0?[[t.output.positions,t.output.radii,t.output.sourceIds,t.output.status]]:[],[t.output.metrics,t.output.status],...t.positions.length>0&&this.maximumIterations>0?[{read:[t.output.status],write:[t.output.positions]}]:[]])}getCommandNodes(e){let{id:n,props:r,maximumIterations:i}=this,{output:o}=r,c=r.positions.length;C(e,n,{...c>0?{positions:r.positions,values:r.values,sourceIds:r.sourceIds,positionsOutput:o.positions,radii:o.radii,sourceIdsOutput:o.sourceIds}:{},metrics:o.metrics,status:o.status});let l=Math.max(1,Math.min(Math.ceil(Math.sqrt(c)),H)),f=l*l,p=Math.max(1,Math.ceil(Math.log(Math.max(c,1))/Math.log(R))),m=Math.ceil(Math.max(c,1)/(r.rowTileSize??Math.max(c,1))),h=(this.neighborGrid?V+2*(p+2)+1:0)+2*m+4*(p+2)+3;for(let[t,r]of[[`positions rows metric scratch`,c===0?0:(c+1)*16],[`position scratch`,c*8],[`reduction scratch`,Math.max(c*4,Math.ceil(c/R)*8)],[`reduced metrics`,16],[`tile parameters`,4],[`grid cell offsets`,this.neighborGrid?(f+1)*4:0],[`grid counts and keys`,this.neighborGrid?Math.max(c,f)*4:0],[`radix histogram and scan scratch`,this.neighborGrid?16*Math.ceil(c/R)*4:0],[`phase dispatch`,c===0?0:h*12]])u(e.device,n,t,r,`reduce positions rows or row tiles, or request a larger maxStorageBufferBindingSize`);if(d(n,e,[r.positions,r.values,r.sourceIds,...Object.values(o)]),c===0)return[y(e,{id:`${n}-empty`,operation:`GPUDorlingCartogram`,variant:`empty`,invocationCount:1,bindings:[{name:`metrics`,view:o.metrics,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`}],body:`metrics[metricsOffset] = 0.0; metrics[metricsOffset+1u] = 0.0; status[statusOffset] = 0u; status[statusOffset+1u] = 1u; status[statusOffset+2u] = 0u; status[statusOffset+3u] = 0u;`})];let g=t(e,`${n}-scratch`,`float32x2`,Math.max(c,1)),_=t(e,`${n}-row-metrics`,`float32x4`,c+1),v=this.neighborGrid,x=t(e,`${n}-reduction-input`,`float32`,c),S=e.createDataView(x.buffer,{format:`uint32`,length:c}),T=t(e,`${n}-reduced-metrics`,`float32`,4),k=(t,n,r=1)=>e.createDataView(t.buffer,{format:`float32`,length:r,byteOffset:t.byteOffset+n*4}),A=`const ROWS: u32 = ${c}u;
const TOLERANCE: f32 = ${b(this.overlapTolerance)};
const MAXIMUM_MAGNITUDE: f32 = ${b(B)};
const MAXIMUM_ITERATIONS: u32 = ${i}u;
${D}
fn valid(value: f32) -> bool { return isSpatialFinite(value); }
${O}
fn nan(row: u32) -> f32 { _ = row; return getSpatialNaN(); }`,j=w(e,`${n}-tile-parameters`,new Uint32Array([Math.min(c,r.rowTileSize??c)])),M=[...j.nodes];M.push(y(e,{id:`${n}-initialize`,operation:`GPUDorlingCartogram`,variant:`initialize`,invocationCount:Math.max(c,1),declarations:A,bindings:[{name:`initial`,view:r.positions,type:`f32`,access:`read`},{name:`values`,view:r.values,type:`f32`,access:`read`},...r.sourceIds?[{name:`ids`,view:r.sourceIds,type:`u32`,access:`read`}]:[],{name:`centers`,view:o.positions,type:`f32`,access:`read_write`},{name:`radii`,view:o.radii,type:`f32`,access:`read_write`},{name:`sourceIds`,view:o.sourceIds,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`}],body:`if (index == 0u) { status[statusOffset] = 0u; status[statusOffset+1u] = 0u; status[statusOffset+2u] = 0u; status[statusOffset+3u] = 0u; }
if (index >= ROWS) { return; }
let center = vec2f(initial[initialOffset+index*2u], initial[initialOffset+index*2u+1u]);
let value = values[valuesOffset+index];
let radius = sqrt(value) * ${b(Math.sqrt(this.areaScale/Math.PI))};
let included = valid(center.x) && valid(center.y) && all(abs(center) <= vec2f(MAXIMUM_MAGNITUDE)) && valid(value) && value >= 0.0 && valid(radius) && radius <= MAXIMUM_MAGNITUDE;
centers[centersOffset+index*2u] = select(nan(index), center.x, included);
centers[centersOffset+index*2u+1u] = select(nan(index), center.y, included);
radii[radiiOffset+index] = select(nan(index), radius, included);
sourceIds[sourceIdsOffset+index] = ${r.sourceIds?`ids[idsOffset+index]`:`index`};`})),M.push(y(e,{id:`${n}-reset-state`,operation:`GPUDorlingCartogram`,variant:`reset-state`,invocationCount:1,bindings:[{name:`rowMetrics`,view:_,type:`f32`,access:`read_write`}],declarations:A,body:`rowMetrics[rowMetricsOffset + ROWS * 4u + 1u] = bitcast<f32>(0u);
rowMetrics[rowMetricsOffset + ROWS * 4u + 2u] = bitcast<f32>(0u);`}));let N=t=>{let n=c,r=t.getCommandNodes(e);return r.map((t,i)=>{let a=i===r.length-1?{x:1,y:1,z:1}:s(`Dorling reduction`,n,R,e.device.limits.maxComputeWorkgroupsPerDimension);return n=Math.ceil(n/R),{...t,workload:{...t.workload,maximumWorkgroupCount:a.x*a.y*a.z}}})},P=t=>{let n=Math.min(c,r.rowTileSize??c),i=[{name:`rowMetrics`,view:_,type:`f32`,access:`read_write`},{name:`tileParameters`,view:j.parameters,type:`u32`,access:`read`}],a=[y(e,{id:`${t.id}-tile-reset`,operation:`GPUDorlingCartogram`,variant:`tile-reset`,invocationCount:1,declarations:A,bindings:i,body:`rowMetrics[rowMetricsOffset + ROWS * 4u + 1u] = bitcast<f32>(0u);
rowMetrics[rowMetricsOffset + ROWS * 4u + 3u] = bitcast<f32>(tileParameters[tileParametersOffset]);`})];for(let r=0,o=0;r<c;r+=n,o++)a.push(L(e,{...t,id:`${t.id}-tile-${o}`,invocationCount:Math.min(n,c-r),body:`{
let tileLength = bitcast<u32>(rowMetrics[rowMetricsOffset + ROWS * 4u + 3u]);
if (index >= tileLength) { return; }
let index = index + bitcast<u32>(rowMetrics[rowMetricsOffset + ROWS * 4u + 1u]);
${t.body}
}`}),y(e,{id:`${t.id}-tile-next-${o}`,operation:`GPUDorlingCartogram`,variant:`tile-next`,invocationCount:1,declarations:A,bindings:i,body:`let base = rowMetricsOffset + ROWS * 4u + 1u;
let nextBase = bitcast<u32>(rowMetrics[base]) + tileParameters[tileParametersOffset];
rowMetrics[base] = bitcast<f32>(nextBase);
rowMetrics[rowMetricsOffset + ROWS * 4u + 3u] = bitcast<f32>(min(tileParameters[tileParametersOffset], ROWS - min(ROWS, nextBase)));`}));return a},I=t=>{let r=[];for(let i=0;i<4;i++){let o=i===2;r.push(y(e,{id:`${n}-extract-metric-${t}-${i}`,operation:`GPUDorlingCartogram`,variant:`extract-metric`,invocationCount:c,bindings:[{name:`rowMetrics`,view:_,type:`f32`,access:`read`},{name:`values`,view:o?S:x,type:o?`u32`:`f32`,access:`read_write`}],body:`values[valuesOffset + index] = ${o?`u32`:`f32`}(rowMetrics[rowMetricsOffset + index * 4u + ${i}u]);`}));let s=k(T,i);r.push(...N(new a({id:`${n}-reduce-metric-${t}-${i}`,input:o?S:x,output:o?e.createDataView(s.buffer,{format:`uint32`,length:1,byteOffset:s.byteOffset}):s,operation:o?`sum`:`max`})))}return r.push(y(e,{id:`${n}-diagnose-${t}`,operation:`GPUDorlingCartogram`,variant:`diagnose`,invocationCount:1,declarations:A,bindings:[{name:`reduced`,view:T,type:`u32`,access:`read`},{name:`metrics`,view:o.metrics,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`},{name:`rowMetrics`,view:_,type:`f32`,access:`read_write`}],body:`let overlap = bitcast<f32>(reduced[reducedOffset]);
let displacement = bitcast<f32>(reduced[reducedOffset + 1u]);
let tolerance = max(TOLERANCE, bitcast<f32>(reduced[reducedOffset + 3u]) * ${U});
metrics[metricsOffset] = overlap; metrics[metricsOffset + 1u] = displacement;
let round = bitcast<u32>(rowMetrics[rowMetricsOffset + ROWS * 4u + 2u]);
status[statusOffset] = round;
rowMetrics[rowMetricsOffset + ROWS * 4u + 2u] = bitcast<f32>(round + 1u);
status[statusOffset + 1u] = select(0u, 1u, overlap <= tolerance);
status[statusOffset + 2u] = select(0u, 1u, overlap > tolerance && status[statusOffset] == MAXIMUM_ITERATIONS);
status[statusOffset + 3u] = reduced[reducedOffset + 2u];`})),r},z=v?t(e,`${n}-grid-bounds`,`float32`,4):void 0,W=v?t(e,`${n}-grid-keys`,`uint32`,c):void 0,G=v?t(e,`${n}-grid-source-rows`,`uint32`,c):void 0,K=`${A}
const GRID_SIDE: u32 = ${l}u;
fn getGridCell(value: f32, minimum: f32, maximum: f32, largestRadius: f32) -> u32 {
  // A radius-derived cell is enlarged only when the bounded grid cannot cover the extent.
  let width = max(largestRadius * 2.0, (maximum - minimum) / f32(GRID_SIDE));
  if (!(width > 0.0)) { return 0u; }
  return u32(clamp(floor((value - minimum) / width), 0.0, f32(GRID_SIDE - 1u)));
}`,q=[],J=e=>`let largestRadius = rowMetrics[rowMetricsOffset + ROWS * 4u];
  let reach = radius + largestRadius;
  let boundsMinimum = vec2f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 2u]);
  let boundsMaximum = vec2f(gridBounds[gridBoundsOffset + 1u], gridBounds[gridBoundsOffset + 3u]);
  let firstColumn = max(getGridCell(center.x - reach, boundsMinimum.x, boundsMaximum.x, largestRadius), 1u) - 1u;
  let lastColumn = min(getGridCell(center.x + reach, boundsMinimum.x, boundsMaximum.x, largestRadius) + 1u, GRID_SIDE - 1u);
  let firstRow = max(getGridCell(center.y - reach, boundsMinimum.y, boundsMaximum.y, largestRadius), 1u) - 1u;
  let lastRow = min(getGridCell(center.y + reach, boundsMinimum.y, boundsMaximum.y, largestRadius) + 1u, GRID_SIDE - 1u);
  for (var cellRow = firstRow; cellRow <= lastRow; cellRow++) {
    for (var cellColumn = firstColumn; cellColumn <= lastColumn; cellColumn++) {
      let cell = cellRow * GRID_SIDE + cellColumn;
      let lastSlot = cellOffsets[cellOffsetsOffset + cell + 1u];
      for (var slot = cellOffsets[cellOffsetsOffset + cell]; slot < lastSlot; slot++) {
        let other = objectIds[objectIdsOffset + slot];
        ${e}
      }
    }
  }`,Y=(t,r)=>{for(let i=0;i<2;i++)M.push(y(e,{id:`${n}-extract-bounds-${r}-${i}`,operation:`GPUDorlingCartogram`,variant:`extract-bounds`,invocationCount:c,bindings:[{name:`centers`,view:t,type:`f32`,access:`read`},{name:`values`,view:x,type:`f32`,access:`read_write`}],body:`values[valuesOffset + index] = centers[centersOffset + index * 2u + ${i}u];`}),...N(new a({id:`${n}-bounds-${r}-${i}`,input:x,output:k(z,i*2,2),operation:`extent`})));M.push(y(e,{id:`${n}-grid-keys-${r}`,operation:`GPUDorlingCartogram`,variant:`grid-keys`,invocationCount:c,declarations:K,bindings:[{name:`centers`,view:t,type:`f32`,access:`read`},{name:`gridBounds`,view:z,type:`f32`,access:`read`},{name:`rowMetrics`,view:_,type:`f32`,access:`read`},{name:`keys`,view:W,type:`u32`,access:`read_write`},{name:`sourceRows`,view:G,type:`u32`,access:`read_write`}],body:`let center = vec2f(centers[centersOffset + index * 2u], centers[centersOffset + index * 2u + 1u]);
let largestRadius = rowMetrics[rowMetricsOffset + ROWS * 4u];
let column = getGridCell(center.x, gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u], largestRadius);
let row = getGridCell(center.y, gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u], largestRadius);
keys[keysOffset + index] = select(${f}u, row * GRID_SIDE + column, valid(center.x) && valid(center.y));
sourceRows[sourceRowsOffset + index] = index;`}));let i=E(e,{id:`${n}-grid-${r}`,rowCount:c,cellKeys:W,sourceRows:G,cellCount:f});M.push(...i.nodes),q=[{name:`cellOffsets`,view:i.cellOffsets,type:`u32`,access:`read`},{name:`objectIds`,view:i.sortedRows,type:`u32`,access:`read`},{name:`gridBounds`,view:z,type:`f32`,access:`read`}]},X=(e,t)=>{v&&Y(e,`diagnose-${t}`);let i=`if (index >= ROWS) { return; }
let radius = radii[radiiOffset+index]; var overlap = 0.0; var displacement = 0.0; var coordinate = 0.0;
if (valid(radius)) {
  let center = vec2f(centers[centersOffset+index*2u],centers[centersOffset+index*2u+1u]);
  displacement = distance(center,vec2f(initial[initialOffset+index*2u],initial[initialOffset+index*2u+1u]));
  coordinate = max(abs(center.x), abs(center.y));
  if (radius > 0.0) {
    ${v?J(`let otherRadius = radii[radiiOffset+other];
        if (other == index || !valid(otherRadius) || otherRadius == 0.0) { continue; }
        let otherCenter = vec2f(centers[centersOffset+other*2u],centers[centersOffset+other*2u+1u]);
        overlap = max(overlap,radius+otherRadius-distance(center,otherCenter));`):`for (var other = index+1u; other < ROWS; other++) {
      let otherRadius = radii[radiiOffset+other];
      if (!valid(otherRadius) || otherRadius == 0.0) { continue; }
      let otherCenter = vec2f(centers[centersOffset+other*2u],centers[centersOffset+other*2u+1u]);
      overlap = max(overlap,radius+otherRadius-distance(center,otherCenter));
    }`}
  }
}
rowMetrics[rowMetricsOffset+index*4u] = overlap;
rowMetrics[rowMetricsOffset+index*4u+1u] = displacement;
rowMetrics[rowMetricsOffset+index*4u+2u] = select(1.0,0.0,valid(radius));
rowMetrics[rowMetricsOffset+index*4u+3u] = coordinate;`;M.push(...P({id:`${n}-row-diagnose-${t}`,operation:`GPUDorlingCartogram`,variant:`row-diagnose`,invocationCount:Math.max(c,1),declarations:v?K:A,bindings:[{name:`centers`,view:e,type:`f32`,access:`read`},{name:`initial`,view:r.positions,type:`f32`,access:`read`},{name:`radii`,view:o.radii,type:`f32`,access:`read`},{name:`rowMetrics`,view:_,type:`f32`,access:`read_write`},...q],body:i})),M.push(...I(t))};v&&M.push(y(e,{id:`${n}-extract-radius`,operation:`GPUDorlingCartogram`,variant:`extract-radius`,invocationCount:c,declarations:A,bindings:[{name:`radii`,view:o.radii,type:`f32`,access:`read`},{name:`values`,view:x,type:`f32`,access:`read_write`}],body:`let radius = radii[radiiOffset + index];
values[valuesOffset + index] = select(0.0, radius, valid(radius));`}),...N(new a({id:`${n}-maximum-radius`,input:x,output:k(_,c*4),operation:`max`})));let Z=M.splice(0),Q=(t,r)=>{M.push(...F(e,`${n}-${r}`,t,o.status,c))};i===0&&(X(o.positions,0),Q(M.splice(0),`final`));for(let t=1;t<=i;t++){let a=o.positions,s=g,l=M.length;if(v&&Y(a,`relax-${t}`),M.push(...P({id:`${n}-relax-${t}`,operation:`GPUDorlingCartogram`,variant:`relax`,invocationCount:Math.max(c,1),declarations:v?K:A,bindings:[{name:`centers`,view:a,type:`f32`,access:`read`},{name:`destinations`,view:s,type:`f32`,access:`read_write`},{name:`radii`,view:o.radii,type:`f32`,access:`read`},...v?[]:[{name:`status`,view:o.status,type:`u32`,access:`read`}],{name:`initial`,view:r.positions,type:`f32`,access:`read`},{name:`rowMetrics`,view:_,type:`f32`,access:`read_write`},...q],body:`if (index >= ROWS) { return; }
let center = vec2f(centers[centersOffset+index*2u],centers[centersOffset+index*2u+1u]);
let radius = radii[radiiOffset+index]; var correction = vec2f(0.0); var neighbors = 0u;
var overlap = 0.0; var displacement = 0.0; var coordinate = 0.0;
let origin = vec2f(initial[initialOffset+index*2u],initial[initialOffset+index*2u+1u]);
if (valid(radius)) { displacement = distance(center, origin); coordinate = max(abs(center.x), abs(center.y)); }
if (valid(radius) && radius > 0.0) {
  ${v?J(`let otherRadius = radii[radiiOffset+other];
    if (other == index || !valid(otherRadius) || otherRadius <= 0.0) { continue; }
    let delta = center-vec2f(centers[centersOffset+other*2u],centers[centersOffset+other*2u+1u]);
    let separation = length(delta); let penetration = radius+otherRadius-separation;
    if (penetration > 0.0) {
      overlap = max(overlap, penetration);
      var direction = vec2f(select(-1.0,1.0,index > other),0.0);
      if (separation > 0.0) { direction = delta/separation; }
      correction += direction*(penetration*0.5); neighbors++;
    }`):`for (var other = 0u; other < ROWS; other++) {
    let otherRadius = radii[radiiOffset+other];
    if (other == index || !valid(otherRadius) || otherRadius <= 0.0) { continue; }
    let delta = center-vec2f(centers[centersOffset+other*2u],centers[centersOffset+other*2u+1u]);
    let separation = length(delta); let penetration = radius+otherRadius-separation;
    if (penetration > 0.0) {
      overlap = max(overlap, penetration);
      var direction = vec2f(select(-1.0,1.0,index > other),0.0);
      if (separation > 0.0) { direction = delta/separation; }
      correction += direction*(penetration*0.5); neighbors++;
    }
  }`}
}
rowMetrics[rowMetricsOffset+index*4u] = overlap;
rowMetrics[rowMetricsOffset+index*4u+1u] = displacement;
rowMetrics[rowMetricsOffset+index*4u+2u] = select(1.0,0.0,valid(radius));
rowMetrics[rowMetricsOffset+index*4u+3u] = coordinate;
var moved = center;
if (valid(radius) && radius > 0.0${v?``:` && status[statusOffset+1u] == 0u`}) {
  moved = center+correction/f32(max(neighbors,1u))+(origin-center)*${b(r.attraction??.01)};
}
destinations[destinationsOffset+index*2u] = moved.x; destinations[destinationsOffset+index*2u+1u] = moved.y;`})),M.push(...I(t-1),y(e,{id:`${n}-commit-${t}`,operation:`GPUDorlingCartogram`,variant:`commit`,invocationCount:Math.max(c*2,1),bindings:[{name:`source`,view:s,type:`f32`,access:`read`},{name:`destinations`,view:o.positions,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read`}],body:`if (index < ${c*2}u && status[statusOffset+1u] == 0u) { destinations[destinationsOffset+index] = source[sourceOffset+index]; }`})),Q(M.splice(l),`round-${t}`),t===i){let e=M.length;X(o.positions,t),Q(M.splice(e),`final`)}}return[...Z,...M]}},Y=28,X=[0,5,20,50,100],Z=k({parameters:N,caption:`Centroids relaxed into circles sized by value; muted dots are where they started.`,createInputs:({random:e,world:t})=>{let n=A(e,t,6),r=Float32Array.from(n.values,e=>.012+.03*e);return{count:n.count,centers:n.centers,areas:r,outline:n.outline,outlineCount:n.outline.length/4}},build(e,t,n){let r=e.upload(`centroids`,`float32x2`,t.centers),i=e.upload(`areas`,`float32`,t.areas),a=e.allocate(`circle-centers`,`float32x2`,t.count),o=e.allocate(`circle-radii`,`float32`,t.count),s=e.allocate(`circle-sources`,`uint32`,t.count),c=e.allocate(`circle-metrics`,`float32x2`,1),l=e.allocate(`circle-status`,`uint32`,4);e.graph.add(new J({positions:r.view,values:i.view,maximumIterations:n.maximumIterations,areaScale:n.areaScale,attraction:n.attraction,output:{positions:a.view,radii:o.view,sourceIds:s.view,metrics:c.view,status:l.view}}));let u=e.allocate(`circle-nodes`,`float32x2`,t.count*Y),d=e.allocate(`circle-node-values`,`float32`,t.count*Y),f=e.upload(`circle-edges`,`uint32x2`,Uint32Array.from({length:t.count*Y*2},(e,t)=>{let n=Math.floor(t/2),r=Math.floor(n/Y),i=n%Y;return r*Y+(t%2==0?i:(i+1)%Y)}));M(e,{id:`circle-pass`,invocationCount:t.count*Y,bindings:[{name:`centers`,buffer:a,access:`read`},{name:`radii`,buffer:o,access:`read`},{name:`nodes`,buffer:u,access:`read_write`},{name:`nodeValues`,buffer:d,access:`read_write`}],body:`
  let circle = index / ${Y}u;
  let angle = 6.2831853 * f32(index % ${Y}u) / ${Y}.0;
  let radius = radii[radiiOffset + circle];
  nodes[nodesOffset + index] = centers[centersOffset + circle] + radius * vec2f(cos(angle), sin(angle));
  nodeValues[nodeValuesOffset + index] = radius;`});let p=e.allocate(`links`,`float32x4`,t.count);return M(e,{id:`link-pass`,invocationCount:t.count,bindings:[{name:`start`,buffer:r,access:`read`},{name:`end`,buffer:a,access:`read`},{name:`links`,buffer:p,access:`read_write`}],body:`
  links[linksOffset + index] = vec4f(start[startOffset + index], end[endOffset + index]);`}),{outputs:{positions:r,nodes:u,nodeValues:d,edges:f,links:p,outline:e.upload(`outline`,`float32x4`,t.outline)}}},rebuildOn:[`maximumIterations`,`areaScale`,`attraction`],buildCache:5,interaction:{kind:`time`,hint:`scrub the relaxation`,rest:[.9,.5],resolve(e,{inputs:t}){let n=X[j(Math.floor(e.unitX*X.length),0,X.length-1)];return{settle:{maximumIterations:n},glyphs:[{shape:`curtain`,x:e.x}],readout:`maximumIterations ${n} · ${t.count} circles`}}},draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.outline,count:e.outlineCount,radius:1,alpha:.5},{layer:`lines`,segments:t.links,color:[.8,.8,.85,.35],radius:1},{layer:`dots`,context:!0,positions:t.positions,radius:3},{layer:`segments`,nodes:t.nodes,edges:t.edges,values:t.nodeValues,radius:2.2}]});export{Z as default};