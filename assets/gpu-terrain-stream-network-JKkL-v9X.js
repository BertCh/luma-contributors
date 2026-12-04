import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,t as n}from"./terrain-binding-preflight-BtK0W7sy.js";import{N as r,_ as i,l as a,v as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as s,n as c,o as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./gpu-compaction-By9Qv3eQ.js";import{t as d}from"./gpu-reduction-3lRYdrui.js";import{t as f}from"./gpu-scan-DYqXBYCv.js";import{u as p}from"./raster-grid-004g_EJ0.js";import{s as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as g}from"./raster-grid-metadata-DO6MhI3g.js";import{p as _}from"./raster-band-utils-CSuUYOxG.js";import{i as v,r as y}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as b,n as x,o as S,r as C,s as w,t as T}from"./raster-expansion-utils-Cvwnu3CN.js";import{o as E,s as D}from"./terrain-processing-utils-CjmoxC_q.js";var O=6,k=5,A=class{id;props;estimatedCommandNodeCount;localOrigin;maximumSteps;roundCount;constructor(t){let n=c(t,[`id`,`grid`,`flowDirections`,`directionEncoding`,`streams`,`localOrigin`,`cellSizeMode`,`maximumSteps`,`output`]);this.id=n.id??`terrain-stream-network`;let s=g(n.grid),u=n.localOrigin&&Object.freeze([...n.localOrigin]);e(this.id,n.output!=null&&typeof n.output==`object`,`output must be an object`);let d=c(n.output,[`sourceCells`,`targetCells`,`vertexOffsets`,`positions`,`lengths`,`reachCount`,`vertexCount`,`status`,`unresolvedCount`]),f=d.status;e(this.id,typeof f==`object`&&!!f,`output.status must be an object`);let m=new Set;for(let e=f;e&&!l(e);e=Object.getPrototypeOf(e))for(let t of Reflect.ownKeys(e))m.add(t);for(let t of m){if(t===`overflow`)continue;let n=Reflect.get(f,t);e(this.id,n==null||typeof n==`function`,`output.status.${String(t)} is unsupported; only overflow is writable`)}let h=Object.freeze({...n,grid:s,localOrigin:u,output:Object.freeze({...d,status:c(f,[`overflow`])})});this.props=h,this.localOrigin=u??Object.freeze([0,0]),e(this.id,this.localOrigin.length===2&&this.localOrigin.every(Number.isFinite),`localOrigin must be two finite numbers`),v(this.id,h.directionEncoding),S(this.id,h,{flowDirections:[`uint32`],streams:[`uint32`],"output.sourceCells":[`uint32`],"output.targetCells":[`uint32`],"output.vertexOffsets":[`uint32`],"output.positions":[`float32x2`],"output.lengths":[`float32`],"output.reachCount":[`uint32`],"output.vertexCount":[`uint32`],"output.status.overflow":[`uint32`],"output.unresolvedCount":[`uint32`]});let y=w(this.id,h.grid,[h.flowDirections,h.streams],a(h.output)),{output:b}=h,T=b.sourceCells.length;C(h.flowDirections,y,this.id,`flowDirections`),C(h.streams,y,this.id,`streams`),C(b.targetCells,T,this.id,`output.targetCells`),C(b.lengths,T,this.id,`output.lengths`),C(b.vertexOffsets,T+1,this.id,`output.vertexOffsets`),r(this.id,`output.reachCount`,b.reachCount,1),r(this.id,`output.vertexCount`,b.vertexCount,1),r(this.id,`output.status.overflow`,b.status.overflow,1),r(this.id,`output.unresolvedCount`,b.unresolvedCount,1),p(this.id,h.cellSizeMode),_(this.id,h.grid,h.cellSizeMode),this.maximumSteps=h.maximumSteps??y,i(this.id,`maximumSteps`,this.maximumSteps),this.roundCount=D(Math.min(this.maximumSteps,y)),this.estimatedCommandNodeCount=40+x(this.roundCount),o(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:i,maximumSteps:o,roundCount:c}=this,{grid:l,output:p}=i,g=l.width*l.height;t(e,r,i,{"pointer state":Uint32Array.BYTES_PER_ELEMENT*O*g,"gate table":n(c)}),b(r,e,[i.flowDirections,i.streams,...a(p)]);let _=`GPUTerrainStreamNetwork`,v=[0,1].map(t=>s(e,`${r}-state-${t}`,`uint32`,g*O)),x=v[c%2],S=s(e,`${r}-converged`,`uint32`,1),C=s(e,`${r}-vertex-counts`,`uint32`,g),w=s(e,`${r}-unresolved-flags`,`uint32`,g),D=s(e,`${r}-reach-flags`,`uint32`,g),A=s(e,`${r}-cell-ids`,`uint32`,g),j=s(e,`${r}-compact-cells`,`uint32`,g),M=s(e,`${r}-reach-total`,`uint32`,1),N=s(e,`${r}-row-vertices`,`uint32`,g),P=s(e,`${r}-row-ends`,`uint32`,g),F=y(l.width,l.height,i.directionEncoding),I=`${F}
fn isStream(cell:u32)->bool {return streams[streamsOffset+cell]!=0u;}
fn incomingCount(cell:u32)->u32 {
 var incoming=0u; let column=i32(cell%GRID_WIDTH); let row=i32(cell/GRID_WIDTH);
 for(var rowOffset=-1;rowOffset<=1;rowOffset++){for(var columnOffset=-1;columnOffset<=1;columnOffset++){
 let otherColumn=column+columnOffset;let otherRow=row+rowOffset;
 if(otherColumn<0||otherRow<0||otherColumn>=i32(GRID_WIDTH)||otherRow>=i32(GRID_HEIGHT)||(columnOffset==0&&rowOffset==0)){continue;}
 let other=u32(otherRow)*GRID_WIDTH+u32(otherColumn);
 if(isStream(other)){
  let word=streams[streamsOffset+other];
  let code=getFlowDirectionCode(directions[directionsOffset+other]);
  let receiver=getFlowReceiver(other,code);
  // An unknown direction may donate to any neighbour. An unknown stream word with a known
  // receiver may or may not contribute that donor, so it cannot certify a junction count.
  if(code==UNRESOLVED_DIRECTION||(word>=UNRESOLVED_DIRECTION&&receiver==cell)){return UNRESOLVED_DIRECTION;}
  if(receiver==cell){incoming++;}
 }
 }}return incoming;
}`,L=[{name:`directions`,view:i.flowDirections,type:`u32`,access:`read`},{name:`streams`,view:i.streams,type:`u32`,access:`read`}];return[m(e,{id:`${r}-seed`,operation:_,invocationCount:g,bindings:[...L,{name:`state`,view:v[0],type:`u32`,access:`read_write`}],declarations:`${I}
${E(l,i.cellSizeMode,!1)}`,body:`var nextCell=NO_CELL;var steps=1u;var outcome=0u;var reachNext=NO_CELL;var reachHops=0u;
var reachDistance=0.0;
if(isStream(index)){
 let stream=streams[streamsOffset+index];
 let code=getFlowDirectionCode(directions[directionsOffset+index]);
 let receiver=getFlowReceiver(index,code);
 let leaves=receiver==NO_CELL||!isStream(receiver);
 if(stream==NO_CELL||stream==UNRESOLVED_DIRECTION||(code!=0u&&receiver==NO_CELL)||incomingCount(index)==UNRESOLVED_DIRECTION){outcome=2u;}
 else if(leaves){outcome=1u;}
 else{nextCell=receiver;}
 // Count the edge into a stream receiver even if a junction there ends this reach.
 if(!leaves){
  reachHops=1u;
  reachDistance=getGroundEdgeLength(index,receiver);
  if(incomingCount(receiver)==1u){reachNext=receiver;}
 }
}
let offset=stateOffset+index*${O}u;
state[offset]=nextCell;state[offset+1u]=steps;state[offset+2u]=outcome;state[offset+3u]=reachNext;state[offset+4u]=reachHops;
state[offset+${k}u]=bitcast<u32>(reachDistance);`}),...T(e,{id:`${r}-jump`,operation:_,invocationCount:g,roundCount:c,status:{converged:S},createRound:({nodeId:t,iteration:n,slotBinding:r,markChangedWGSL:i,condition:a,extraResources:o},s)=>m(e,{id:t,operation:_,variant:`jump`,invocationCount:g,bindings:[{name:`previous`,view:v[n%2],type:`u32`,access:`read`},{name:`next`,view:v[(n+1)%2],type:`u32`,access:`read_write`},{name:`status`,view:s,type:`atomic<u32>`,access:`read_write`},r],declarations:`const NO_CELL: u32 = 0xffffffffu;`,condition:a,extraResources:o,body:`let offset=previousOffset+index*${O}u;let destination=nextOffset+index*${O}u;
for(var component=0u;component<${O}u;component++){next[destination+component]=previous[offset+component];}
let pathNext=previous[offset];
if(pathNext!=NO_CELL){
 let ancestor=previousOffset+pathNext*${O}u;
 next[destination]=previous[ancestor];
 next[destination+1u]=min(${g+1}u,previous[offset+1u]+previous[ancestor+1u]);
 next[destination+2u]=previous[ancestor+2u];
 ${i}
}
let reachNext=previous[offset+3u];
if(reachNext!=NO_CELL){
 let ancestor=previousOffset+reachNext*${O}u;
 next[destination+3u]=previous[ancestor+3u];
 next[destination+4u]=min(${g+1}u,previous[offset+4u]+previous[ancestor+4u]);
 next[destination+${k}u]=bitcast<u32>(
  bitcast<f32>(previous[offset+${k}u])+bitcast<f32>(previous[ancestor+${k}u])
 );
 ${i}
}`})}),m(e,{id:`${r}-reaches`,operation:_,invocationCount:g,bindings:[...L,{name:`state`,view:x,type:`u32`,access:`read`},{name:`vertexCounts`,view:C,type:`u32`,access:`read_write`},{name:`unresolvedFlags`,view:w,type:`u32`,access:`read_write`},{name:`reachFlags`,view:D,type:`u32`,access:`read_write`},{name:`cellIds`,view:A,type:`u32`,access:`read_write`}],declarations:I,body:`var vertices=0u;var unresolved=0u;
if(isStream(index)){
 let offset=stateOffset+index*${O}u;
 let complete=state[offset]==NO_CELL&&state[offset+2u]==1u&&state[offset+1u]<=${o}u;
 unresolved=u32(!complete);
 if(complete&&incomingCount(index)!=1u){
  vertices=1u+state[offset+4u];
  if(vertices<2u){vertices=0u;}
 }
}
vertexCounts[vertexCountsOffset+index]=vertices;unresolvedFlags[unresolvedFlagsOffset+index]=unresolved;
reachFlags[reachFlagsOffset+index]=u32(vertices>0u);cellIds[cellIdsOffset+index]=index;`}),...new d({id:`${r}-unresolved-sum`,input:w,output:p.unresolvedCount,operation:`sum`}).getCommandNodes(e),...new u({id:`${r}-compaction`,input:A,flags:D,output:j,count:M}).getCommandNodes(e),m(e,{id:`${r}-gather`,operation:_,invocationCount:g,bindings:[{name:`compactCells`,view:j,type:`u32`,access:`read`},{name:`reachTotal`,view:M,type:`u32`,access:`read`},{name:`vertexCounts`,view:C,type:`u32`,access:`read`},{name:`rowVertices`,view:N,type:`u32`,access:`read_write`}],body:`rowVertices[rowVerticesOffset+index]=select(0u,vertexCounts[vertexCountsOffset+compactCells[compactCellsOffset+index]],index<reachTotal[reachTotalOffset]);`}),...new f({id:`${r}-vertex-scan`,input:N,output:P,mode:`inclusive`}).getCommandNodes(e),m(e,{id:`${r}-publish-clear`,operation:_,invocationCount:1,bindings:[{name:`reachTotal`,view:M,type:`u32`,access:`read`},{name:`offsets`,view:p.vertexOffsets,type:`u32`,access:`read_write`},{name:`reachCount`,view:p.reachCount,type:`u32`,access:`read_write`},{name:`vertexCount`,view:p.vertexCount,type:`u32`,access:`read_write`},{name:`overflow`,view:p.status.overflow,type:`u32`,access:`read_write`}],body:`offsets[offsetsOffset]=0u;reachCount[reachCountOffset]=0u;vertexCount[vertexCountOffset]=0u;overflow[overflowOffset]=u32(reachTotal[reachTotalOffset]>0u);`}),m(e,{id:`${r}-publish`,operation:_,invocationCount:g,bindings:[{name:`compactCells`,view:j,type:`u32`,access:`read`},{name:`reachTotal`,view:M,type:`u32`,access:`read`},{name:`rowEnds`,view:P,type:`u32`,access:`read`},{name:`sources`,view:p.sourceCells,type:`u32`,access:`read_write`},{name:`offsets`,view:p.vertexOffsets,type:`u32`,access:`read_write`},{name:`reachCount`,view:p.reachCount,type:`u32`,access:`read_write`},{name:`vertexCount`,view:p.vertexCount,type:`u32`,access:`read_write`},{name:`overflow`,view:p.status.overflow,type:`u32`,access:`read_write`}],body:`let total=reachTotal[reachTotalOffset];
if(index>=total){return;}
let end=rowEnds[rowEndsOffset+index];
if(index>=${p.sourceCells.length}u||end>${p.positions.length}u){return;}
sources[sourcesOffset+index]=compactCells[compactCellsOffset+index];offsets[offsetsOffset+index+1u]=end;
var nextKept=false;
if(index+1u<total){nextKept=index+1u<${p.sourceCells.length}u&&rowEnds[rowEndsOffset+index+1u]<=${p.positions.length}u;}
if(!nextKept){reachCount[reachCountOffset]=index+1u;vertexCount[vertexCountOffset]=end;overflow[overflowOffset]=u32(index+1u<total);}`}),m(e,{id:`${r}-geometry`,operation:_,invocationCount:p.sourceCells.length,bindings:[{name:`directions`,view:i.flowDirections,type:`u32`,access:`read`},{name:`sources`,view:p.sourceCells,type:`u32`,access:`read`},{name:`state`,view:x,type:`u32`,access:`read`},{name:`offsets`,view:p.vertexOffsets,type:`u32`,access:`read`},{name:`reachCount`,view:p.reachCount,type:`u32`,access:`read`},{name:`positions`,view:p.positions,type:`f32`,access:`read_write`},{name:`targets`,view:p.targetCells,type:`u32`,access:`read_write`},{name:`lengths`,view:p.lengths,type:`f32`,access:`read_write`}],declarations:`${F}
fn position(cell:u32)->vec2<f32>{let column=f32(cell%GRID_WIDTH)+${l.pixelInterpretation===`area`?`0.5`:`0.0`};let row=f32(cell/GRID_WIDTH)+${l.pixelInterpretation===`area`?`0.5`:`0.0`};return vec2<f32>(${h(l.affine[0])}*column+${h(l.affine[1])}*row+${h(l.affine[2]-this.localOrigin[0])},${h(l.affine[3])}*column+${h(l.affine[4])}*row+${h(l.affine[5]-this.localOrigin[1])});}`,body:`if(index>=reachCount[reachCountOffset]){return;}
let source=sources[sourcesOffset+index];
var current=source;
for(var vertex=offsets[offsetsOffset+index];vertex<offsets[offsetsOffset+index+1u];vertex++){
 let point=position(current);positions[positionsOffset+vertex*2u]=point.x;positions[positionsOffset+vertex*2u+1u]=point.y;
 if(vertex+1u<offsets[offsetsOffset+index+1u]){current=getFlowReceiver(current,getFlowDirectionCode(directions[directionsOffset+current]));}
}
targets[targetsOffset+index]=current;
lengths[lengthsOffset+index]=bitcast<f32>(state[stateOffset+source*${O}u+${k}u]);`})]}};export{A as t};