import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,t as n}from"./urban-landscape-recipe-validation-CPDAYeMt.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{a,u as o}from"./recipe-utils-DY_eMIKQ.js";import{p as s}from"./wgsl-common-BKrfDSni.js";import{D as c,j as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as d,i as f,n as p,r as m,t as h}from"./urban-ray-utils-vjeaA4bA.js";import{n as g}from"./define-run-CmSjKmXo.js";import{M as _,N as v}from"./pointer-overlay-BrluZLp7.js";import{n as y,t as b}from"./kernel-C81WZCjN.js";import{a as x,r as S,t as C}from"./urban-D7A1ccno.js";import{_f as w}from"./entry-preview-BpX85BBF.js";var T=1024,E=8,D=1e-5;function O(e,t,n,r){let i=`let blocked=getSegmentCandidate(origin,direction,${u(t)},other);
  if(blocked.y>0.0){nearest=min(nearest,blocked.x);if(other<row){nearestLowerRow=min(nearestLowerRow,blocked.x);}}`,a=`let reach=nearest+slack;
 return facadeDistance<=reach&&nearestLowerRow>reach;`;return r?`
fn isFacadeIntervalVisible(origin:vec2<f32>,direction:vec2<f32>,facadeDistance:f32,slack:f32,row:u32)->bool{
 var nearest=facadeDistance;var nearestLowerRow=3.0e38;
 var stack:array<u32,64>;var depth=1u;stack[0u]=0u;
 loop{
  if(depth==0u){break;}
  depth--;let node=stack[depth];
  // Only a hit within slack of the nearest one can change the result. Rounding slack on the
  // pruning distance keeps every such segment in the search.
  let pruning=nearest+slack;
  let limit=pruning+pruning*1.0e-5+${u(4*n)};
  if(getBoxEntry(node,origin,direction,limit)>=3.0e38){continue;}
  if(node<${r.internalNodeCount}u){stack[depth]=node*2u+2u;stack[depth+1u]=node*2u+1u;depth+=2u;continue;}
  let other=leafIds[leafIdsOffset+node-${r.internalNodeCount}u];
  if(other>=${e}u||other==row){continue;}
  ${i}
 }
 ${a}
}`:`
fn isFacadeIntervalVisible(origin:vec2<f32>,direction:vec2<f32>,facadeDistance:f32,slack:f32,row:u32)->bool{
 var nearest=facadeDistance;var nearestLowerRow=3.0e38;
 for(var other=0u;other<${e}u;other++){
  if(other==row){continue;}
  ${i}
 }
 ${a}
}`}function k(g,_){let v=_.id??`street-profiles`;l(_.positions,[`float32x2`],v+` positions`),l(_.normals,[`float32x2`],v+` normals`),l(_.segments,[`float32x4`],v+` segments`),l(_.segmentBuildingIds,[`uint32`],v+` segmentBuildingIds`),l(_.buildingHeights,[`float32`],v+` buildingHeights`),_.streetSegment&&l(_.streetSegment,[`float32x4`],v+` streetSegment`);let y=_.positions.length,b=_.segments.length,x=_.buildingHeights.length,S=_.tolerance??1e-6;e(v,y>0,`positions must have at least 1 row`),e(v,_.normals.length===y,`normals must have one row per position`),e(v,b>0&&b<=16777216,`segments must have between 1 and ${h} rows`),e(v,_.segmentBuildingIds.length===b,`segmentBuildingIds must have one row per segment`),e(v,x>0,`buildingHeights must have at least 1 row`),e(v,Number.isFinite(_.maximumDistance)&&_.maximumDistance>0,`maximumDistance must be a positive finite number`),e(v,Number.isFinite(_.sampleSpacing)&&_.sampleSpacing>0,`sampleSpacing must be a positive finite number`),e(v,Number.isFinite(S)&&S>0,`tolerance must be a positive finite number`),_.streetSegment&&(e(v,_.streetSegment.length===1,`streetSegment must have 1 row`),e(v,b<=T,`segments must have at most ${T} rows when streetSegment is given`));let C=t(v,{output:_.output},[`profiles`,`buildings`,`validity`,`canyon`,`frontage`,`facadeLengths`,`facadeFrontage`]);c(v,g,[_.positions,_.normals,_.segments,_.segmentBuildingIds,_.buildingHeights,_.streetSegment]),n(g,[[`${v}-profiles`,`float32x4`,y,C?.profiles],[`${v}-buildings`,`uint32x2`,y,C?.buildings],[`${v}-validity`,`uint32`,y,C?.validity],[`${v}-canyon`,`float32x4`,y,C?.canyon],[`${v}-frontage`,`float32x2`,x,C?.frontage]]),_.streetSegment&&n(g,[[`${v}-facade-lengths`,`float32x2`,b,C?.facadeLengths],[`${v}-facade-frontage`,`float32x2`,x,C?.facadeFrontage]]);let w=o(g,`${v}-profiles`,`float32x4`,y,C?.profiles),k=o(g,`${v}-buildings`,`uint32x2`,y,C?.buildings),A=o(g,`${v}-validity`,`uint32`,y,C?.validity),j=o(g,`${v}-canyon`,`float32x4`,y,C?.canyon),M=o(g,`${v}-frontage`,`float32x2`,x,C?.frontage),N=r(g,`${v}-non-finite-flags`,`uint32`,b),P=r(g,`${v}-bad-owner-flags`,`uint32`,b),F=r(g,`${v}-non-finite-count`,`uint32`,1),I=r(g,`${v}-bad-owner-count`,`uint32`,1);g.add(a(g,{id:`${v}-segment-flags`,operation:v,invocationCount:b,declarations:s,bindings:[{name:`segments`,view:_.segments,type:`f32`,access:`read`},{name:`owners`,view:_.segmentBuildingIds,type:`u32`,access:`read`},{name:`nonFiniteFlags`,view:N,type:`u32`,access:`read_write`},{name:`badOwnerFlags`,view:P,type:`u32`,access:`read_write`}],body:`let base=segmentsOffset+4u*index;
let finiteSegment=isFiniteValue(segments[base])&&isFiniteValue(segments[base+1u])&&isFiniteValue(segments[base+2u])&&isFiniteValue(segments[base+3u]);
nonFiniteFlags[nonFiniteFlagsOffset+index]=u32(!finiteSegment);
badOwnerFlags[badOwnerFlagsOffset+index]=u32(owners[ownersOffset+index]>=${x}u);`})),g.add(new i({id:`${v}-non-finite-segments`,input:N,output:F,operation:`sum`}).getCommandNodes(g)),g.add(new i({id:`${v}-bad-owner-segments`,input:P,output:I,operation:`sum`}).getCommandNodes(g));let L=d(_.obstacleIndex,b)===`bvh`?p(g,{id:`${v}-obstacles`,operation:v,segments:_.segments,tolerance:S}):void 0,R=s+f(b,S,L),z=L?m(L):[],B=r(g,`${v}-ray-hits`,`float32x4`,y);g.add(a(g,{id:`${v}-rays`,operation:v,invocationCount:y,declarations:R,bindings:[{name:`positions`,view:_.positions,type:`f32`,access:`read`},{name:`normals`,view:_.normals,type:`f32`,access:`read`},{name:`segments`,view:_.segments,type:`f32`,access:`read`},...z,{name:`rayHits`,view:B,type:`f32`,access:`read_write`},{name:`validity`,view:A,type:`u32`,access:`read_write`}],body:`let origin=vec2<f32>(positions[positionsOffset+2u*index],positions[positionsOffset+2u*index+1u]);
let normal=vec2<f32>(normals[normalsOffset+2u*index],normals[normalsOffset+2u*index+1u]);
let inputValid=isFiniteValue(origin.x)&&isFiniteValue(origin.y)&&isFiniteValue(normal.x)&&isFiniteValue(normal.y)&&isFiniteValue(length(normal))&&length(normal)>0.0;
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
for(var side=0u;side<2u;side++){
  var hit=vec2<f32>(missing,-1.0);
  if(inputValid){hit=castRay(origin,normalize(normal)*select(1.0,-1.0,side==1u),${_.maximumDistance});}
  rayHits[rayHitsOffset+4u*index+side]=hit.x;
  rayHits[rayHitsOffset+4u*index+2u+side]=hit.y;
}
validity[validityOffset+index]=select(8u,0u,inputValid);`})),g.add(a(g,{id:`${v}-profile-flags`,operation:v,invocationCount:y,declarations:s,bindings:[{name:`nonFiniteCount`,view:F,type:`u32`,access:`read`},{name:`badOwnerCount`,view:I,type:`u32`,access:`read`},{name:`owners`,view:_.segmentBuildingIds,type:`u32`,access:`read`},{name:`heights`,view:_.buildingHeights,type:`f32`,access:`read`},{name:`rayHits`,view:B,type:`f32`,access:`read`},{name:`profiles`,view:w,type:`f32`,access:`read_write`},{name:`buildings`,view:k,type:`u32`,access:`read_write`},{name:`validity`,view:A,type:`u32`,access:`read_write`}],body:`let valid=validity[validityOffset+index]==0u&&nonFiniteCount[nonFiniteCountOffset]==0u&&badOwnerCount[badOwnerCountOffset]==0u;
var flags=0u;
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
for(var side=0u;side<2u;side++){
  var distance=missing;
  var height=missing;
  var owner=0xffffffffu;
  if(valid){
    distance=rayHits[rayHitsOffset+4u*index+side];
    let hitRow=rayHits[rayHitsOffset+4u*index+2u+side];
    if(hitRow>=0.0){
      owner=owners[ownersOffset+u32(hitRow)];
      height=heights[heightsOffset+owner];
      if(!isFiniteValue(height)||height<0.0){height=missing;}
      flags|=1u<<side;
    }
    if(distance<=${S}){flags|=4u;}
  }
  profiles[profilesOffset+4u*index+side]=distance;
  profiles[profilesOffset+4u*index+side+2u]=height;
  buildings[buildingsOffset+2u*index+side]=owner;
}
if(!valid){flags|=8u;}
validity[validityOffset+index]=flags;`})),g.add(a(g,{id:`${v}-canyon`,operation:v,invocationCount:y,declarations:s,bindings:[{name:`profiles`,view:w,type:`f32`,access:`read`},{name:`validity`,view:A,type:`u32`,access:`read`},{name:`output`,view:j,type:`f32`,access:`read_write`}],body:`let base=profilesOffset+4u*index;
let flags=validity[validityOffset+index];
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
let complete=flags==3u;
let width=profiles[base]+profiles[base+1u];
let meanHeight=0.5*(profiles[base+2u]+profiles[base+3u]);
output[outputOffset+4u*index]=select(missing,width,complete);
output[outputOffset+4u*index+1u]=select(missing,meanHeight,complete);
output[outputOffset+4u*index+2u]=select(missing,meanHeight/width,complete&&width>0.0&&isFiniteValue(meanHeight));
output[outputOffset+4u*index+3u]=select(missing,width,(flags&12u)==0u);`})),g.add(a(g,{id:`${v}-frontage`,operation:v,invocationCount:x,bindings:[{name:`buildings`,view:k,type:`u32`,access:`read`},{name:`validity`,view:A,type:`u32`,access:`read`},{name:`output`,view:M,type:`f32`,access:`read_write`}],body:`for(var side=0u;side<2u;side++){
  var length=0.0;
  for(var sample=0u;sample<${y}u;sample++){
    let flags=validity[validityOffset+sample];
    if((flags&12u)==0u&&(flags&(1u<<side))!=0u&&buildings[buildingsOffset+2u*sample+side]==index){length+=${_.sampleSpacing};}
  }
  output[outputOffset+2u*index+side]=length;
}`}));let V;if(_.streetSegment){let e=r(g,`${v}-invalid-facades`,`uint32`,1);g.add(a(g,{id:`${v}-facade-input-validity`,operation:v,invocationCount:1,bindings:[{name:`nonFiniteCount`,view:F,type:`u32`,access:`read`},{name:`badOwnerCount`,view:I,type:`u32`,access:`read`},{name:`output`,view:e,type:`u32`,access:`read_write`}],body:`output[outputOffset+index]=u32(nonFiniteCount[nonFiniteCountOffset]!=0u||badOwnerCount[badOwnerCountOffset]!=0u);`}));let t=3*b+E,n=o(g,`${v}-facade-events`,`float32`,b*t),i=o(g,`${v}-facade-lengths`,`float32x2`,b,C?.facadeLengths),c=o(g,`${v}-facade-frontage`,`float32x2`,x,C?.facadeFrontage);g.add(a(g,{id:`${v}-facade-intervals`,operation:v,invocationCount:b,workgroupSize:2,declarations:`${s}${f(b,S,L,`local`)}
${O(b,_.maximumDistance,S,L)}
const EVENT_STRIDE:u32=${t}u;
fn setEvent(row:u32,slot:u32,value:f32){facadeEvents[facadeEventsOffset+row*EVENT_STRIDE+slot]=value;}
fn getEvent(row:u32,slot:u32)->f32{return facadeEvents[facadeEventsOffset+row*EVENT_STRIDE+slot];}`,bindings:[{name:`segments`,view:_.segments,type:`f32`,access:`read`},{name:`street`,view:_.streetSegment,type:`f32`,access:`read`},{name:`invalidFacades`,view:e,type:`u32`,access:`read`},...z,{name:`output`,view:i,type:`f32`,access:`read_write`},{name:`facadeEvents`,view:n,type:`f32`,access:`read_write`}],body:`urbanFrameOrigin=vec2<f32>(street[streetOffset],street[streetOffset+1u]);
let streetVector=vec2<f32>(street[streetOffset+2u],street[streetOffset+3u])-urbanFrameOrigin;
let streetLength=length(streetVector);
let axis=streetVector/streetLength;
let normal=vec2<f32>(-axis.y,axis.x);
// Every coordinate below is relative to the street start.
let segment=readSegment(index);
let start=segment.xy;
let end=segment.zw;
let displacement=end-start;
let facadeLength=length(displacement);
let projectedStart=dot(start,axis);
let projectedDelta=dot(displacement,axis);
let sideStart=dot(start,normal);
let sideDelta=dot(displacement,normal);
// A wall seen edge-on from the street has no visible length.
let edgeOn=abs(projectedDelta)<=${S}+${D}*facadeLength;
let slack=${S}+${D}*max(streetLength,${u(_.maximumDistance)});
setEvent(index,0u,0.0);
setEvent(index,1u,1.0);
var size=2u;
if(!edgeOn){
  setEvent(index,size,clamp(-projectedStart/projectedDelta,0.0,1.0));size++;
  setEvent(index,size,clamp((streetLength-projectedStart)/projectedDelta,0.0,1.0));size++;
}
if(abs(sideDelta)>${S}){
  for(var boundary=0u;boundary<3u;boundary++){
    setEvent(index,size,clamp((f32(i32(boundary)-1)*${_.maximumDistance}-sideStart)/sideDelta,0.0,1.0));size++;
  }
}
for(var other=0u;other<${b}u;other++){
  let obstacle=readSegment(other);
  if(!edgeOn){
    setEvent(index,size,clamp((dot(obstacle.xy,axis)-projectedStart)/projectedDelta,0.0,1.0));size++;
    setEvent(index,size,clamp((dot(obstacle.zw,axis)-projectedStart)/projectedDelta,0.0,1.0));size++;
  }
  let otherDelta=obstacle.zw-obstacle.xy;
  let denominator=displacement.x*otherDelta.y-displacement.y*otherDelta.x;
  if(abs(denominator)>${S}){
    let difference=obstacle.xy-start;
    let crossing=(difference.x*otherDelta.y-difference.y*otherDelta.x)/denominator;
    setEvent(index,size,clamp(crossing,0.0,1.0));size++;
  }
}
for(var event=1u;event<size;event++){
  let value=getEvent(index,event);
  var insertion=event;
  loop{
    if(insertion==0u||getEvent(index,insertion-1u)<=value){break;}
    setEvent(index,insertion,getEvent(index,insertion-1u));
    insertion--;
  }
  setEvent(index,insertion,value);
}
var total=vec2<f32>(0.0);
for(var event=1u;event<size;event++){
  let middle=0.5*(getEvent(index,event)+getEvent(index,event-1u));
  let longitudinal=projectedStart+middle*projectedDelta;
  let lateral=sideStart+middle*sideDelta;
  if(edgeOn||longitudinal<0.0||longitudinal>streetLength||abs(lateral)<=${S}||abs(lateral)>${_.maximumDistance}){continue;}
  // The sightline leaves the street axis at the foot of the perpendicular through the interval
  // midpoint, so it reaches this wall at abs(lateral). The lowest row within a slack of the
  // nearest hit owns the stretch; the slack scales with the corridor, and no two distances are
  // compared for equality.
  if(isFacadeIntervalVisible(longitudinal*axis,normal*sign(lateral),abs(lateral),slack,index)){
    let side=u32(lateral<0.0);
    total[side]+=(getEvent(index,event)-getEvent(index,event-1u))*facadeLength;
  }
}
let valid=isFiniteValue(streetLength)&&streetLength>${S}&&invalidFacades[invalidFacadesOffset]==0u;
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
output[outputOffset+2u*index]=select(missing,total.x,valid);
output[outputOffset+2u*index+1u]=select(missing,total.y,valid);`})),g.add(a(g,{id:`${v}-facade-summary`,operation:v,invocationCount:x,bindings:[{name:`owners`,view:_.segmentBuildingIds,type:`u32`,access:`read`},{name:`lengths`,view:i,type:`f32`,access:`read`},{name:`badOwnerCount`,view:I,type:`u32`,access:`read`},{name:`output`,view:c,type:`f32`,access:`read_write`}],body:`var total=vec2<f32>(0.0);
for(var segment=0u;segment<${b}u;segment++){
  if(owners[ownersOffset+segment]==index){total+=vec2<f32>(lengths[lengthsOffset+2u*segment],lengths[lengthsOffset+2u*segment+1u]);}
}
let valid=badOwnerCount[badOwnerCountOffset]==0u;
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
output[outputOffset+2u*index]=select(missing,total.x,valid);
output[outputOffset+2u*index+1u]=select(missing,total.y,valid);`})),V={lengths:i,frontage:c}}return{outputs:{profiles:w,buildings:k,validity:A,canyon:j,frontage:M},facades:V,provenance:{positions:_.positions,normals:_.normals,segments:_.segments,segmentBuildingIds:_.segmentBuildingIds,maximumDistance:_.maximumDistance,sampleSpacing:_.sampleSpacing,tolerance:S,obstacleIndex:L?`bvh`:`brute-force`}}}var A=40,j=g({parameters:w,caption:`Street cross-sections: distance to the facade on each side, colored by height-to-width.`,createInputs:({world:e})=>{let t=C(e,24),n=x(t,A);return{layout:t,samples:n,normals:Float32Array.from({length:80},(e,t)=>t%2),index:v(n),focus:{row:-1}}},build(e,t,n){let r=S(t.layout,1,n.streetWidth),i=e.upload(`samples`,`float32x2`,t.samples),a=e.upload(`normals`,`float32x2`,t.normals),o=e.upload(`walls`,`float32x4`,r.segments),s=e.upload(`wall-owners`,`uint32`,r.segmentBuildingIds),c=e.upload(`heights`,`float32`,t.layout.heights),l=k(e.graph,{positions:i.view,normals:a.view,segments:o.view,segmentBuildingIds:s.view,buildingHeights:c.view,maximumDistance:n.maximumDistance,sampleSpacing:t.samples[2]-t.samples[0],tolerance:5e-4}),u=e.allocate(`profile-rays`,`float32x4`,80),d=e.allocate(`canyon-ratios`,`float32`,A);b(e,{id:`profile-publish-pass`,invocationCount:A,bindings:[{name:`positions`,buffer:i,access:`read`},{name:`normals`,buffer:a,access:`read`},{name:`profiles`,buffer:y(l.outputs.profiles),access:`read`},{name:`canyon`,buffer:y(l.outputs.canyon),access:`read`},{name:`validity`,buffer:y(l.outputs.validity),access:`read`},{name:`rays`,buffer:u,access:`read_write`},{name:`ratios`,buffer:d,access:`read_write`}],body:`
  let origin = positions[positionsOffset + index];
  let normal = normals[normalsOffset + index];
  let profile = profiles[profilesOffset + index];
  let isFinitePair = validity[validityOffset + index] == 3u;
  rays[raysOffset + 2u * index] = select(vec4f(-9.0), vec4f(origin, origin + normal * profile.x), isFinitePair);
  rays[raysOffset + 2u * index + 1u] = select(vec4f(-9.0), vec4f(origin, origin - normal * profile.y), isFinitePair);
  ratios[ratiosOffset + index] = select(1.0e30, canyon[canyonOffset + index].z, isFinitePair);`});let f=e.allocate(`wall-segments`,`float32x4`,r.segments.length/4);return{outputs:{positions:i,rays:u,ratios:d,wallSegments:f},update:e=>{let n=S(t.layout,1,e.streetWidth);o.write(n.segments),f.write(n.segments)}}},rebuildOn:[`maximumDistance`],interaction:{kind:`probe`,hint:`hover along the street`,rest:({inputs:e,toUnit:t})=>t([e.samples[40],e.samples[41]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=_(t.index,e.x,t.samples[1],t.focus.row);if(t.focus.row=a,a<0)return{};let o=i(n.rays),s=i(n.ratios),c=[{shape:`ring`,at:[t.samples[a*2],t.samples[a*2+1]],radius:.03},{shape:`line`,from:[t.samples[a*2],t.samples[a*2+1]-r.maximumDistance],to:[t.samples[a*2],t.samples[a*2+1]+r.maximumDistance],dashed:!0}],l=`sample ${a} · no facade in reach`;if(o&&s&&o[a*8]>-8){let e=Math.hypot(o[a*8+2]-o[a*8],o[a*8+3]-o[a*8+1]),t=Math.hypot(o[a*8+6]-o[a*8+4],o[a*8+7]-o[a*8+5]);for(let e of[0,1]){let t=a*8+e*4;c.push({shape:`line`,from:[o[t],o[t+1]],to:[o[t+2],o[t+3]]},{shape:`dot`,at:[o[t+2],o[t+3]]})}l=`left ${e.toFixed(2)} · right ${t.toFixed(2)} · H/W ${s[a]>1e29?`-`:s[a].toFixed(1)}`}return{focus:a,glyphs:c,readout:l}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.wallSegments,radius:3},{layer:`lines`,segments:e.rays,color:[.38,.68,1,.3],radius:1},{layer:`dots`,positions:e.positions,values:e.ratios,radius:6.5,range:[0,2]}]});export{j as default};