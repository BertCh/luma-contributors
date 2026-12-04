import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{r,t as i}from"./urban-landscape-recipe-validation-CPDAYeMt.js";import{t as a}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{D as s,N as c,O as l,_ as u,j as d,v as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{u as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{u as h}from"./recipe-utils-DY_eMIKQ.js";import{a as g,i as _,n as v,o as y,s as b,t as x}from"./visibility-graph-point-grid-Dw0UQGKM.js";import{t as S}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as C}from"./gpu-scan-DYqXBYCv.js";import{t as w}from"./gpu-sort-DJW-ayr2.js";import{r as T}from"./scan-total-B7xJNn_n.js";import{t as E}from"./load-balanced-for-each-CnGbwNEl.js";import{a as D,p as O}from"./wgsl-common-BKrfDSni.js";import{t as k}from"./binary-search-wgsl-KqEjkes6.js";import{n as A}from"./point-neighbor-grid-index-VRPoS6gn.js";import{n as j,r as M,t as N}from"./gpu-polygon-triangulation-B52DfEnC.js";import{t as P}from"./prepared-recipe-BY5SIX0j.js";import{a as F,t as I}from"./gpu-polygon-overlay-Dh4wPg8j.js";import{n as L}from"./define-run-CmSjKmXo.js";import{M as R,N as z,o as B}from"./pointer-overlay-BrluZLp7.js";import{n as V}from"./kernel-C81WZCjN.js";import{n as H}from"./polygons-DwtRk1Iz.js";import{r as U,t as W}from"./urban-D7A1ccno.js";import{hp as G}from"./entry-preview-BpX85BBF.js";var K=16777216;function q(e,n){let{id:r,buildingCount:i,sampleCapacity:s}=n,c=n.segments.length,l=t(e,`${r}-segment-counts`,`uint32`,c),u=t(e,`${r}-segment-offsets`,`uint32`,c+1),d=t(e,`${r}-invalid-segments`,`uint32`,c),f=t(e,`${r}-invalid-count`,`uint32`,1),p=t(e,`${r}-sample-total`,`uint32`,1),m=t(e,`${r}-sample-data`,`uint32`,s*3),h=e.createDataView(m.buffer,{format:`float32x2`,length:s}),g=e.createDataView(m.buffer,{format:`uint32`,byteOffset:s*8,length:s}),_=t(e,`${r}-sample-rows`,`uint32`,s);e.add(a(e,{id:`${r}-count-segments`,operation:r,invocationCount:c,declarations:O,bindings:[{name:`segments`,view:n.segments,type:`f32`,access:`read`},{name:`owners`,view:n.segmentBuildingIds,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`counts`,view:l,type:`u32`,access:`read_write`},{name:`invalid`,view:d,type:`u32`,access:`read_write`}],body:`let base=segmentsOffset+4u*index;
let start=vec2<f32>(segments[base],segments[base+1u]);
let end=vec2<f32>(segments[base+2u],segments[base+3u]);
let span=distance(start,end);
let spacing=parameters[parametersOffset];
let required=ceil(span/spacing);
let valid=isFiniteValue(spacing)&&spacing>0.0&&isFiniteValue(start.x)&&isFiniteValue(start.y)&&isFiniteValue(end.x)&&isFiniteValue(end.y)&&span>0.0&&isFiniteValue(required)&&required<=${K}.0&&owners[ownersOffset+index]<${i}u;
counts[countsOffset+index]=select(0u,u32(clamp(required,0.0,${K}.0)),valid);
invalid[invalidOffset+index]=u32(!valid);`})),e.add(T(e,{id:`${r}-sample-scan`,operation:r,counts:l,offsets:u,rowCount:c,total:p})),e.add(new o({id:`${r}-invalid-total`,input:d,output:f,operation:`sum`}).getCommandNodes(e)),e.add(a(e,{id:`${r}-sample-status`,operation:r,invocationCount:1,bindings:[{name:`total`,view:p,type:`u32`,access:`read`},{name:`invalid`,view:f,type:`u32`,access:`read`},{name:`status`,view:n.samplingStatus,type:`u32`,access:`read_write`},{name:`offsets`,view:u,type:`u32`,access:`read_write`}],body:`let required=total[totalOffset];
offsets[offsetsOffset+${c}u]=required;
status[statusOffset]=min(required,${s}u);
status[statusOffset+1u]=required;
status[statusOffset+2u]=u32(required>${s}u);
status[statusOffset+3u]=invalid[invalidOffset];`})),e.add(a(e,{id:`${r}-clear-samples`,operation:r,invocationCount:s,bindings:[{name:`samples`,view:m,type:`u32`,access:`read_write`},{name:`rows`,view:_,type:`u32`,access:`read_write`}],body:`samples[samplesOffset+2u*index]=0x7fc00000u;
samples[samplesOffset+2u*index+1u]=0x7fc00000u;
samples[samplesOffset+${s*2}u+index]=0xffffffffu;
rows[rowsOffset+index]=index;`})),e.add(E(e,{id:`${r}-write-samples`,operation:r,offsets:u,itemCapacity:s,bindings:[{name:`segments`,view:n.segments,type:`f32`,access:`read`},{name:`buildingIds`,view:n.segmentBuildingIds,type:`u32`,access:`read`},{name:`counts`,view:l,type:`u32`,access:`read`},{name:`samples`,view:m,type:`u32`,access:`read_write`}],declarations:`fn visitLoadBalancedItem(row:u32,item:u32,lane:u32){
let base=segmentsOffset+4u*row;
let start=vec2<f32>(segments[base],segments[base+1u]);
let end=vec2<f32>(segments[base+2u],segments[base+3u]);
let part=item-loadBalancedOffsets[loadBalancedOffsetsOffset+row];
let position=mix(start,end,f32(part)/f32(counts[countsOffset+row]));
samples[samplesOffset+2u*item]=bitcast<u32>(position.x);samples[samplesOffset+2u*item+1u]=bitcast<u32>(position.y);
samples[samplesOffset+${s*2}u+item]=buildingIds[buildingIdsOffset+row];
}`}));let v=t(e,`${r}-building-counts`,`uint32`,i),y=t(e,`${r}-building-offsets`,`uint32`,i+1),b=t(e,`${r}-building-samples`,`uint32`,s),x=t(e,`${r}-sorted-owners`,`uint32`,s);e.add(new S({id:`${r}-count-buildings`,keys:g,output:v}).getCommandNodes(e)),e.add(new C({id:`${r}-building-scan`,input:v,output:y}).getCommandNodes(e)),e.add(new w({id:`${r}-building-sort`,keys:g,values:_,outputKeys:x,outputValues:b}).getCommandNodes(e));let D=t(e,`${r}-building-index`,`uint32`,4+i+1+s);return e.add(a(e,{id:`${r}-pack-buildings`,operation:r,invocationCount:Math.max(4,i+1,s),bindings:[{name:`counts`,view:v,type:`u32`,access:`read`},{name:`offsets`,view:y,type:`u32`,access:`read`},{name:`rows`,view:b,type:`u32`,access:`read`},{name:`output`,view:D,type:`u32`,access:`read_write`},{name:`status`,view:n.samplingStatus,type:`u32`,access:`read`}],body:`if(index<4u){output[outputOffset+index]=status[statusOffset+index];}
if(index<${i}u){output[outputOffset+4u+index]=offsets[offsetsOffset+index];}
if(index==${i}u){output[outputOffset+4u+index]=offsets[offsetsOffset+${i-1}u]+counts[countsOffset+${i-1}u];}
if(index<${s}u){output[outputOffset+${i+5}u+index]=rows[rowsOffset+index];}`})),{samples:h,sampleData:m,owners:g,buildingIndex:D}}var J=1024;function Y(e){let t=Math.min(J,Math.max(1,Math.ceil(Math.sqrt(e)))),n=t*t;return{dimension:t,cellCount:n,rowsPerBin:Math.ceil(e/t),byteLength:(5*e+n+1)*4}}function X(e,n){let{id:r,positions:i,count:o}=n,s=i.length,{dimension:c,cellCount:l,rowsPerBin:u,byteLength:d}=Y(s),f=t(e,`${r}-packed`,`uint32`,d/4),p=t(e,`${r}-keys`,`uint32`,s),m=t(e,`${r}-rows`,`uint32`,s);for(let n of[0,1]){let c=t(e,`${r}-sorted-keys-${n}`,`uint32`,s),l=t(e,`${r}-sorted-rows-${n}`,`uint32`,s);e.add(a(e,{id:`${r}-prepare-${n}`,operation:`BuildingTessellationIndex`,invocationCount:s,declarations:D+O,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`count`,view:o,type:`u32`,access:`read`},{name:`keys`,view:p,type:`u32`,access:`read_write`},{name:`rows`,view:m,type:`u32`,access:`read_write`}],body:`let point=vec2<f32>(positions[positionsOffset+2u*index],positions[positionsOffset+2u*index+1u]);
let valid=index<count[countOffset]&&isFiniteValue(point.x)&&isFiniteValue(point.y);
keys[keysOffset+index]=select(0xffffffffu,getOrderedKey(point[${n}u]),valid);
rows[rowsOffset+index]=index;`})),e.add(new w({id:`${r}-sort-${n}`,keys:p,values:m,outputKeys:c,outputValues:l}).getCommandNodes(e)),e.add(a(e,{id:`${r}-pack-${n}`,operation:`BuildingTessellationIndex`,invocationCount:s,bindings:[{name:`keys`,view:c,type:`u32`,access:`read`},{name:`rows`,view:l,type:`u32`,access:`read`},{name:`pointIndex`,view:f,type:`u32`,access:`read_write`}],body:`pointIndex[pointIndexOffset+${2*n*s}u+index]=keys[keysOffset+index];
pointIndex[pointIndexOffset+${(2*n+1)*s}u+index]=rows[rowsOffset+index];`}))}let h=t(e,`${r}-bins`,`uint32x2`,s);e.add(a(e,{id:`${r}-ranks`,operation:`BuildingTessellationIndex`,invocationCount:s,bindings:[{name:`pointIndex`,view:f,type:`u32`,access:`read`},{name:`bins`,view:h,type:`u32`,access:`read_write`}],body:`let horizontalRow=pointIndex[pointIndexOffset+${s}u+index];
let verticalRow=pointIndex[pointIndexOffset+${3*s}u+index];
bins[binsOffset+2u*horizontalRow]=index/${u}u;
bins[binsOffset+2u*verticalRow+1u]=index/${u}u;`})),e.add(a(e,{id:`${r}-cells`,operation:`BuildingTessellationIndex`,invocationCount:s,bindings:[{name:`bins`,view:h,type:`u32`,access:`read`},{name:`count`,view:o,type:`u32`,access:`read`},{name:`keys`,view:p,type:`u32`,access:`read_write`},{name:`rows`,view:m,type:`u32`,access:`read_write`}],body:`keys[keysOffset+index]=select(${l}u,bins[binsOffset+2u*index]+${c}u*bins[binsOffset+2u*index+1u],index<count[countOffset]);
rows[rowsOffset+index]=index;`}));let g=A(e,{id:`${r}-grid`,rowCount:s,cellKeys:p,sourceRows:m,cellCount:l});return e.add(g.nodes),e.add(a(e,{id:`${r}-pack-grid`,operation:`BuildingTessellationIndex`,invocationCount:Math.max(s,l+1),bindings:[{name:`offsets`,view:g.cellOffsets,type:`u32`,access:`read`},{name:`rows`,view:g.sortedRows,type:`u32`,access:`read`},{name:`pointIndex`,view:f,type:`u32`,access:`read_write`}],body:`if(index<${l+1}u){pointIndex[pointIndexOffset+${4*s}u+index]=offsets[offsetsOffset+index];}
if(index<${s}u){pointIndex[pointIndexOffset+${4*s+l+1}u+index]=rows[rowsOffset+index];}`})),{data:f,rowCount:s,dimension:c,rowsPerBin:u}}function Z(e){let{rowCount:t}=e;return D+k(`pointIndex`)+`
fn getCandidateRanges(center:vec2<f32>,radius:f32)->vec4<u32>{
 let lower=center-vec2<f32>(radius);let upper=center+vec2<f32>(radius);
 // Infinite endpoints are valid ordered search bounds; NaNs are excluded by the caller.
 let horizontalFirst=lowerBoundPointIndex(0u,${t}u,select(getOrderedKey(lower.x),0x7fffffffu,lower.x==0.0));
 let horizontalEnd=upperBoundPointIndex(0u,${t}u,select(getOrderedKey(upper.x),0x80000000u,upper.x==0.0));
 let verticalFirst=lowerBoundPointIndex(${2*t}u,${3*t}u,select(getOrderedKey(lower.y),0x7fffffffu,lower.y==0.0));
 let verticalEnd=upperBoundPointIndex(${2*t}u,${3*t}u,select(getOrderedKey(upper.y),0x80000000u,upper.y==0.0));
 return vec4<u32>(horizontalFirst,horizontalEnd,verticalFirst-${2*t}u,verticalEnd-${2*t}u);
}
fn getCandidateInterval(center:vec2<f32>,radius:f32)->vec3<u32>{
 let ranges=getCandidateRanges(center,radius);
 if(ranges.w-ranges.z<ranges.y-ranges.x){return vec3<u32>(ranges.z+${2*t}u,ranges.w+${2*t}u,${t}u);}
 return vec3<u32>(ranges.x,ranges.y,${t}u);
}
`}function Q(e,t,n){let{dimension:r,rowsPerBin:i,rowCount:a}=e,o=4*a,s=o+r*r+1;return`let ranges=getCandidateRanges(center,searchRadius);
 if(ranges.x==ranges.y||ranges.z==ranges.w){return vec2<u32>(0u);}
 let lower=vec2<u32>(ranges.x,ranges.z)/${i}u;
 let upper=(vec2<u32>(ranges.y,ranges.w)-vec2<u32>(1u))/${i}u;
 for(var gridRow=lower.y;gridRow<=upper.y;gridRow++){
  for(var gridColumn=lower.x;gridColumn<=upper.x;gridColumn++){
   let cell=gridRow*${r}u+gridColumn;
   let first=pointIndex[pointIndexOffset+${o}u+cell];
   let end=pointIndex[pointIndexOffset+${o+1}u+cell];
   for(var slot=first;slot<end;slot++){
    ${n}
    let candidate=pointIndex[pointIndexOffset+${s}u+slot];
    ${t}
   }
  }
 }`}function ee(e,n){let{id:r,positions:i,triangleCapacity:o}=n,s=t(e,`${r}-feature-offsets`,`uint32`,2),c=t(e,`${r}-polygon-offsets`,`uint32`,2),l=n.ringOffsets??t(e,`${r}-ring-offsets`,`uint32`,2),u=t(e,`${r}-indices`,`uint32`,3*o),d=t(e,`${r}-valid`,`uint32`,1),f=t(e,`${r}-triangles`,`float32x2`,1+3*o);return e.add(a(e,{id:`${r}-layout`,operation:`BuildingTessellationEnclosure`,invocationCount:1,bindings:[{name:`features`,view:s,type:`u32`,access:`read_write`},{name:`polygons`,view:c,type:`u32`,access:`read_write`},...n.ringOffsets?[]:[{name:`rings`,view:l,type:`u32`,access:`read_write`}]],body:`features[featuresOffset]=0u;features[featuresOffset+1u]=1u;
polygons[polygonsOffset]=0u;polygons[polygonsOffset+1u]=${l.length-1}u;
${n.ringOffsets?``:`rings[ringsOffset]=0u;rings[ringsOffset+1u]=${i.length}u;`}`})),e.add(new N({id:`${r}-triangulation`,positions:i,featureOffsets:s,polygonOffsets:c,ringOffsets:l,output:{indices:u,valid:d},useZOrderHash:!1,largePolygonMethod:`none`}).getCommandNodes(e)),e.add(a(e,{id:`${r}-pack`,operation:`BuildingTessellationEnclosure`,invocationCount:o,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`indices`,view:u,type:`u32`,access:`read`},{name:`validity`,view:d,type:`u32`,access:`read`},{name:`triangles`,view:f,type:`f32`,access:`read_write`}],body:`if(index==0u){triangles[trianglesOffset]=f32(validity[validityOffset]);triangles[trianglesOffset+1u]=0.0;}
for(var vertex=0u;vertex<3u;vertex++){
 let source=indices[indicesOffset+3u*index+vertex];
 let destination=trianglesOffset+2u*(1u+3u*index+vertex);
 triangles[destination]=positions[positionsOffset+2u*source];triangles[destination+1u]=positions[positionsOffset+2u*source+1u];
}`})),f}function te(e,t){let{buildingCount:n,maximumSamplesPerBuilding:r,candidateCapacity:i,cellVertexCapacity:o}=t,s=t.simpleEnclosure?3:t.enclosure.length,c=r*t.enclosurePieceCount,l=s+i,u=t.sampleData.length/3;return a(e,{id:t.id,operation:`GPUBuildingTessellation`,variant:`local-sample-cell-union`,invocationCount:n,workgroupSize:4,bindings:[{name:`samples`,view:t.sampleData,type:`u32`,access:`read`},{name:`buildingIndex`,view:t.buildingIndex,type:`u32`,access:`read`},{name:`pointIndex`,view:t.pointIndex.data,type:`u32`,access:`read`},{name:`enclosure`,view:t.enclosure,type:`f32`,access:`read`},{name:`positions`,view:t.positions,type:`f32`,access:`read_write`},{name:`cells`,view:t.cells,type:`u32`,access:`read_write`},{name:`buildingStatus`,view:t.buildingStatus,type:`u32`,access:`read_write`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`}],declarations:O+Z(t.pointIndex)+`
var<private> candidateRows:array<u32,${i}>;
fn readSample(row:u32)->vec2<f32>{return vec2<f32>(bitcast<f32>(samples[samplesOffset+2u*row]),bitcast<f32>(samples[samplesOffset+2u*row+1u]));}
fn readOwner(row:u32)->u32{return samples[samplesOffset+${2*u}u+row];}
fn readOwnSample(slot:u32)->u32{return buildingIndex[buildingIndexOffset+${n+5}u+slot];}
fn readEnclosure(row:u32)->vec2<f32>{return vec2<f32>(enclosure[enclosureOffset+2u*row],enclosure[enclosureOffset+2u*row+1u]);}
fn crossVectors(first:vec2<f32>,second:vec2<f32>)->f32{return first.x*second.y-first.y*second.x;}
// No constant-trip-count fill of candidateRows: all stores use a data-dependent append index.
fn gatherGridCandidates(center:vec2<f32>,searchRadius:f32)->vec2<u32>{
 var count=0u;var visited=0u;
 ${Q(t.pointIndex,`
  visited++;
  let displacement=readSample(candidate)-center;
  if(any(abs(displacement)>vec2<f32>(searchRadius))){continue;}
  let candidateDistance=length(displacement);
  if(!isFiniteValue(candidateDistance)){return vec2<u32>(count,2u);}
  if(candidateDistance<=searchRadius){
   if(count>=${i}u){return vec2<u32>(count,1u);}
   candidateRows[count]=candidate;count++;
  }`,`if(visited>=${t.maximumGridVisits}u){return vec2<u32>(count,1u);}`)}
 return vec2<u32>(count,0u);
}
fn gatherCandidates(center:vec2<f32>,searchRadius:f32)->vec2<u32>{
 let gridResult=gatherGridCandidates(center,searchRadius);
 if(gridResult.y!=1u){return gridResult;}
 // Retry a dense/coarse grid query independently; neither interval depends on global extent.
 var count=0u;var visited=0u;
 let interval=getCandidateInterval(center,searchRadius);
 for(var slot=interval.x;slot<interval.y;slot++){
  if(visited>=${t.maximumGridVisits}u){return vec2<u32>(count,1u);}
  visited++;
  let candidate=pointIndex[pointIndexOffset+interval.z+slot];
  let displacement=readSample(candidate)-center;
  if(any(abs(displacement)>vec2<f32>(searchRadius))){continue;}
  let candidateDistance=length(displacement);
  if(!isFiniteValue(candidateDistance)){return vec2<u32>(count,2u);}
  if(candidateDistance<=searchRadius){
   if(count>=${i}u){return vec2<u32>(count,1u);}
   candidateRows[count]=candidate;count++;
  }
 }
 return vec2<u32>(count,0u);
}
`,body:`let first=buildingIndex[buildingIndexOffset+4u+index];
let end=buildingIndex[buildingIndexOffset+5u+index];
let ownCount=end-first;
let rowBase=buildingStatusOffset+4u*index;
buildingStatus[rowBase]=0u;buildingStatus[rowBase+1u]=0u;buildingStatus[rowBase+2u]=0u;buildingStatus[rowBase+3u]=0u;
for(var part=0u;part<${c}u;part++){
 let record=cellsOffset+4u*(index*${c}u+part);
 cells[record]=0u;cells[record+1u]=select(0u,0xffffffffu,part<ownCount*${t.enclosurePieceCount}u);cells[record+2u]=index;cells[record+3u]=0xffffffffu;
 if(part<ownCount*${t.enclosurePieceCount}u){cells[record+3u]=readOwnSample(first+part/${t.enclosurePieceCount}u);}
}
if(buildingIndex[buildingIndexOffset+3u]!=0u){buildingStatus[rowBase+3u]=1u;return;}
if(buildingIndex[buildingIndexOffset+2u]!=0u||ownCount>${r}u){buildingStatus[rowBase+2u]=1u;return;}
if(ownCount==0u){buildingStatus[rowBase+3u]=1u;return;}
let radius=parameters[parametersOffset+1u];let tolerance=parameters[parametersOffset+2u];
if(!isFiniteValue(radius)||radius<=0.0||!isFiniteValue(tolerance)||tolerance<=0.0){buildingStatus[rowBase+3u]=1u;return;}
var lower=vec2<f32>(3.402823e38);var upper=vec2<f32>(-3.402823e38);
for(var part=0u;part<ownCount;part++){let point=readSample(readOwnSample(first+part));lower=min(lower,point);upper=max(upper,point);}
let center=0.5*lower+0.5*upper;
// Slack covers float32 cell assignment, the radius predicate and the twice-radius certificate.
let slack=max(4.0*tolerance,1.0e-5*(max(abs(center.x),abs(center.y))+radius));
let searchRadius=radius+slack;
if(!isFiniteValue(searchRadius)||!isFiniteValue(center.x)||!isFiniteValue(center.y)){buildingStatus[rowBase+3u]=1u;return;}
for(var part=0u;part<ownCount;part++){
 let ownDistance=distance(readSample(readOwnSample(first+part)),center)+slack;
 if(!isFiniteValue(ownDistance)){buildingStatus[rowBase+3u]=1u;return;}
 if(ownDistance>=radius){buildingStatus[rowBase+2u]=1u;return;}
}
${t.simpleEnclosure?`if(enclosure[enclosureOffset]!=1.0){buildingStatus[rowBase+3u]=1u;return;}`:`// Convexity is certified against every edge, not only consecutive turns (a star ring can
// turn consistently). This is bounded by the named enclosure capacity, never by building count.
var enclosureValid=true;var enclosureArea=0.0;let enclosureAnchor=readEnclosure(0u)-center;
for(var vertex=0u;vertex<${s}u;vertex++){
 let point=readEnclosure(vertex)-center;let next=readEnclosure((vertex+1u)%${s}u)-center;
 enclosureValid=enclosureValid&&isFiniteValue(point.x)&&isFiniteValue(point.y);
 enclosureArea+=crossVectors(point-enclosureAnchor,next-enclosureAnchor);
 for(var otherVertex=0u;otherVertex<${s}u;otherVertex++){
  let other=readEnclosure(otherVertex)-center;let side=crossVectors(next-point,other-point);
  enclosureValid=enclosureValid&&isFiniteValue(side)&&side>=0.0;
  if(otherVertex!=vertex&&all(other==point)){enclosureValid=false;}
 }
}
if(!enclosureValid||!isFiniteValue(enclosureArea)||enclosureArea<=0.0){buildingStatus[rowBase+3u]=1u;return;}
`}
let gathered=gatherCandidates(center,searchRadius);
if(gathered.y!=0u){buildingStatus[rowBase+select(2u,3u,gathered.y==2u)]=1u;return;}
let exhaustive=gathered.x==buildingIndex[buildingIndexOffset];
var polygon:array<vec2<f32>,${l}>;
var scratch:array<vec2<f32>,${l}>;
var candidateOverflow=false;var overflow=false;var invalid=false;
// A building is one feature represented by the union of its own sample cells. Clipping against
// its other own sites partitions this union without changing its area or exterior boundary.
for(var part=0u;part<ownCount;part++){
 let sampleRow=readOwnSample(first+part);let site=readSample(sampleRow)-center;
 for(var enclosurePart=0u;enclosurePart<${t.enclosurePieceCount}u;enclosurePart++){
 let piece=part*${t.enclosurePieceCount}u+enclosurePart;
 var size=${s}u;
 for(var vertex=0u;vertex<${s}u;vertex++){
  polygon[vertex]=readEnclosure(${t.simpleEnclosure?`1u+3u*enclosurePart+vertex`:`vertex`})-center;
 }
 ${t.simpleEnclosure?`let triangleArea=crossVectors(polygon[1u]-polygon[0u],polygon[2u]-polygon[0u]);
 let firstVertex=readEnclosure(1u+3u*enclosurePart);
 let secondVertex=readEnclosure(2u+3u*enclosurePart);
 let thirdVertex=readEnclosure(3u+3u*enclosurePart);
 let padding=all(firstVertex==secondVertex)&&all(secondVertex==thirdVertex);
 // Padding is exactly repeated source vertices. A real triangle lost to translation/underflow
 // must invalidate the building instead of silently dropping area.
 if(padding){size=0u;}
 else if(!isFiniteValue(triangleArea)||triangleArea<=0.0){invalid=true;}`:``}
 for(var candidateIndex=0u;candidateIndex<gathered.x;candidateIndex++){
  if(size==0u||invalid){break;}
  let other=candidateRows[candidateIndex];if(other==sampleRow){continue;}
  let displacement=(readSample(other)-center)-site;let squared=dot(displacement,displacement);
  if(!isFiniteValue(squared)){invalid=true;break;}
  if(squared==0.0){
   if(readOwner(other)!=index){invalid=true;}
   else if(other<sampleRow){size=0u;}
   continue;
  }
  let threshold=0.5*squared;var outputSize=0u;
  for(var vertex=0u;vertex<size;vertex++){
   let start=polygon[vertex];let finish=polygon[(vertex+1u)%size];
   let startProducts=(start-site)*displacement;let endProducts=(finish-site)*displacement;
   let startSide=startProducts.x+startProducts.y-threshold;let endSide=endProducts.x+endProducts.y-threshold;
   if(!isFiniteValue(startProducts.x)||!isFiniteValue(startProducts.y)||!isFiniteValue(endProducts.x)||!isFiniteValue(endProducts.y)){invalid=true;break;}
   let inside=startSide<=0.0;let nextInside=endSide<=0.0;
   if(!isFiniteValue(startSide)||!isFiniteValue(endSide)){invalid=true;break;}
   if(inside){if(outputSize<${l}u){scratch[outputSize]=start;}outputSize++;}
   if(inside!=nextInside){
    // Normalize before subtracting: finite opposite sides can have an infinite difference.
    let sideScale=max(abs(startSide),abs(endSide));
    let scaledStart=startSide/sideScale;let scaledEnd=endSide/sideScale;
    let denominator=scaledStart-scaledEnd;let fraction=scaledStart/denominator;
    if(!isFiniteValue(sideScale)||sideScale==0.0||!isFiniteValue(denominator)||denominator==0.0||!isFiniteValue(fraction)||fraction<0.0||fraction>1.0){invalid=true;break;}
    let intersection=(1.0-fraction)*start+fraction*finish;
    invalid=invalid||!isFiniteValue(intersection.x)||!isFiniteValue(intersection.y);
    if(outputSize<${l}u){scratch[outputSize]=intersection;}outputSize++;
   }
  }
  if(outputSize>${l}u){invalid=true;break;}
  size=outputSize;for(var vertex=0u;vertex<size;vertex++){polygon[vertex]=scratch[vertex];}
 }
 if(size<3u){size=0u;}
 if(size>0u&&!invalid&&!exhaustive){
  var greatest=0.0;
  for(var vertex=0u;vertex<size;vertex++){greatest=max(greatest,distance(polygon[vertex],site));}
  // If an excluded site q could cut a point x, |q-site| <= 2|x-site|. Every excluded
  // site is beyond radius from center; this triangle bound therefore certifies completeness.
  let certificate=length(site)+2.0*greatest+slack;
  if(!isFiniteValue(greatest)||!isFiniteValue(certificate)){invalid=true;}
  else if(certificate>=radius){candidateOverflow=true;}
 }
 let record=cellsOffset+4u*(index*${c}u+piece);
 cells[record+1u]=select(size,0xffffffffu,invalid);
 if(!invalid&&size>${o}u){overflow=true;}
 if(!invalid&&size<=${o}u){
  cells[record]=size;
  for(var vertex=0u;vertex<size;vertex++){
   let destination=positionsOffset+2u*((index*${c}u+piece)*${o}u+vertex);
   let point=polygon[vertex]+center;invalid=invalid||!isFiniteValue(point.x)||!isFiniteValue(point.y);positions[destination]=point.x;positions[destination+1u]=point.y;
  }
 }
}
}
let valid=!candidateOverflow&&!overflow&&!invalid;
buildingStatus[rowBase]=u32(valid);buildingStatus[rowBase+1u]=u32(overflow&&!candidateOverflow&&!invalid);buildingStatus[rowBase+2u]=u32(candidateOverflow);buildingStatus[rowBase+3u]=u32(invalid);
if(!valid){for(var part=0u;part<${c}u;part++){
 let record=cellsOffset+4u*(index*${c}u+part);cells[record]=0u;
 if(part<ownCount*${t.enclosurePieceCount}u&&(candidateOverflow||invalid)){cells[record+1u]=0xffffffffu;}
}}`})}var ne=1e6,re=16777216,ie=8192,ae=2147483647;function oe(i,g){g=n(g,[`id`,`mode`,`segments`,`segmentBuildingIds`,`buildingCount`,`enclosure`,`enclosureMode`,`enclosureRingOffsets`,`spatialContext`,`sampleSpacing`,`sampleCapacity`,`parameters`,`candidateRadius`,`maximumSamplesPerBuilding`,`candidateCapacity`,`cellVertexCapacity`,`maximumGridVisits`,`vertexTolerance`,`output`]);let _=g.id??`building-tessellation`;g={...g,output:r(_,{output:g.output},[`positions`,`cells`,`buildingStatus`,`samplingStatus`,`status`])};let v=g.maximumSamplesPerBuilding??8,x=g.candidateCapacity??128,S=g.cellVertexCapacity??12,C=g.maximumGridVisits??2048,w=p(_,g.spatialContext);u(_,`buildingCount`,g.buildingCount,1,ne),u(_,`sampleCapacity`,g.sampleCapacity,1,re),u(_,`maximumSamplesPerBuilding`,v,1,32),u(_,`candidateCapacity`,x,1,256),u(_,`cellVertexCapacity`,S,3,128),u(_,`maximumGridVisits`,C,1,ie),u(_,`enclosure.length`,g.enclosure.length,3,32),e(_,g.enclosureMode===void 0||g.enclosureMode===`convex`||g.enclosureMode===`simple`,`enclosureMode must be 'convex' or 'simple'`),e(_,!g.enclosureRingOffsets||g.enclosureMode===`simple`,`enclosureRingOffsets requires enclosureMode 'simple'`),g.enclosureRingOffsets&&(d(g.enclosureRingOffsets,[`uint32`],`${_} enclosureRingOffsets`),u(_,`enclosureRingOffsets.length`,g.enclosureRingOffsets.length,2,33));let T=g.enclosureMode===`simple`?j(g.enclosure.length,(g.enclosureRingOffsets?.length??2)-1,1)/3:1,E=v*T;for(let t of[`sampleSpacing`,`candidateRadius`,`vertexTolerance`])e(_,Number.isFinite(g[t])&&Math.fround(g[t])>0&&Number.isFinite(Math.fround(g[t])),`${t} must be a positive finite float32 number`);e(_,g.segments.length>0&&g.segmentBuildingIds.length===g.segments.length,`segments must have at least 1 row and segmentBuildingIds one row per segment`),d(g.segments,[`float32x4`],`${_} segments`),d(g.segmentBuildingIds,[`uint32`],`${_} segmentBuildingIds`),d(g.enclosure,[`float32x2`],`${_} enclosure`),g.parameters&&(d(g.parameters,[`float32`],`${_} parameters`),c(_,`parameters`,g.parameters,3)),s(_,i,[g.segments,g.segmentBuildingIds,g.enclosure,g.enclosureRingOffsets,g.parameters]),y(i,_,{segments:g.segments,segmentBuildingIds:g.segmentBuildingIds,enclosure:g.enclosure,enclosureRingOffsets:g.enclosureRingOffsets,parameters:g.parameters},g.output,[[`output.positions`,`output.cells`,`output.buildingStatus`,`parameters`,...g.enclosureMode===`simple`?[]:[`enclosure`]]]);let D=g.buildingCount*E,O=D*S;l(_,`buildingCount * piecesPerBuilding * cellVertexCapacity`,O,ae);for(let[e,t,n,r]of[[`positions`,`float32x2`,O,g.output?.positions],[`cells`,`uint32x4`,D,g.output?.cells],[`buildingStatus`,`uint32x4`,g.buildingCount,g.output?.buildingStatus],[`samplingStatus`,`uint32x4`,1,g.output?.samplingStatus],...Object.entries(g.output?.status??{}).map(([e,t])=>[e,`uint32`,1,t])])r&&(d(r,[t],`${_} output.${e}`),c(_,`output.${e}`,r,n));f(_,768);for(let[e,t,n]of[[`segments`,g.segments.length*16,`reduce segments length`],[`segment offsets`,(g.segments.length+1)*4,`reduce segments length`],[`sample coordinates and owners`,g.sampleCapacity*12,`reduce sampleCapacity`],[`sorted coordinate index`,Y(g.sampleCapacity).byteLength,`reduce sampleCapacity`],[`building index`,(g.buildingCount+5+g.sampleCapacity)*4,`reduce buildingCount or sampleCapacity`],[`positions`,O*8,`reduce buildingCount, maximumSamplesPerBuilding or cellVertexCapacity`],[`cells`,D*16,`reduce buildingCount or maximumSamplesPerBuilding`],[`building status`,g.buildingCount*16,`reduce buildingCount`],[`enclosure triangulation scratch`,M(g.enclosure.length,(g.enclosureRingOffsets?.length??2)-1,1)*16,`reduce enclosure length or ring count`],[`enclosure triangles`,(1+3*T)*8,`reduce enclosure length or ring count`]])b(i.device,_,e,t,n);let k=g.output,A=h(i,`${_}-local-positions`,`float32x2`,O,k?.positions),N=h(i,`${_}-local-cells`,`uint32x4`,D,k?.cells),P=h(i,`${_}-local-building-status`,`uint32x4`,g.buildingCount,k?.buildingStatus),F=h(i,`${_}-local-sampling-status`,`uint32x4`,1,k?.samplingStatus),I=e=>h(i,`${_}-local-${e}`,`uint32`,1,k?.status?.[e]),L={count:I(`count`),requiredCount:I(`requiredCount`),overflow:I(`overflow`),candidateOverflow:I(`candidateOverflow`),invalidCount:I(`invalidCount`)},R=g.parameters??t(i,`${_}-local-parameters`,`float32`,3);g.parameters||i.add(a(i,{id:`${_}-local-default-parameters`,operation:_,invocationCount:1,bindings:[{name:`parameters`,view:R,type:`f32`,access:`read_write`}],body:`parameters[parametersOffset]=${m(g.sampleSpacing)};
parameters[parametersOffset+1u]=${m(g.candidateRadius)};
parameters[parametersOffset+2u]=${m(g.vertexTolerance)};`}));let z=q(i,{...g,parameters:R,id:`${_}-local`,samplingStatus:F}),B=X(i,{id:`${_}-local-index`,positions:z.samples,count:F}),V=g.enclosureMode===`simple`?ee(i,{id:`${_}-local-enclosure`,positions:g.enclosure,ringOffsets:g.enclosureRingOffsets,triangleCapacity:T}):g.enclosure;i.add(te(i,{id:`${_}-local-cells`,buildingCount:g.buildingCount,maximumSamplesPerBuilding:v,candidateCapacity:x,cellVertexCapacity:S,maximumGridVisits:C,parameters:R,enclosure:V,simpleEnclosure:g.enclosureMode===`simple`,enclosurePieceCount:T,pointIndex:B,sampleData:z.sampleData,buildingIndex:z.buildingIndex,positions:A,cells:N,buildingStatus:P}));let H=[`validity`,`overflow`,`candidateOverflow`,`invalidCount`].map(e=>t(i,`${_}-local-${e}-rows`,`uint32`,g.buildingCount));i.add(a(i,{id:`${_}-local-status-rows`,operation:_,invocationCount:g.buildingCount,bindings:[{name:`records`,view:P,type:`u32`,access:`read`},...H.map((e,t)=>({name:`flag${t}`,view:e,type:`u32`,access:`read_write`}))],body:H.map((e,t)=>`flag${t}[flag${t}Offset+index]=records[recordsOffset+4u*index+${t}u];`).join(`
`)}));let U=[L.count,L.overflow,L.candidateOverflow,L.invalidCount];return H.forEach((e,t)=>i.add(new o({id:`${_}-local-status-${t}`,input:e,output:U[t],operation:t===0||t===3?`sum`:`max`}).getCommandNodes(i))),i.add(a(i,{id:`${_}-local-required-count`,operation:_,invocationCount:1,bindings:[{name:`required`,view:L.requiredCount,type:`u32`,access:`read_write`}],body:`required[requiredOffset]=${g.buildingCount}u;`})),{outputs:{positions:A,cells:N,buildingStatus:P},status:{...L,sampling:F},intermediates:{...z,parameters:R},estimatedCommandNodeCount:768,provenance:{segments:g.segments,segmentBuildingIds:g.segmentBuildingIds,enclosure:g.enclosure,enclosureRingOffsets:g.enclosureRingOffsets,enclosurePieceCount:T,piecesPerBuilding:E,spatialContext:w,sampleSpacing:g.sampleSpacing,candidateRadius:g.candidateRadius,vertexTolerance:g.vertexTolerance,maximumSamplesPerBuilding:v,candidateCapacity:x,cellVertexCapacity:S,maximumGridVisits:C,mode:`local`,representation:`sample-cell-union`}}}var se=16777216;function ce(t,n){return e(n.id??`building-tessellation`,n.mode===void 0||n.mode===`reference`||n.mode===`local`,`mode must be 'reference' or 'local'`),n.mode===`local`||`candidateRadius`in n&&n.mode!==`reference`?oe(t,n):le(t,n)}function le(e,t){t=n(t,[`id`,`mode`,`segments`,`segmentBuildingIds`,`buildingCount`,`enclosure`,`enclosureMode`,`enclosureRingOffsets`,`sampleSpacing`,`sampleCapacity`,`searchStructure`,`vertexTolerance`,`capacity`,`output`]);let i=t.id??`building-tessellation`;t={...t,output:r(i,{output:t.output},[`overlays`,`samples`,`owners`,`fragments`,`fragmentCounts`,`samplingStatus`,`complete`])};for(let[n,r]of Object.entries({segments:t.segments,segmentBuildingIds:t.segmentBuildingIds,enclosure:t.enclosure,enclosureRingOffsets:t.enclosureRingOffsets}))s(`${t.id??`building-tessellation`} ${n}`,e,[r]);y(e,t.id??`building-tessellation`,{segments:t.segments,segmentBuildingIds:t.segmentBuildingIds,enclosure:t.enclosure,enclosureRingOffsets:t.enclosureRingOffsets},t.output);let a=t.output?.overlays,o=P(e,t,ue);return a&&(o.outputs=o.outputs.map((e,t)=>a[t]??e)),o}function ue(n,r){let s=r.id??`building-tessellation`;e(s,r.enclosureMode===void 0||[`convex`,`simple`].includes(r.enclosureMode),`enclosureMode must be convex or simple; received ${String(r.enclosureMode)}`),e(s,r.searchStructure===void 0||[`grid`,`brute-force`].includes(r.searchStructure),`searchStructure must be grid or brute-force; received ${String(r.searchStructure)}`),d(r.segments,[`float32x4`],`${s} segments`),d(r.segmentBuildingIds,[`uint32`],`${s} segmentBuildingIds`),d(r.enclosure,[`float32x2`],`${s} enclosure`),r.enclosureRingOffsets&&d(r.enclosureRingOffsets,[`uint32`],`${s} enclosureRingOffsets`);let c=r.segments.length,l=r.enclosure.length,f=r.enclosureMode===`simple`,p=r.sampleCapacity,S=p+l;e(s,c>0&&r.segmentBuildingIds.length===c,`segments must have at least 1 row and segmentBuildingIds one row per segment`),u(s,`buildingCount`,r.buildingCount,1,64),e(s,l>=3&&l<=32,`enclosure must have between 3 and 32 rows`),u(s,`sampleCapacity`,p,1,128),e(s,Number.isFinite(Math.fround(r.sampleSpacing))&&Math.fround(r.sampleSpacing)>0,`sampleSpacing must be a positive finite float32 number`),e(s,Number.isFinite(Math.fround(r.vertexTolerance))&&Math.fround(r.vertexTolerance)>0,`vertexTolerance must be a positive finite float32 number`),e(s,Object.values(r.capacity).every(e=>Number.isSafeInteger(e)&&e>0),`capacity entries (intersections, nodedSegments, vertices, rings) must be positive integers`),e(s,!r.enclosureRingOffsets||f&&r.enclosureRingOffsets.length>=2,`enclosureRingOffsets needs enclosureMode 'simple' and at least 2 rows`),y(n,s,{segments:r.segments,segmentBuildingIds:r.segmentBuildingIds,enclosure:r.enclosure,enclosureRingOffsets:r.enclosureRingOffsets},r.output);for(let e=0;e<r.buildingCount;e++){let t=r.output?.overlays?.[e],i={vertexCapacity:r.capacity.vertices,ringCapacity:r.capacity.rings,boundaryCapacity:r.capacity.nodedSegments},a=t?{vertexCapacity:t.geometry.positions.length,ringCapacity:t.geometry.ringOffsets.length-1,boundaryCapacity:t.boundary.endpoints.length}:i,o=f?i:a;F(n.device,{id:`${s}-building-${e}-dissolve`,operation:`dissolve`,left:{vertexCount:p*S,ringCount:p},capacity:r.capacity,vertexTolerance:r.vertexTolerance,output:o}),f&&F(n.device,{id:`${s}-building-${e}-clip-enclosure`,operation:`intersection`,left:{vertexCount:o.vertexCapacity,ringCount:o.ringCapacity},right:{vertexCount:l,ringCount:(r.enclosureRingOffsets?.length??2)-1},capacity:r.capacity,vertexTolerance:r.vertexTolerance,output:a})}for(let[e,t,i]of[[`point grid`,r.searchStructure===`grid`?_(p).byteLength:4,`reduce sampleCapacity`],[`segments`,c*16,`reduce segments length`],[`segmentBuildingIds`,c*4,`reduce segments length`],[`sample scratch`,p*8,`reduce sampleCapacity`],[`segment scratch`,c*4,`reduce segments length`],[`fragments and per-building packed positions`,p*S*8,`reduce sampleCapacity`],[`per-building offsets`,(p+1)*4,`reduce sampleCapacity`],[`complete`,r.buildingCount*4,`reduce buildingCount`],[`aligned building parameters`,r.buildingCount*256,`reduce buildingCount`]])b(n.device,s,e,t,i);let C=r.output;i(n,[[`${s}-fragment-counts`,`uint32`,p,C?.fragmentCounts],[`${s}-complete`,`uint32`,r.buildingCount,C?.complete]]),C?.overlays?.forEach((e,t)=>{!e||t>=r.buildingCount||new I({id:`${s}-building-${t}-${f?`clip-enclosure`:`dissolve`}`,left:e.geometry,operation:`dissolve`,capacity:r.capacity,vertexTolerance:r.vertexTolerance,output:e})});let w=(e,t,r)=>h(n,`${s}-${e}`,t,r),E=h(n,`${s}-samples`,`float32x2`,p,C?.samples),D=h(n,`${s}-owners`,`uint32`,p,C?.owners),k=h(n,`${s}-sampling-status`,`uint32x4`,1,C?.samplingStatus),A=h(n,`${s}-fragments`,`float32x2`,p*S,C?.fragments),j=w(`enclosure-offsets`,`uint32`,2),M=w(`enclosure-indices`,`uint32`,2),N=w(`enclosure-polygons`,`uint32`,2);f&&n.add(a(n,{id:`${s}-enclosure-layout`,operation:s,invocationCount:1,bindings:[{name:`offsets`,view:j,type:`u32`,access:`read_write`},{name:`indices`,view:M,type:`u32`,access:`read_write`},{name:`polygons`,view:N,type:`u32`,access:`read_write`}],body:`offsets[offsetsOffset]=0u;offsets[offsetsOffset+1u]=${l}u;indices[indicesOffset]=0u;indices[indicesOffset+1u]=1u;polygons[polygonsOffset]=0u;polygons[polygonsOffset+1u]=${r.enclosureRingOffsets?r.enclosureRingOffsets.length-1:1}u;`}));let P=h(n,`${s}-fragment-counts`,`uint32`,p,C?.fragmentCounts),L=t(n,`${s}-sample-counts`,`uint32`,c),R=t(n,`${s}-sample-offsets`,`uint32`,c),z=t(n,`${s}-invalid-segments`,`uint32`,c),B=t(n,`${s}-required-samples`,`uint32`,1),V=t(n,`${s}-invalid-segment-count`,`uint32`,1);n.add(a(n,{id:`${s}-sample-counts`,operation:s,invocationCount:c,declarations:O,bindings:[{name:`segments`,view:r.segments,type:`f32`,access:`read`},{name:`buildingIds`,view:r.segmentBuildingIds,type:`u32`,access:`read`},{name:`counts`,view:L,type:`u32`,access:`read_write`},{name:`invalidFlags`,view:z,type:`u32`,access:`read_write`}],body:`let base=segmentsOffset+4u*index;
let start=vec2<f32>(segments[base],segments[base+1u]);
let end=vec2<f32>(segments[base+2u],segments[base+3u]);
let owner=buildingIds[buildingIdsOffset+index];
let length=distance(start,end);
var count=0u;
var invalid=!isFiniteValue(start.x)||!isFiniteValue(start.y)||!isFiniteValue(end.x)||!isFiniteValue(end.y)||!isFiniteValue(length)||owner>=${r.buildingCount}u||length==0.0;
if(!invalid){
  let countValue=ceil(length/${m(r.sampleSpacing)});
  if(!isFiniteValue(countValue)||countValue>${se}.0){invalid=true;}else{count=u32(countValue);}
}
counts[countsOffset+index]=count;
invalidFlags[invalidFlagsOffset+index]=u32(invalid);`})),n.add(T(n,{id:`${s}-sample-total`,operation:s,counts:L,offsets:R,rowCount:c,total:B})),n.add(new o({id:`${s}-invalid-segment-total`,input:z,output:V,operation:`sum`}).getCommandNodes(n)),n.add(a(n,{id:`${s}-clear-samples`,operation:s,invocationCount:p,bindings:[{name:`samples`,view:E,type:`f32`,access:`read_write`},{name:`owners`,view:D,type:`u32`,access:`read_write`}],body:`owners[ownersOffset+index]=0xffffffffu;
samples[samplesOffset+2u*index]=0.0;
samples[samplesOffset+2u*index+1u]=0.0;`})),n.add(a(n,{id:`${s}-write-samples`,operation:s,invocationCount:c,bindings:[{name:`segments`,view:r.segments,type:`f32`,access:`read`},{name:`buildingIds`,view:r.segmentBuildingIds,type:`u32`,access:`read`},{name:`counts`,view:L,type:`u32`,access:`read`},{name:`offsets`,view:R,type:`u32`,access:`read`},{name:`samples`,view:E,type:`f32`,access:`read_write`},{name:`owners`,view:D,type:`u32`,access:`read_write`}],body:`let count=counts[countsOffset+index];
let first=offsets[offsetsOffset+index];
let base=segmentsOffset+4u*index;
let start=vec2<f32>(segments[base],segments[base+1u]);
let end=vec2<f32>(segments[base+2u],segments[base+3u]);
for(var part=0u;part<min(count,${p}u);part++){
  if(first>=${p}u||part>=${p}u-first){break;}
  let position=mix(start,end,f32(part)/f32(count));
  let sampleRow=first+part;
  samples[samplesOffset+2u*sampleRow]=position.x;
  samples[samplesOffset+2u*sampleRow+1u]=position.y;
  owners[ownersOffset+sampleRow]=buildingIds[buildingIdsOffset+index];
}`})),n.add(a(n,{id:`${s}-sampling-status`,operation:s,invocationCount:1,bindings:[{name:`required`,view:B,type:`u32`,access:`read`},{name:`invalid`,view:V,type:`u32`,access:`read`},{name:`status`,view:k,type:`u32`,access:`read_write`}],body:`let requiredTotal=required[requiredOffset];
status[statusOffset]=min(requiredTotal,${p}u);
status[statusOffset+1u]=requiredTotal;
status[statusOffset+2u]=u32(requiredTotal>${p}u);
status[statusOffset+3u]=invalid[invalidOffset];`}));let H=r.searchStructure===`grid`?x(n,{id:`${s}-sample-grid`,positions:E,count:k}):void 0,U=` if(other==index||size==0u){continue;}let displacement=readSample(other)-site;let squared=dot(displacement,displacement);
 if(squared==0.0){if(owners[ownersOffset+other]!=owners[ownersOffset+index]){valid=false;}else if(other<index){size=0u;}continue;}
 let threshold=0.5*squared;var outputSize=0u;
 for(var vertex=0u;vertex<size;vertex++){let start=polygon[vertex];let end=polygon[(vertex+1u)%size];let startProducts=(start-site)*displacement;let endProducts=(end-site)*displacement;
 let startSide=startProducts.x+startProducts.y-threshold;let endSide=endProducts.x+endProducts.y-threshold;
 if(!isFiniteValue(startProducts.x)||!isFiniteValue(startProducts.y)||!isFiniteValue(endProducts.x)||!isFiniteValue(endProducts.y)){valid=false;break;}let inside=startSide<=0.0;let nextInside=endSide<=0.0;
 if(inside){if(outputSize<${S}u){scratch[outputSize]=start;}outputSize++;}
 if(!isFiniteValue(startSide)||!isFiniteValue(endSide)||!isFiniteValue(squared)){valid=false;break;}
 if(inside!=nextInside){let sideScale=max(abs(startSide),abs(endSide));let scaledStart=startSide/sideScale;let denominator=scaledStart-endSide/sideScale;let fraction=scaledStart/denominator;
 let intersection=(1.0-fraction)*start+fraction*end;
 valid=valid&&isFiniteValue(fraction)&&isFiniteValue(denominator)&&denominator!=0.0&&isFiniteValue(intersection.x)&&isFiniteValue(intersection.y);
 if(outputSize<${S}u){scratch[outputSize]=intersection;}outputSize++;}
 }
 if(outputSize>${S}u){valid=false;break;}size=outputSize;for(var vertex=0u;vertex<size;vertex++){polygon[vertex]=scratch[vertex];}`;n.add(a(n,{id:`${s}-clip-cells`,operation:s,invocationCount:p,workgroupSize:2,declarations:O+(H?v(H):``)+`
fn readSample(row:u32)->vec2<f32>{return vec2<f32>(samples[samplesOffset+2u*row],samples[samplesOffset+2u*row+1u]);}
fn readEnclosure(row:u32)->vec2<f32>{return vec2<f32>(enclosure[enclosureOffset+2u*row],enclosure[enclosureOffset+2u*row+1u]);}
fn crossVectors(first:vec2<f32>,second:vec2<f32>)->f32{return first.x*second.y-first.y*second.x;}`,bindings:[...H?[{name:`pointGrid`,view:H.data,type:`u32`,access:`read`}]:[],{name:`samples`,view:E,type:`f32`,access:`read`},{name:`owners`,view:D,type:`u32`,access:`read`},{name:`status`,view:k,type:`u32`,access:`read`},{name:`enclosure`,view:r.enclosure,type:`f32`,access:`read`},{name:`fragments`,view:A,type:`f32`,access:`read_write`},{name:`counts`,view:P,type:`u32`,access:`read_write`}],body:`counts[countsOffset+index]=0u;if(index>=status[statusOffset]||status[statusOffset+2u]!=0u||status[statusOffset+3u]!=0u){return;}
var polygon:array<vec2<f32>,${S}>;var scratch:array<vec2<f32>,${S}>;var size=${l}u;let site=readSample(index);var valid=true;var area=0.0;
for(var vertex=0u;vertex<${l}u;vertex++){let position=readEnclosure(vertex);let next=readEnclosure((vertex+1u)%${l}u);let after=readEnclosure((vertex+2u)%${l}u);polygon[vertex]=position;valid=valid&&isFiniteValue(position.x)&&isFiniteValue(position.y)&&crossVectors(next-position,after-next)>=0.0;area+=crossVectors(position,next);}
valid=valid&&area>0.0;
${f?`valid=abs(area)>0.0;var lower=vec2<f32>(3.402823e38);var upper=vec2<f32>(-3.402823e38);
for(var vertex=0u;vertex<${l}u;vertex++){let point=readEnclosure(vertex);valid=valid&&isFiniteValue(point.x)&&isFiniteValue(point.y);lower=min(lower,point);upper=max(upper,point);}
polygon[0u]=lower;polygon[1u]=vec2<f32>(upper.x,lower.y);polygon[2u]=upper;polygon[3u]=vec2<f32>(lower.x,upper.y);size=4u;`:``}
${H?g(H,U):`for(var other=0u;other<status[statusOffset];other++){${U}}`}

if(!valid){counts[countsOffset+index]=0xffffffffu;return;}
if(size<3u){size=0u;}counts[countsOffset+index]=size;
for(var vertex=0u;vertex<size;vertex++){let destination=fragmentsOffset+2u*(index*${S}u+vertex);fragments[destination]=polygon[vertex].x;fragments[destination+1u]=polygon[vertex].y;}`}));let W=h(n,`${s}-complete`,`uint32`,r.buildingCount,C?.complete),G=w(`building-parameters`,`uint32`,r.buildingCount*64);n.add(a(n,{id:`${s}-building-parameters`,operation:s,invocationCount:r.buildingCount,bindings:[{name:`rows`,view:G,type:`u32`,access:`read_write`}],body:`rows[rowsOffset+64u*index]=index;`}));let K=[];for(let e=0;e<r.buildingCount;e++){let t=`building-${e}`,i=n.createDataView(G.buffer,{format:`uint32`,byteOffset:e*256,length:1}),o=w(`${t}-input-positions`,`float32x2`,p*S),c=w(`${t}-input-offsets`,`uint32`,p+1),l=w(`${t}-input-indices`,`uint32`,p+1);n.add(a(n,{id:`${s}-${t}-pack`,operation:s,invocationCount:1,bindings:[{name:`fragments`,view:A,type:`f32`,access:`read`},{name:`counts`,view:P,type:`u32`,access:`read`},{name:`owners`,view:D,type:`u32`,access:`read`},{name:`positions`,view:o,type:`f32`,access:`read_write`},{name:`offsets`,view:c,type:`u32`,access:`read_write`},{name:`indices`,view:l,type:`u32`,access:`read_write`},{name:`buildingParameter`,view:i,type:`u32`,access:`read`}],body:`var valid=true;for(var sampleRow=0u;sampleRow<${p}u;sampleRow++){valid=valid&&counts[countsOffset+sampleRow]!=0xffffffffu;}
var written=0u;offsets[offsetsOffset]=0u;indices[indicesOffset]=0u;
for(var sampleRow=0u;sampleRow<${p}u;sampleRow++){if(valid&&owners[ownersOffset+sampleRow]==buildingParameter[buildingParameterOffset]){for(var vertex=0u;vertex<counts[countsOffset+sampleRow];vertex++){let source=fragmentsOffset+2u*(sampleRow*${S}u+vertex);positions[positionsOffset+2u*written]=fragments[source];positions[positionsOffset+2u*written+1u]=fragments[source+1u];written++;}}offsets[offsetsOffset+sampleRow+1u]=written;indices[indicesOffset+sampleRow+1u]=sampleRow+1u;}`}));let u=e=>({count:w(`${t}-${e}-count`,`uint32`,1),overflow:w(`${t}-${e}-overflow`,`uint32`,1),candidateOverflow:w(`${t}-${e}-candidates`,`uint32`,1)}),d=e=>({...u(e),requiredRingCount:w(`${t}-${e}-required`,`uint32`,1)}),m=e=>({...u(e),requiredCount:w(`${t}-${e}-required`,`uint32`,1)}),h=e=>({geometry:{kind:`polygons`,positions:w(`${t}-${e}positions`,`float32x2`,r.capacity.vertices),featureOffsets:w(`${t}-${e}features`,`uint32`,r.capacity.rings+1),polygonOffsets:w(`${t}-${e}polygons`,`uint32`,r.capacity.rings+1),ringOffsets:w(`${t}-${e}rings`,`uint32`,r.capacity.rings+1)},status:d(`${e}geometry`),boundary:{endpoints:w(`${t}-${e}boundary`,`float32x4`,r.capacity.nodedSegments),operandIds:w(`${t}-${e}operands`,`uint32`,r.capacity.nodedSegments),sourceFeatureIds:w(`${t}-${e}boundary-sources`,`uint32`,r.capacity.nodedSegments),status:m(`${e}boundary`)}}),g=C?.overlays?.[e],_=!f&&g?g:h(``),v=new I({id:`${s}-${t}-dissolve`,left:{kind:`polygons`,positions:o,featureOffsets:l,polygonOffsets:l,ringOffsets:c},operation:`dissolve`,capacity:r.capacity,vertexTolerance:r.vertexTolerance,output:_});v.preflight(n),n.add(v);let y=_;if(f){_=g??h(`clip-`);let e=new I({id:`${s}-${t}-clip-enclosure`,left:y.geometry,right:{kind:`polygons`,positions:r.enclosure,featureOffsets:M,polygonOffsets:N,ringOffsets:r.enclosureRingOffsets??j},operation:`intersection`,capacity:r.capacity,vertexTolerance:r.vertexTolerance,output:_});e.preflight(n),n.add(e)}let b=_;K.push(b),n.add(a(n,{id:`${s}-${t}-evidence`,operation:s,invocationCount:1,bindings:[{name:`sampling`,view:k,type:`u32`,access:`read`},{name:`counts`,view:P,type:`u32`,access:`read`},{name:`overflow`,view:b.status.overflow,type:`u32`,access:`read`},{name:`candidateOverflow`,view:b.status.candidateOverflow,type:`u32`,access:`read`},{name:`dissolveOverflow`,view:y.status.overflow,type:`u32`,access:`read`},{name:`dissolveCandidates`,view:y.status.candidateOverflow,type:`u32`,access:`read`},{name:`complete`,view:W,type:`u32`,access:`read_write`},{name:`buildingParameter`,view:i,type:`u32`,access:`read`}],body:`var valid=dissolveOverflow[dissolveOverflowOffset]==0u&&dissolveCandidates[dissolveCandidatesOffset]==0u&&sampling[samplingOffset+2u]==0u&&sampling[samplingOffset+3u]==0u&&overflow[overflowOffset]==0u&&candidateOverflow[candidateOverflowOffset]==0u;for(var sampleRow=0u;sampleRow<${p}u;sampleRow++){valid=valid&&counts[countsOffset+sampleRow]!=0xffffffffu;}complete[completeOffset+buildingParameter[buildingParameterOffset]]=u32(valid);`}))}return{outputs:K,intermediates:{samples:E,owners:D,fragments:A,fragmentCounts:P},status:{sampling:k,complete:W},provenance:{segments:r.segments,segmentBuildingIds:r.segmentBuildingIds,enclosure:r.enclosure,sampleSpacing:r.sampleSpacing,vertexTolerance:r.vertexTolerance,enclosurePolicy:r.enclosureMode??`convex`,mode:`reference`,searchStructure:H?`grid`:`brute-force`}}}var $=[[.35,.66,1,1],[1,.7,.3,1],[1,.42,.42,1],[.31,.82,.77,1],[.55,.85,.35,1],[.78,.58,.93,1]],de=L({parameters:G,caption:`Each building gets the territory closest to it; colored outlines are those territories.`,createInputs:({world:e})=>{let t=W(e,10,!0);return{layout:t,world:e,index:z(Float32Array.from(t.centers.flat())),carried:{building:-1,offset:[0,0]}}},build(e,t,n){let r=U(t.layout,n.fill),i=e.upload(`walls`,`float32x4`,r.segments),a=e.upload(`wall-owners`,`uint32`,r.segmentBuildingIds),o=t.layout.rings.flat(),s=Math.min(...o.map(e=>e[0]))-.07,c=Math.max(...o.map(e=>e[0]))+.07,l=Math.min(...o.map(e=>e[1]))-.07,u=Math.max(...o.map(e=>e[1]))+.07,d=e.upload(`enclosure`,`float32x2`,Float32Array.of(s,l,c,l,c,u,s,u)),f=ce(e.graph,{segments:i.view,segmentBuildingIds:a.view,buildingCount:r.count,enclosure:d.view,sampleSpacing:n.sampleSpacing,sampleCapacity:128,vertexTolerance:.001,capacity:{intersections:4096,nodedSegments:4096,vertices:1024,rings:64}}).outputs.map((t,n)=>H(e,`territory-${n}`,{positions:V(t.geometry.positions),featureOffsets:V(t.geometry.featureOffsets),polygonOffsets:V(t.geometry.polygonOffsets),ringOffsets:V(t.geometry.ringOffsets)},V(t.status.count),{closed:!0,status:t.status})),p=e.allocate(`wall-segments`,`float32x4`,r.segments.length/4);return{outputs:{walls:p,territories:f},update:e=>{let n=U(t.layout,e.fill,0,t.carried);i.write(n.segments),p.write(n.segments)}}},rebuildOn:[`sampleSpacing`],interaction:{kind:`drag`,hint:`move a building`,rest:({inputs:e,toUnit:t})=>t(e.layout.centers[0]),resolve(e,{inputs:t}){let n=R(t.index,e.x,e.y,t.carried.building);if(n<0)return{};let[r,i]=t.layout.centers[n],a=e.x-r,o=e.y-i,s=B((.3-Math.hypot(a,o))/.22,0,1),c=[a*s,o*s],l=n!==t.carried.building||c[0]!==t.carried.offset[0]||c[1]!==t.carried.offset[1];return t.carried.building=n,t.carried.offset=c,{rerun:l,glyphs:[{shape:`polyline`,points:t.layout.rings[n].flatMap(([e,t])=>[e+c[0],t+c[1]]),closed:!0},{shape:`crosshair`,at:[e.x,e.y]}],readout:`building ${n} · territories re-form`}}},draw:({outputs:e})=>[...e.territories.map((e,t)=>({layer:`lines`,segments:e.segments,color:$[t%$.length],radius:2.6})),{layer:`lines`,context:!0,segments:e.walls,radius:3}]});export{de as default};