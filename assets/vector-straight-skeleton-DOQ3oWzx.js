import{n as e,t}from"./refinement-output-validation-o71PoGGY.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as r}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i}from"./refinement-storage-validation-BWBLmr9Q.js";import{d as a}from"./construction-snapshot-DoJVhTks.js";import{s as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as d}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{j as f}from"./pointer-overlay-BrluZLp7.js";import{n as p}from"./define-run-CmSjKmXo.js";import{s as m,v as h,y as g}from"./polygon-set-DMrGwuDH.js";import{a as _,c as v,d as y,f as b}from"./pointer-support-0C5G28pV.js";import{m as x,s as S}from"./shape-segments-C12eHnty.js";import{Dd as C}from"./entry-preview-BpX85BBF.js";var w=class{id;props;maximumVertices;maximumEvents;constructor(n){this.id=n.id??`vector-straight-skeleton`,n={...n,output:{...n.output}},this.props=n,t({id:this.id,contributor:`GPUVectorStraightSkeleton`},`offsetDistance`,n.offsetDistance),t({id:this.id,contributor:`GPUVectorStraightSkeleton`},`eventTolerance`,n.eventTolerance??1e-5,!0),this.maximumVertices=n.maximumVertices??128,this.maximumEvents=n.maximumEvents??128,c(this.id,`maximumVertices`,this.maximumVertices,3,1024),c(this.id,`maximumEvents`,this.maximumEvents,0,4096),c(this.id,`segmentCapacity`,n.segmentCapacity,1),l(n.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPUVectorStraightSkeleton`});for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])l(n[e],[`uint32`],{id:this.id,contributor:`GPUVectorStraightSkeleton`},e);let i=n.polygonOffsets.length-1,a=this.maximumVertices+2*this.maximumEvents;for(let[t,r,o]of[[`segments`,`float32x4`,i*n.segmentCapacity],[`sourceEdges`,`uint32x2`,i*n.segmentCapacity],[`offsetPositions`,`float32x2`,i*a],[`offsetLinks`,`uint32x2`,i*a],[`status`,`uint32x4`,i]])l(n.output[t],[r],`${this.id} output.${t}`,{id:this.id,contributor:`GPUVectorStraightSkeleton`}),e({id:this.id,contributor:`GPUVectorStraightSkeleton`},`output.${t}`,n.output[t],o,t===`status`?`polygonOffsets.length - 1`:t===`segments`||t===`sourceEdges`?`(polygonOffsets.length - 1) * segmentCapacity`:`(polygonOffsets.length - 1) * (maximumVertices + 2 * maximumEvents)`);r(this.id,n.output,[Object.keys(n.output)]),u(this.id,Object.values(n.output),[n.positions,n.ringOffsets,n.polygonOffsets,n.featureOffsets])}getCommandNodes(e){let{props:t,id:r}=this,c=this.maximumVertices+2*this.maximumEvents,l=t.polygonOffsets.length-1;n(e,r,Object.fromEntries([t.positions,t.ringOffsets,t.polygonOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),i(e,r,{wavefront:(t.polygonOffsets.length-1+(Math.min(t.positions.length,(t.polygonOffsets.length-1)*this.maximumVertices)+(t.polygonOffsets.length-1)*2*this.maximumEvents)*19)*4});let u=t.positions.length<l*this.maximumVertices,f=u?t.positions.length+l*2*this.maximumEvents:l*c,p=e=>u?`${e} + (rings[ringsOffset + polygons[polygonsOffset + ${e}]] + ${e} * ${2*this.maximumEvents}u) * 19u`:`${e} * ${1+c*19}u`,m=a(e,`${r}-wavefront`,`uint32`,l+f*19);return[o(e,{id:`${r}-events`,operation:`GPUVectorStraightSkeleton`,invocationCount:l,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`rings`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`polygons`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`workspace`,view:m,type:`u32`,access:`read_write`},{name:`segments`,view:t.output.segments,type:`f32`,access:`read_write`},{name:`sources`,view:t.output.sourceEdges,type:`u32`,access:`read_write`},{name:`offsets`,view:t.output.offsetPositions,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`const SLOTS: u32 = ${c}u;
const TOLERANCE: f32 = ${s(t.eventTolerance??1e-5)};
fn readWord(base:u32, vertex:u32, field:u32)->u32 { return workspace[workspaceOffset+base+1u+vertex*19u+field]; }
fn put(base:u32, vertex:u32, field:u32, value:u32) { workspace[workspaceOffset+base+1u+vertex*19u+field]=value; }
fn scalar(base:u32, vertex:u32, field:u32)->f32 { return bitcast<f32>(readWord(base,vertex,field)); }
fn store(base:u32, vertex:u32, field:u32, value:f32) { put(base,vertex,field,bitcast<u32>(value)); }
${d(`point`,`positions`)}
fn cross(left:vec2f,right:vec2f)->f32 { return left.x*right.y-left.y*right.x; }
fn normal(base:u32,edge:u32)->vec2f { return vec2f(scalar(base,edge,11u),scalar(base,edge,12u)); }
fn at(base:u32,vertex:u32,time:f32)->vec2f { return vec2f(scalar(base,vertex,0u),scalar(base,vertex,1u))+time*vec2f(scalar(base,vertex,2u),scalar(base,vertex,3u)); }
fn initialize(base:u32,vertex:u32,left:u32,right:u32,previous:u32,next:u32,origin:vec2f,time:f32) {
  put(base,vertex,4u,left); put(base,vertex,5u,right); put(base,vertex,6u,previous); put(base,vertex,7u,next); put(base,vertex,8u,1u);
  put(base,vertex,15u,0xffffffffu); put(base,vertex,16u,0xffffffffu); put(base,vertex,17u,0u);
  store(base,vertex,9u,origin.x); store(base,vertex,10u,origin.y);
  let first=normal(base,left); let second=normal(base,right); let determinant=cross(first,second);
  var start=origin; var velocity=vec2f(0.0);
  if (abs(determinant)>1e-7) {
    let firstConstant=scalar(base,left,13u); let secondConstant=scalar(base,right,13u);
    start=vec2f(firstConstant*second.y-first.y*secondConstant,first.x*secondConstant-firstConstant*second.x)/determinant;
    velocity=vec2f(second.y-first.y,first.x-second.x)/determinant;
  }
  else if(dot(first,second)>0.999999) { velocity=first; start=origin-time*velocity; }
  store(base,vertex,0u,start.x); store(base,vertex,1u,start.y); store(base,vertex,2u,velocity.x); store(base,vertex,3u,velocity.y);
}
fn emit(polygon:u32,base:u32,vertex:u32,end:vec2f,required:u32)->u32 {
  let start=vec2f(scalar(base,vertex,9u),scalar(base,vertex,10u));
  if (distance(start,end)<=TOLERANCE) { return required; }
  if (required<${t.segmentCapacity}u) {
    let slot=polygon*${t.segmentCapacity}u+required;
    segments[segmentsOffset+slot*4u]=start.x; segments[segmentsOffset+slot*4u+1u]=start.y; segments[segmentsOffset+slot*4u+2u]=end.x; segments[segmentsOffset+slot*4u+3u]=end.y;
    sources[sourcesOffset+slot*2u]=readWord(base,readWord(base,vertex,4u),14u); sources[sourcesOffset+slot*2u+1u]=readWord(base,readWord(base,vertex,5u),14u);
  }
  return required+1u;
}
fn snapshot(polygon:u32,base:u32,count:u32,time:f32)->u32 {
  var activeCount=0u;
  for(var vertex=0u;vertex<count;vertex++) { if(readWord(base,vertex,8u)!=0u) {
    let location=at(base,vertex,time); let slot=polygon*SLOTS+vertex;
    offsets[offsetsOffset+slot*2u]=location.x; offsets[offsetsOffset+slot*2u+1u]=location.y;
    put(base,vertex,15u,readWord(base,vertex,6u)); put(base,vertex,16u,readWord(base,vertex,7u)); activeCount++;
  } }
  return activeCount;
}
fn emitRidge(polygon:u32,base:u32,vertex:u32,end:vec2f,required:u32,count:u32,time:f32)->u32 {
  let written=emit(polygon,base,vertex,end,required);
  if(written==required || required>=${t.segmentCapacity}u) { return written; }
  let start=vec2f(scalar(base,vertex,9u),scalar(base,vertex,10u));
  // Containment uses the midpoint relative to each interval start: an absolute float32
  // midpoint can round onto the boundary of the adjacent caller edge although both ridge
  // endpoints are exact (8388608.5 is not representable).
  let halfRidge=0.5*(end-start);
  let first=readWord(base,vertex,5u); var second=0xffffffffu;
  for(var candidate=0u;candidate<count;candidate++) {
    if(readWord(base,candidate,8u)==0u) { continue; }
    let edge=readWord(base,candidate,5u);
    if(dot(normal(base,first),normal(base,edge))>=-0.999999) { continue; }
    let intervalStart=at(base,candidate,time); let intervalEnd=at(base,readWord(base,candidate,7u),time);
    let direction=intervalEnd-intervalStart; let lengthSquared=dot(direction,direction);
    let separation=(start-intervalStart)+halfRidge; let fraction=dot(separation,direction)/max(lengthSquared,1e-30);
    if(lengthSquared>TOLERANCE*TOLERANCE && fraction*sqrt(lengthSquared)>=-TOLERANCE && (fraction-1.0)*sqrt(lengthSquared)<=TOLERANCE && abs(cross(separation,direction))<=TOLERANCE*sqrt(lengthSquared)) { second=edge; break; }
  }
  let slot=polygon*${t.segmentCapacity}u+required;
  sources[sourcesOffset+slot*2u]=0xffffffffu; sources[sourcesOffset+slot*2u+1u]=0xffffffffu;
  if(first!=0xffffffffu) { sources[sourcesOffset+slot*2u]=readWord(base,first,14u); }
  if(second!=0xffffffffu) { sources[sourcesOffset+slot*2u+1u]=readWord(base,second,14u); }
  return written;
}`,body:`let base=${p(`index`)};
var count=0u; var flags=0u; var required=0u;
let firstRing=polygons[polygonsOffset+index]; let lastRing=polygons[polygonsOffset+index+1u];
for(var ring=firstRing;ring<lastRing;ring++) {
  let first=rings[ringsOffset+ring]; var last=rings[ringsOffset+ring+1u];
  if(last>first && all(point(first)==point(last-1u))) { last--; }
  if(last-first<3u) { flags|=1u; continue; }
  var area=0.0; for(var vertex=first;vertex<last;vertex++) { let next=select(vertex+1u,first,vertex+1u==last); area+=cross(point(vertex),point(next)); }
  let reverse=select((area < 0.0), (area > 0.0), (ring > firstRing));
  let ringStart=count;
  for(var ordinal=0u;ordinal<last-first;ordinal++) {
    let vertex=first+select(ordinal,last-first-1u-ordinal,reverse);
    let before=first+(vertex-first+last-first-1u)%(last-first); let after=first+(vertex-first+1u)%(last-first);
    if(all(point(vertex)==point(before)) || all(point(vertex)==point(after))) { flags|=1u; continue; }
    if(count>=${this.maximumVertices}u) { flags|=1u; break; }
    let location=point(vertex); if(any((bitcast<vec2u>(location)&vec2u(0x7f800000u))==vec2u(0x7f800000u))) { flags|=1u; }
    store(base,count,9u,location.x); store(base,count,10u,location.y); put(base,count,14u,select(vertex,before,reverse)); count++;
  }
  if(count-ringStart<3u) { flags|=1u; continue; }
  for(var vertex=ringStart;vertex<count;vertex++) {
    let next=select(vertex+1u,ringStart,vertex+1u==count); let previous=select(vertex-1u,count-1u,vertex==ringStart);
    let start=vec2f(scalar(base,vertex,9u),scalar(base,vertex,10u)); let finish=vec2f(scalar(base,next,9u),scalar(base,next,10u)); let edge=finish-start;
    let inward=vec2f(-edge.y,edge.x)/length(edge); store(base,vertex,11u,inward.x); store(base,vertex,12u,inward.y); store(base,vertex,13u,dot(inward,start)); put(base,vertex,6u,previous); put(base,vertex,7u,next);
  }
}
for(var vertex=0u;vertex<count;vertex++) { initialize(base,vertex,readWord(base,vertex,6u),vertex,readWord(base,vertex,6u),readWord(base,vertex,7u),vec2f(scalar(base,vertex,9u),scalar(base,vertex,10u)),0.0); }
var time=0.0; var offsetCount=0u; var captured=false; var eventCount=0u;
loop {
  if(flags!=0u) { break; }
  // Preserve ascending slot order while skipping every historical inactive vertex in searches.
  var firstActive=count;
  for(var remaining=count;remaining>0u;remaining--) { let vertex=remaining-1u; if(readWord(base,vertex,8u)!=0u) { put(base,vertex,18u,firstActive); firstActive=vertex; } }
  // A terminal two-vertex component is a ridge, including simultaneous opposing edge collapses.
  for(var vertex=firstActive;vertex<count;vertex=readWord(base,vertex,18u)) { if(readWord(base,vertex,8u)!=0u) {
    let next=readWord(base,vertex,7u);
    if(next==vertex) { put(base,vertex,8u,0u); }
    else if(readWord(base,next,7u)==vertex) {
      // The last two vertices retain the two surviving supports. They need not be parallel:
      // a terminal arc of a convex pentagon is an ordinary bisector of oblique edges.
      required=emit(index,base,vertex,vec2f(scalar(base,next,9u),scalar(base,next,10u)),required); put(base,vertex,8u,0u); put(base,next,8u,0u);
    }
  } }
  // Simultaneous parallel collisions leave zero-area wavefront components. Their
  // elementary undirected edges are terminal ridges; collinear vertices split them.
  let visitGeneration=eventCount+1u;
  for(var root=firstActive;root<count;root=readWord(base,root,18u)) { if(readWord(base,root,8u)==0u || readWord(base,root,17u)==visitGeneration) { continue; }
    var vertex=root; var twiceArea=0.0; var areaMagnitude=0.0; var perimeter=0.0; var traversed=0u;
    loop { let next=readWord(base,vertex,7u); let start=at(base,vertex,time); let finish=at(base,next,time); let areaTerm=cross(start,finish); twiceArea+=areaTerm; areaMagnitude+=abs(areaTerm); perimeter+=distance(start,finish); put(base,vertex,17u,visitGeneration); vertex=next; traversed++; if(vertex==root || traversed>count) { break; } }
    if(traversed>count) { flags|=8u; break; }
    if(abs(twiceArea)>TOLERANCE*(1.0+perimeter)) {
      // Every rotated sum uses the same terms. A conservative rounding envelope preserves
      // the original per-root checks when their order could change the tolerance decision.
      let roundingEnvelope=8.0*f32(traversed)*1.1920928955078125e-7*(areaMagnitude+TOLERANCE*(1.0+perimeter));
      if (!(abs(twiceArea)>TOLERANCE*(1.0+perimeter)+roundingEnvelope)) {
        vertex=root; loop { put(base,vertex,17u,0u); vertex=readWord(base,vertex,7u); if(vertex==root) { break; } }
      }
      continue;
    }
    vertex=root;
    loop { required=emit(index,base,vertex,at(base,vertex,time),required); vertex=readWord(base,vertex,7u); if(vertex==root) { break; } }
    vertex=root;
    loop {
      let next=readWord(base,vertex,7u); let start=at(base,vertex,time); let finish=at(base,next,time); let direction=finish-start; let lengthSquared=dot(direction,direction); var keep=lengthSquared>TOLERANCE*TOLERANCE;
      var other=root;
      loop {
        let otherNext=readWord(base,other,7u); let otherStart=at(base,other,time); let otherFinish=at(base,otherNext,time);
        let fraction=dot(otherStart-start,direction)/max(lengthSquared,1e-30);
        if(fraction>TOLERANCE && fraction<1.0-TOLERANCE && abs(cross(otherStart-start,direction))<=TOLERANCE*sqrt(lengthSquared)) { keep=false; }
        if(other<vertex && ((distance(start,otherStart)<=TOLERANCE && distance(finish,otherFinish)<=TOLERANCE) || (distance(start,otherFinish)<=TOLERANCE && distance(finish,otherStart)<=TOLERANCE))) { keep=false; }
        other=otherNext; if(other==root) { break; }
      }
      if(keep) { store(base,vertex,9u,start.x); store(base,vertex,10u,start.y); required=emitRidge(index,base,vertex,finish,required,count,time); }
      vertex=next; if(vertex==root) { break; }
    }
    vertex=root; loop { put(base,vertex,8u,0u); vertex=readWord(base,vertex,7u); if(vertex==root) { break; } }
  }
  var activeCount=0u; for(var vertex=firstActive;vertex<count;vertex=readWord(base,vertex,18u)) { activeCount+=readWord(base,vertex,8u); }
  if(activeCount==0u) { break; }
  var eventTime=3.0e38; var eventVertex=0xffffffffu; var eventEdge=0xffffffffu; var split=false;
  for(var vertex=firstActive;vertex<count;vertex=readWord(base,vertex,18u)) { if(readWord(base,vertex,8u)==0u) { continue; }
    let next=readWord(base,vertex,7u); let delta=at(base,next,0.0)-at(base,vertex,0.0);
    let velocity=vec2f(scalar(base,next,2u)-scalar(base,vertex,2u),scalar(base,next,3u)-scalar(base,vertex,3u)); let denominator=dot(velocity,velocity);
    if(denominator>1e-12) {
      let candidate=-dot(delta,velocity)/denominator;
      if(candidate>=time-TOLERANCE && candidate<eventTime && length(delta+candidate*velocity)<=TOLERANCE*(1.0+length(at(base,vertex,candidate)))) { eventTime=max(time,candidate); eventVertex=vertex; eventEdge=next; split=false; }
    }
  }
  for(var vertex=firstActive;vertex<count;vertex=readWord(base,vertex,18u)) { if(readWord(base,vertex,8u)==0u || cross(normal(base,readWord(base,vertex,4u)),normal(base,readWord(base,vertex,5u)))>=-1e-7) { continue; }
    let origin=at(base,vertex,0.0); let velocity=vec2f(scalar(base,vertex,2u),scalar(base,vertex,3u));
    for(var edge=firstActive;edge<count;edge=readWord(base,edge,18u)) { if(readWord(base,edge,8u)==0u) { continue; } let next=readWord(base,edge,7u);
      if(edge==vertex || next==vertex) { continue; }
      let edgeId=readWord(base,edge,5u); let inward=normal(base,edgeId); let rate=dot(inward,velocity)-1.0;
      if(rate>=-1e-7) { continue; }
      let candidate=(scalar(base,edgeId,13u)-dot(inward,origin))/rate;
      if(candidate<time-TOLERANCE || candidate>=eventTime-TOLERANCE) { continue; }
      let location=origin+candidate*velocity; let start=at(base,edge,candidate); let finish=at(base,next,candidate); let direction=finish-start;
      let fraction=dot(location-start,direction)/dot(direction,direction);
      if(fraction>=-TOLERANCE && fraction<=1.0+TOLERANCE) { eventTime=max(time,candidate); eventVertex=vertex; eventEdge=edge; split=true; }
    }
  }
  if(!captured && ${s(t.offsetDistance)}<=eventTime) { offsetCount=snapshot(index,base,count,${s(t.offsetDistance)}); captured=true; }
  if(eventVertex==0xffffffffu) { flags|=8u; break; }
  if(eventCount>=${this.maximumEvents}u || count+select(1u,2u,split)>SLOTS) { flags|=4u; break; }
  let location=at(base,eventVertex,eventTime); let previous=readWord(base,eventVertex,6u); let next=readWord(base,eventVertex,7u);
  required=emit(index,base,eventVertex,location,required); put(base,eventVertex,8u,0u);
  if(split) {
    let edgeNext=readWord(base,eventEdge,7u); let edgeId=readWord(base,eventEdge,5u);
    initialize(base,count,readWord(base,eventVertex,4u),edgeId,previous,edgeNext,location,eventTime);
    initialize(base,count+1u,edgeId,readWord(base,eventVertex,5u),eventEdge,next,location,eventTime);
    put(base,previous,7u,count); put(base,edgeNext,6u,count); put(base,eventEdge,7u,count+1u); put(base,next,6u,count+1u); count+=2u;
  } else {
    let after=readWord(base,eventEdge,7u); required=emit(index,base,eventEdge,location,required); put(base,eventEdge,8u,0u);
    initialize(base,count,readWord(base,eventVertex,4u),readWord(base,eventEdge,5u),previous,after,location,eventTime);
    put(base,previous,7u,count); put(base,after,6u,count); count++;
  }
  time=eventTime; eventCount++;
}
workspace[workspaceOffset+base]=count;
if(required>${t.segmentCapacity}u) { flags|=2u; }
status[statusOffset+index*4u]=min(required,${t.segmentCapacity}u); status[statusOffset+index*4u+1u]=required; status[statusOffset+index*4u+2u]=offsetCount; status[statusOffset+index*4u+3u]=flags;`}),o(e,{id:`${r}-offset-links`,operation:`GPUVectorStraightSkeleton`,invocationCount:l*c,bindings:[{name:`workspace`,view:m,type:`u32`,access:`read`},{name:`rings`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`polygons`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`links`,view:t.output.offsetLinks,type:`u32`,access:`read_write`}],body:`let polygon=index/${c}u; let vertex=index%${c}u;
let base=${p(`polygon`)};
var previous=0xffffffffu; var next=0xffffffffu;
if(vertex<workspace[workspaceOffset+base]) { previous=workspace[workspaceOffset+base+1u+vertex*19u+15u]; next=workspace[workspaceOffset+base+1u+vertex*19u+16u]; }
links[linksOffset+index*2u]=previous; links[linksOffset+index*2u+1u]=next;`})]}},T=16,E=32,D=64,O={vertexCount:12,rows:1,columns:3},k=[.008,.02,.032,.044,.06],A=.2,j=p({parameters:C,caption:`Skeleton arcs and the inward offset curve of star-shaped polygons.`,buildCache:5,createInputs:({seed:e,world:t})=>{let n=m(f(e),t,{...O,irregularity:.4});return{seed:e,world:t,set:n,restPoint:_((e,t)=>{let r=b(n,e,t);return r?.isInside?r.depth:null},.02,t)}},build(e,t,n){let r=h(e,t.set),i=t.set.count,a=e.allocate(`segments`,`float32x4`,i*D),o=e.allocate(`offset-positions`,`float32x2`,i*80),s=e.allocate(`offset-links`,`uint32x2`,i*80),c=e.allocate(`status`,`uint32x4`,i);e.graph.add(new w({positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view,maximumVertices:T,maximumEvents:E,segmentCapacity:D,offsetDistance:n.offsetDistance,output:{segments:a.view,sourceEdges:e.allocate(`source-edges`,`uint32x2`,i*D).view,offsetPositions:o.view,offsetLinks:s.view,status:c.view}}));let l=e.allocate(`offset-edges`,`uint32x2`,i*80),u=e.allocate(`parked-offsets`,`float32x2`,i*80);return S(e,{id:`offset-edges`,invocationCount:i*80,bindings:[{name:`links`,buffer:s,access:`read`},{name:`status`,buffer:c,access:`read`},{name:`positions`,buffer:o,access:`read`},{name:`edges`,buffer:l,access:`read_write`},{name:`parked`,buffer:u,access:`read_write`}],body:`let isWritten = index % 80u < status[statusOffset + (index / 80u) * 4u + 2u];
  let nextVertex = links[linksOffset + index * 2u + 1u];
  let hasNext = isWritten && nextVertex != 0xffffffffu;
  edges[edgesOffset + index * 2u] = index;
  edges[edgesOffset + index * 2u + 1u] = select(index, (index / 80u) * 80u + nextVertex, hasNext);
  parked[parkedOffset + index * 2u] = select(1000000.0, positions[positionsOffset + index * 2u], isWritten);
  parked[parkedOffset + index * 2u + 1u] = select(1000000.0, positions[positionsOffset + index * 2u + 1u], isWritten);`}),{outputs:{...r,offsetPositions:u,offsetEdges:l,skeleton:x(e,`skeleton`,a)},update:e=>g(r,m(f(t.seed),t.world,{...O,irregularity:e.irregularity}))}},rebuildOn:[`offsetDistance`],interaction:{kind:`reach`,hint:`go deeper inside`,rest:({inputs:e,toUnit:t})=>t(e.restPoint),resolve(e,{inputs:t,values:n}){let r=b(t.set,e.x,e.y),i=r?.isInside?y(k,r.depth):k[v(r?.depth??0,A,k.length)];return{settle:{offsetDistance:i},glyphs:r?[{shape:`line`,from:[e.x,e.y],to:r.point,dashed:!0},{shape:`dot`,at:r.point}]:[],readout:i===n.offsetDistance?`offsetDistance ${i.toFixed(3)}`:`offsetDistance ${n.offsetDistance.toFixed(3)} -> ${i.toFixed(3)}`}}},draw:({inputs:e,outputs:t,theme:n})=>[{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`lines`,segments:t.skeleton,color:[...n.ink,1],radius:1.6},{layer:`segments`,nodes:t.offsetPositions,edges:t.offsetEdges,color:[1,.6,.2,1],radius:2}]});export{j as default};