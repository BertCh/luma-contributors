import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as i}from"./gpu-segment-ring-assembly-BxzljRMn.js";function a(e,t){let{id:a,endpoints:o,groups:s,count:c,frame:l,order:u,owners:d,state:f,removed:p,queue:m,vertexTolerance:h}=t,g=o.length,_=g/2,v=`${i(r(h),!0,0)}
const CONTACT_TOLERANCE:f32=${r(h)};
fn contactPoint(row:u32)->vec2f{return vec2f(endpoints[endpointsOffset+4u*row],endpoints[endpointsOffset+4u*row+1u]);}
fn beforeContactCell(row:u32,group:u32,cellX:u32,cellY:u32)->bool{
 let origin=ringOrigin();let point=contactPoint(row);let x=ringQuantize(point.x,origin.x);let y=ringQuantize(point.y,origin.y);let otherGroup=groups[groupsOffset+row];
 return otherGroup<group || (otherGroup==group && (x<cellX || (x==cellX && y<cellY)));
}
fn firstContactCell(group:u32,cellX:u32,cellY:u32)->u32{
 var low=0u;var high=atomicLoad(&counters[countersOffset+1u]);
 while(low<high){let middle=low+(high-low)/2u;if(beforeContactCell(order[orderOffset+middle],group,cellX,cellY)){low=middle+1u;}else{high=middle;}}
 return low;
}
fn inContactCell(row:u32,group:u32,cellX:u32,cellY:u32)->bool{
 let origin=ringOrigin();let point=contactPoint(row);
 return groups[groupsOffset+row]==group && ringQuantize(point.x,origin.x)==cellX && ringQuantize(point.y,origin.y)==cellY;
}`,y=[{name:`endpoints`,view:o,type:`f32`,access:`read`},{name:`groups`,view:s,type:`u32`,access:`read`},{name:`order`,view:u,type:`u32`,access:`read`},{name:`owners`,view:d,type:`u32`,access:`read`},{name:`state`,view:f,type:`atomic<u32>`,access:`read_write`},{name:`removed`,view:p,type:`atomic<u32>`,access:`read_write`},{name:`counters`,view:m,type:`atomic<u32>`,access:`read_write`}],b=`fn enqueueContactEdge(edge:u32){
 let previous=atomicOr(&removed[removedOffset+edge],2u);
 if(previous==0u){let slot=atomicAdd(&counters[countersOffset+3u],1u);atomicStore(&counters[countersOffset+4u+slot],edge);}
}`;return[n(e,{id:`${a}-contact-queue-clear`,operation:`GPUPolygonize`,invocationCount:1,bindings:[{name:`frame`,view:l,type:`u32`,access:`read`},{name:`count`,view:c,type:`u32`,access:`read`},{name:`queue`,view:m,type:`u32`,access:`read_write`}],body:`queue[queueOffset]=frame[frameOffset];queue[queueOffset+1u]=count[countOffset];queue[queueOffset+2u]=0u;queue[queueOffset+3u]=0u;`}),n(e,{id:`${a}-contact-counts`,operation:`GPUPolygonize`,invocationCount:g,bindings:y,declarations:v,body:`var neighbors=0u;
 let total=atomicLoad(&counters[countersOffset+1u]);
 if(index<total && owners[ownersOffset+index/2u]==index/2u && atomicLoad(&removed[removedOffset+index/2u])==0u){
  let position=contactPoint(index);let origin=ringOrigin();let group=groups[groupsOffset+index];let ownX=ringQuantize(position.x,origin.x);let ownY=ringQuantize(position.y,origin.y);
  for(var deltaY=-1;deltaY<=1;deltaY++){for(var deltaX=-1;deltaX<=1;deltaX++){
   let cellX=u32(i32(ownX)+deltaX);let cellY=u32(i32(ownY)+deltaY);var slot=firstContactCell(group,cellX,cellY);
   while(slot<total){let candidate=order[orderOffset+slot];if(!inContactCell(candidate,group,cellX,cellY)){break;}
    let edge=candidate/2u;
    if(edge!=index/2u && owners[ownersOffset+edge]==edge && atomicLoad(&removed[removedOffset+edge])==0u && all(abs(contactPoint(candidate)-position)<=vec2f(CONTACT_TOLERANCE))){neighbors++;}
    slot++;
   }
  }}
 }
 atomicStore(&state[stateOffset+index],neighbors);`}),n(e,{id:`${a}-contact-seed`,operation:`GPUPolygonize`,invocationCount:_,bindings:[{name:`owners`,view:d,type:`u32`,access:`read`},{name:`state`,view:f,type:`atomic<u32>`,access:`read_write`},{name:`removed`,view:p,type:`atomic<u32>`,access:`read_write`},{name:`counters`,view:m,type:`atomic<u32>`,access:`read_write`}],declarations:b,body:`if(owners[ownersOffset+index]!=index || atomicLoad(&removed[removedOffset+index])!=0u){return;}
 if(atomicLoad(&state[stateOffset+2u*index])==0u || atomicLoad(&state[stateOffset+2u*index+1u])==0u){enqueueContactEdge(index);}`}),n(e,{id:`${a}-peel-direct`,operation:`GPUPolygonize`,invocationCount:64,workgroupSize:64,guardIndex:!1,bindings:y,declarations:`${v}\n${b}
const CONTACT_LANE_COUNT:u32=64u;
var<workgroup> directPeelEdge:u32;`,body:`loop {
 if(localInvocationIndex==0u){
  let head=atomicLoad(&counters[countersOffset+2u]);let tail=atomicLoad(&counters[countersOffset+3u]);
  directPeelEdge=0xffffffffu;
  if(head<tail){let edge=atomicLoad(&counters[countersOffset+4u+head]);atomicStore(&counters[countersOffset+2u],head+1u);atomicStore(&removed[removedOffset+edge],1u);directPeelEdge=edge;}
 }
 storageBarrier();
 let edge=workgroupUniformLoad(&directPeelEdge);if(edge==0xffffffffu){break;}
 let total=atomicLoad(&counters[countersOffset+1u]);let origin=ringOrigin();
 for(var side=0u;side<2u;side++){
  let endpoint=2u*edge+side;let position=contactPoint(endpoint);let group=groups[groupsOffset+endpoint];let ownX=ringQuantize(position.x,origin.x);let ownY=ringQuantize(position.y,origin.y);
  for(var deltaY=-1;deltaY<=1;deltaY++){for(var deltaX=-1;deltaX<=1;deltaX++){
   let cellX=u32(i32(ownX)+deltaX);let cellY=u32(i32(ownY)+deltaY);var slot=firstContactCell(group,cellX,cellY)+localInvocationIndex;
   while(slot<total){let candidate=order[orderOffset+slot];if(!inContactCell(candidate,group,cellX,cellY)){break;}
    let otherEdge=candidate/2u;
    if(otherEdge!=edge && owners[ownersOffset+otherEdge]==otherEdge && atomicLoad(&removed[removedOffset+otherEdge])!=1u && all(abs(contactPoint(candidate)-position)<=vec2f(CONTACT_TOLERANCE))){
     let previous=atomicSub(&state[stateOffset+candidate],1u);if(previous==1u){enqueueContactEdge(otherEdge);}
    }
    slot+=CONTACT_LANE_COUNT;
   }
  }}
 }
 storageBarrier();workgroupBarrier();
}`})]}function o(o,s){let{id:c,endpoints:l,groups:u,count:d,vertexTolerance:f,candidateCounts:p}=s,m=l.length,h=m/2,g=(t,n,r)=>e(o,`${c}-${t}`,n,r),_=g(`endpoint-keys-x`,`uint32`,m),v=g(`endpoint-keys-y`,`uint32`,m),y=g(`frame`,`uint32`,1),b=g(`endpoint-order`,`uint32`,m),x=g(`vertex-rows`,`uint32`,m),S=g(`first-rows`,`uint32`,h),C=g(`last-rows`,`uint32`,h),w=g(`edge-order`,`uint32`,h),T=g(`owners`,`uint32`,h),E=g(`vertex-state`,`uint32`,2*m),D=g(`leaf-queue`,`uint32`,Math.max(m,h+4)),O=g(`removed`,`uint32`,h),k=g(`face-endpoints`,`float32x4`,m),A=(e,t)=>n(o,{id:`${c}-${e}`,operation:`GPUPolygonize`,...t}),j=t(o,{id:`${c}-endpoint-sort`,operation:`GPUPolygonize`,algorithm:`radix`,indices:b,indicesAreIdentity:!0,keys:[{view:u,keyBits:32},{view:_,keyBits:32},{view:v,keyBits:32}]}),M=t(o,{id:`${c}-edge-sort`,operation:`GPUPolygonize`,algorithm:`radix`,indices:w,indicesAreIdentity:!0,keys:[{view:S,keyBits:32},{view:C,keyBits:32}]}),N=[A(`frame-clear`,{invocationCount:1,bindings:[{name:`counters`,view:y,type:`u32`,access:`read_write`}],body:`counters[countersOffset]=0u;`}),A(`endpoint-keys`,{invocationCount:m,bindings:[{name:`endpoints`,view:l,type:`f32`,access:`read`},{name:`count`,view:d,type:`u32`,access:`read`},{name:`counters`,view:y,type:`u32`,access:`read`},{name:`keysX`,view:_,type:`u32`,access:`read_write`},{name:`keysY`,view:v,type:`u32`,access:`read_write`},{name:`order`,view:b,type:`u32`,access:`read_write`},{name:`parents`,view:x,type:`u32`,access:`read_write`}],declarations:i(r(f),!1,0),body:`order[orderOffset+index]=index;
  var cellX=0xffffffffu;var cellY=0xffffffffu;var parent=0xffffffffu;
  if(index<count[countOffset]) {
    cellX=ringQuantize(endpoints[endpointsOffset+index*4u],0.0);
    cellY=ringQuantize(endpoints[endpointsOffset+index*4u+1u],0.0);
    parent=index;
  }
  keysX[keysXOffset+index]=cellX;keysY[keysYOffset+index]=cellY;
  parents[parentsOffset+index]=parent;`}),...j.nodes,A(`vertices`,{invocationCount:m,bindings:[{name:`endpoints`,view:l,type:`f32`,access:`read`},{name:`groups`,view:u,type:`u32`,access:`read`},{name:`count`,view:d,type:`u32`,access:`read`},{name:`keysX`,view:_,type:`u32`,access:`read`},{name:`keysY`,view:v,type:`u32`,access:`read`},{name:`order`,view:j.sortedIndices,type:`u32`,access:`read`},{name:`parents`,view:x,type:`atomic<u32>`,access:`read_write`},...p?[{name:`candidateCounts`,view:p,type:`u32`,access:`read_write`}]:[]],declarations:`const TOLERANCE:f32=${r(f)};
fn point(row:u32)->vec2f {return vec2f(endpoints[endpointsOffset+row*4u],endpoints[endpointsOffset+row*4u+1u]);}
fn findRoot(vertex:u32)->u32 {
  var root=vertex;var parent=atomicLoad(&parents[parentsOffset+root]);
  while(parent!=root) {root=parent;parent=atomicLoad(&parents[parentsOffset+root]);}
  return root;
}
fn joinVertices(first:u32,second:u32) {
  var left=first;var right=second;
  loop {
    left=findRoot(left);right=findRoot(right);
    if(left==right) {return;}
    let upper=max(left,right);let lower=min(left,right);
    let previous=atomicMin(&parents[parentsOffset+upper],lower);
    if(previous==upper) {return;}
    left=previous;right=lower;
  }
}
fn beforeCell(row:u32,group:u32,cellX:u32,cellY:u32)->bool {
  let candidateGroup=groups[groupsOffset+row];
  let candidateX=keysX[keysXOffset+row];let candidateY=keysY[keysYOffset+row];
  return candidateGroup<group || (candidateGroup==group && (candidateX<cellX || (candidateX==cellX && candidateY<cellY)));
}`,body:`let total=count[countOffset];
  var visits=0u;
  if(index<total) {
    let position=point(index);let group=groups[groupsOffset+index];
    let ownX=keysX[keysXOffset+index];let ownY=keysY[keysYOffset+index];
    // Matching vertices lie in the same or adjacent cells on each axis.
    for(var deltaY=-1;deltaY<=1;deltaY++) {
      for(var deltaX=-1;deltaX<=1;deltaX++) {
        let cellX=u32(i32(ownX)+deltaX);let cellY=u32(i32(ownY)+deltaY);
        var low=0u;var high=total;
        while(low<high) {
          let middle=low+(high-low)/2u;
          if(beforeCell(order[orderOffset+middle],group,cellX,cellY)) {low=middle+1u;} else {high=middle;}
        }
        var slot=low;
        while(slot<total) {
          let candidate=order[orderOffset+slot];
          if(groups[groupsOffset+candidate]!=group || keysX[keysXOffset+candidate]!=cellX || keysY[keysYOffset+candidate]!=cellY) {break;}
          visits++;
          if(candidate>index && all(point(candidate)==position)) {joinVertices(index,candidate);}
          slot++;
        }
      }
    }
  }
  ${p?`candidateCounts[candidateCountsOffset+index]=visits;`:``}`}),...Array.from({length:Math.ceil(Math.log2(Math.max(m,2)))},(e,t)=>A(`compress-${t}`,{invocationCount:m,bindings:[{name:`parents`,view:x,type:`atomic<u32>`,access:`read_write`},{name:`count`,view:d,type:`u32`,access:`read`}],body:`if(index>=count[countOffset]) {return;}
  let parent=atomicLoad(&parents[parentsOffset+index]);
  let ancestor=atomicLoad(&parents[parentsOffset+parent]);
  atomicMin(&parents[parentsOffset+index],ancestor);`})),A(`edge-keys`,{invocationCount:h,bindings:[{name:`endpoints`,view:l,type:`f32`,access:`read`},{name:`vertices`,view:x,type:`u32`,access:`read`},{name:`first`,view:S,type:`u32`,access:`read_write`},{name:`last`,view:C,type:`u32`,access:`read_write`},{name:`order`,view:w,type:`u32`,access:`read_write`}],body:`let firstVertex=vertices[verticesOffset+2u*index];var lastVertex=vertices[verticesOffset+2u*index+1u];
  let start=vec2f(endpoints[endpointsOffset+8u*index],endpoints[endpointsOffset+8u*index+1u]);
  let end=vec2f(endpoints[endpointsOffset+8u*index+4u],endpoints[endpointsOffset+8u*index+5u]);
  if(all(abs(start-end)<=vec2f(${r(f)}))) {lastVertex=firstVertex;}
  first[firstOffset+index]=min(firstVertex,lastVertex);last[lastOffset+index]=max(firstVertex,lastVertex);order[orderOffset+index]=index;`}),...M.nodes,A(`clear`,{invocationCount:2*m,bindings:[{name:`state`,view:E,type:`u32`,access:`read_write`},{name:`removed`,view:O,type:`u32`,access:`read_write`}],body:`state[stateOffset+index]=0u;
  if(index<${h}u) {removed[removedOffset+index]=0u;}`}),A(`degrees`,{invocationCount:h,bindings:[{name:`first`,view:S,type:`u32`,access:`read`},{name:`last`,view:C,type:`u32`,access:`read`},{name:`order`,view:M.sortedIndices,type:`u32`,access:`read`},{name:`owners`,view:T,type:`u32`,access:`read_write`},{name:`state`,view:E,type:`atomic<u32>`,access:`read_write`},{name:`removed`,view:O,type:`u32`,access:`read_write`}],body:`let firstVertex=first[firstOffset+index];let lastVertex=last[lastOffset+index];
  var owner=0xffffffffu;
  if(firstVertex!=0xffffffffu) {
    var low=0u;var high=${h}u;
    while(low<high) {
      let middle=low+(high-low)/2u;let candidate=order[orderOffset+middle];
      let before=first[firstOffset+candidate]<firstVertex || (first[firstOffset+candidate]==firstVertex && last[lastOffset+candidate]<lastVertex);
      if(before) {low=middle+1u;} else {high=middle;}
    }
    owner=order[orderOffset+low];
    // An edge whose ends are identified by tolerance contributes no degree.
    // Retain its source row as a dangle and allow the remaining fringe to peel.
    if(firstVertex==lastVertex) {
      if(owner==index) {removed[removedOffset+index]=1u;}
    } else if(owner==index) {
      atomicAdd(&state[stateOffset+firstVertex],1u);atomicAdd(&state[stateOffset+lastVertex],1u);
      atomicAdd(&state[stateOffset+${m}u+firstVertex],index+1u);
      atomicAdd(&state[stateOffset+${m}u+lastVertex],index+1u);
    }
  }
  owners[ownersOffset+index]=owner;`}),A(`peel`,{invocationCount:1,bindings:[{name:`vertices`,view:x,type:`u32`,access:`read`},{name:`state`,view:E,type:`u32`,access:`read_write`},{name:`queue`,view:D,type:`u32`,access:`read_write`},{name:`removed`,view:O,type:`u32`,access:`read_write`},{name:`count`,view:d,type:`u32`,access:`read`}],body:`let total=count[countOffset];
  var head=0u;var tail=0u;
  for(var vertex=0u;vertex<total;vertex++) {
    if(state[stateOffset+vertex]==1u) {queue[queueOffset+tail]=vertex;tail++;}
  }
  while(head<tail) {
    let vertex=queue[queueOffset+head];head++;
    if(state[stateOffset+vertex]!=1u) {continue;}
    let edge=state[stateOffset+${m}u+vertex] - 1u;
    if(removed[removedOffset+edge]!=0u) {continue;}
    removed[removedOffset+edge]=1u;
    for(var side=0u;side<2u;side++) {
      let endpoint=vertices[verticesOffset+edge*2u+side];
      state[stateOffset+endpoint]=state[stateOffset+endpoint] - 1u;
      state[stateOffset+${m}u+endpoint]=state[stateOffset+${m}u+endpoint] - (edge+1u);
      if(state[stateOffset+endpoint]==1u) {queue[queueOffset+tail]=endpoint;tail++;}
    }
  }`}),A(`face-endpoints`,{invocationCount:m,bindings:[{name:`endpoints`,view:l,type:`f32`,access:`read`},{name:`owners`,view:T,type:`u32`,access:`read`},{name:`removed`,view:O,type:`u32`,access:`read`},{name:`output`,view:k,type:`f32`,access:`read_write`}],body:`let owner=owners[ownersOffset+index/2u];
  var peeled=false;
  if(owner!=0xffffffffu) {peeled=removed[removedOffset+owner]!=0u;}
  let base=endpointsOffset+index*4u;let destination=outputOffset+index*4u;
  output[destination]=endpoints[base];output[destination+1u]=endpoints[base+1u];
  output[destination+2u]=select(endpoints[base+2u],endpoints[base],peeled);
  output[destination+3u]=select(endpoints[base+3u],endpoints[base+1u],peeled);`})];if(f>0){let e=a(o,{id:c,endpoints:l,groups:u,count:d,frame:y,order:j.sortedIndices,owners:T,state:E,removed:O,queue:D,vertexTolerance:f}),t=N.findIndex(e=>e.id===`${c}-peel`);N.splice(t,1,...e)}return{nodes:N,endpoints:k}}export{o as t};