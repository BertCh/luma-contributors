import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{N as t,O as n,P as r,_ as i,j as a,v as o,w as s,y as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l,t as u}from"./raster-component-forest-D3t3vqRS.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{t as m}from"./gpu-raster-DyQ7IG51.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as g,n as _}from"./raster-grid-metadata-DO6MhI3g.js";import{r as v}from"./raster-storage-preflight-7PdhsIKy.js";import{i as y,n as b,r as x,t as S}from"./gpu-raster-connected-components-BLCp_rCD.js";import{t as C}from"./gpu-reduction-3lRYdrui.js";import{d as w,m as T,s as E,t as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as O}from"./raster-band-CkYV6eRc.js";import{t as k}from"./gpu-raster-grid-Czdi1kaA.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as j,N as ee}from"./pointer-overlay-BrluZLp7.js";import{Xc as M}from"./entry-preview-BpX85BBF.js";import{t as N}from"./bands-B1XJ904f.js";import{a as te,i as P}from"./gestures-1xRYRQUE.js";import{t as F}from"./labels-DCti69jO.js";var I=67108863;function L(o,s,c,l){if(s===void 0&&c===void 0)return;e(o,s!==void 0&&c!==void 0,`informationGain and output.informationGain must both be supplied to score frontiers`),e(o,typeof s==`object`&&!!s,`informationGain must be an object with rayOffsets, maximumRayOffset and sensorRule`),e(o,typeof c==`object`&&!!c,`output.informationGain must be an object with score destinations and status`);let u=f(s,[`rayOffsets`,`maximumRayOffset`,`sensorRule`]),{rayOffsets:d,maximumRayOffset:m,sensorRule:g}=u,_={id:o,contributor:`GPURasterOccupancyFrontiers`};a(d,[`sint32x2`],_,`informationGain.rayOffsets`),i(o,`informationGain.rayOffsets.length`,d.length,1,256),i(o,`informationGain.maximumRayOffset`,m,1,64),e(o,g===`through-unknown`||g===`first-unknown`,`informationGain.sensorRule must be 'through-unknown' or 'first-unknown'`);let v=l.ids.length;n(o,`output.frontiers capacity with informationGain`,v,I);let{visibleUnknownCellCount:y,bestRepresentative:b,status:x}=f(c,[`visibleUnknownCellCount`,`bestRepresentative`,`status`]),S=`output.informationGain.status`;e(o,typeof x==`object`&&!!x,`${S} must be an object containing one-row uint32 views`);let C=p(o,x,[`complete`,`invalidCount`],S),w={[`${S}.complete`]:C.complete,[`${S}.invalidCount`]:C.invalidCount},T=`output.informationGain.visibleUnknownCellCount`;a(y,[`uint32`],_,T),t(o,T,y,v);for(let[e,n]of Object.entries({"output.informationGain.bestRepresentative":b,...w}))a(n,[`uint32`],_,e),t(o,e,n,1);return h(o,w,{strictAlignedBindings:!0}),r(o,w,{"output.frontiers.status.complete":l.status.complete}),v>0&&r(o,{[T]:y},{"output.frontiers.ids":l.ids,"output.frontiers.status.count":l.status.count}),{...u,output:{visibleUnknownCellCount:y,bestRepresentative:b,status:C}}}function R(e){let t=e*2+1;return Math.ceil(t*t/32)}function z(e){return e===0?2:13}var B=`GPURasterOccupancyFrontiers`,V=`${u}u`,H=256,U=H*3;function W(e,t,r,i,a){let o=Uint32Array.BYTES_PER_ELEMENT,s=R(a.maximumRayOffset)+1;if(n(t,`informationGain workgroup storage bytes`,(i>0?Math.max(s,U):1)*o,e.device.limits.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`),i!==0){v(e,t,[],{"informationGain occupancy states":r*o,"informationGain score and rank column":i*o});for(let[n,r]of[[i*64,64],[i,H]])T(e,{id:t,operation:`${t} informationGain output.frontiers capacity`,bindings:[],invocationCount:n,workgroupSize:r})}}function G(e,t,n,r,i,a){let{rayOffsets:o,output:s}=i,{status:c,bestRepresentative:l,visibleUnknownCellCount:u}=s,f=q(i),p=E(e,{id:`${t}-information-gain-status`,operation:B,variant:`sensor-completeness`,bindings:[w(`rayOffsets`,o),w(`regionComplete`,r.status.complete),w(`scoreComplete`,c.complete,`read_write`),w(`invalidCount`,c.invalidCount,`read_write`)],invocationCount:64,workgroupSize:64,guardIndex:!1,declarations:`${f}\nvar<workgroup> invalidRayCount: atomic<u32>;`,body:`for (var rayIndex = localInvocationIndex;
       rayIndex < RAY_COUNT; rayIndex += 64u) {
    if (!isBoundedRay(getRayOffset(rayIndex))) { atomicAdd(&invalidRayCount, 1u); }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let rejectedRays = atomicLoad(&invalidRayCount);
    invalidCount[invalidCountOffset] = rejectedRays;
    let complete = rejectedRays == 0u && regionComplete[regionCompleteOffset] == 1u;
    scoreComplete[scoreCompleteOffset] = select(0u, 1u, complete);
  }`});if(!a)return[p,D(e,{id:`${t}-information-gain-best`,operation:B,view:l,type:`u32`,value:V})];let m=r.ids.length,h=`${t}-internal-information-gain`,g=d(e,`${h}-rows`,`uint32`,m),_=d(e,`${h}-maximum`,`uint32`,1);return[p,K(e,t,n,r,i,a,g,f),...new C({id:`${h}-max-score`,input:g,output:_,operation:`max`}).getCommandNodes(e),E(e,{id:`${t}-information-gain-publish`,operation:B,variant:`scores-and-winning-candidates`,bindings:[w(`representatives`,r.ids),w(`count`,r.status.count),w(`maximumScore`,_),w(`rowScratch`,g,`read_write`),w(`visibleUnknownCellCount`,u,`read_write`)],invocationCount:m,body:`var candidate = ${V};
  if (index < count[countOffset]) {
    let score = rowScratch[rowScratchOffset + index];
    visibleUnknownCellCount[visibleUnknownCellCountOffset + index] = score;
    if (score == maximumScore[maximumScoreOffset]) {
      candidate = representatives[representativesOffset + index];
    }
  }
  rowScratch[rowScratchOffset + index] = candidate;`}),...new C({id:`${h}-best`,input:g,output:l,operation:`min`}).getCommandNodes(e)]}function K(e,t,n,r,i,a,o,s){let{width:c,height:l}=n,{rayOffsets:u,maximumRayOffset:d,sensorRule:f}=i,p=R(d),m=d*2+1;return E(e,{id:`${t}-information-gain-rays`,operation:B,variant:f,bindings:[w(`rayOffsets`,u),w(`representatives`,r.ids),w(`count`,r.status.count),w(`occupancyStates`,a),w(`rowScratch`,o,`read_write`)],invocationCount:r.ids.length*64,workgroupSize:64,guardIndex:!1,declarations:`${s}
// WGSL initializes workgroup variables to zero independently for each representative and replay.
var<workgroup> seenUnknown: array<atomic<u32>, ${p}>;
var<workgroup> visibleCount: atomic<u32>;

fn traceRay(origin: vec2i, endpointOffset: vec2i) {
  let extent = abs(endpointOffset);
  let direction = sign(endpointOffset);
  var crossed = vec2i(0);
  // Compare crossing times (2 * crossed + 1) / (2 * extent) by cross multiplication.
  var crossingOrder = vec2i(extent.y, extent.x);
  for (var crossing = 0i; crossing < 2i * MAXIMUM_RAY_OFFSET; crossing++) {
    if (all(crossed == extent)) { break; }
    let crossColumn = crossed.x < extent.x && (crossed.y == extent.y || crossingOrder.x <= crossingOrder.y);
    let crossRow = crossed.y < extent.y && (crossed.x == extent.x || crossingOrder.y <= crossingOrder.x);
    if (crossColumn) {
      crossed.x += 1i;
      crossingOrder.x += 2i * extent.y;
    }
    if (crossRow) {
      crossed.y += 1i;
      crossingOrder.y += 2i * extent.x;
    }
    let relativeCell = crossed * direction;
    let cell = origin + relativeCell;
    if (any(cell < vec2i(0)) || any(cell >= vec2i(${c}i, ${l}i))) { break; }
    let cellIndex = u32(cell.y) * ${c}u + u32(cell.x);
    let state = occupancyStates[occupancyStatesOffset + cellIndex];
    if (state == 2u) {
      let localCell = vec2u(relativeCell + vec2i(MAXIMUM_RAY_OFFSET));
      let bitIndex = localCell.y * ${m}u + localCell.x;
      let bit = 1u << (bitIndex % 32u);
      let previous = atomicOr(&seenUnknown[bitIndex / 32u], bit);
      if ((previous & bit) == 0u) { atomicAdd(&visibleCount, 1u); }
      ${f===`first-unknown`?`break;`:``}
    } else if (state != 1u) {
      break;
    }
  }
}`,body:`if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  if (workgroupIndex < count[countOffset]) {
    let representative = representatives[representativesOffset + workgroupIndex];
    let origin = vec2i(i32(representative % ${c}u), i32(representative / ${c}u));
    for (var rayIndex = localInvocationIndex;
         rayIndex < RAY_COUNT; rayIndex += 64u) {
      let endpointOffset = getRayOffset(rayIndex);
      if (isBoundedRay(endpointOffset)) { traceRay(origin, endpointOffset); }
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    rowScratch[rowScratchOffset + workgroupIndex] = atomicLoad(&visibleCount);
  }`})}function q({rayOffsets:e,maximumRayOffset:t}){return`const RAY_COUNT = ${e.length}u;
const MAXIMUM_RAY_OFFSET = ${t}i;
fn getRayOffset(rayIndex: u32) -> vec2i {
  let word = rayOffsetsOffset + rayIndex * 2u;
  return vec2i(rayOffsets[word], rayOffsets[word + 1u]);
}
fn isBoundedRay(endpointOffset: vec2i) -> bool {
  return all(endpointOffset >= vec2i(-MAXIMUM_RAY_OFFSET)) &&
    all(endpointOffset <= vec2i(MAXIMUM_RAY_OFFSET));
}`}var J=4294967295;function ne(e){let t=new Uint32Array(2);return e!==void 0&&(i(`getGPURasterOccupancyFrontiersParameterValues`,`noDataValue`,e,0,J),t[0]=1,t[1]=e),t}var Y=`GPURasterOccupancyFrontiers`;function re(e,t,n,r,i,a,o,s){let{width:c,height:l}=n,{validity:d,noDataValue:f}=r,p=r.format===`sint32`,m=p?`i32`:`u32`,h=o?`((parameters[parametersOffset + 0u] & 1u) != 0u &&
     occupancyValue == parameters[parametersOffset + 1u])`:f===void 0?void 0:`occupancyValue == ${f}u`,g=[...p?[]:[`occupancyValue == 4294967295u`],...h?[h]:[],...d?[`observed[observedOffset + cellIndex] == 0u`]:[]].join(` || `)||`false`,_=p?`occupancyValue < 0i`:`occupancyValue == 0u`;return E(e,{id:`${t}-classify`,operation:Y,variant:`${r.format}-${i===4?`four-neighbors`:`eight-neighbors`}${s?`-occupancy-states`:``}`,bindings:[{name:`occupancy`,view:r.storage.values,type:m,access:`read`},...d?[{name:`observed`,view:d,type:`u32`,access:`read`}]:[],...o?[{name:`parameters`,view:o,type:`u32`,access:`read`}]:[],{name:`classes`,view:a,type:`u32`,access:`read_write`},...s?[{name:`occupancyStates`,view:s,type:`u32`,access:`read_write`}]:[]],invocationCount:a.length,declarations:`
fn isUnknown(cellIndex: u32, occupancyValue: ${m}) -> bool {
  return ${g};
}

fn isUnknownAt(column: i32, row: i32) -> bool {
  if (column < 0 || column >= ${c}i || row < 0 || row >= ${l}i) {
    return false;
  }
  let cellIndex = u32(row) * ${c}u + u32(column);
  return isUnknown(cellIndex, occupancy[occupancyOffset + cellIndex]);
}`,body:`let occupancyValue = occupancy[occupancyOffset + index];
  let column = i32(index % ${c}u);
  let row = i32(index / ${c}u);${s?`
  let cellUnknown = isUnknown(index, occupancyValue);`:``}
  let frontier = ${_} &&
    !${s?`cellUnknown`:`isUnknown(index, occupancyValue)`} &&
    (isUnknownAt(column - 1, row) || isUnknownAt(column + 1, row) ||
     isUnknownAt(column, row - 1) || isUnknownAt(column, row + 1)${i===8?` || isUnknownAt(column - 1, row - 1) || isUnknownAt(column + 1, row - 1) ||
     isUnknownAt(column - 1, row + 1) || isUnknownAt(column + 1, row + 1)`:``});
  classes[classesOffset + index] = select(${u}u, 1u, frontier);${s?`\n  occupancyStates[occupancyStatesOffset + index] = select(select(0u, 1u, ${_}), 2u, cellUnknown);`:``}`})}function ie(e,t,n,r){let{ids:i,status:a}=n;return E(e,{id:`${t}-source-ids`,operation:Y,variant:r?`gather-source-ids`:`representative-source-ids`,bindings:[{name:`count`,view:a.count,type:`u32`,access:`read`},{name:`representatives`,view:i,type:`u32`,access:`read`},...r?[{name:`inputIds`,view:r,type:`u32`,access:`read`}]:[],{name:`sourceIds`,view:n.sourceIds,type:`u32`,access:`read_write`}],invocationCount:i.length,body:`if (index < count[countOffset]) {
    let representative = representatives[representativesOffset + index];
    sourceIds[sourceIdsOffset + index] = ${r?`inputIds[inputIdsOffset + representative]`:`representative`};
  }`})}var X=[`count`,`requiredCount`,`overflow`,`componentCount`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`],ae=class{id;estimatedCommandNodeCount;grid;input;sourceIds;parameters;connectivity;maximumIterations;output;informationGain;views;constructor(t){let r=f(t,[`id`,`grid`,`input`,`sourceIds`,`parameters`,`connectivity`,`maximumIterations`,`informationGain`,`output`]),{id:a=`raster-occupancy-frontiers`,connectivity:u,sourceIds:d,parameters:p}=r,_=r.maximumIterations??32,v=oe(a,r.grid),b=g(a,v);n(a,`grid cell count`,b,x),e(a,u===4||u===8,`connectivity must be 4 or 8`),i(a,`maximumIterations`,_,1,l);let S=se(a,r.input);new m({id:`${a} input`,metadata:v,bands:[S]}),d!==void 0&&Z(a,`sourceIds`,d,b),p!==void 0&&(e(a,S.format===`uint32`,`parameters require uint32 occupancy`),Z(a,`parameters`,p,2));let C=ce(a,r.output),{labels:w,validity:T,frontiers:E}=C;c(a,E,`output.frontiers`);let D=E.ids.length;i(a,`output.frontiers capacity`,D,0,b),Z(a,`output.labels`,w,b),Z(a,`output.validity`,T,b),Z(a,`output.frontiers.cellCount`,E.cellCount,D),Z(a,`output.frontiers.sourceIds`,E.sourceIds,D);let O=Object.fromEntries(X.map(e=>[`output.frontiers.status.${e}`,E.status[e]]));for(let[e,t]of Object.entries(O))Z(a,e,t,1);let k=L(a,r.informationGain,C.informationGain,E),A={"input.storage.values":S.storage.values,"input.validity":S.validity,sourceIds:d,parameters:p,"informationGain.rayOffsets":k?.rayOffsets},j={"output.labels":w,"output.validity":T,"output.frontiers.ids":E.ids,"output.frontiers.cellCount":E.cellCount,"output.frontiers.sourceIds":E.sourceIds,...O,"output.informationGain.visibleUnknownCellCount":k?.output.visibleUnknownCellCount,"output.informationGain.bestRepresentative":k?.output.bestRepresentative,"output.informationGain.status.complete":k?.output.status.complete,"output.informationGain.status.invalidCount":k?.output.status.invalidCount};s(a,j,A),h(a,j,{separateDispatches:!0}),le(a,C),this.id=a,this.grid=v,this.input=S,this.sourceIds=d,this.parameters=p,this.connectivity=u,this.maximumIterations=_,this.output={labels:w,validity:T,frontiers:E},this.informationGain=k,this.views=[...Object.values(A),...Object.values(j)],this.estimatedCommandNodeCount=y(b,_,D>0,!1)+1+Number(D>0)+(k?z(D):0),o(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,input:r,sourceIds:i,parameters:a,output:o,connectivity:s,maximumIterations:c}=this,{informationGain:l}=this,{frontiers:u,labels:f,validity:p}=o,m=f.length,h=u.ids.length;b(e,t,n,s,this.views),v(e,t,[],{"component measurement column":Math.max(1,h)*Uint32Array.BYTES_PER_ELEMENT}),l&&W(e,t,m,h,l);let g=d(e,`${t}-classes`,`uint32`,m),_=l&&h>0?d(e,`${t}-internal-information-gain-states`,`uint32`,m):void 0,y=n=>d(e,`${t}-${n}`,`uint32`,h),x=new S({id:`${t}-components`,grid:n,input:{id:`frontier-classes`,format:`uint32`,storage:{kind:`buffer`,values:g}},connectivity:s,maximumIterations:c,output:{labels:f,validity:p,components:{ids:u.ids,cellCount:u.cellCount,status:u.status,classValues:y(`class-values`),minimumColumn:y(`minimum-column`),minimumRow:y(`minimum-row`),maximumColumn:y(`maximum-column`),maximumRow:y(`maximum-row`),touchesRasterEdge:y(`touches-raster-edge`)}}}).getCommandNodes(e);return[re(e,t,n,r,s,g,a,_),...x,...h>0?[ie(e,t,u,i)]:[],...l?G(e,t,n,u,l,_):[]]}};function oe(t,n){e(t,n!=null,`grid must describe a positive raster extent`);let r=f(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);return e(t,Array.isArray(r.affine)&&r.affine.length===6&&r.affine.every(Number.isFinite),`grid affine must be six finite values`),_(r)}function se(t,n){e(t,n!=null,`input must be a buffer-backed occupancy band`);let r=f(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),i=r.storage?.kind;e(t,i===`buffer`,`input.storage.kind must be buffer`),e(t,r.format===`uint32`||r.format===`sint32`,`input.format must be uint32 or sint32`),e(t,(r.scale??1)===1&&(r.offset??0)===0,`input.scale and input.offset must be identity (1 and 0)`);let{values:a}=f(r.storage,[`values`]);return e(t,a!=null,`input.storage.values must contain packed ${r.format} samples`),r.format===`sint32`?(e(t,r.noDataValue===void 0,`sint32 occupancy uses input.validity for nodata`),e(t,a.format===`sint32`,`sint32 occupancy requires sint32 samples`),{...r,format:`sint32`,storage:{kind:i,values:a}}):(e(t,a.format===`uint32`,`uint32 occupancy requires uint32 samples`),{...r,format:`uint32`,storage:{kind:i,values:a}})}function ce(t,n){e(t,n!=null,`output must contain labels, validity and frontiers`);let r=f(n,[`labels`,`validity`,`frontiers`,`informationGain`]);e(t,r.frontiers!=null,`output.frontiers must contain table columns and status`);let i=f(r.frontiers,[`ids`,`cellCount`,`sourceIds`,`status`]);e(t,i.status!=null,`output.frontiers.status must contain one-row uint32 views`);let a=p(t,i.status,X,`output.frontiers.status`);return{...r,frontiers:{...i,status:a}}}function Z(e,n,r,i){a(r,[`uint32`],{id:e,contributor:`GPURasterOccupancyFrontiers`},n),t(e,n,r,i)}function le(e,t){let{frontiers:n,validity:i}=t,{count:a,requiredCount:o,overflow:s,componentCount:c,complete:l,converged:u,iterationCount:d,iterationLimitReached:f}=n.status,p={"output.frontiers.status.count":a,"output.frontiers.status.overflow":s,"output.frontiers.status.componentCount":c,"output.frontiers.status.complete":l,"output.frontiers.status.iterationLimitReached":f},m={"output.frontiers.status.converged":u},g={"output.frontiers.status.requiredCount":o};h(e,p,{strictAlignedBindings:!0}),r(e,p,{...m,...g}),r(e,{"output.validity":i},g),r(e,{"output.frontiers.status.iterationCount":d},m),n.ids.length>0&&r(e,{"output.frontiers.sourceIds":n.sourceIds},{"output.frontiers.ids":n.ids,"output.frontiers.status.count":a})}var Q=9,$=[`..... ..... ..... .....`,`..... ..... ..... .....`,`..??? ?.... ..### ##...`,`..??? ??... ..#?? ?#...`,`..??? ??... ..#?? ?#...`,`....? ?.... ..### ##...`,`..... ..... ..... .....`,`..... nnnnn ..... .....`,`..... nnnnn ..... .....`,`..... .nnnn n.... ??...`,`..... ..nnn n.... ???..`,`..... ..... ..... .??..`,`..... ..... ..... .....`,`..... ..... ..... .....`],ue={".":0,"#":1,"?":J,n:Q},de=A({parameters:M,rebuildOn:[`connectivity`,`occupancyFormat`],buildCache:4,caption:`Colors mark free cells along unknown space. Walls enclose the pocket at upper right.`,createInputs({world:e}){let t=$.length,n=k({width:20,height:t,cellSize:[e.width/20,e.height/t],origin:[0,e.height]}),r=Uint32Array.from($.join(``).replaceAll(` `,``),e=>ue[e]),i=new Float32Array(r.length*2);for(let n=0;n<r.length;n++)i.set(te({columns:20,rows:t},e,n%20,Math.floor(n/20)),n*2);return{columns:20,rows:t,grid:n,occupancy:r,centers:ee(i),probeCell:-1}},build(e,t,n){let r=t.occupancy.length,i=e.allocate(`occupancy-context`,`float32`,r),a=n.occupancyFormat===0,o=a?e.allocate(`observed-cells`,`uint32`,r):void 0,s=a?void 0:e.allocate(`parameters`,`uint32`,2),c=o?O(e.upload(`log-odds`,`sint32`,Int32Array.from(t.occupancy,e=>e===0?-512:0)).view,t.grid,{id:`log-odds`,validity:o.view}):O(e.upload(`occupancy`,`uint32`,t.occupancy).view,t.grid,{id:`occupancy`}),l=t=>e.allocate(t,`uint32`,r),u=t=>e.allocate(t,`uint32`,1),d=l(`labels`),f=l(`ids`),p=l(`cell-count`),m=u(`count`);return e.graph.add(new ae({grid:t.grid,input:c,connectivity:n.connectivity===0?4:8,parameters:s?.view,output:{labels:d.view,validity:l(`validity`).view,frontiers:{ids:f.view,cellCount:p.view,sourceIds:l(`source-ids`).view,status:{count:m.view,requiredCount:u(`required-count`).view,overflow:u(`overflow`).view,componentCount:u(`component-count`).view,iterationCount:u(`iteration-count`).view,converged:u(`converged`).view,iterationLimitReached:u(`iteration-limit-reached`).view,complete:u(`complete`).view}}}})),{outputs:{context:i,labels:d,ids:f,sizes:p,count:m},update(e){let n=e.noDataValue===0?Q:void 0;s?.write(ne(n)),o?.write(Uint32Array.from(t.occupancy,e=>Number(e!==4294967295&&e!==n))),i.write(Float32Array.from(t.occupancy,e=>e===4294967295||e===n?0:e===0?.4:1))}}},interaction:{kind:`probe`,hint:`probe a frontier`,rest:[.475,6.5/14],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=j(t.centers,e.x,e.y,t.probeCell);t.probeCell=a;let o=[P(t,r,a%t.columns,Math.floor(a/t.columns))],s=i(n.labels)?.[a];if(s===void 0)return{glyphs:o,readout:`Finding frontiers`};if(s===4294967295)return{glyphs:o,readout:`No frontier here`};let c=i(n.ids),l=i(n.sizes),u=i(n.count)?.[0]??0,d=c?.subarray(0,u).indexOf(s)??-1,f=d>=0?l?.[d]:void 0;return{focus:s,glyphs:o,readout:f===void 0?`Region ${s}`:`Region ${s} · ${f} cells`}}},draw:({inputs:e,outputs:t,interaction:n})=>[N(e,t.context,{context:!0,range:[0,1]}),N(e,t.labels),N(e,t.labels,{highlight:{id:typeof n.focus==`number`?n.focus:void 0,ids:t.labels,color:F}})]});export{de as default};