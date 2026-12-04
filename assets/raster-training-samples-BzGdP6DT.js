import{b as e,d as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{rt as i}from"./dist-DkmyNt-b.js";import{t as a}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as o,n as s}from"./raster-grid-metadata-DO6MhI3g.js";import{n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{a as u,i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as f,D as p,N as m,O as h,P as g,_,j as v,v as y,w as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as x}from"./gpu-scan-DYqXBYCv.js";import{t as S}from"./gpu-sort-DJW-ayr2.js";import{t as C}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as w}from"./binary-search-wgsl-KqEjkes6.js";import{t as T}from"./sorted-segment-offsets-CEdZBaHs.js";import{f as E}from"./wgsl-common-BKrfDSni.js";import{n as D}from"./define-run-CmSjKmXo.js";import{a as O}from"./pointer-overlay-BrluZLp7.js";import{Po as k}from"./entry-preview-BpX85BBF.js";var A=`raster-training-samples`,j=`GPURasterTrainingSamples`,M=2**20,N=65536,P=2**24,F={seed:0,scenario:1,samplesPerClass:2},I=4294967295;function L(e){let{seed:t,scenario:n,samplesPerClass:r}=e;return _(A,`seed`,t,0,4294967295),_(A,`scenario`,n,0,4294967295),_(A,`samplesPerClass`,r,0,M),Uint32Array.of(t,n,r)}function R(e,t,n=`read`){return{name:e,view:t,type:`u32`,access:n}}function ee(t,n,{cellCount:r,groupCount:i}){let a=`${n}-internal`,o=(n,r)=>e(t,`${a}-${n}`,`uint32`,r),s=o(`invalid-features`,r),c=o(`source-groups`,r),l=o(`priorities`,r),u=o(`source-rows`,r),d=o(`sorted-priorities`,r),f=o(`priority-rows`,r),p=o(`priority-groups`,r),m=o(`sorted-groups`,r),h=o(`sorted-rows`,r),g=o(`group-starts`,i+1),_=o(`selected-counts`,i),v=o(`group-ends`,i);return{invalidFeatures:s,sourceGroups:c,priorities:l,sourceRows:u,priorityRows:f,priorityGroups:p,sortedGroups:m,sortedRows:h,groupStarts:g,selectedCounts:_,groupEnds:v,prioritySortNodes:new S({id:`${a}-sort-priorities`,algorithm:`radix`,keys:l,values:u,outputKeys:d,outputValues:f}).getCommandNodes(t),groupSortNodes:new S({id:`${a}-sort-groups`,algorithm:`radix`,keyBits:32-Math.clz32(i),keys:p,values:f,outputKeys:m,outputValues:h}).getCommandNodes(t),quotaScanNodes:new x({id:`${a}-scan-quotas`,input:_,output:v,mode:`inclusive`}).getCommandNodes(t)}}function z(e,t,r,i){let{output:a,featureBands:o,labelBand:s,blockIds:c,blockFolds:l,parameters:u,classCount:d,foldCount:f}=r,{cellCount:p,groupCount:m,patchWidth:h,patchCellCount:g}=i,{width:_,height:v}=r.grid,y=r.patchRadius??0,b=a.ids.length,x=j,S=`${t}-internal`,D=(t,r)=>n(e,{...r,id:`${S}-${t}`,operation:x,variant:t}),{invalidFeatures:O,sourceGroups:k,priorities:A,sourceRows:M,priorityRows:N,priorityGroups:P,sortedGroups:L,sortedRows:z,groupStarts:B,selectedCounts:V,groupEnds:H,prioritySortNodes:U,groupSortNodes:W,quotaScanNodes:G}=ee(e,t,i),K=`${I}u`,q=`
const GRID_WIDTH: u32 = ${_}u;
const PATCH_RADIUS: u32 = ${y}u;
const PATCH_WIDTH: u32 = ${h}u;
const PATCH_CELL_COUNT: u32 = ${g}u;
fn getFootprintCell(center: u32, patchCell: u32) -> u32 {
  let firstCell = center - PATCH_RADIUS * GRID_WIDTH - PATCH_RADIUS;
  return firstCell + (patchCell / PATCH_WIDTH) * GRID_WIDTH + patchCell % PATCH_WIDTH;
}
`;return[...o.map((e,t)=>D(`feature-validity-${t}`,{invocationCount:p,bindings:[R(`bandValues`,e.storage.values),...e.validity?[R(`bandValidity`,e.validity)]:[],R(`invalidFeatures`,O,`read_write`)],declarations:E,body:`
let invalid = !isFiniteValueBits(bandValues[bandValuesOffset + index])${e.validity?` || bandValidity[bandValidityOffset + index] == 0u`:``};
${t===0?`invalidFeatures[invalidFeaturesOffset + index] = u32(invalid);`:`if (invalid) { invalidFeatures[invalidFeaturesOffset + index] = 1u; }`}`})),D(`eligible-groups`,{invocationCount:p,bindings:[R(`labelValues`,s.storage.values),...s.validity?[R(`labelValidity`,s.validity)]:[],R(`blocks`,c),R(`blockFolds`,l),R(`invalidFeatures`,O),R(`sourceGroups`,k,`read_write`)],declarations:q,body:`
sourceGroups[sourceGroupsOffset + index] = ${m}u;
let label = labelValues[labelValuesOffset + index];
if (label >= ${d}u${s.validity?` || labelValidity[labelValidityOffset + index] == 0u`:``}) {
  return;
}
let blockId = blocks[blocksOffset + index];
if (blockId >= ${l.length}u) {
  return;
}
let foldId = blockFolds[blockFoldsOffset + blockId];
if (foldId >= ${f}u) {
  return;
}
let row = index / GRID_WIDTH;
let column = index % GRID_WIDTH;
if (row < PATCH_RADIUS || row + PATCH_RADIUS >= ${v}u ||
    column < PATCH_RADIUS || column + PATCH_RADIUS >= GRID_WIDTH) {
  return;
}
// contract-allow: single-invocation Construction caps patchRadius at 7 (225 footprint cells).
for (var patchCell = 0u; patchCell < PATCH_CELL_COUNT; patchCell++) {
  let cell = getFootprintCell(index, patchCell);
  if (blocks[blocksOffset + cell] != blockId || invalidFeatures[invalidFeaturesOffset + cell] != 0u) {
    return;
  }
}
sourceGroups[sourceGroupsOffset + index] = foldId * ${d}u + label;`}),D(`counter-priorities`,{invocationCount:p,bindings:[R(`parameters`,u),R(`priorities`,A,`read_write`),R(`sourceRows`,M,`read_write`)],declarations:C,body:`
let seed = parameters[parametersOffset + ${F.seed}u];
let scenario = parameters[parametersOffset + ${F.scenario}u];
priorities[prioritiesOffset + index] =
  counterRandomUint32(CounterRandomKey(seed, scenario, index, 0u, 0u));
sourceRows[sourceRowsOffset + index] = index;`}),...U,D(`permute-groups`,{invocationCount:p,bindings:[R(`sourceGroups`,k),R(`priorityRows`,N),R(`priorityGroups`,P,`read_write`)],body:`
let sourceRow = priorityRows[priorityRowsOffset + index];
priorityGroups[priorityGroupsOffset + index] = sourceGroups[sourceGroupsOffset + sourceRow];`}),...W,T(e,{id:`${S}-group-starts`,operation:x,segmentCount:m,sortedKeys:L,segmentOffsets:B}),D(`apply-quotas`,{invocationCount:m,bindings:[R(`groupStarts`,B),R(`parameters`,u),R(`classCounts`,a.classCounts,`read_write`),R(`selectedCounts`,V,`read_write`)],body:`
let eligible = groupStarts[groupStartsOffset + index + 1u] - groupStarts[groupStartsOffset + index];
let quota = parameters[parametersOffset + ${F.samplesPerClass}u];
classCounts[classCountsOffset + index] = eligible;
selectedCounts[selectedCountsOffset + index] = min(eligible, quota);`}),...G,D(`publish-status`,{invocationCount:1,bindings:[R(`groupEnds`,H),R(`writtenCount`,a.status.count,`read_write`),R(`requiredCount`,a.status.requiredCount,`read_write`),R(`overflow`,a.status.overflow,`read_write`),R(`complete`,a.status.complete,`read_write`)],body:`
let total = groupEnds[groupEndsOffset + ${m-1}u];
writtenCount[writtenCountOffset] = min(total, ${b}u);
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = u32(total > ${b}u);
complete[completeOffset] = u32(total <= ${b}u);`}),D(`gather-rows`,{invocationCount:b,bindings:[R(`groupEnds`,H),R(`groupStarts`,B),R(`sortedRows`,z),R(`outputRows`,a.ids,`read_write`),R(`outputLabels`,a.labels,`read_write`),R(`outputFolds`,a.foldIds,`read_write`),R(`outputValidity`,a.validity,`read_write`)],declarations:w(`groupEnds`),body:`
if (index >= groupEnds[groupEndsOffset + ${m-1}u]) {
  outputRows[outputRowsOffset + index] = ${K};
  outputLabels[outputLabelsOffset + index] = ${K};
  outputFolds[outputFoldsOffset + index] = ${K};
  outputValidity[outputValidityOffset + index] = 0u;
  return;
}
// Find the first exclusive end strictly above this slot, skipping every empty group.
let groupIndex = upperBoundGroupEnds(0u, ${m}u, index);
var previousEnd = 0u;
if (groupIndex > 0u) {
  previousEnd = groupEnds[groupEndsOffset + groupIndex - 1u];
}
let sortedIndex = groupStarts[groupStartsOffset + groupIndex] + (index - previousEnd);
outputRows[outputRowsOffset + index] = sortedRows[sortedRowsOffset + sortedIndex];
outputLabels[outputLabelsOffset + index] = groupIndex % ${d}u;
outputFolds[outputFoldsOffset + index] = groupIndex / ${d}u;
outputValidity[outputValidityOffset + index] = 1u;`}),D(`gather-blocks`,{invocationCount:b,bindings:[R(`outputRows`,a.ids),R(`blocks`,c),R(`outputBlocks`,a.blockIds,`read_write`)],body:`
let sourceRow = outputRows[outputRowsOffset + index];
var blockId = ${K};
if (sourceRow != ${K}) {
  blockId = blocks[blocksOffset + sourceRow];
}
outputBlocks[outputBlocksOffset + index] = blockId;`}),...o.map((e,t)=>D(`gather-feature-${t}`,{invocationCount:b*g,bindings:[R(`outputRows`,a.ids),R(`bandValues`,e.storage.values),R(`outputFeatures`,a.features,`read_write`)],declarations:q,body:`
let sourceRow = outputRows[outputRowsOffset + index / PATCH_CELL_COUNT];
var featureWord = 0u;
if (sourceRow != ${K}) {
  let cell = getFootprintCell(sourceRow, index % PATCH_CELL_COUNT);
  featureWord = bandValues[bandValuesOffset + cell];
}
outputFeatures[outputFeaturesOffset + index * ${o.length}u + ${t}u] = featureWord;`}))]}var B=[`count`,`requiredCount`,`overflow`,`complete`],V=256,H=[`ids`,`labels`,`blockIds`,`foldIds`,`validity`,`features`,`classCounts`];function U(e,t,n){r(e,!!n,`${t} must supply a prepared buffer band`);let{storage:i,...a}=c(n,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);r(e,i?.kind===`buffer`,`${t}.storage.kind must be buffer`);let{values:o}=c(i,[`values`]);return Object.freeze({...a,storage:Object.freeze({kind:`buffer`,values:o})})}function W(e,t,n,a,o){v(n,[a],e,t),o!==void 0&&m(e,t,n,o),r(e,(n.buffer.usage&i.STORAGE)!==0,`${t} buffer usage must include Buffer.STORAGE`)}function G(e,t,n,i,a){r(e,n.format===i,`${t}.format must be ${i}`),r(e,(n.scale??1)===1&&(n.offset??0)===0&&n.noDataValue===void 0,`${t} must have identity scale/offset (1/0) and encode no-data in validity`),W(e,`${t}.storage.values`,n.storage.values,i,a),n.validity!==void 0&&W(e,`${t}.validity`,n.validity,`uint32`,a)}function K(e){let t={blockIds:e.blockIds,blockFolds:e.blockFolds,parameters:e.parameters,"labelBand.storage.values":e.labelBand.storage.values,"labelBand.validity":e.labelBand.validity};for(let[n,r]of e.featureBands.entries())t[`featureBands[${n}].storage.values`]=r.storage.values,t[`featureBands[${n}].validity`]=r.validity;return t}function q(e){return Object.fromEntries([...H.map(t=>[`output.${t}`,e[t]]),...B.map(t=>[`output.status.${t}`,e.status[t]])])}var te=class{id;estimatedCommandNodeCount;featureCount;props;shape;constructor(e){let t=c(e,[`id`,`grid`,`labelBand`,`featureBands`,`blockIds`,`blockFolds`,`classCount`,`foldCount`,`patchRadius`,`parameters`,`output`]),n=t.id??`raster-training-samples`,i={id:n,contributor:j};r(i,!!t.grid,`grid must supply dimensions and affine`);let u=c(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);r(i,Array.isArray(u.affine),`grid.affine must contain six finite values`);let f=s(u),p=o(n,f);h(i,`grid cell count`,p,M),r(i,f.pixelInterpretation===`area`||f.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let m=t.patchRadius??0;_(i,`patchRadius`,m,0,7),_(i,`classCount`,t.classCount,1,256),_(i,`foldCount`,t.foldCount,2,64);let v=t.foldCount*t.classCount;r(i,Array.isArray(t.featureBands),`featureBands must be an array of packed float32 bands`);let x=t.featureBands.length;_(i,`featureBands.length`,x,1,32);let S=U(i,`labelBand`,t.labelBand),C=Object.freeze(Array.from({length:x},(e,n)=>U(i,`featureBands[${n}]`,t.featureBands[n])));G(i,`labelBand`,S,`uint32`,p);for(let[e,t]of C.entries())G(i,`featureBands[${e}]`,t,`float32`,p);W(i,`blockIds`,t.blockIds,`uint32`,p),W(i,`blockFolds`,t.blockFolds,`uint32`),_(i,`blockFolds.length`,t.blockFolds.length,1,N),W(i,`parameters`,t.parameters,`uint32`,3),r(i,!!t.output,`output must supply caller-owned table views and status`);let w=c(t.output,[...H,`status`]);r(i,!!w.status,`output.status must supply four uint32 scalars`);let T=l(i,w.status,B),E=Object.freeze({...w,status:T});W(i,`output.ids`,E.ids,`uint32`);let D=E.ids.length;_(i,`output.ids.length`,D,1,p);let O=2*m+1,k=O*O,A=k*x,F=D*A;h(i,`output.features word count`,F,P),W(i,`output.features`,E.features,`float32`,F),W(i,`output.classCounts`,E.classCounts,`uint32`,v);for(let e of[`labels`,`blockIds`,`foldIds`,`validity`])W(i,`output.${e}`,E[e],`uint32`,D);for(let e of B)W(i,`output.status.${e}`,T[e],`uint32`,1);let I=Object.freeze({...t,grid:f,patchRadius:m,labelBand:S,featureBands:C,output:E}),L=q(E),R=K(I);b(n,L,R),a(n,L,R),d(n,L,{separateDispatches:!0}),d(n,{"output.ids":E.ids,"output.labels":E.labels,"output.foldIds":E.foldIds,"output.validity":E.validity},{strictAlignedBindings:!0}),d(n,Object.fromEntries(B.map(e=>[`output.status.${e}`,T[e]])),{strictAlignedBindings:!0}),g(n,{"output.blockIds":E.blockIds,"output.features":E.features},{"output.ids":E.ids}),this.estimatedCommandNodeCount=8+2*x+256+8,y(n,this.estimatedCommandNodeCount),this.id=n,this.props=I,this.featureCount=A,this.shape=Object.freeze({cellCount:p,patchWidth:O,patchCellCount:k,groupCount:v})}getCommandNodes(e){let{id:t,props:n,shape:i}=this,a={...K(n),...q(n.output)};p(t,e,Object.values(a)),u(e,t,a);let o=i.cellCount>1?16*Math.ceil(i.cellCount/V):0,s=Math.max(i.cellCount,i.groupCount+1,o);f(e.device,t,`training sample sort and group scratch`,s*Uint32Array.BYTES_PER_ELEMENT,`use a smaller raster or fewer fold-class groups`),_(t,`device.maxStorageBuffersPerShaderStage`,e.device.limits.maxStorageBuffersPerShaderStage,7);for(let n of[`maxComputeWorkgroupSizeX`,`maxComputeInvocationsPerWorkgroup`])r(t,e.device.limits[n]>=V,`device.limits.${n} must be at least ${V}`);return z(e,t,n,i)}},J=24,Y=12,X=288,Z=2,ne=3,re=1,ie=72;function Q({aspect:e}){let t=new Uint32Array(X),n=new Uint32Array(X),r=new Float32Array(X),i=new Float32Array(X),a=new Uint32Array(X).fill(1);for(let e=0;e<X;e++){let a=e%J,o=Math.floor(e/J);t[e]=Math.floor(a/8),n[e]=(Math.floor(o/3)+Math.floor(a/3))%Z,r[e]=a/J,i[e]=o/Y}return a[99]=0,a[188]=0,{aspect:e,blocks:t,labels:n,firstBand:r,secondBand:i,validity:a}}function $(e,t){let n=(t,n=ie)=>e.allocate(t,`uint32`,n),r=e.upload(`blocks`,`uint32`,t.blocks),i=n(`controls`,3),a=n(`sample-ids`),o=n(`sample-labels`),s=n(`sample-validity`),c=n(`sample-count`,1),l=e.upload(`classes`,`uint32`,t.labels),u=e.upload(`feature-validity`,`uint32`,t.validity),d={ids:a.view,labels:o.view,blockIds:n(`sample-blocks`).view,foldIds:n(`sample-folds`).view,validity:s.view,features:e.allocate(`sample-features`,`float32`,1296).view,classCounts:n(`class-counts`,6).view,status:{count:c.view,requiredCount:n(`required-count`,1).view,overflow:n(`overflow`,1).view,complete:n(`complete`,1).view}};return e.graph.add(new te({grid:{width:J,height:Y,affine:[t.aspect/J,0,0,0,-1/Y,1],pixelInterpretation:`area`},labelBand:{id:`classes`,format:`uint32`,storage:{kind:`buffer`,values:l.view}},featureBands:[t.firstBand,t.secondBand].map((t,n)=>({id:`band-${n}`,format:`float32`,storage:{kind:`buffer`,values:e.upload(`band-${n}`,`float32`,t).view},validity:n===0?u.view:void 0})),blockIds:r.view,blockFolds:e.upload(`block-folds`,`uint32`,Uint32Array.of(0,1,2)).view,classCount:Z,foldCount:ne,patchRadius:re,parameters:i.view,output:d})),{blocks:r,ids:a,labels:o,validity:s,output:d,update(e,t){i.write(L({samplesPerClass:e,seed:t,scenario:0}))}}}function ae(e,r,i,a,o){let s=e.allocate(r,`float32x2`,i.length);return e.graph.add(n(e.graph,{id:`${r}-display`,operation:`TrainingSampleDisplay`,invocationCount:i.length,bindings:[t(`sourceIds`,i.view),t(`rowValidity`,a.view),t(`positions`,s.view,`read_write`)],body:`
let destination = positionsOffset + 2u * index;
let sourceCell = sourceIds[sourceIdsOffset + index];
var xPosition = -10.0;
var yPosition = -10.0;
if (rowValidity[rowValidityOffset + index] != 0u) {
  xPosition = (f32(sourceCell % ${J}u) + 0.5) * ${o/J};
  yPosition = 1.0 - (f32(sourceCell / ${J}u) + 0.5) / f32(${Y}u);
}
positions[destination] = xPosition;
positions[destination + 1u] = yPosition;`})),s}function oe(e){return{layer:`raster`,context:!0,values:e,columns:J,rows:Y}}var se=D({parameters:k,caption:`Dots mark sampled patch centers by class on three synthetic spatial blocks.`,createInputs:Q,build(e,t){let n=$(e,t),r=ae(e,`sample-positions`,n.ids,n.validity,t.aspect);return{outputs:{blocks:n.blocks,positions:r,labels:n.labels},update:e=>n.update(e.samplesPerClass,e.seed)}},interaction:O(k,{kind:`pad`,hint:`resample patches`,x:`seed`,y:`samplesPerClass`}),draw:({outputs:e})=>[oe(e.blocks),{layer:`dots`,positions:e.positions,values:e.labels,radius:4}]});export{ae as addSamplePositions,$ as addTrainingSamples,Q as createTrainingRaster,se as default,I as i,M as n,P as r,N as t,oe as trainingBlockLayer};