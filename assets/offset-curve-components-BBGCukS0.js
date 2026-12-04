import{r as e,t}from"./gpu-offset-curve-DD33not9.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as r}from"./validate-outline-output-passes-BsmPd4Rg.js";import{a as i,i as a,r as o}from"./refinement-storage-validation-BWBLmr9Q.js";import{d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{a as l}from"./ports-ZYNG_8nR.js";import{t as u}from"./gpu-line-noding-BA7YuJBt.js";import{a as d,o as f,s as p,u as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as h,j as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{o as y,s as b}from"./analysis-validation-error-CvcPbFHS.js";import{n as x}from"./exact-orientation-wgsl-Dp1z44NC.js";import{i as S}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{n as C}from"./define-run-CmSjKmXo.js";import{F as w}from"./pointer-overlay-BrluZLp7.js";import{o as T}from"./hydrography-N8loF-Ds.js";import{a as E}from"./polygon-set-DMrGwuDH.js";import{a as D,d as O}from"./pointer-support-0C5G28pV.js";import{s as k}from"./shape-segments-C12eHnty.js";import{Bd as A}from"./entry-preview-BpX85BBF.js";var j=4294967295,M=2048;function N(e,t){let n=[],r=0;for(let i of t){let t=i.nodes.reduce((e,t)=>e+(t.workload?.maximumInvocationCount??0),0);h(e,`assembly invocations per round`,t,0,j);let a=i.nodes.reduce((e,t)=>e+(t.workload?.commandCount??1),0);h(e,`assembly dispatches per round`,a,0,M);let o=Math.floor(M/Math.max(a,1)),s=Math.min(o,Math.floor(j/Math.max(t,1)));for(let t=0;t<i.repetitions;t+=s){let a=F(r===0?e:`${e}-batch-${r}`,[{nodes:i.nodes,repetitions:Math.min(s,i.repetitions-t)}]);n.push(a),r++}}return n}function P(e,t,n){let r={buffer:t,usage:`storage-read-write`},i=[],a=()=>{i.push(b({id:`${e}-pass-boundary-${i.length}`,resources:[r],workload:{operation:`GPUOffsetCurveComponents`,commandCount:0},compile:()=>({encode:()=>{}})}))};a();let o=0;for(let s of n){if(s.type===`compute`){let t=s.workload?.commandCount??1;h(e,`assembly dispatches per command`,t,0,M),o+t>M&&(a(),o=0),o+=t}else o=0;i.push({...s,resources:[...(s.resources??[]).filter(e=>!(`buffer`in e&&e.buffer===t)),r]})}return a(),i}function F(e,t){let n=new Map,r=new Map,i=0,a=0,o=0;for(let s of t)for(let t of s.nodes){i+=(t.workload?.commandCount??1)*s.repetitions,a+=(t.workload?.maximumInvocationCount??0)*s.repetitions,o+=(t.workload?.maximumWorkgroupCount??0)*s.repetitions;for(let n of t.resources??[]){if(!(`buffer`in n)||!(`format`in n.buffer))throw Error(`${e} offset assembly requires buffer views`);let t=n.buffer,i=r.get(t);r.set(t,{buffer:t,usage:i?.usage===`storage-read-write`||n.usage===`storage-read-write`?`storage-read-write`:`storage-read`})}if(t.condition?.source===`gpu`){let e=t.condition,i=e.buffer.graph.createDataView(e.buffer,{format:`uint32`,length:3,byteOffset:e.byteOffset??0});n.set(t,i),r.set(i,{buffer:i,usage:`indirect`})}}return y({id:e,resources:[...r.values()],workload:{operation:`GPUOffsetCurveComponents`,variant:`bounded-assembly`,commandCount:i,...Number.isSafeInteger(a)?{maximumInvocationCount:a}:{},...Number.isSafeInteger(o)?{maximumWorkgroupCount:o}:{}},compile:r=>{let i=new Map;try{for(let n of t)for(let t of n.nodes){if(t.type!==`compute`)throw Error(`${e} offset assembly requires compute commands`);i.has(t)||i.set(t,t.compile(r))}}catch(e){for(let e of i.values())e.destroy?.();throw e}return{encode:e=>{let r=new Map;for(let t of i.keys()){let i=t.condition;if(i?.source===`gpu`){let a=e.computePass,o=e.getBuffer(n.get(t)),s=new Proxy(a,{get(e,t){if(t===`dispatch`)return()=>e.dispatchIndirect(o,i.byteOffset??0);let n=Reflect.get(e,t,e);return typeof n==`function`?n.bind(e):n}});r.set(t,{...e,computePass:s})}else r.set(t,e)}for(let e of t)for(let t=0;t<e.repetitions;t++)for(let t of e.nodes)i.get(t).encode(r.get(t))},destroy:()=>{for(let e of i.values())e.destroy?.()}}}})}var I=64,L=128,R=1024;L*R;function z(e){let t=e<=I*R?I:L;return{workgroupSize:t,declarations:`
const FRAGMENT_CAPACITY:u32=${e}u;
const LANES:u32=${t}u;
const ROUNDS:u32=32u;
var<workgroup> liveRows:u32;
`,cancelDeclarations:`
var<workgroup> firstCandidate:u32;
var<workgroup> oppositeRow:atomic<u32>;
`,cancelBody:`
if(index==0u) {
 liveRows=min(live[liveOffset],FRAGMENT_CAPACITY);
 firstCandidate=control[controlOffset];
}
let count=workgroupUniformLoad(&liveRows);
let begin=workgroupUniformLoad(&firstCandidate);
for(var round=0u;round<ROUNDS;round++) {
 let candidate=begin+round;
 if(candidate>=count) {break;}
 if(index==0u) {atomicStore(&oppositeRow,NONE);}
 workgroupBarrier();
 let eligible=state(candidate)==1u;
 if(eligible) {
  for(var row=index;row<FRAGMENT_CAPACITY && row<count;row+=LANES) {
   if(isOpposite(candidate,row)) {atomicMin(&oppositeRow,row);}
  }
 }
 // Finish all reads of the candidate and the reduction before any lane changes its state.
 storageBarrier();
 workgroupBarrier();
 let opposite=atomicLoad(&oppositeRow);
 if(eligible) {
  for(var row=index;row<FRAGMENT_CAPACITY && row<count;row+=LANES) {
   if(shouldCancel(candidate,row,opposite)) {metadata[metadataOffset+original(row)*4u+2u]=0u;}
  }
 }
 storageBarrier();
 workgroupBarrier();
}
if(index==0u) {control[controlOffset]=min(begin+ROUNDS,count);}
`,traverseDeclarations:`
var<workgroup> currentRow:u32;
var<workgroup> committedRow:u32;
var<workgroup> firstSeed:atomic<u32>;
var<workgroup> firstActive:atomic<u32>;
var<workgroup> firstNext:atomic<u32>;
`,traverseBody:`
if(index==0u) {liveRows=min(control[controlOffset+11u],FRAGMENT_CAPACITY);}
let count=workgroupUniformLoad(&liveRows);
for(var round=0u;round<ROUNDS;round++) {
 if(index==0u) {
  currentRow=control[controlOffset];
  atomicStore(&firstSeed,NONE);atomicStore(&firstActive,NONE);atomicStore(&firstNext,NONE);
 }
 let current=workgroupUniformLoad(&currentRow);
 for(var row=index;row<FRAGMENT_CAPACITY && row<count;row+=LANES) {
  if(state(row)!=1u) {continue;}
  atomicMin(&firstActive,row);
  if(incoming[incomingOffset+row]==0u) {atomicMin(&firstSeed,row);}
  if(current<count && follows(current,row)) {atomicMin(&firstNext,row);}
 }
 storageBarrier();
 workgroupBarrier();
 if(index==0u) {
  committedRow=commitSelection(current,atomicLoad(&firstSeed),atomicLoad(&firstActive),atomicLoad(&firstNext),count);
 }
 let used=workgroupUniformLoad(&committedRow);
 if(used==NONE) {break;}
 storageBarrier();
 for(var row=index;row<FRAGMENT_CAPACITY && row<count;row+=LANES) {
  if(state(row)==1u && follows(used,row)) {
   incoming[incomingOffset+row]=incoming[incomingOffset+row]-1u;
  }
 }
 storageBarrier();
}
`}}var B=8192,V=256;function H(e,t){let{id:n,capacity:r,fragments:i,metadata:a,output:o}=t,c=Math.min(t.maximumIterations??r,r),l=r>=B&&r<=131072,u=z(r),m=(t,r)=>s(e,`${n}-${t}`,`uint32`,r),h=m(`flags`,r),g=m(`ranks`,r),_=m(`rows`,r),y=m(`live`,1),b=m(`control`,16),x=m(`incoming`,r),S=d(e,{id:`${n}-active`,operation:`GPUOffsetCurveComponents`,count:y,maximumItemCount:r,workgroupSize:V}),C=f(e,{id:`${n}-traversal-dispatch`,operation:`GPUOffsetCurveComponents`,shapes:l?[[u.workgroupSize,u.workgroupSize]]:[[1],[r,V]]}),w=C.getGate(0).condition,T=`((control[controlOffset+10u]|control[controlOffset+12u])!=0u)`,E=(e,t,n=`read`,r=!1)=>({name:e,view:t,type:r?`atomic<u32>`:t.format.startsWith(`float`)?`f32`:`u32`,access:n}),D=`const NONE:u32=0xffffffffu;
fn original(row:u32)->u32{return rows[rowsOffset+row];}
fn startPoint(row:u32)->vec2f{let base=fragmentsOffset+original(row)*4u;return vec2f(fragments[base],fragments[base+1u]);}
fn endPoint(row:u32)->vec2f{let base=fragmentsOffset+original(row)*4u;return vec2f(fragments[base+2u],fragments[base+3u]);}
fn line(row:u32)->u32{return metadata[metadataOffset+original(row)*4u];}
fn source(row:u32)->u32{return metadata[metadataOffset+original(row)*4u+1u];}
fn state(row:u32)->u32{return metadata[metadataOffset+original(row)*4u+2u];}
fn matches(first:vec2f,last:vec2f)->bool{return all(first==last);}
fn follows(previous:u32,next:u32)->bool{return line(previous)==line(next) && matches(endPoint(previous),startPoint(next));}`,O=`
fn isOpposite(candidate:u32,row:u32)->bool {
 return row>candidate && state(row)==1u && line(row)==line(candidate) && matches(startPoint(candidate),endPoint(row)) && matches(endPoint(candidate),startPoint(row));
}
fn shouldCancel(candidate:u32,row:u32,opposite:u32)->bool {
 if(row==candidate) {return opposite!=NONE;}
 return row>candidate && state(row)==1u && line(row)==line(candidate) &&
   (row==opposite || (row<opposite && matches(startPoint(candidate),startPoint(row)) && matches(endPoint(candidate),endPoint(row))));
}`,k=[E(`fragments`,i),E(`metadata`,a),E(`rows`,_)],A=(t,i,a,o=``,s=!1,c=s?S.condition:void 0)=>p(e,{id:`${n}-${t}`,operation:`GPUOffsetCurveComponents`,variant:t,bindings:s&&!i.some(e=>e.name===`live`)?[...i,E(`live`,y)]:i,body:s?`if(index>=live[liveOffset]) {return;}
`+a:a,declarations:o,invocationCount:s?r:1,...s?{workgroupSize:V}:{},...c?{condition:c}:{}}),j=()=>A(`cancel-prepare`,[E(`metadata`,a),E(`rows`,_),E(`live`,y),E(`control`,b,`read_write`)],`let candidate=control[controlOffset];control[controlOffset+1u]=candidate;control[controlOffset+2u]=0u;control[controlOffset+3u]=0xffffffffu;
if(candidate<live[liveOffset]) {control[controlOffset+2u]=select(0u,1u,metadata[metadataOffset+rows[rowsOffset+candidate]*4u+2u]==1u);}
control[controlOffset]=candidate+1u;`),M=()=>A(`cancel-opposite`,[...k,E(`control`,b,`read_write`,!0)],`if(atomicLoad(&control[controlOffset+2u])==0u) {return;}
let candidate=atomicLoad(&control[controlOffset+1u]);
if(isOpposite(candidate,index)) {atomicMin(&control[controlOffset+3u],index);}`,D+O,!0),F=()=>A(`cancel-apply`,[E(`fragments`,i),E(`metadata`,a,`read_write`),E(`rows`,_),E(`control`,b)],`if(control[controlOffset+2u]==0u) {return;}let candidate=control[controlOffset+1u];let opposite=control[controlOffset+3u];
if(shouldCancel(candidate,index,opposite)) {metadata[metadataOffset+original(index)*4u+2u]=0u;}`,D+O,!0),I=A(`incoming-census`,[...k,E(`control`,b),E(`live`,y),E(`incoming`,x,`read_write`)],`if(state(index)!=1u) {return;}var count=incoming[incomingOffset+index];
for(var local=0u;local<256u;local++) {let other=control[controlOffset]+local;if(other>=live[liveOffset]) {break;}
if(other!=index && state(other)==1u && follows(other,index)) {count++;}}
incoming[incomingOffset+index]=count;`,D,!0),L=A(`incoming-next`,[E(`control`,b,`read_write`)],`control[controlOffset]=control[controlOffset]+256u;`),R=()=>{let t=e.createDataView(S.condition.buffer,{format:`uint32`,length:3,byteOffset:S.condition.byteOffset??0});return A(`select-clear`,[E(`control`,b,`read_write`),E(`activeDimensions`,t),C.binding],`if(${T} || activeDimensions[activeDimensionsOffset]==0u) {${C.disarmWGSL}return;}
${C.armWGSL}
dispatch[dispatchOffset+3u]=activeDimensions[activeDimensionsOffset];
dispatch[dispatchOffset+4u]=activeDimensions[activeDimensionsOffset+1u];
dispatch[dispatchOffset+5u]=activeDimensions[activeDimensionsOffset+2u];
control[controlOffset+1u]=0xffffffffu;control[controlOffset+2u]=0xffffffffu;control[controlOffset+3u]=0xffffffffu;control[controlOffset+4u]=0xffffffffu;`)},H=()=>A(`select`,[...k,E(`incoming`,x),E(`control`,b,`read_write`,!0)],`if(state(index)!=1u) {return;}
atomicMin(&control[controlOffset+3u],index);if(incoming[incomingOffset+index]==0u) {atomicMin(&control[controlOffset+2u],index);}
let current=atomicLoad(&control[controlOffset]);if(current<live[liveOffset] && follows(current,index)) {atomicMin(&control[controlOffset+4u],index);}`,D,!0,C.getGate(1).condition),U=[E(`fragments`,i),E(`metadata`,a,`read_write`),E(`rows`,_),E(`control`,b,`read_write`),E(`positions`,o.positions,`read_write`),E(`sources`,o.sourceEdges,`read_write`),E(`components`,o.components,`read_write`)],W=`
fn commitSelection(previous:u32,seed:u32,firstActive:u32,next:u32,limit:u32)->u32 {
 if(control[controlOffset+10u]!=0u || control[controlOffset+12u]!=0u) {return NONE;}
 var current=previous;
 if(current!=NONE && (current>=limit || state(current)!=2u)) {control[controlOffset+10u]=1u;return NONE;}
 if(current!=NONE && next==NONE) {finishComponent();current=NONE;}
 if(current==NONE && firstActive==NONE) {control[controlOffset+12u]=1u;return NONE;}
 // One extra selection can close the last component, but may never commit another fragment.
 if(control[controlOffset+13u]>=${c}u) {control[controlOffset+10u]=1u;return NONE;}
if(current==NONE) {
 current=select(seed,firstActive,seed==NONE);
 if(current>=limit || state(current)!=1u) {control[controlOffset+10u]=1u;return NONE;}
 control[controlOffset+5u]=control[controlOffset+6u];writeVertex(startPoint(current),source(current));
} else {
 if(next>=limit || state(next)!=1u || !follows(current,next)) {control[controlOffset+10u]=1u;return NONE;}
 current=next;
}
writeVertex(endPoint(current),source(current));metadata[metadataOffset+original(current)*4u+2u]=2u;
control[controlOffset+13u]++;
control[controlOffset]=current;return current;
}
fn writeVertex(point:vec2f,edge:u32) {let vertex=control[controlOffset+6u];if(vertex<${o.positions.length}u) {positions[positionsOffset+vertex*2u]=point.x;positions[positionsOffset+vertex*2u+1u]=point.y;sources[sourcesOffset+vertex]=edge;}control[controlOffset+6u]=vertex+1u;}
fn finishComponent() {let component=control[controlOffset+7u];let vertex=control[controlOffset+6u];let start=control[controlOffset+5u];
if(component<${o.components.length}u && vertex<=${o.positions.length}u) {let base=componentsOffset+component*4u;components[base]=start;components[base+1u]=vertex-start;components[base+2u]=line(control[controlOffset]);components[base+3u]=0u;control[controlOffset+9u]=control[controlOffset+9u] + 1u;control[controlOffset+8u]=vertex;}
control[controlOffset+7u]=component+1u;control[controlOffset]=NONE;}`,G=()=>A(`commit`,[...U,E(`live`,y)],`control[controlOffset+1u]=commitSelection(control[controlOffset],control[controlOffset+2u],control[controlOffset+3u],control[controlOffset+4u],min(live[liveOffset],${r}u));`,D+W,!1,w),K=()=>A(`incoming-remove`,[...k,E(`control`,b),E(`incoming`,x,`read_write`)],`let used=control[controlOffset+1u];if(used==NONE || state(index)!=1u) {return;}
if(follows(used,index)) {incoming[incomingOffset+index]=incoming[incomingOffset+index] - 1u;}`,D,!0,C.getGate(1).condition),q=(t,r,i,a,o)=>p(e,{id:`${n}-${t}`,operation:`GPUOffsetCurveComponents`,variant:t,invocationCount:u.workgroupSize,workgroupSize:u.workgroupSize,guardIndex:!1,bindings:r,body:i,...o?{condition:o}:{},declarations:D+u.declarations+a}),J=l?{nodes:[q(`cancel-workgroup`,[...U.slice(0,4),E(`live`,y)],u.cancelBody,O+u.cancelDeclarations)],repetitions:Math.ceil(r/32)}:{nodes:[j(),M(),F()],repetitions:r},Y=l?{nodes:[p(e,{id:`${n}-update-workgroup-traversal`,operation:`GPUOffsetCurveComponents`,invocationCount:1,bindings:[E(`control`,b),C.binding],body:`if(control[controlOffset+11u]==0u || ${T}) {${C.disarmWGSL}return;}
${C.armWGSL}`}),q(`traverse-workgroup`,[...U,E(`incoming`,x,`read_write`)],u.traverseBody,W+u.traverseDeclarations,w)],repetitions:Math.ceil((c+1)/32)}:{nodes:[R(),H(),G(),K()],repetitions:c+1};return P(n,a,[p(e,{id:`${n}-clear-components`,operation:`GPUOffsetCurveComponents`,invocationCount:o.components.length*4,bindings:[E(`components`,o.components,`read_write`)],body:`components[componentsOffset+index]=0u;`}),p(e,{id:`${n}-flags`,operation:`GPUOffsetCurveComponents`,invocationCount:r,bindings:[E(`metadata`,a),E(`flags`,h,`read_write`)],body:`flags[flagsOffset+index]=select(0u,1u,metadata[metadataOffset+index*4u+2u]==1u);`}),...new v({id:`${n}-scan`,input:h,output:g,mode:`exclusive`}).getCommandNodes(e),p(e,{id:`${n}-compact`,operation:`GPUOffsetCurveComponents`,invocationCount:r,bindings:[E(`flags`,h),E(`ranks`,g),E(`rows`,_,`read_write`),E(`live`,y,`read_write`)],body:`if(flags[flagsOffset+index]!=0u) {rows[rowsOffset+ranks[ranksOffset+index]]=index;}
if(index==${r-1}u) {live[liveOffset]=ranks[ranksOffset+index]+flags[flagsOffset+index];}`}),S.updateNode,A(`cancel-init`,[E(`control`,b,`read_write`)],`control[controlOffset]=0u;`),...N(`${n}-cancellation`,[J]),p(e,{id:`${n}-incoming-clear`,operation:`GPUOffsetCurveComponents`,invocationCount:r,bindings:[E(`incoming`,x,`read_write`)],body:`incoming[incomingOffset+index]=0u;`}),A(`incoming-init`,[E(`control`,b,`read_write`)],`control[controlOffset]=0u;`),...N(`${n}-census`,[{nodes:[I,L],repetitions:Math.ceil(r/256)}]),p(e,{id:`${n}-traversal-init`,operation:`GPUOffsetCurveComponents`,invocationCount:16,bindings:[E(`control`,b,`read_write`),...l?[E(`live`,y)]:[]],body:`control[controlOffset+index]=select(0u,0xffffffffu,index==0u);
${l?`if(index==11u) {control[controlOffset+11u]=live[liveOffset];}`:``}`}),...N(`${n}-traversal`,[Y]),A(`status`,[E(`control`,b),E(`status`,o.status,`read_write`)],`let vertices=control[controlOffset+6u];let components=control[controlOffset+7u];
status[statusOffset]=control[controlOffset+9u];status[statusOffset+1u]=control[controlOffset+8u];status[statusOffset+2u]=components;status[statusOffset+3u]=vertices;
status[statusOffset+4u]=select(0u,1u,components>${o.components.length}u || vertices>${o.positions.length}u);status[statusOffset+5u]=0u;
status[statusOffset+6u]=select(0u,1u,control[controlOffset+10u]!=0u || control[controlOffset]!=0xffffffffu);status[statusOffset+7u]=0u;`)])}var U=`${x}
fn endpointTangent(delta:vec2f,direction:vec2f,radius:f32)->bool {
 if(orientSign(vec2f(0.0),delta,vec2f(-direction.y,direction.x))!=0) {return false;}
 let values=array<u32,3>(bitcast<u32>(delta.x)&0x7fffffffu,bitcast<u32>(delta.y)&0x7fffffffu,bitcast<u32>(radius)&0x7fffffffu);
 var minimum=1000;var maximum=-1000;
 for(var term=0u;term<3u;term++) {
  let bits=values[term];if(bits==0u) {continue;}
  if(bits<0x00800000u || bits>=0x7f800000u) {return false;}
  let exponent=2*(i32(bits>>23u)-150);minimum=min(minimum,exponent);maximum=max(maximum,exponent);
 }
 if(maximum-minimum>200) {return false;}
 if(minimum>maximum) {return true;}
 var positive:array<u32,8>;var negative:array<u32,8>;
 for(var term=0u;term<3u;term++) {
  let bits=values[term];if(bits==0u) {continue;}
  let significand=(bits&0x7fffffu)|0x800000u;let product=multiply24(significand,significand);
  let shift=u32(2*(i32(bits>>23u)-150)-minimum);
  if(term<2u) {accumulateShifted(&positive,product.x,product.y,shift);} else {accumulateShifted(&negative,product.x,product.y,shift);}
 }
 for(var word=0u;word<8u;word++) {if(positive[word]!=negative[word]) {return false;}}
 return true;
}`,W=4294967295,G=32,K=class{id;props;constructor(e){let t=c(e,[`id`,`original`,`raw`,`distance`,`tolerance`,`rowsPerVertex`,`intersectionCapacity`,`segmentCapacity`,`maximumIterations`,`output`]),n=Object.freeze({...t,original:c(t.original,[`positions`,`lineOffsets`,`featureOffsets`]),raw:c(t.raw,[`positions`,`lineOffsets`,`featureOffsets`]),output:c(t.output,[`positions`,`components`,`sourceEdges`,`status`])});this.id=n.id??`offset-curve-components`,this.props=n,i(this.id,`distance magnitude`,Math.abs(n.distance)),i(this.id,`tolerance`,n.tolerance),h(this.id,`fragment metadata words`,n.segmentCapacity*(n.original.positions.length*6+1)*4,1,W),h(this.id,`cut parameter and coordinate words`,n.segmentCapacity*(n.original.positions.length*6+2)*3,1,W),h(this.id,`output component words`,n.output.components.length*4,0,W),h(this.id,`output position words`,n.output.positions.length*2,0,W);for(let e of[n.original,n.raw])g(e.positions,[`float32x2`],this.id),g(e.lineOffsets,[`uint32`],this.id),e.featureOffsets&&(l(this.id,{...e,kind:`lines`,featureOffsets:e.featureOffsets}),g(e.featureOffsets,[`uint32`],`${this.id} featureOffsets`));if(n.original.featureOffsets?.length!==n.raw.featureOffsets?.length)throw Error(`${this.id} original.featureOffsets and raw.featureOffsets must both be absent or have matching lengths; use identical feature-to-part grouping on aligned source lines`);if(h(this.id,`segmentCapacity`,n.segmentCapacity,1),h(this.id,`intersectionCapacity`,n.intersectionCapacity,1),h(this.id,`rowsPerVertex`,n.rowsPerVertex??1,1),h(this.id,`maximumIterations`,n.maximumIterations??0,0),n.original.lineOffsets.length!==n.raw.lineOffsets.length||!Number.isFinite(n.distance)||!(Number.isFinite(n.tolerance)&&n.tolerance>=0))throw Error(`Invalid offset component contract`);if(g(n.output.positions,[`float32x2`],this.id),g(n.output.components,[`uint32x4`],this.id),g(n.output.sourceEdges,[`uint32`],this.id),g(n.output.status,[`uint32x4`],this.id),n.output.sourceEdges.length!==n.output.positions.length||n.output.status.length!==2)throw Error(`Invalid offset output size`);r(this.id,n.output,[Object.keys(n.output)]),_(this.id,Object.values(n.output),[n.original.positions,n.original.lineOffsets,n.original.featureOffsets,n.raw.positions,n.raw.lineOffsets,n.raw.featureOffsets])}getCommandNodes(e){let{props:t,id:r}=this,i=t.segmentCapacity;n(e,r,Object.fromEntries([t.original.positions,t.original.lineOffsets,t.original.featureOffsets,t.raw.positions,t.raw.lineOffsets,t.raw.featureOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),o(e,r,t.raw.positions.length,t.raw.lineOffsets.length-1,t.intersectionCapacity);let c=t.original.positions.length*6+2;a(e,r,{fragmentsAndMetadata:i*(c-1)*16,cuts:i*c*12,nodedEndpoints:i*16,assemblyFlagsRanksRowsIncoming:i*(c-1)*4});let l=(t,n,i)=>s(e,`${r}-${t}`,n,i),d={count:l(`count`,`uint32`,1),requiredCount:l(`required`,`uint32`,1),overflow:l(`overflow`,`uint32`,1),candidateOverflow:l(`candidate-overflow`,`uint32`,1)},f={endpoints:l(`endpoints`,`float32x4`,i),sourceFeatureIds:l(`source-lines`,`uint32`,i),sourceRingIds:l(`source-rings`,`uint32`,i),sourceEdgeIds:l(`source-edges`,`uint32`,i),sourceStartParameters:l(`starts`,`float32`,i),sourceEndParameters:l(`ends`,`float32`,i),status:d},h=t.original.positions.length*6+2,g=i*(h-1),_=Math.min(t.maximumIterations??g,g),v=l(`cuts`,`float32`,i*h*3),y=l(`fragments`,`float32x4`,g),b=s(e,`${r}-fragment-metadata`,`uint32`,g*4);return[...new u({id:`${r}-node`,lines:{kind:`lines`,positions:t.raw.positions,lineOffsets:t.raw.lineOffsets},intersectionCapacity:t.intersectionCapacity,output:f}).getCommandNodes(e),p(e,{id:`${r}-clip-distance-band`,operation:`GPUOffsetCurveComponents`,invocationCount:i,bindings:[{name:`positions`,view:t.original.positions,type:`f32`,access:`read`},{name:`offsets`,view:t.original.lineOffsets,type:`u32`,access:`read`},{name:`endpoints`,view:f.endpoints,type:`f32`,access:`read`},{name:`lines`,view:f.sourceFeatureIds,type:`u32`,access:`read`},{name:`edges`,view:f.sourceEdgeIds,type:`u32`,access:`read`},{name:`cuts`,view:v,type:`f32`,access:`read_write`},{name:`fragments`,view:y,type:`f32`,access:`read_write`},{name:`metadata`,view:b,type:`u32`,access:`read_write`}],declarations:`const CUTS:u32=${h}u;
const ORIGINAL_POSITION_COUNT:u32=${t.original.positions.length}u;
const DISTANCE:f32=${m(Math.abs(t.distance))};
const TOLERANCE:f32=${m(t.tolerance)};
${S(`point`,`positions`)}
${U}
fn insertCut(base:u32,count:u32,value:f32,position:vec2f)->u32 {
 if(!(value>0.0 && value<1.0) || count>=CUTS) {return count;}
 var destination=count;
 for(var slot=count;slot>0u;slot--) {
  if(cuts[cutsOffset+(base+slot-1u)*3u]<=value) {break;}
  destination=slot-1u;
 }
 if(destination>0u && cuts[cutsOffset+(base+destination-1u)*3u]==value) {return count;}
 for(var slot=count;slot>destination;slot--) {for(var component=0u;component<3u;component++) {cuts[cutsOffset+(base+slot)*3u+component]=cuts[cutsOffset+(base+slot-1u)*3u+component];}}
 cuts[cutsOffset+(base+destination)*3u]=value;cuts[cutsOffset+(base+destination)*3u+1u]=position.x;cuts[cutsOffset+(base+destination)*3u+2u]=position.y;return count+1u;
}
fn separation(query:vec2f,firstEdge:u32,endEdge:u32,owner:u32,outerJoin:bool,roundingSign:f32)->f32 {
 var minimum=3.0e38;
 for(var vertex=firstEdge;vertex<endEdge;vertex++) {
  if(outerJoin && (vertex==owner || vertex+1u==owner)) {continue;}
  let start=point(vertex);let direction=point(vertex+1u)-start;let denominator=dot(direction,direction);if(denominator==0.0) {continue;}
  let delta=query-start;let projection=dot(delta,direction)/denominator;
  var normal=vec2f(-direction.y,direction.x)/sqrt(denominator);
  var separation=abs(delta.x*normal.x+delta.y*normal.y);
  if(projection<=0.0) {separation=length(delta);if(separation>0.0) {normal=delta/separation;}}
  if(projection>=1.0) {let residual=query-point(vertex+1u);separation=length(residual);if(separation>0.0) {normal=residual/separation;}}
  let roundingFloor=1.1920928955078125e-7*(DISTANCE+abs(query.x*normal.x)+abs(query.y*normal.y));
  minimum=min(minimum,separation+roundingSign*roundingFloor);
 }
 return minimum;
}`,body:`let base=index*CUTS;let fragmentBase=index*(CUTS-1u);
for(var slot=0u;slot<CUTS-1u;slot++) {metadata[metadataOffset+(fragmentBase+slot)*4u+2u]=0u;}
let lossWord=metadataOffset+fragmentBase*4u+3u;metadata[lossWord]=0u;
let line=lines[linesOffset+index];if(line>=${t.original.lineOffsets.length-1}u) {return;}
let firstVertex=offsets[offsetsOffset+line];let endVertex=offsets[offsetsOffset+line+1u];
if(firstVertex>endVertex || endVertex>ORIGINAL_POSITION_COUNT) {metadata[lossWord]=1u;return;}
let endEdge=max(endVertex,1u)-1u;
let first=vec2f(endpoints[endpointsOffset+index*4u],endpoints[endpointsOffset+index*4u+1u]);let last=vec2f(endpoints[endpointsOffset+index*4u+2u],endpoints[endpointsOffset+index*4u+3u]);let direction=last-first;let squaredLength=dot(direction,direction);if(squaredLength==0.0) {return;}
let rawEdge=edges[edgesOffset+index];let owner=rawEdge/${t.rowsPerVertex??1}u;var outerJoin=false;
if(rawEdge%${t.rowsPerVertex??1}u+1u<${t.rowsPerVertex??1}u && owner>firstVertex && owner<endEdge) {
 let incoming=point(owner)-point(owner-1u);let outgoing=point(owner+1u)-point(owner);
 outerJoin=(incoming.x*outgoing.y-incoming.y*outgoing.x)*${m(t.distance)}<0.0;
}
cuts[cutsOffset+base*3u]=0.0;cuts[cutsOffset+base*3u+1u]=first.x;cuts[cutsOffset+base*3u+2u]=first.y;
cuts[cutsOffset+(base+1u)*3u]=1.0;cuts[cutsOffset+(base+1u)*3u+1u]=last.x;cuts[cutsOffset+(base+1u)*3u+2u]=last.y;var count=2u;
for(var vertex=firstVertex;vertex<endEdge;vertex++) {
 if(outerJoin && (vertex==owner || vertex+1u==owner)) {continue;}
 let start=point(vertex);let finish=point(vertex+1u);let edge=finish-start;let lengthSquared=dot(edge,edge);if(lengthSquared==0.0) {continue;}
 let normal=vec2f(-edge.y,edge.x)/sqrt(lengthSquared);let denominator=dot(direction,normal);
 if(abs(denominator)>1e-20) {for(var side=0u;side<2u;side++) {
  let bandDistance=select(-DISTANCE,DISTANCE,side==1u);
  let fraction=(bandDistance-dot(first-start,normal))/denominator;var position=first+fraction*direction;
  if(normal.x==0.0) {position.y=start.y+bandDistance*normal.y;}
  if(normal.y==0.0) {position.x=start.x+bandDistance*normal.x;}
  let projection=dot(position-start,edge)/lengthSquared;
  if(projection>=0.0 && projection<=1.0) {count=insertCut(base,count,fraction,position);}
 }}
 for(var endpoint=0u;endpoint<2u;endpoint++) {
  let center=select(start,finish,endpoint==1u);
  if(endpointTangent(first-center,direction,DISTANCE) || endpointTangent(last-center,direction,DISTANCE)) {continue;}
  let delta=first-center;var segmentLength=sqrt(squaredLength);var unit=direction/segmentLength;
  if(direction.y==0.0) {segmentLength=abs(direction.x);unit=vec2f(sign(direction.x),0.0);}
  else if(direction.x==0.0) {segmentLength=abs(direction.y);unit=vec2f(0.0,sign(direction.y));}
  let along=dot(delta,unit);let across=delta.x*unit.y-delta.y*unit.x;
  let discriminant=(DISTANCE-abs(across))*(DISTANCE+abs(across));
  if(discriminant>=0.0) {
   let root=sqrt(discriminant);
   // Construct the geometric circle intersection directly. Reconstructing a tangent via a
   // rounded fraction can turn x=3 into 3.000000238 and prevent a reversed spur cancelling.
   let foot=center+across*vec2f(unit.y,-unit.x);
   count=insertCut(base,count,(-along-root)/segmentLength,foot-root*unit);
   count=insertCut(base,count,(-along+root)/segmentLength,foot+root*unit);
  }
 }
}
// Cut coordinates are stored once at insertion, and moved with their parameters while sorting.
let outward=vec2f(-direction.y,direction.x)/sqrt(squaredLength);
for(var slot=0u;slot+1u<count;slot++) {
 let startParameter=cuts[cutsOffset+(base+slot)*3u];let endParameter=cuts[cutsOffset+(base+slot+1u)*3u];if(endParameter<=startParameter) {continue;}
 let start=vec2f(cuts[cutsOffset+(base+slot)*3u+1u],cuts[cutsOffset+(base+slot)*3u+2u]);
 let finish=vec2f(cuts[cutsOffset+(base+slot+1u)*3u+1u],cuts[cutsOffset+(base+slot+1u)*3u+2u]);
 if(all(start==finish)) {continue;}
 let middle=first+0.5*(startParameter+endParameter)*direction;
 // Probe far enough to move along the normal (four relative ULPs of coordinate magnitude), independently
 // of endpoint identity. A 1e-5-unit probe cannot move x at projected-coordinate magnitudes.
 let roundingFloor=1.1920928955078125e-7*max(DISTANCE,max(abs(middle.x*outward.x),abs(middle.y*outward.y)));
 let roundingStep=4.0*roundingFloor;
 let epsilon=max(roundingStep,max(1e-5,max(TOLERANCE*2.0,DISTANCE*1e-5)));
 if(separation(middle,firstVertex,endEdge,owner,outerJoin,1.0)+TOLERANCE<DISTANCE) {continue;}
 // A probe longer than this interval cannot decide its local two-sided coverage. Retain the
 // already distance-band-selected interval rather than removing a tiny connector.
 if(distance(start,finish)>epsilon && max(separation(middle+epsilon*outward,firstVertex,endEdge,owner,outerJoin,-1.0),separation(middle-epsilon*outward,firstVertex,endEdge,owner,outerJoin,-1.0))<=DISTANCE+epsilon*0.05) {continue;}
 let fragment=fragmentBase+slot;
 fragments[fragmentsOffset+fragment*4u]=start.x;fragments[fragmentsOffset+fragment*4u+1u]=start.y;fragments[fragmentsOffset+fragment*4u+2u]=finish.x;fragments[fragmentsOffset+fragment*4u+3u]=finish.y;
 metadata[metadataOffset+fragment*4u]=line;metadata[metadataOffset+fragment*4u+1u]=owner;metadata[metadataOffset+fragment*4u+2u]=1u;
}`}),...g<=256?[p(e,{id:`${r}-clear-components`,operation:`GPUOffsetCurveComponents`,invocationCount:t.output.components.length*4,bindings:[{name:`components`,view:t.output.components,type:`u32`,access:`read_write`}],body:`components[componentsOffset+index]=0u;`}),p(e,{id:`${r}-components`,operation:`GPUOffsetCurveComponents`,invocationCount:1,bindings:[{name:`fragments`,view:y,type:`f32`,access:`read`},{name:`metadata`,view:b,type:`u32`,access:`read_write`},{name:`positions`,view:t.output.positions,type:`f32`,access:`read_write`},{name:`components`,view:t.output.components,type:`u32`,access:`read_write`},{name:`sources`,view:t.output.sourceEdges,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`const CAPACITY:u32=${g}u;
const MAXIMUM_ITERATIONS:u32=${_}u;
fn startPoint(fragment:u32)->vec2f {return vec2f(fragments[fragmentsOffset+fragment*4u],fragments[fragmentsOffset+fragment*4u+1u]);}
fn endPoint(fragment:u32)->vec2f {return vec2f(fragments[fragmentsOffset+fragment*4u+2u],fragments[fragmentsOffset+fragment*4u+3u]);}
// Shared noded/clipped endpoints establish topology; proximity must never bridge a clipped gap.
fn matches(left:vec2f,right:vec2f)->bool {return all(left==right);}
fn writeVertex(index:u32,value:vec2f,source:u32) {if(index<${t.output.positions.length}u) {positions[positionsOffset+index*2u]=value.x;positions[positionsOffset+index*2u+1u]=value.y;sources[sourcesOffset+index]=source;}}`,body:`var componentCount=0u;var vertexCount=0u;var writtenComponents=0u;var writtenVertices=0u;
// Opposite coincident fragments bound no offset component; cancel collapsed spurs.
for(var candidate=0u;candidate<CAPACITY;candidate++) {if(metadata[metadataOffset+candidate*4u+2u]!=1u) {continue;}
 for(var other=candidate+1u;other<CAPACITY;other++) {if(metadata[metadataOffset+other*4u+2u]!=1u || metadata[metadataOffset+other*4u]!=metadata[metadataOffset+candidate*4u]) {continue;}
  if(matches(startPoint(candidate),endPoint(other)) && matches(endPoint(candidate),startPoint(other))) {metadata[metadataOffset+candidate*4u+2u]=0u;metadata[metadataOffset+other*4u+2u]=0u;break;}
  if(matches(startPoint(candidate),startPoint(other)) && matches(endPoint(candidate),endPoint(other))) {metadata[metadataOffset+other*4u+2u]=0u;}
 }
}
var consumed=0u;var iterationLimit=0u;
for(var componentRound=0u;componentRound<CAPACITY && consumed<MAXIMUM_ITERATIONS;componentRound++) {
 var seed=0xffffffffu;
 for(var candidate=0u;candidate<CAPACITY;candidate++) {if(metadata[metadataOffset+candidate*4u+2u]!=1u) {continue;}
  if(seed==0xffffffffu) {seed=candidate;}
  var incoming=false;for(var other=0u;other<CAPACITY;other++) {if(other!=candidate && metadata[metadataOffset+other*4u+2u]==1u && metadata[metadataOffset+other*4u]==metadata[metadataOffset+candidate*4u] && matches(endPoint(other),startPoint(candidate))) {incoming=true;break;}}
  if(!incoming) {seed=candidate;break;}
 }
 if(seed==0xffffffffu) {break;}
 let componentStart=vertexCount;let line=metadata[metadataOffset+seed*4u];var fragment=seed;
 writeVertex(vertexCount,startPoint(seed),metadata[metadataOffset+seed*4u+1u]);vertexCount++;
 for(var step=0u;step<CAPACITY;step++) {
  if(consumed==MAXIMUM_ITERATIONS || fragment==0xffffffffu) {break;}
  consumed++;
  metadata[metadataOffset+fragment*4u+2u]=2u;let finish=endPoint(fragment);writeVertex(vertexCount,finish,metadata[metadataOffset+fragment*4u+1u]);vertexCount++;
  var next=0xffffffffu;for(var candidate=0u;candidate<CAPACITY;candidate++) {if(metadata[metadataOffset+candidate*4u+2u]==1u && metadata[metadataOffset+candidate*4u]==line && matches(finish,startPoint(candidate))) {next=candidate;break;}}
  fragment=next;
 }
 if(fragment!=0xffffffffu) {iterationLimit=1u;break;}
 if(componentCount<${t.output.components.length}u && vertexCount<=${t.output.positions.length}u) {components[componentsOffset+componentCount*4u]=componentStart;components[componentsOffset+componentCount*4u+1u]=vertexCount-componentStart;components[componentsOffset+componentCount*4u+2u]=line;writtenComponents++;writtenVertices=vertexCount;}componentCount++;
}
let overflow=componentCount>${t.output.components.length}u || vertexCount>${t.output.positions.length}u;
status[statusOffset]=writtenComponents;status[statusOffset+1u]=writtenVertices;status[statusOffset+2u]=componentCount;status[statusOffset+3u]=vertexCount;status[statusOffset+4u]=select(0u,1u,overflow);status[statusOffset+6u]=iterationLimit;status[statusOffset+7u]=0u;`})]:H(e,{id:`${r}-assembly`,capacity:g,maximumIterations:_,fragments:y,metadata:b,output:t.output}),p(e,{id:`${r}-assembly-completeness`,operation:`GPUOffsetCurveComponents`,invocationCount:g,bindings:[{name:`metadata`,view:b,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`atomic<u32>`,access:`read_write`}],body:`let base=metadataOffset+index*4u;
if(metadata[base+2u]==1u || (index%${h-1}u==0u && metadata[base+3u]!=0u)) {
 atomicOr(&status[statusOffset+6u],1u);
}`}),p(e,{id:`${r}-noding-status`,operation:`GPUOffsetCurveComponents`,invocationCount:1,bindings:[{name:`overflow`,view:d.overflow,type:`u32`,access:`read`},{name:`candidate`,view:d.candidateOverflow,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],body:`status[statusOffset+5u]=overflow[overflowOffset]|candidate[candidateOffset];
if(status[statusOffset+6u]!=0u) {status[statusOffset]=0u;status[statusOffset+1u]=0u;}`}),...t.original.featureOffsets?[p(e,{id:`${r}-component-features`,operation:`GPUOffsetCurveComponents`,invocationCount:t.output.components.length,bindings:[{name:`features`,view:t.original.featureOffsets,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read`},{name:`components`,view:t.output.components,type:`u32`,access:`read_write`}],body:`if(index>=status[statusOffset]) {return;}
let base=componentsOffset+index*4u;let line=components[base+2u];
var low=0u;var high=${t.original.featureOffsets.length-1}u;
for(var step=0u;step<${G}u && high-low>1u;step++) {
 let middle=low+(high-low)/2u;if(features[featuresOffset+middle]<=line) {low=middle;} else {high=middle;}
}
components[base+3u]=low;`})]:[]]}},q=[`round`,`mitre`,`bevel`],J=8,Y=1024,X=[.03,.06,.09,.12,.15],Z=.5,Q=128;function $(e,t,n,r,i){k(e,{id:`component-edges`,invocationCount:r.length,bindings:[{name:`components`,buffer:t,access:`read`},{name:`status`,buffer:n,access:`read`},{name:`edges`,buffer:r,access:`read_write`},{name:`categories`,buffer:i,access:`read_write`}],body:`let writtenComponents = status[statusOffset];
  let writtenVertices = status[statusOffset + 1u];
  let requiredComponents = status[statusOffset + 2u];
  let requiredVertices = status[statusOffset + 3u];
  let loss = status[statusOffset + 4u] | status[statusOffset + 5u] | status[statusOffset + 6u];
  let complete = loss == 0u && writtenComponents == requiredComponents &&
    writtenVertices == requiredVertices && writtenVertices <= ${r.length}u;
  let componentCount = select(0u, min(writtenComponents, ${t.length}u),
    complete && index < writtenVertices);
  var nextVertex = index;
  var category = 0xffffffffu;
  for (var component = 0u; component < componentCount; component++) {
    let first = components[componentsOffset + component * 4u];
    let count = components[componentsOffset + component * 4u + 1u];
    if (first <= writtenVertices && count <= writtenVertices - first &&
        index >= first && index - first < count) {
      category = component;
      if (index - first + 1u < count) { nextVertex = index + 1u; }
      break;
    }
  }
  edges[edgesOffset + index * 2u] = index;
  edges[edgesOffset + index * 2u + 1u] = nextVertex;
  categories[categoriesOffset + index] = category;`})}var ee=C({parameters:A,caption:`The raw offset of a river reach, cleaned into valid components.`,buildCache:5,createInputs:({world:e})=>{let t=Float32Array.from(T(1,24,e).flat());return{positions:t,vertexCount:24,restPoint:D((e,n)=>w(t,e,n)?.distance??null,.09/Z,e)}},build(n,{positions:r,vertexCount:i},a){let o=q[a.joinStyle],s=e(o,J,`buffer`),c=i*s,l=n.upload(`original`,`float32x2`,r),u=n.upload(`original-offsets`,`uint32`,Uint32Array.of(0,i)),d=n.allocate(`raw`,`float32x2`,c),f=n.upload(`raw-offsets`,`uint32`,Uint32Array.of(0,c)),p=n.upload(`parameters`,`float32`,Float32Array.of(a.distance,5,0,0));n.graph.add(new t({positions:l.view,lineOffsets:u.view,joinStyle:o,quadSegments:J,insideTurns:`buffer`,parameters:p.view,output:{positions:d.view}}));let m=n.allocate(`cleaned`,`float32x2`,Y),h=n.allocate(`components`,`uint32x4`,Q),g=n.allocate(`status`,`uint32x4`,2);n.graph.add(new K({original:{positions:l.view,lineOffsets:u.view},raw:{positions:d.view,lineOffsets:f.view},rowsPerVertex:s,distance:a.distance,tolerance:a.distance*.01,segmentCapacity:512,intersectionCapacity:256,output:{positions:m.view,sourceEdges:n.allocate(`source-edges`,`uint32`,Y).view,components:h.view,status:g.view}}));let _=n.allocate(`component-edges`,`uint32x2`,Y),v=n.allocate(`component-categories`,`uint32`,Y);return $(n,h,g,_,v),{outputs:{original:l,raw:d,cleaned:m,edges:_,categories:v,originalIds:n.upload(`original-ids`,`uint32`,E(i)),rawIds:n.upload(`raw-ids`,`uint32`,E(c))}}},rebuildOn:[`distance`,`joinStyle`],interaction:{kind:`reach`,hint:`move away from the river`,rest:({inputs:e,toUnit:t})=>t(e.restPoint),resolve(e,{inputs:t,values:n}){let r=w(t.positions,e.x,e.y),i=O(X,(r?.distance??0)*Z);return{settle:{distance:i},glyphs:r?[{shape:`ring`,at:r.point,radius:i,dashed:!0},{shape:`line`,from:[e.x,e.y],to:r.point,dashed:!0}]:[],readout:i===n.distance?`distance ${i.toFixed(3)} · ${n.joinStyle===0?`round`:n.joinStyle===1?`mitre`:`bevel`} joins`:`distance ${n.distance.toFixed(3)} -> ${i.toFixed(3)}`}}},draw:({outputs:e,inputs:t,theme:n})=>[{layer:`paths`,context:!0,nodes:e.raw,ids:e.rawIds,count:e.rawIds.length,radius:1.2},{layer:`segments`,nodes:e.cleaned,edges:e.edges,values:e.categories,radius:2.8},{layer:`paths`,nodes:e.original,ids:e.originalIds,count:t.vertexCount,color:[...n.ink,1],radius:1.4}]});export{$ as addOffsetCurveComponentEdges,ee as default};