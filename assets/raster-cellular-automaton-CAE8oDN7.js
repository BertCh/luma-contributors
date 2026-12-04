import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{D as n,I as r,N as i,_ as a,j as o,v as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c,n as l}from"./construction-snapshot-DoJVhTks.js";import{a as u}from"./raster-grid-metadata-DO6MhI3g.js";import{r as d}from"./raster-storage-preflight-7PdhsIKy.js";import{t as f}from"./gpu-reduction-3lRYdrui.js";import{o as p,s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as h,t as g}from"./philox-random-CF1QEW4n.js";import{t as _}from"./gpu-raster-grid-Czdi1kaA.js";import{n as v}from"./define-run-CmSjKmXo.js";import{M as y,N as b,V as x}from"./pointer-overlay-BrluZLp7.js";import{vl as S}from"./entry-preview-BpX85BBF.js";import{t as C}from"./bands-B1XJ904f.js";var w=`raster-cellular-automaton`,T=4294967295,E=2**24;function D(e,n,r,i){return a(e,`stateCount`,n,1,16),t(e,r===`moore`||r===`von-neumann`,`neighborhood must be 'moore' or 'von-neumann'`),t(e,i===`count`||i===`sum`,`neighborAggregation must be 'count' or 'sum'`),1+(r===`moore`?8:4)*(i===`sum`?n-1:1)}function O(e){let{stateCount:n,neighborhood:r=`moore`,neighborAggregation:i=`count`,stepCount:o,seed:s=0,transitions:c}=e,{countedState:l=Math.min(1,n-1),fixedState:u=0}=e,d=w,f=D(d,n,r,i);a(d,`stepCount`,o,0,128),a(d,`seed`,s,0,T),a(d,`countedState`,l,0,n-1),a(d,`fixedState`,u,0,n-1),t(d,c?.length===n,`transitions must contain ${n} state rows`);let p=new Uint32Array(4+n*f);p.set([o,s,l,u]);for(let e=0;e<n;e++){let r=c[e];t(d,r?.length===f,`transitions[${e}] must contain ${f} ${i===`count`?`neighbor-count`:`neighbor-sum`} entries`);for(let i=0;i<f;i++){let o=`transitions[${e}][${i}]`,s=r[i];t(d,!!s,`${o} must supply a transition`);let{nextState:c,probability:l=1}=s;a(d,`${o}.nextState`,c,0,n-1),t(d,Number.isFinite(l)&&l>=0&&l<=1,`${o}.probability must be finite in [0, 1]`);let u=Math.ceil(l*E);p[4+e*f+i]=u*16+c}}return p}function k(e,t){return`
const STATE_COUNT = ${e}u;
fn isCellEnabled(cellIndex: u32) -> bool {
  return ${t?`cellValidity[cellValidityOffset + cellIndex] != 0u`:`true`};
}
`}function A(e,t,n,r){return`
let requestedSteps = parameters[parametersOffset];
let countedState = parameters[parametersOffset + 2u];
let fixedState = parameters[parametersOffset + 3u];
var valid = requestedSteps <= ${n}u &&
  countedState < ${e}u && fixedState < ${e}u;
// This is the small rule table (at most 16 states by 121 columns), independent of raster size.
for (var entry = 0u; entry < ${e*t}u; entry++) {
  let ruleWord = parameters[parametersOffset + 4u + entry];
  valid = valid && ruleWord % 16u < ${e}u &&
    ruleWord / 16u <= ${E}u;
}
let steps = select(0u, requestedSteps, valid);
runInfo[runInfoOffset] = steps;
runInfo[runInfoOffset + 1u] = u32(valid);
${r}
for (var stepIndex = steps; stepIndex < ${n}u; stepIndex++) {
  dispatch[dispatchOffset + 3u * stepIndex] = 0u;
}
if ((steps & 1u) == 0u) { dispatch[dispatchOffset + ${n*3}u] = 0u; }
`}function j(e,t,n,r,i,a){let o={fixed:`if (column < 0 || column >= WIDTH || row < 0 || row >= HEIGHT) {
    return getNeighborContribution(parameters[parametersOffset + 3u], countedState);
  }
  let sampleColumn = column;
  let sampleRow = row;`,wrap:`let sampleColumn = wrapCoordinate(column, WIDTH);
  let sampleRow = wrapCoordinate(row, HEIGHT);`,clamp:`let sampleColumn = clamp(column, 0, WIDTH - 1);
  let sampleRow = clamp(row, 0, HEIGHT - 1);`}[i];return`
${h}
${k(n,r)}
const WIDTH = ${e}i;
const HEIGHT = ${t}i;
override STEP_INDEX: u32;
fn wrapCoordinate(coordinate: i32, length: i32) -> i32 {
  if (coordinate < 0) { return length - 1; }
  if (coordinate == length) { return 0; }
  return coordinate;
}
fn getNeighborContribution(sampleState: u32, countedState: u32) -> u32 {
  return ${a===`sum`?`sampleState`:`u32(sampleState == countedState)`};
}
fn getNeighborValue(column: i32, row: i32, countedState: u32) -> u32 {
  ${o}
  let neighborIndex = u32(sampleRow) * u32(WIDTH) + u32(sampleColumn);
  let sampleState = source[sourceOffset + neighborIndex];
  return select(0u, getNeighborContribution(sampleState, countedState),
    isCellEnabled(neighborIndex) && sampleState < STATE_COUNT);
}
`}function M(e,t){return`
let previousState = source[sourceOffset + index];
var nextState = previousState;
if (isCellEnabled(index) && previousState < STATE_COUNT) {
  let column = i32(index % u32(WIDTH));
  let row = i32(index / u32(WIDTH));
  let countedState = parameters[parametersOffset + 2u];
  var neighborAggregate = getNeighborValue(column - 1, row, countedState)
    + getNeighborValue(column + 1, row, countedState)
    + getNeighborValue(column, row - 1, countedState)
    + getNeighborValue(column, row + 1, countedState);
  ${t===`moore`?`neighborAggregate += getNeighborValue(column - 1, row - 1, countedState)
    + getNeighborValue(column + 1, row - 1, countedState)
    + getNeighborValue(column - 1, row + 1, countedState)
    + getNeighborValue(column + 1, row + 1, countedState);`:``}
  let ruleIndex = previousState * ${e}u + neighborAggregate;
  let ruleWord = parameters[parametersOffset + 4u + ruleIndex];
  let threshold = ruleWord / 16u;
  let targetState = ruleWord % 16u;
  if (threshold == ${E}u) {
    nextState = targetState;
  } else if (threshold != 0u && targetState != previousState) {
    let counter = vec4<u32>(index, generation[generationOffset] + STEP_INDEX, 0u, 0u);
    let key = vec2<u32>(parameters[parametersOffset + 1u], ${g.cellularAutomaton.id}u);
    let draw = philox4x32(counter, key).x >> 8u;
    nextState = select(previousState, targetState, draw < threshold);
  }
}
destination[destinationOffset + index] = nextState;
changes[changesOffset + index] += u32(nextState != previousState);
`}function N(e,t){let{id:n,width:r,height:i,stateCount:a,transitionColumns:o,neighborhood:s,neighborAggregation:l,boundaryMode:u,maximumSteps:d,state:h,validity:g,scratch:_,generation:v,parameters:y,output:b}=t,x=`GPURasterCellularAutomaton`,S=r*i,C=c(e,`${n}-cell-changes`,`uint32`,S),w=c(e,`${n}-cell-invalid`,`uint32`,S),T=c(e,`${n}-run-info`,`uint32`,2),E=[S],D=p(e,{id:`${n}-dispatch`,operation:x,shapes:Array.from({length:d+1},()=>E)}),O=g?[{name:`cellValidity`,view:g,type:`u32`,access:`read`}]:[],N={name:`runInfo`,view:T,type:`u32`,access:`read`},P={name:`parameters`,view:y,type:`u32`,access:`read`},F={name:`changes`,view:C,type:`u32`,access:`read_write`},I={name:`generation`,view:v,type:`u32`,access:`read`},L=[m(e,{id:`${n}-init-run`,operation:x,invocationCount:1,bindings:[P,{...N,access:`read_write`},D.binding],body:A(a,o,d,D.armWGSL)}),m(e,{id:`${n}-init-cells`,operation:x,invocationCount:S,bindings:[{name:`source`,view:h,type:`u32`,access:`read`},...O,F,{name:`invalid`,view:w,type:`u32`,access:`read_write`}],declarations:k(a,!!g),body:`
changes[changesOffset + index] = 0u;
invalid[invalidOffset + index] =
  u32(isCellEnabled(index) && source[sourceOffset + index] >= STATE_COUNT);
`})],R=j(r,i,a,!!g,u,l),z=M(o,s);for(let t=0;t<d;t++){let[r,i]=t%2==0?[h,_]:[_,h];L.push(m(e,{id:`${n}-step-${t}`,operation:x,invocationCount:S,...D.getGate(t),bindings:[{name:`source`,view:r,type:`u32`,access:`read`},{name:`destination`,view:i,type:`u32`,access:`read_write`},...O,P,I,F],declarations:R,constants:{STEP_INDEX:t},body:z}))}L.push(m(e,{id:`${n}-copy-odd-result`,operation:x,invocationCount:S,...D.getGate(d),bindings:[{name:`source`,view:_,type:`u32`,access:`read`},{name:`destination`,view:h,type:`u32`,access:`read_write`}],body:`destination[destinationOffset + index] = source[sourceOffset + index];`}));for(let[t,r,i]of[[`changes`,C,b.changeCount],[`invalid`,w,b.status.invalidCount]])L.push(...new f({id:`${n}-sum-${t}`,input:r,output:i,operation:`sum`}).getCommandNodes(e));return L.push(m(e,{id:`${n}-publish`,operation:x,invocationCount:1,bindings:[N,{...I,access:`read_write`},{name:`invalidCount`,view:b.status.invalidCount,type:`u32`,access:`read`},{name:`iterationCount`,view:b.status.iterationCount,type:`u32`,access:`read_write`},{name:`complete`,view:b.status.complete,type:`u32`,access:`read_write`}],body:`
let steps = runInfo[runInfoOffset];
generation[generationOffset] += steps;
iterationCount[iterationCountOffset] = steps;
complete[completeOffset] = u32(runInfo[runInfoOffset + 1u] != 0u && invalidCount[invalidCountOffset] == 0u);
`})),L}var P=[`iterationCount`,`invalidCount`,`complete`],F={count:!0,requiredCount:!0,overflow:!0,candidateOverflow:!0,uncertainCount:!0,unresolvedCount:!0,converged:!0,iterationLimitReached:!0,approximation:!0,vertexCount:!0,requiredVertexCount:!0,ringCount:!0,requiredRingCount:!0,antimeridianUncertainCount:!0,poleUncertainCount:!0},I=2147483647,L=class{id;estimatedCommandNodeCount;kernelProps;views;constructor(n){t(w,typeof n==`object`&&!!n,`props must supply the automaton configuration`);let{id:c=w,grid:d,state:f,stateCount:p,neighborhood:m=`moore`,neighborAggregation:h=`count`,boundaryMode:g=`fixed`,maximumSteps:_=1,scratch:v,generation:y,parameters:b,output:x}=l(n,[`id`,`grid`,`state`,`stateCount`,`neighborhood`,`neighborAggregation`,`boundaryMode`,`maximumSteps`,`scratch`,`generation`,`parameters`,`output`]);this.id=c,t(c,typeof d==`object`&&!!d,`grid must supply raster metadata`);let S=l(d,[`width`,`height`,`affine`,`pixelInterpretation`]);t(c,typeof S.affine?.every==`function`,`grid affine must be six finite values`);let C=u(c,S);a(c,`grid.width`,S.width,1,I),a(c,`grid.height`,S.height,1,I),a(c,`maximumSteps`,_,0,128),a(c,`grid cell count for maximumSteps`,C,1,Math.floor(T/Math.max(_,1)));let E=D(c,p,m,h);e(c,`boundaryMode`,g,[`fixed`,`wrap`,`clamp`]),t(c,typeof f==`object`&&!!f,`state must be a uint32 buffer band`);let O=l(f,[`storage`,`format`,`validity`,`scale`,`offset`,`noDataValue`]);t(c,O.storage!=null&&typeof O.storage==`object`,`state.storage must supply a uint32 buffer view`);let k=l(O.storage,[`kind`,`values`]);t(c,k.kind===`buffer`&&O.format===`uint32`,`state must be a uint32 buffer band`),t(c,O.scale===void 0||O.scale===1,`state.scale must be 1`),t(c,O.offset===void 0||O.offset===0,`state.offset must be 0`),t(c,O.noDataValue===void 0,`state.noDataValue must be omitted; use state.validity`),t(c,typeof x==`object`&&!!x,`output must supply changeCount and status`);let{changeCount:A,status:j}=l(x,[`changeCount`,`status`]);t(c,typeof j==`object`&&!!j&&Reflect.ownKeys(j).every(e=>P.some(t=>t===e))&&!Object.keys(F).some(e=>e in j),`output.status must contain only iterationCount, invalidCount and complete`);let M=l(j,P),N={parameters:b,"state.validity":O.validity},L={"state.storage.values":k.values,scratch:v,generation:y,"output.changeCount":A,"output.status.iterationCount":M.iterationCount,"output.status.invalidCount":M.invalidCount,"output.status.complete":M.complete},R={...N,...L},z={id:c,contributor:`GPURasterCellularAutomaton`};for(let[e,t]of Object.entries(R)){if(e===`state.validity`&&t===void 0)continue;let n=e===`parameters`?4+p*E:e.startsWith(`state.`)||e===`scratch`?C:1;o(t,[`uint32`],z,e),i(c,e,t,n)}for(let[e,n]of Object.entries({"state.storage.values":k.values,scratch:v,generation:y}))t(c,!n.buffer.transient,`${e} must be imported persistent storage`);let B=new Map;for(let[e,t]of Object.entries(N))t&&B.set(r(t),e);for(let[e,n]of Object.entries(L)){let i=r(n),a=B.get(i);t(c,a===void 0,`${e} must use a different buffer from ${a}`),B.set(i,e)}this.views=Object.values(R),this.kernelProps={id:c,width:S.width,height:S.height,stateCount:p,transitionColumns:E,neighborhood:m,neighborAggregation:h,boundaryMode:g,maximumSteps:_,state:k.values,validity:O.validity,scratch:v,generation:y,parameters:b,output:{changeCount:A,status:M}},this.estimatedCommandNodeCount=4+_+10,s(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let{width:t,height:r}=this.kernelProps;return n(this.id,e,this.views),d(e,this.id,this.views,{"per-cell change and invalid counts (each)":t*r*4,"indirect dispatch records":(this.kernelProps.maximumSteps+1)*3*4}),N(e,this.kernelProps)}},R=64,z=40,B=2560,V=[[188/255,178/255,155/255],[38/255,112/255,82/255],[224/255,93/255,39/255]],H={stateCount:3,countedState:2,transitions:[Array.from({length:9},()=>({nextState:1,probability:.075})),Array.from({length:9},(e,t)=>({nextState:t?2:1})),Array.from({length:9},()=>({nextState:0}))]},U=v({parameters:S,caption:`Cells cycle through empty ground, trees and fire on a wrapping grid.`,createInputs({random:e,world:t}){let n=[0,0,t.width,t.height],r=new Float32Array(B*2);for(let e=0;e<B;e++){let t=e%R,i=Math.floor(e/R);r.set(x(R,z,n,t,i),e*2)}return{columns:R,rows:z,forest:Uint32Array.from({length:B},()=>Number(e()>=.2)),cellCenters:b(r),ignition:1246}},build(e,t){let n=_({width:R,height:z}),r=e.allocate(`initial`,`uint32`,B),i=e.allocate(`state`,`uint32`,B),a=e.allocate(`generation`,`uint32`,1),o=e.upload(`parameters`,`uint32`,O({...H,stepCount:0})),s=Uint32Array.of(0),c=new Uint32Array(B);return e.graph.add(new L({grid:n,state:{id:`state`,format:`uint32`,storage:{kind:`buffer`,values:i.view}},scratch:e.allocate(`scratch`,`uint32`,B).view,generation:a.view,parameters:o.view,stateCount:H.stateCount,boundaryMode:`wrap`,maximumSteps:32,output:{changeCount:e.allocate(`change-count`,`uint32`,1).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{initial:r,state:i},update:({stepCount:e,seed:n})=>{c.set(t.forest),c[t.ignition]=2,r.write(c),i.write(c),a.write(s),o.write(O({...H,stepCount:e,seed:n}))}}},interaction:{kind:`place`,hint:`move ignition`,rest:[30.5/R,19.5/z],resolve(e,{inputs:t,world:n}){let r=y(t.cellCenters,e.x,e.y,t.ignition),i=r!==t.ignition;t.ignition=r;let a=r%R,o=Math.floor(r/R);return{rerun:i,glyphs:[{shape:`crosshair`,at:x(R,z,[0,0,n.width,n.height],a,o)}],readout:`Ignition cell ${a}, ${o}`}}},draw:({inputs:e,outputs:t})=>[C(e,t.initial,{context:!0,ramp:`sequential`,range:[0,2]}),C(e,t.state,{categories:V,range:[0,2]})]});export{U as default};