import{a as e,o as t,t as n}from"./gpu-dense-network-BZMaqTP6.js";import{D as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,t as f}from"./philox-random-CF1QEW4n.js";import{d as p,n as m,r as ee}from"./construction-snapshot-DoJVhTks.js";import{i as te}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as h}from"./raster-grid-metadata-DO6MhI3g.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{rt as _}from"./dist-DkmyNt-b.js";import{t as v}from"./gpu-convolution-BXEv7yJW.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";import{p as b}from"./wgsl-common-BKrfDSni.js";import{d as x,o as S,s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as w}from"./gpu-raster-grid-Czdi1kaA.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D,V as O}from"./pointer-overlay-BrluZLp7.js";import{Nl as k}from"./entry-preview-BpX85BBF.js";import{t as A}from"./bands-B1XJ904f.js";var j=`neural-cellular-automaton`,M=2**24,N=f.neuralCellularAutomatonUpdate.id;function P(e,t){let{stepCount:n,seed:r=0,updateProbability:i=.5,aliveThreshold:a=.1}=t,{channelNames:s}=e,c=s.indexOf(`alpha`),{alphaChannel:l=c<0?Math.min(3,s.length-1):c}=t,d=j;o(d,`stepCount`,n,0,64),o(d,`seed`,r,0,4294967295),y(d,Number.isFinite(i)&&i>=0&&i<=1,`updateProbability must be a finite number in [0, 1]`),u(d,`aliveThreshold`,a,0,1);let f=typeof l==`string`?s.indexOf(l):l;typeof l==`string`&&y(d,f>=0,`alphaChannel must match one of layout.channelNames`),o(d,`alphaChannel`,f,0,s.length-1);let p=new Uint32Array(Float32Array.of(a).buffer)[0];return Uint32Array.of(n,r,Math.ceil(i*M),p,f)}function F(e,t){return[{width:t,activation:`relu`},{width:e,activation:`identity`}]}function I(e,t,n){o(e,`channelCount`,t,1,32),o(e,`hiddenWidth`,n,1,256)}function L(e,n=128){let r=typeof e==`number`?e:e.length;I(j,r,n);let i=typeof e==`number`?Array.from({length:r},(e,t)=>`channel${t}`):Array.from(e);y(j,i.every(e=>typeof e==`string`&&e.trim().length>0)&&new Set(i).size===r,`channelNames must contain one unique nonempty name per channel`);let a=t(3*r,F(r,n));return Object.freeze({...a,channelNames:Object.freeze(i)})}var R=[1,0,-1,2,0,-2,1,0,-1].map(e=>e/8),ne=[1,2,1,0,0,0,-1,-2,-1].map(e=>e/8);function re(e,t,n){let r=(e,t)=>Array.from(t,(t,n)=>`${e}[${e}Offset + ${n}u] = f32(${t});`).join(`
`);return`
let requestedSteps = parameters[parametersOffset];
let probability = parameters[parametersOffset + 2u];
let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
let valid = requestedSteps <= ${e}u &&
  probability <= ${M}u &&
  isFiniteValue(threshold) && threshold >= 0.0 && threshold <= 1.0 &&
  alphaChannel < ${t}u;

// runState holds the requested step count, the committed step count and the complete flag.
runState[runStateOffset] = requestedSteps;
runState[runStateOffset + 1u] = 0u;
runState[runStateOffset + 2u] = u32(valid);
${r(`sobelX`,R)}
${r(`sobelY`,ne)}
${r(`networkControls`,n)}
`}function ie(e,t,n){return`
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const CHANNEL_COUNT: u32 = ${n}u;
const PLANE_LENGTH: u32 = ${e*(t+1)}u;
`}var ae=`
let channel = index / PLANE_LENGTH;
let planeIndex = index % PLANE_LENGTH;
var value = 0.0;
if (planeIndex < WIDTH * HEIGHT) {
  value = state[stateOffset + planeIndex * CHANNEL_COUNT + channel];
}
stacked[stackedOffset + index] = value;
`,oe=`
let cell = index / CHANNEL_COUNT;
let channel = index % CHANNEL_COUNT;
let planeIndex = channel * PLANE_LENGTH + cell;
let featureIndex = perceptionOffset + 3u * index;
perception[featureIndex] = stacked[stackedOffset + planeIndex];
perception[featureIndex + 1u] = gradientX[gradientXOffset + planeIndex];
perception[featureIndex + 2u] = gradientY[gradientYOffset + planeIndex];
`;function se(e){return`
fn hasMatureNeighbor(cell: u32, alphaChannel: u32, threshold: f32) -> bool {
  let column = i32(cell % WIDTH);
  let row = i32(cell / WIDTH);
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    let neighborRow = row + rowOffset;
    if (neighborRow < 0 || neighborRow >= i32(HEIGHT)) { continue; }
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      let neighborColumn = column + columnOffset;
      if (neighborColumn < 0 || neighborColumn >= i32(WIDTH)) { continue; }
      let neighborCell = u32(neighborRow) * WIDTH + u32(neighborColumn);
      let alphaIndex = neighborCell * CHANNEL_COUNT + alphaChannel;
      if (${e}[${e}Offset + alphaIndex] > threshold) { return true; }
    }
  }
  return false;
}
`}var ce=`
${d}
${b}

struct ResidualSum {
  value: f32,
  valid: bool,
}

// Near the finite limit apply round-to-nearest-even explicitly. A sum between the
// largest finite value and the overflow midpoint rounds down to that finite value.
// Avoid evaluating the actual addition anywhere above the largest finite value.
fn addResidual(stateValue: f32, increment: f32) -> ResidualSum {
  if (!isFiniteValue(stateValue) || !isFiniteValue(increment)) {
    return ResidualSum(0.0, false);
  }
  let stateBits = bitcast<u32>(stateValue);
  let incrementBits = bitcast<u32>(increment);
  let signMask = 0x80000000u;
  let stateMagnitude = stateBits & ~signMask;
  let incrementMagnitude = incrementBits & ~signMask;
  let larger = max(stateMagnitude, incrementMagnitude);
  let smaller = min(stateMagnitude, incrementMagnitude);
  // Opposite signs cannot overflow. If both magnitudes are below 2^127,
  // their sum is at most the largest finite f32.
  if (((stateBits ^ incrementBits) & signMask) == 0u && larger >= 0x7f000000u) {
    let largestFinite = 0x7f7fffffu;
    // Float32 spacing in this binade is 2^104 and the integer difference fits 23 bits.
    let finiteGap = f32(largestFinite - larger) * bitcast<f32>(0x73800000u);
    if (smaller > bitcast<u32>(finiteGap)) {
      // Half a spacing is 2^103. The gap plus half a spacing fits exactly in 24 bits.
      let midpointGap = finiteGap + bitcast<f32>(0x73000000u);
      let rounded = bitcast<f32>((stateBits & signMask) | largestFinite);
      return ResidualSum(rounded, smaller < bitcast<u32>(midpointGap));
    }
  }
  return ResidualSum(stateValue + increment, true);
}
`,le=`
if (networkComplete[networkCompleteOffset] == 0u) { return; }

let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
previouslyAlive[previouslyAliveOffset + index] = u32(hasMatureNeighbor(index, alphaChannel, threshold));
let probability = parameters[parametersOffset + 2u];
var updateCell = probability == ${M}u;
if (probability > 0u && !updateCell) {
  let committedSteps = atomicLoad(&runState[runStateOffset + 1u]);
  let counter = vec4<u32>(index, generation[generationOffset] + committedSteps, 0u, 0u);
  let key = vec2<u32>(parameters[parametersOffset + 1u], ${N}u);
  updateCell = (philox4x32(counter, key).x >> 8u) < probability;
}

let cellOffset = index * CHANNEL_COUNT;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let element = cellOffset + channel;
  var value = state[stateOffset + element];
  if (updateCell) {
    let sum = addResidual(value, prediction[predictionOffset + element]);
    if (!sum.valid) {
      atomicAnd(&runState[runStateOffset + 2u], 0u);
      return;
    }
    value = sum.value;
  }
  candidate[candidateOffset + element] = value;
}
`,ue=`
let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
let keepCell = previouslyAlive[previouslyAliveOffset + index] != 0u &&
  hasMatureNeighbor(index, alphaChannel, threshold);
let cellOffset = index * CHANNEL_COUNT;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let element = cellOffset + channel;
  state[stateOffset + element] = select(0.0, candidate[candidateOffset + element], keepCell);
}
`,de=12,z=39,fe=`
fn armDispatchWords(stepWord: u32, firstWord: u32, endWord: u32) {
  for (var word = firstWord; word < endWord; word++) {
    dispatch[dispatchOffset + stepWord + word] = dispatchTemplate[dispatchTemplateOffset + word];
  }
}
`;function B(e){return Math.ceil((e+1)/2)*z}function V(e,t){return{name:e,view:t,type:`f32`,access:`read`}}function H(e,t){return{name:e,view:t,type:`f32`,access:`read_write`}}function U(e,t,n,r){let i=Math.floor(n/2)*z+3*r;return{condition:{id:`${e}-step-${n}-dispatch-${r}`,source:`gpu`,mode:`indirect`,buffer:t.buffer,byteOffset:t.byteOffset+4*i},extraResources:[{buffer:t,usage:`indirect`}]}}function W(t,r){let{id:i,width:a,height:o,channelCount:s,maximumSteps:c,state:l,generation:u,modelParameters:d,parameters:f,output:m,layers:ee,layout:te}=r,h=`GPUNeuralCellularAutomaton`,g=a*o,w=g*s,T=(o+1)*s,E=a*T,D=(e,n)=>p(t,`${i}-${e}`,`float32`,n),O=D(`stacked-planes`,E),k=D(`gradient-x`,E),A=D(`gradient-y`,E),j=D(`sobel-x-coefficients`,9),M=D(`sobel-y-coefficients`,9),N=D(`perception`,3*w),P=D(`prediction`,w),F=D(`candidate-state`,w),I=p(t,`${i}-previously-alive`,`uint32`,g),L=p(t,`${i}-run-state`,`uint32`,3),R=p(t,`${i}-network-complete`,`uint32`,1),ne=e(te),W=D(`network-controls`,ne.length),G={name:`parameters`,view:f,type:`u32`,access:`read`},pe={name:`generation`,view:u,type:`u32`,access:`read`},K={name:`runState`,view:L,type:`u32`,access:`read`},me={name:`networkComplete`,view:R,type:`u32`,access:`read`},q={name:`previouslyAlive`,view:I,type:`u32`,access:`read`},J=(e,n)=>C(t,{id:`${i}-${e}`,operation:h,...n}),Y=ie(a,o,s),he={width:a,height:T,input:O,kernelWidth:3,kernelHeight:3,strategy:`direct`,boundary:`zero`},X=e=>[J(`${e}-pack-planes`,{invocationCount:E,bindings:[V(`state`,l),H(`stacked`,O)],declarations:Y,body:ae}),...new v({...he,id:`${i}-${e}-sobel-x`,kernel:j,output:k}).getCommandNodes(t),...new v({...he,id:`${i}-${e}-sobel-y`,kernel:M,output:A}).getCommandNodes(t),J(`${e}-gather-perception`,{invocationCount:w,bindings:[V(`stacked`,O),V(`gradientX`,k),V(`gradientY`,A),H(`perception`,N)],declarations:Y,body:oe}),...new n({id:`${i}-${e}-network`,rowCount:g,inputWidth:3*s,layers:ee,inputs:N,parameters:d,controls:W,output:{predictions:P,status:{complete:R}}}).getCommandNodes(t),J(`${e}-candidate`,{invocationCount:g,bindings:[V(`state`,l),V(`prediction`,P),pe,G,me,H(`candidate`,F),{...q,access:`read_write`},{...K,type:`atomic<u32>`,access:`read_write`}],declarations:Y+se(`state`)+ce,body:le})].map(e=>{let t=e.workload?.maximumWorkgroupCount;return y(i,e.type===`compute`&&e.condition===void 0&&e.workload?.commandCount===1&&t!==void 0&&t>0,`step phase nodes must be unconditional single compute dispatches with a workgroup count`),{node:e,shape:[2*t,2]}}),Z=X(`step-0`);y(i,Z.length===11,`one step phase must declare 11 command nodes`);let Q=S(t,{id:`${i}-dispatch-template`,operation:h,shapes:[[g],...Z.map(({shape:e})=>e),[1]]}),ge=B(c),$=[`even`,`odd`].map(e=>p(t,`${i}-dispatch-${e}`,`uint32`,ge,_.STORAGE|_.INDIRECT)),_e=x(`dispatchTemplate`,Q.view),ve=[J(`clear-dispatch`,{invocationCount:ge,bindings:[x(`evenDispatch`,$[0],`read_write`),x(`oddDispatch`,$[1],`read_write`),Q.binding],body:`
evenDispatch[evenDispatchOffset + index] = 0u;
oddDispatch[oddDispatchOffset + index] = 0u;
if (index == 0u) { ${Q.armWGSL} }
`}),J(`initialize`,{invocationCount:1,bindings:[G,{...K,access:`read_write`},H(`sobelX`,j),H(`sobelY`,M),H(`networkControls`,W),x(`dispatch`,$[0],`read_write`),_e],declarations:b+fe,body:`
${re(c,s,ne)}
if (valid && requestedSteps > 0u) { armDispatchWords(0u, 3u, ${z}u); }
`})];for(let e=0;e<c;e++){let t=`step-${e}`,n=e===0?Z:X(t),r=$[e%2],a=$[(e+1)%2];ve.push(...n.map(({node:t},n)=>{let{condition:a,extraResources:o}=U(i,r,e,n+1);return{...t,condition:a,resources:[...t.resources??[],...o]}}),J(`${t}-advance`,{invocationCount:1,...U(i,r,e,de),bindings:[{...K,access:`read_write`},me,x(`dispatch`,a,`read_write`),_e],declarations:fe,body:`
if (runState[runStateOffset + 2u] == 0u) { return; }
if (networkComplete[networkCompleteOffset] == 0u) {
  runState[runStateOffset + 2u] = 0u;
  return;
}
let committedSteps = runState[runStateOffset + 1u] + 1u;
runState[runStateOffset + 1u] = committedSteps;
let nextStepWord = (committedSteps / 2u) * ${z}u;
armDispatchWords(nextStepWord, 0u, 3u);
if (committedSteps < runState[runStateOffset]) {
  armDispatchWords(nextStepWord, 3u, ${z}u);
}
`}),J(`${t}-commit`,{invocationCount:g,...U(i,a,e+1,0),bindings:[V(`candidate`,F),q,G,H(`state`,l)],declarations:Y+se(`candidate`),body:ue}))}return ve.push({...J(`publish`,{invocationCount:1,bindings:[K,{...pe,access:`read_write`},{name:`iterationCount`,view:m.status.iterationCount,type:`u32`,access:`read_write`},{name:`complete`,view:m.status.complete,type:`u32`,access:`read_write`}],body:`
let committed = runState[runStateOffset + 1u];
generation[generationOffset] += committed;
iterationCount[iterationCountOffset] = committed;
complete[completeOffset] = runState[runStateOffset + 2u];
`}),dependsOn:[`${i}-step-${c-1}-commit`]}),ve}var G=[`iterationCount`,`complete`],pe=5e9,K=268435456,me=class{id;estimatedCommandNodeCount;kernelProps;views;constructor(e){let{id:n=j,grid:r,state:u,generation:d,channelCount:f,hiddenWidth:p=128,maximumSteps:g=1,modelParameters:_,parameters:v,output:b}=m(e,[`id`,`grid`,`state`,`generation`,`channelCount`,`hiddenWidth`,`maximumSteps`,`modelParameters`,`parameters`,`output`]);this.id=n;let x=m(r,[`width`,`height`,`affine`,`pixelInterpretation`]),{width:S,height:C}=x,w=h(n,x);I(n,f,p),o(n,`maximumSteps`,g,1,64);let T=w*f,E=S*(C+1)*f;a(n,`grid, channelCount, hiddenWidth and maximumSteps multiply-accumulate count`,g*(18*E+4*T*p),pe);let D=3*E+5*T+w+30+g*w*(2*p+f)+2*B(g)+B(1);a(n,`grid, channelCount, hiddenWidth and maximumSteps scratchByteLength`,D*4,K);let O=b?.status;y(n,O!=null,`output.status must supply iterationCount and complete`);let k=ee(n,O,G),A=F(f,p),M=t(3*f,A),N={parameters:v,modelParameters:_},P={state:u,generation:d,"output.status.iterationCount":k.iterationCount,"output.status.complete":k.complete},L={...N,...P},R={id:n,contributor:`GPUNeuralCellularAutomaton`};for(let[e,t]of Object.entries(L)){let r=e===`state`||e===`modelParameters`?`float32`:`uint32`,a=e===`state`?T:e===`modelParameters`?M.parameterCount:e===`parameters`?5:1;s(t,[r],R,e),i(n,e,t,a)}for(let[e,t]of Object.entries({state:u,generation:d}))y(n,!t.buffer.transient,`${e} must use imported persistent storage`);te(n,P,{strictAlignedBindings:!0}),l(n,P,N),this.views=Object.values(L),this.kernelProps={id:n,width:S,height:C,channelCount:f,maximumSteps:g,state:u,generation:d,modelParameters:_,parameters:v,output:{status:k},layers:A,layout:M},this.estimatedCommandNodeCount=3+g*13,c(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,width:n,height:i,channelCount:a,layers:s,maximumSteps:c}=this.kernelProps;r(t,e,this.views),g(e,t,this.views,{"stacked channel planes (each)":n*(i+1)*a*4,perception:n*i*a*3*4,"dense hidden layer (each)":n*i*s[0].width*4,"step dispatch schedule (each)":B(c)*4});let{limits:l}=e.device;return y(t,e.device.type===`webgpu`,`device must support WebGPU compute`),o(t,`maxComputeWorkgroupSizeX`,l.maxComputeWorkgroupSizeX,256),o(t,`maxComputeWorkgroupSizeY`,l.maxComputeWorkgroupSizeY,16),o(t,`maxComputeInvocationsPerWorkgroup`,l.maxComputeInvocationsPerWorkgroup,256),o(t,`maxComputeWorkgroupStorageSize`,l.maxComputeWorkgroupStorageSize,2048),o(t,`maxStorageBuffersPerShaderStage`,l.maxStorageBuffersPerShaderStage,8),W(e,this.kernelProps)}},q=64,J=40,Y=2560,he=24,X=4,Z=L([`alpha`],X),Q=T({parameters:k,caption:`Alpha grows outward from one cell using seeded illustrative weights.`,createInputs({random:e,seed:t,world:n}){let r=[0,0,n.width,n.height],i=new Float32Array(Y*2);for(let e=0;e<Y;e++){let t=e%q,n=Math.floor(e/q);i.set(O(q,J,r,t,n),e*2)}let a=Float32Array.from({length:Z.parameterCount},()=>(e()-.5)*.16);return a[Z.layers[1].biasOffset]=.18+e()*.04,{columns:q,rows:J,bounds:r,cellCenters:D(i),model:a,seed:t,seedCell:1247}},build(e,t){let n=e.allocate(`state`,`float32`,Y),r=e.allocate(`generation`,`uint32`,1),i=e.upload(`parameters`,`uint32`,P(Z,{stepCount:0})),a=new Float32Array(Y),o=Uint32Array.of(0);return e.graph.add(new me({grid:w({width:q,height:J,cellSize:[t.bounds[2]/q,t.bounds[3]/J],origin:[0,t.bounds[3]]}),state:n.view,generation:r.view,channelCount:Z.channelNames.length,hiddenWidth:X,maximumSteps:he,modelParameters:e.upload(`model`,`float32`,t.model).view,parameters:i.view,output:{status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{state:n},update({stepCount:e,updateProbability:s}){a.fill(0),a[t.seedCell]=1,n.write(a),r.write(o),i.write(P(Z,{stepCount:e,updateProbability:s,seed:t.seed}))}}},interaction:{kind:`place`,hint:`move seed cell`,rest:[31.5/q,19.5/J],resolve(e,{inputs:t}){let n=E(t.cellCenters,e.x,e.y,t.seedCell),r=n!==t.seedCell;t.seedCell=n;let i=n%q,a=Math.floor(n/q);return{rerun:r,glyphs:[{shape:`crosshair`,at:O(q,J,t.bounds,i,a)}],readout:`Seed cell ${i}, ${a}`}}},draw:({inputs:e,outputs:t})=>[A(e,t.state,{ramp:`sequential`,range:[0,2.5],smoothing:!0})]});export{Q as default};