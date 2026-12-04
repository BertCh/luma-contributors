import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{D as n,I as r,N as i,_ as a,j as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l,r as u}from"./construction-snapshot-DoJVhTks.js";import{d,m as f,s as p,u as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./validate-writable-import-handles-G4nkyxoD.js";import{c as _,d as v}from"./raster-band-utils-CSuUYOxG.js";import{t as y}from"./reaction-diffusion-grid-B32UFWv_.js";import{r as b}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as x}from"./gpu-terrain-surface-runoff-CPcKZhj4.js";import{n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{C,T as w,w as T}from"./terrain-surface-runoff-kernels-CVdSe6r8.js";import{n as E}from"./terrain-surface-runoff-nodes-DpsZtAYJ.js";import{t as D}from"./counter-random-stream-kernels-8i3rYjhA.js";import{p as O,r as k}from"./wgsl-common-BKrfDSni.js";import{a as A,s as j,t as M}from"./multilevel-monte-carlo-parameters-BTQNkadm.js";var N=`
  if (index < CELL_COUNT) {
    depth[depthOffset + index] = 0.0;
    remainder[remainderOffset + index] = 0.0;
    maximumDepth[maximumDepthOffset + index] = 0.0;
  }
  discharge[dischargeOffset + index] = 0.0;
`,P=D+k+O+`
override TIME_STEP: f32;
override COLUMN_SPACING: f32;
override ROW_SPACING: f32;
override SCENARIO_LANE: u32;
override SAMPLE_INDEX: u32;
override FORCING_SEED: u32 = 0u;
`;function F(e,t){return`
  var value = templateWords[templateWordsOffset + index];
  if (index == ${C.rainfallRate}u) {
    let scenario = SCENARIO_LANE + ${e?`seedWords[seedWordsOffset + 1u]`:`0u`};
    let seed = ${e?`seedWords[seedWordsOffset]`:`FORCING_SEED`};
    let draw = counterRandomUniform(CounterRandomKey(seed, scenario, SAMPLE_INDEX, 0u, 0u));
    let minimumRate = forcing[forcingOffset];
    let rateRange = forcing[forcingOffset + 1u];
    let multiplier = ${t===void 0?`1.0`:`multipliers[multipliersOffset + ${t}u]`};
    let accepted = isFiniteValue(minimumRate) && minimumRate >= 0.0 &&
      isFiniteValue(rateRange) && rateRange >= 0.0 &&
      isFiniteValue(minimumRate + rateRange) &&
      isFiniteValue(multiplier) && multiplier >= 0.0 &&
      templateWords[templateWordsOffset] == COLUMN_SPACING &&
      templateWords[templateWordsOffset + 1u] == ROW_SPACING;
    let rainRate = (minimumRate + rateRange * draw) * multiplier;
    value = select(getNaN(), rainRate, accepted);
  } else if (index == ${C.timeStep}u) {
    value = TIME_STEP;
  }
  settings[settingsOffset + index] = value;
`}var I=k+O;function L(e,t){return`
  let coarseCost = bitcast<f32>(settings[settingsOffset + ${j.costs}u]);
  let fineCost = bitcast<f32>(settings[settingsOffset + ${j.costs+1}u]);
  let minimumCost = ${m(A)};
  let maximumCost = ${m(M)};
  let valid = isFiniteValue(coarseCost) && coarseCost >= minimumCost && coarseCost <= maximumCost &&
    isFiniteValue(fineCost) && fineCost >= minimumCost && fineCost <= maximumCost;
  let cost = ${e}.0 * coarseCost + ${t}.0 * fineCost;
  eagerCost[eagerCostOffset] = select(getNaN(), cost, valid);
`}function R(e,t,n,r){let i=`result[resultOffset + ${e}]`;return`
  var value = stored[storedOffset];
  var valid = complete[completeOffset] == 1u && isFiniteValue(value);
  ${r?`
  let observed = observedVolume[observedVolumeOffset + ${t}u];
  valid = valid && isFiniteValue(observed) && observed >= 0.0;
  let error = value - observed;
  value = error * (error / ${n}.0);
  ${t>0?`
  let previous = ${i};
  valid = valid && isFiniteValue(previous);
  value += previous;
  `:``}
  `:``}
  ${i} = select(getNaN(), value, valid && isFiniteValue(value));
`}var z=`terrain-runoff-cma-es`,B=`terrain-runoff-multilevel-monte-carlo`,V=`TerrainRunoffScenario`,H=65536;function U({rainfallRate:e,rainfallRateRange:t=0}){return c(V,`rainfallRate`,e,0),c(V,`rainfallRateRange`,t,0),c(V,`rainfallRate + rainfallRateRange`,Math.fround(e)+Math.fround(t),0),new Float32Array([e,t])}function W(n,r,a,s){i(n,r,a,s),o(a,[`float32`],{id:n,contributor:V},r),t(n,!!(a.buffer.usage&e.STORAGE),`${r} must use Buffer.STORAGE`)}function G(e,n){t(e,n!=null,`level must supply a runoff scenario workspace`);let r=l(n,[`grid`,`elevation`,`boundary`,`timeStep`,`parameterTemplate`,`parameters`,`observations`]);t(e,r.grid!=null,`grid must supply metric raster metadata`),t(e,r.elevation!=null,`elevation must supply a raster band`);let i=S(r.grid),o=_(r.elevation);t(e,i.pixelInterpretation===`area`,`grid.pixelInterpretation must be area`),y(e,i.coordinateReferenceSystem,{coordinateSpace:`planar`,metric:`native`,units:`meters`}),c(e,`timeStep`,r.timeStep,2**-149),a(e,`grid cell count`,i.width*i.height,1,H),t(e,Array.isArray(r.observations),`observations must be an array`);let s=r.observations.length;a(e,`observations.length`,s,1,4),W(e,`parameterTemplate`,r.parameterTemplate,10),W(e,`parameters`,r.parameters,10);let d=Math.fround(r.timeStep),f=0,p=Array.from({length:s},(n,i)=>{let o=`observations[${i}]`,s=r.observations[i];t(e,s!=null,`${o} must supply stepCount, state and output`);let{stepCount:p,state:m,output:h}=l(s,[`stepCount`,`state`,`output`]);a(e,`${o}.stepCount`,p,f+1,256),c(e,`${o} observation time`,p*d,2**-149),f=p,t(e,m!=null,`${o}.state must supply the native runoff state views`),t(e,h!=null,`${o}.output must supply the native runoff output views`);let g=l(h,[`velocityMagnitude`,`validity`,`status`]);t(e,g.status!=null,`${o}.output.status must supply the native status views`);let _=u(e,g.status,[`complete`,`validity`,`approximation`,`iterationCount`,`cflExceeded`,`simulatedTime`,`lastTimeStep`,`massBalance`],`${o}.output.status`);t(e,_.massBalance!=null,`${o}.output.status.massBalance must supply the native volume views`);let v=u(e,_.massBalance,[`initialStorage`,`rainIn`,`infiltrationLoss`,`outflow`,`stored`,`residual`],`${o}.output.status.massBalance`);return{stepCount:p,state:l(m,[`depth`,`depthRemainder`,`maximumDepth`,`faceDischarge`]),output:{...g,status:{..._,massBalance:v}}}}),m={grid:i,elevation:o,parameters:r.parameters,cellSizeMode:`uniform`,boundary:r.boundary??`closed`,timeStepping:`fixed`},h=p.reduce((t,n,r)=>t+new x({...m,...n,id:`${e} observations[${r}]`}).estimatedCommandNodeCount,0),{parameterTemplate:g}=r,v={parameterTemplate:g,"elevation.storage.values":o.storage.kind===`buffer`?o.storage.values:void 0,"elevation.validity":o.validity},b={parameters:r.parameters};for(let[e,{state:t,output:n}]of p.entries()){let{status:r,...i}=n,{massBalance:a,...o}=r;for(let[n,r]of Object.entries({...t,...i,...Object.fromEntries(Object.entries(o).map(([e,t])=>[`status.${e}`,t])),...a}))b[`observations[${e}].${n}`]=r}let C=w({},i);return{forward:m,observations:p,parameterTemplate:g,timeStep:d,inputs:v,outputs:b,columnSpacing:C[0],rowSpacing:C[1],cellCount:i.width*i.height,faceCount:T(i.width,i.height),estimatedCommandNodeCount:h+1+2*p.length}}function K(e,n,i,a={}){let o={...i,...a};s(e,o,n),s(e,i,a);let c=new Map;for(let[n,a]of Object.entries(i)){let i=r(a),o=c.get(i);t(e,o===void 0,`${n} must use a distinct buffer; conflicts with ${o}`),c.set(i,n)}g(e,o,n)}function q(e,r,i,o){n(r,e,Object.values(i)),h(e,r,i),t(r,e.device.type===`webgpu`,`device must support WebGPU`);for(let[t,{forward:n,cellCount:i,faceCount:s}]of Object.entries(o)){let o=`${r} ${t}`,{elevation:c,grid:l}=n,{limits:u}=e.device;v(`${o}.elevation`,e,c,[]);let d=E(i),[,p]=d[0];if(b(e,o,{},{"runoff cell scratch":Float32Array.BYTES_PER_ELEMENT*8*i,"runoff face scratch":Float32Array.BYTES_PER_ELEMENT*s,"runoff dispatch arguments":Uint32Array.BYTES_PER_ELEMENT*3*(2+d.length)}),a(o,`runoff reduction workgroup size`,p,1,Math.min(u.maxComputeWorkgroupSizeX,u.maxComputeInvocationsPerWorkgroup)),a(o,`runoff storage bindings`,8,1,u.maxStorageBuffersPerShaderStage),a(o,`runoff workgroup storage bytes`,3*Float32Array.BYTES_PER_ELEMENT*p,1,u.maxComputeWorkgroupStorageSize),f(e,{id:`${o} faces`,operation:V,bindings:[],invocationCount:s}),(c.format===`float32`||c.storage.kind===`texture`)&&(a(o,`elevation conversion workgroup height`,8,1,u.maxComputeWorkgroupSizeY),a(o,`elevation conversion workgroups per axis`,Math.ceil(Math.max(l.width,l.height)/8),1,u.maxComputeWorkgroupsPerDimension)),c.storage.kind===`texture`){a(o,`elevation sampled textures`,1,1,u.maxSampledTexturesPerShaderStage);let{width:e,height:t}=c.storage.view.texture;a(o,`elevation texture dimension`,Math.max(e,t),1,u.maxTextureDimension2D)}}}function J(e,t,n,r){let{forward:i,observations:a,parameterTemplate:o,timeStep:s,cellCount:c,faceCount:l}=n,{forcing:u,seedWords:f,tableStride:m,scenarioLane:h,sampleIndex:g,result:_,outputRow:v,objective:y}=r,b=d,S=(e,t)=>d(e,t,`read_write`),C=[p(e,{id:`${t}-prepare`,operation:V,invocationCount:10,bindings:[b(`forcing`,u),...y?[]:[b(`seedWords`,f)],b(`templateWords`,o),...y?[b(`multipliers`,y.multipliers)]:[],S(`settings`,i.parameters)],constants:{TIME_STEP:s,COLUMN_SPACING:n.columnSpacing,ROW_SPACING:n.rowSpacing,SCENARIO_LANE:h,SAMPLE_INDEX:g,...y?{FORCING_SEED:y.forcingSeed}:{}},declarations:P,body:F(m!==void 0,y?.multiplierRow)})];for(let[n,r]of a.entries()){let o=`${t}-observation-${n}`,{state:s,output:u}=r;if(C.push(p(e,{id:`${o}-reset`,operation:V,invocationCount:l,bindings:[S(`depth`,s.depth),S(`remainder`,s.depthRemainder),S(`maximumDepth`,s.maximumDepth),S(`discharge`,s.faceDischarge)],declarations:`override CELL_COUNT: u32;`,constants:{CELL_COUNT:c},body:N})),C.push(...new x({...i,...r,id:o}).getCommandNodes(e)),!y&&n!==a.length-1)continue;let d=m===void 0?`${v}u`:`((seedWords[seedWordsOffset + 1u] + ${h}u) & 3u) * ${2*m}u + ${v}u`;C.push(p(e,{id:`${o}-response`,operation:V,invocationCount:1,bindings:[b(`complete`,u.status.complete),b(`stored`,u.status.massBalance.stored),...y?[b(`observedVolume`,y.observedVolume)]:[],...m===void 0?[]:[b(`seedWords`,f)],S(`result`,_)],declarations:I,body:R(d,n,a.length,!!y)}))}return C}function Y(e,t){W(e,`forcing`,t,2)}export{K as a,B as c,I as d,L as f,Y as i,V as l,J as n,W as o,q as r,z as s,G as t,U as u};