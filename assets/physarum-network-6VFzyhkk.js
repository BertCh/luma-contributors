import{D as e,N as t,O as n,_ as r,i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as l}from"./analysis-validation-error-CvcPbFHS.js";import{n as u,t as d}from"./philox-random-CF1QEW4n.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{d as p,n as m}from"./construction-snapshot-DoJVhTks.js";import{f as h,i as g,u as _,x as v}from"./raster-band-utils-CSuUYOxG.js";import{r as y}from"./raster-storage-preflight-7PdhsIKy.js";import{d as b,o as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as C,u as w}from"./wgsl-common-BKrfDSni.js";import{a as T}from"./raster-grid-metadata-DO6MhI3g.js";import{n as E}from"./define-run-CmSjKmXo.js";import{M as D,N as O,V as k}from"./pointer-overlay-BrluZLp7.js";import{Ol as A}from"./entry-preview-BpX85BBF.js";import{r as j,t as M}from"./bands-B1XJ904f.js";var N=`physarum-network`,P=65535,F=33554432,I=1e6,L=1024,R=1e30,z=d.physarumSteering.id;function B(e={},t=new Float32Array(7)){l(N,t.length>=7,`target must contain at least 7 float32 elements`);let{sensorDistance:n=3,sensorAngle:r=Math.PI/4,rotationAngle:i=Math.PI/4,stepDistance:a=1,depositAmount:o=1,decay:s=.05,attractorWeight:u=1}=e;for(let[e,t,d]of[[`sensorDistance`,n,128],[`sensorAngle`,r,Math.PI],[`rotationAngle`,i,Math.PI],[`stepDistance`,a,1],[`depositAmount`,o,16],[`decay`,s,1],[`attractorWeight`,u,L]])c(N,e,t),l(N,t>=0&&t<=d,`${e} must be in [0, ${d}]`);return t.set([n,r,i,a,Math.round(o*256),s,u]),t}function ee({stepCount:e,seed:t=0},n=new Uint32Array(2)){return l(N,n.length>=2,`target must contain at least 2 uint32 elements`),r(N,`stepCount`,e,0),r(N,`seed`,t,0),n.set([e,t]),n}var V=`
const STEP_TARGET: u32 = 0u;
const ITERATION: u32 = 1u;
const STARTING_STEP: u32 = 2u;
const SEED: u32 = 3u;
const INVALID_COUNT: u32 = 4u;
const LIMIT_REACHED: u32 = 5u;
`,H=`
override WIDTH: u32;
override HEIGHT: u32;

fn isInside(cell: vec2<i32>) -> bool {
  return all(cell >= vec2<i32>(0)) && all(cell < vec2<i32>(i32(WIDTH), i32(HEIGHT)));
}

fn getCellIndex(cell: vec2<i32>) -> u32 {
  return u32(cell.y) * WIDTH + u32(cell.x);
}
`,U=`
${w}

fn getConcentration(value: f32) -> f32 {
  if (!isFiniteBits(value)) { return 0.0; }
  return clamp(value, 0.0, ${R});
}
`,W=`
fn getSetting(setting: u32, maximum: f32) -> f32 {
  let value = parameters[parametersOffset + setting];
  if (!isFiniteBits(value)) { return 0.0; }
  return clamp(value, 0.0, maximum);
}
`;function te(e,t,n){return{declarations:`
${H}

fn isAllowed(cell: vec2<i32>) -> bool {
  if (!isInside(cell)) { return false; }
  let cellIndex = getCellIndex(cell);
  ${e?`if (mask[maskOffset + cellIndex] == 0u) { return false; }`:``}
  ${t?`if (trailValidity[trailValidityOffset + cellIndex] == 0u) { return false; }`:``}
  return true;
}
`,body:`
  let cell = vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
  var encodedDomain = 0u;
  if (isAllowed(cell)) {
    encodedDomain = 1u;
    // Eight bounded neighbors. Send each unavailable share back to the source.
    for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
      for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
        if (!isAllowed(cell + vec2<i32>(columnOffset, rowOffset))) {
          encodedDomain += 1u;
        }
      }
    }
  }
  domain[domainOffset + index] = encodedDomain;
  atomicStore(&deposits[depositsOffset + index], 0u);
  ${n?`validity[validityOffset + index] = select(0u, 1u, encodedDomain != 0u);`:``}
`}}function ne(e){return{declarations:`
${H}
${U}
${W}
${V}
${u}
const PI: f32 = 3.14159274;
const FULL_TURN: f32 = 6.28318548;
// The largest f32 below mathematical pi keeps even rounded endpoints in the accuracy range.
const TRIGONOMETRY_LIMIT: f32 = 3.1415925;

fn isAllowed(cell: vec2<i32>) -> bool {
  if (!isInside(cell)) { return false; }
  return domain[domainOffset + getCellIndex(cell)] != 0u;
}

fn direction(heading: f32) -> vec2<f32> {
  let reduced = heading - FULL_TURN * round(heading / FULL_TURN);
  let bounded = clamp(reduced, -TRIGONOMETRY_LIMIT, TRIGONOMETRY_LIMIT);
  return vec2<f32>(cos(bounded), sin(bounded));
}

fn wrapHeading(heading: f32) -> f32 {
  return heading - FULL_TURN * floor(heading / FULL_TURN);
}

struct SensorReading {
  trailValue: f32,
  attractorValue: f32,
}

fn sense(position: vec2<f32>, heading: f32, distance: f32) -> SensorReading {
  let cell = vec2<i32>(floor(position + direction(heading) * distance));
  if (!isAllowed(cell)) { return SensorReading(-1.0, 0.0); }
  let cellIndex = getCellIndex(cell);
  let concentration = getConcentration(trail[trailOffset + cellIndex]);
  return SensorReading(concentration, ${e?`getConcentration(attractor[attractorOffset + cellIndex])`:`0.0`});
}

fn getScoreDifference(first: SensorReading, second: SensorReading, attractorWeight: f32) -> f32 {
  let trailDifference = first.trailValue - second.trailValue;
  // Blocked sensors rank below every valid sample. In valid pairs, subtract the common
  // attractor contribution before weighting so it cannot round away a trail difference.
  if (first.trailValue < 0.0 || second.trailValue < 0.0) { return trailDifference; }
  return trailDifference + attractorWeight * (first.attractorValue - second.attractorValue);
}

fn canMove(startCell: vec2<i32>, nextCell: vec2<i32>) -> bool {
  if (any(abs(nextCell - startCell) > vec2<i32>(1)) || !isAllowed(nextCell)) { return false; }
  if (startCell.x != nextCell.x && startCell.y != nextCell.y) {
    return isAllowed(vec2<i32>(startCell.x, nextCell.y)) &&
      isAllowed(vec2<i32>(nextCell.x, startCell.y));
  }
  return true;
}
`,body:`
  let positionIndex = positionsOffset + 2u * index;
  let headingIndex = headingsOffset + index;
  let position = vec2<f32>(positions[positionIndex], positions[positionIndex + 1u]);
  var heading = headings[headingIndex];
  let iteration = atomicLoad(&control[controlOffset + ITERATION]);
  let isFiniteAgent = isFiniteBits(position.x) && isFiniteBits(position.y) &&
    isFiniteBits(heading);
  if (!isFiniteAgent || abs(heading) > FULL_TURN ||
      any(position < vec2<f32>(0.0)) ||
      position.x >= f32(WIDTH) || position.y >= f32(HEIGHT)) {
    if (iteration == 0u) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }
    return;
  }
  let startCell = vec2<i32>(floor(position));
  if (!isAllowed(startCell)) {
    if (iteration == 0u) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }
    return;
  }

  let absoluteStep = atomicLoad(&control[controlOffset + STARTING_STEP]) + iteration;
  let seed = atomicLoad(&control[controlOffset + SEED]);
  let sensorDistance = getSetting(0u, 128.0);
  let sensorAngle = getSetting(1u, PI);
  let rotationAngle = getSetting(2u, PI);
  let forward = sense(position, heading, sensorDistance);
  let positive = sense(position, heading + sensorAngle, sensorDistance);
  let negative = sense(position, heading - sensorAngle, sensorDistance);
  let attractorWeight = ${e?`getSetting(6u, ${L}.0)`:`0.0`};
  let forwardMinusPositive = getScoreDifference(forward, positive, attractorWeight);
  let forwardMinusNegative = getScoreDifference(forward, negative, attractorWeight);
  var hasRandom = false;
  var random = vec4<u32>(0u);
  let randomCounter = vec4<u32>(index, absoluteStep, 0u, 0u);
  let randomKey = vec2<u32>(seed, ${z}u);
  // Figure 3 keeps a strictly strongest forward heading. Otherwise compare the sides,
  // with a random turn when both beat forward.
  if (forwardMinusPositive < 0.0 && forwardMinusNegative < 0.0) {
    random = philox4x32(randomCounter, randomKey);
    hasRandom = true;
    heading += select(-rotationAngle, rotationAngle, (random.x & 1u) != 0u);
  } else if (forwardMinusPositive <= 0.0 || forwardMinusNegative <= 0.0) {
    let sideDifference = getScoreDifference(positive, negative, attractorWeight);
    if (sideDifference > 0.0) {
      heading += rotationAngle;
    } else if (sideDifference < 0.0) {
      heading -= rotationAngle;
    }
  }
  heading = wrapHeading(heading);
  let nextPosition = position + direction(heading) * getSetting(3u, 1.0);
  let nextCell = vec2<i32>(floor(nextPosition));
  var destination = startCell;
  if (canMove(startCell, nextCell)) {
    positions[positionIndex] = nextPosition.x;
    positions[positionIndex + 1u] = nextPosition.y;
    destination = nextCell;
  } else {
    if (!hasRandom) { random = philox4x32(randomCounter, randomKey); }
    heading = FULL_TURN * philoxUnitFloat(random.y);
  }
  headings[headingIndex] = heading;
  let depositUnits = u32(getSetting(4u, 4096.0));
  if (depositUnits != 0u) {
    atomicAdd(&deposits[depositsOffset + getCellIndex(destination)], depositUnits);
  }
`}}var re={declarations:U,body:`
  let deposited = atomicExchange(&deposits[depositsOffset + index], 0u);
  var concentration = 0.0;
  if (domain[domainOffset + index] != 0u) {
    concentration = getConcentration(trail[trailOffset + index]) +
      f32(deposited) / 256.0;
  }
  combined[combinedOffset + index] = concentration;
`},ie={declarations:`
${w}
${W}
${C}
`,body:`
  let encodedDomain = domain[domainOffset + index];
  if (encodedDomain == 0u) {
    trail[trailOffset + index] = getQuietNaN(index);
    return;
  }
  let reflected = (f32(encodedDomain - 1u) / 9.0) * combined[combinedOffset + index];
  trail[trailOffset + index] =
    (diffused[diffusedOffset + index] + reflected) * (1.0 - getSetting(5u, 1.0));
`},G=`GPUPhysarumNetwork`,K=8,ae=2,oe=Object.freeze(Array(9).fill(1/9));function se(e,t,n,r){let{grid:a,state:o,maximumSteps:s,output:c,mask:u}=n,{width:d,height:f}=a,m=d*f,h=b,_=p(e,`${t}-control`,`uint32`,6),y=h(`control`,_,`read_write`),C=s>0?x(e,{id:`${t}-dispatch`,operation:G,shapes:[[r],[m],[1]]}):void 0,w=[S(e,{id:`${t}-setup`,operation:G,invocationCount:1,bindings:[h(`words`,n.uint32Parameters),h(`step`,o.step),y,...C?[C.binding]:[]],declarations:`${V}\noverride MAXIMUM_STEPS: u32;`,constants:{MAXIMUM_STEPS:s},body:`
  let requested = words[wordsOffset];
  let stepTarget = min(requested, MAXIMUM_STEPS);
  control[controlOffset + STEP_TARGET] = stepTarget;
  control[controlOffset + ITERATION] = 0u;
  control[controlOffset + STARTING_STEP] = step[stepOffset];
  control[controlOffset + SEED] = words[wordsOffset + 1u];
  control[controlOffset + INVALID_COUNT] = 0u;
  control[controlOffset + LIMIT_REACHED] = select(0u, 1u, requested > MAXIMUM_STEPS);
  ${C?`
  ${C.armWGSL}
  dispatch[dispatchOffset + 6u] =
    ${Math.ceil(d/K)}u;
  dispatch[dispatchOffset + 7u] =
    ${Math.ceil(f/K)}u;
  if (stepTarget == 0u) {
    ${C.disarmWGSL}
  }
  `:``}
`})];if(C){let b=C.getGate(0),x=C.getGate(1),T=C.getGate(ae),E=e=>(l(t,e.type===`compute`,`GPURasterNeighborhood must declare one compute node`),{...e,condition:T.condition,resources:[...e.resources??[],...T.extraResources]}),D=p(e,`${t}-domain`,`uint32`,m),O=p(e,`${t}-deposits`,`uint32`,m),k=p(e,`${t}-combined`,`float32`,m),A=p(e,`${t}-diffused`,`float32`,m),j=p(e,`${t}-diffused-validity`,`uint32`,m),M=n.attractor&&g(e,`${t}-attractor`,n.attractor,a,!0),N=h(`domain`,D),P=h(`deposits`,O,`atomic`),F=h(`parameters`,n.parameters),I=o.trail.storage.values,L={WIDTH:d,HEIGHT:f};w.push(...M?.nodes.map(E)??[]),w.push(S(e,{id:`${t}-domain`,operation:G,invocationCount:m,...x,bindings:[h(`domain`,D,`read_write`),P,...u?[h(`mask`,u)]:[],...o.trail.validity?[h(`trailValidity`,o.trail.validity)]:[],...c.validity?[h(`validity`,c.validity,`read_write`)]:[]],constants:L,...te(!!u,!!o.trail.validity,!!c.validity)}));let R=ne(!!M);for(let n=0;n<s;n++){let a=`${t}-step-${n}`;w.push(S(e,{id:`${a}-agents`,operation:G,invocationCount:r,...b,bindings:[h(`positions`,o.positions,`read_write`),h(`headings`,o.headings,`read_write`),h(`trail`,I),N,P,F,h(`control`,_,`atomic`),...M?[h(`attractor`,M.band.storage.values)]:[]],constants:L,...R})),w.push(S(e,{id:`${a}-combine-deposits`,operation:G,invocationCount:m,...x,bindings:[P,N,h(`trail`,I),h(`combined`,k,`read_write`)],...re})),w.push(...i(e,()=>new v({id:`${a}-diffuse`,width:d,height:f,input:{id:`combined`,format:`float32`,storage:{kind:`buffer`,values:k}},output:A,outputValidity:j,radius:1,kernel:oe,borderMode:`constant`,borderValue:0}).addToGraph(e)).map(E)),w.push(S(e,{id:`${a}-decay`,operation:G,invocationCount:m,...x,bindings:[N,F,h(`combined`,k),h(`diffused`,A),h(`trail`,I,`read_write`)],...ie})),w.push(S(e,{id:`${a}-advance`,operation:G,invocationCount:1,bindings:[y,C.binding],declarations:V,body:`
  let completed = control[controlOffset + ITERATION];
  let stepTarget = control[controlOffset + STEP_TARGET];
  if (completed >= stepTarget) { return; }
  let advanced = completed + 1u;
  control[controlOffset + ITERATION] = advanced;
  if (advanced == stepTarget) {
    ${C.disarmWGSL}
  }
`}))}}return w.push(S(e,{id:`${t}-publish`,operation:G,invocationCount:1,bindings:[h(`control`,_),h(`step`,o.step,`read_write`),h(`iterationCount`,c.status.iterationCount,`read_write`),h(`converged`,c.status.converged,`read_write`),h(`iterationLimitReached`,c.status.iterationLimitReached,`read_write`),h(`invalidCount`,c.status.invalidCount,`read_write`)],declarations:V,body:`
  let completed = control[controlOffset + ITERATION];
  step[stepOffset] = control[controlOffset + STARTING_STEP] + completed;
  iterationCount[iterationCountOffset] = completed;
  converged[convergedOffset] = 0u;
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + LIMIT_REACHED];
  invalidCount[invalidCountOffset] = control[controlOffset + INVALID_COUNT];
`})),w}var q=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],ce=class{id;estimatedCommandNodeCount;agentCount;props;inputs;outputs;constructor(e){let t=m(e,[`id`,`grid`,`spatialContext`,`maximumSteps`,`state`,`attractor`,`mask`,`parameters`,`uint32Parameters`,`output`]),i=t.id??`physarum-network`;J(i,`grid`,t.grid),J(i,`state`,t.state),J(i,`output`,t.output);let c=m(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),{affine:u}=c,d=Array.isArray(u)&&u.length===6;l(i,d,`grid affine must be six finite values`);let p=Object.freeze({...c,affine:Object.freeze([u[0],u[1],u[2],u[3],u[4],u[5]])}),g=m(t.state,[`positions`,`headings`,`trail`,`step`]),_=Y(i,`state.trail`,g.trail),v=t.attractor&&Y(i,`attractor`,t.attractor),y=m(t.output,[`validity`,`status`]);le(i,y.status);let b=m(y.status,q),x=f(i,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`]}),S=Object.freeze({...t,grid:p,spatialContext:x,attractor:v,state:Object.freeze({...g,trail:_}),output:Object.freeze({...y,status:b})});for(let[e,t]of[[`grid.width`,p.width],[`grid.height`,p.height]])r(i,e,t,1,P);let C=T(i,p);n(i,`grid.width * grid.height`,C,F),r(i,`maximumSteps`,S.maximumSteps,0,64),a(g.positions,[`float32x2`],`${i} state.positions`,i);let w=g.positions.length;if(r(i,`state.positions rows`,w,1,I),Z(i,`state.headings`,g.headings,`float32`,w),Z(i,`state.step`,g.step,`uint32`,1),X(i,`state.trail`,_,p,C),l(i,_.scale===void 0&&_.offset===void 0&&_.noDataValue===void 0,`state.trail scale, offset and noDataValue must be omitted for writable concentrations`),v){X(i,`attractor`,v,p,C);for(let e of[`scale`,`offset`,`noDataValue`]){let t=v[e];l(i,t===void 0||Number.isFinite(Math.fround(t))||e===`noDataValue`&&Number.isNaN(t),`attractor.${e} must fit in a finite float32${e===`noDataValue`?` or be NaN`:``}`)}}S.mask&&Z(i,`mask`,S.mask,`uint32`,C),y.validity&&Z(i,`output.validity`,y.validity,`uint32`,C),Z(i,`parameters`,S.parameters,`float32`,7),Z(i,`uint32Parameters`,S.uint32Parameters,`uint32`,2);for(let e of q)Z(i,`output.status.${e}`,b[e],`uint32`,1);let E={parameters:S.parameters,uint32Parameters:S.uint32Parameters,mask:S.mask,"state.trail.validity":_.validity,attractor:v?.storage.values,"attractor.validity":v?.validity},D={"state.positions":g.positions,"state.headings":g.headings,"state.trail":_.storage.values,"state.step":g.step,"output.validity":y.validity,...Object.fromEntries(q.map(e=>[`output.status.${e}`,b[e]]))};s(i,D,E),h(i,Object.values(D),[]);let O=S.maximumSteps,k=2+(O>0?5*O+1+Number(!!v):0);o(i,k),this.id=i,this.agentCount=w,this.estimatedCommandNodeCount=k,this.props=S,this.inputs=E,this.outputs=D}getCommandNodes(t){let{id:n,props:r,agentCount:i}=this,a=[...Object.values(this.inputs),...Object.values(this.outputs)];e(n,t,a);let o=r.maximumSteps>0?r.grid.width*r.grid.height*4:0;return y(t,n,a,{cellBuffer:o}),se(t,n,r,i)}};function J(e,t,n){l(e,typeof n==`object`&&!!n&&!Array.isArray(n),`${t} must be an object`)}function le(e,t){J(e,`output.status`,t);for(let n=t;n&&n!==Object.prototype;n=Object.getPrototypeOf(n))for(let r of Reflect.ownKeys(n))(n===t||r!==`constructor`)&&l(e,q.some(e=>e===r),`output.status.${String(r)} must be omitted. Supported fields are ${q.join(`, `)}`)}function Y(e,t,n){J(e,t,n);let r=m(n,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);return J(e,`${t}.storage`,r.storage),Object.freeze({...r,storage:m(r.storage,[`kind`,`values`])})}function X(e,t,n,r,i){l(e,n.format===`float32`&&n.storage.kind===`buffer`,`${t} must be a buffer-backed float32 raster band`),_(n,r,`${e} ${t}`),Z(e,`${t}.storage.values`,n.storage.values,`float32`,i),n.validity&&Z(e,`${t}.validity`,n.validity,`uint32`,i)}function Z(e,n,r,i,o){l(e,!!r,`${n} must contain exactly ${o} ${i} rows`),a(r,[i],`${e} ${n}`,e),t(e,n,r,o)}var ue=88,Q=2200,$=[.78,.52],de=E({parameters:A,caption:`Trail concentration as agents move around a wall and toward attractors.`,createInputs({random:e,world:t}){let n=j(t,ue),{columns:r,rows:i,cellCount:a}=n,o=Uint32Array.from({length:a},(e,t)=>{let n=t%r,a=Math.floor(t/r),o=Math.abs(n-r*.51)<1.5,s=Math.abs(a/i-.28)<.09||Math.abs(a/i-.74)<.09;return Number(!o||s)}),s=Array.from(o.keys()).filter(e=>o[e]!==0),c=[0,0,t.width,t.height],l=O(s.flatMap(e=>k(r,i,c,e%r,Math.floor(e/r)))),u=l.nearest($[0]*t.width,1-$[1]),d=new Float32Array(Q*2),f=new Float32Array(Q);for(let t=0;t<Q;t++){let n=s[Math.floor(e()*s.length)];d[2*t]=n%r+.5,d[2*t+1]=Math.floor(n/r)+.5,f[t]=e()*2*Math.PI}return{...n,target:{index:u},defaultTargetIndex:u,cellIndex:l,passableCells:s,mask:o,initialPositions:d,initialHeadings:f}},build(e,{grid:t,columns:n,rows:r,cellCount:i,target:a,passableCells:o,mask:s,initialPositions:c,initialHeadings:l}){let u=e.upload(`positions`,`float32x2`,c),d=e.upload(`headings`,`float32`,l),f=e.allocate(`trail`,`float32`,i),p=e.allocate(`time`,`uint32`,1),m=e.allocate(`attractor`,`float32`,i),h=e.upload(`mask`,`uint32`,s),g=e.allocate(`settings`,`float32`,7),_=e.allocate(`request`,`uint32`,2),v=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new ce({grid:t,maximumSteps:64,parameters:g.view,uint32Parameters:_.view,mask:h.view,attractor:{id:`attractor`,format:`float32`,storage:{kind:`buffer`,values:m.view}},state:{positions:u.view,headings:d.view,step:p.view,trail:{id:`trail`,format:`float32`,storage:{kind:`buffer`,values:f.view}}},output:{status:{iterationCount:v(`iteration-count`),iterationLimitReached:v(`iteration-limit`),invalidCount:v(`invalid-agents`),converged:v(`converged`)}}}));let y=new Float32Array(i),b=Uint32Array.of(0),x=new Float32Array(i);return{outputs:{attractor:m,trail:f},update({stepCount:e,decay:t}){let h=o[a.index],v=[{column:h%n,row:Math.floor(h/n)},{column:n*.2,row:r*.29},{column:n*.25,row:r*.73}];for(let e=0;e<i;e++){let t=e%n,r=Math.floor(e/n);x[e]=s[e]?v.reduce((e,n)=>{let i=(t-n.column)**2+(r-n.row)**2;return e+5*Math.exp(-i/60)},0):NaN}m.write(x),u.write(c),d.write(l),f.write(y),p.write(b),g.write(B({decay:t,sensorDistance:4,stepDistance:.85})),_.write(ee({stepCount:e,seed:17}))}}},interaction:{kind:`place`,hint:`move the attractor`,rest:$,resolve(e,{inputs:{columns:t,rows:n,target:r,defaultTargetIndex:i,cellIndex:a,passableCells:o},world:s}){let c=e.unitX===$[0]&&e.unitY===$[1]?i:D(a,e.x,e.y,r.index),l=o[c],u=l%t,d=Math.floor(l/t),f=c!==r.index;r.index=c;let p=[0,0,s.width,s.height];return{rerun:f,glyphs:[{shape:`crosshair`,at:k(t,n,p,u,d)}],readout:`Attractor cell ${u}, ${d}`}}},draw:({inputs:e,outputs:t})=>[M(e,t.attractor,{context:!0,range:[0,5]}),M(e,t.trail,{range:[0,12],smoothing:!0})]});export{de as default};