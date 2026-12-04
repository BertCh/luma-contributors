import{n as e,t}from"./flow-raster-placement--EOQUyg6.js";import{D as n,k as r,l as i,w as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s,t as c}from"./philox-random-CF1QEW4n.js";import{n as l,v as u,y as d}from"./construction-snapshot-DoJVhTks.js";import{r as f}from"./raster-storage-preflight-7PdhsIKy.js";import{s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as m}from"./vector-field-sampling-KzXxZj8z.js";import{n as h}from"./define-run-CmSjKmXo.js";import{o as g}from"./pointer-overlay-BrluZLp7.js";import{Jt as _}from"./entry-preview-BpX85BBF.js";import{t as v}from"./vector-field-BqwWPbqG.js";var y=c.particleAdvectionSpawn.id,b=c.particleAdvectionDrop.id;function x(n,i,a=new Float32Array(12)){if(a.length<12)throw Error(`Particle advection parameter target must hold 12 elements`);let[s,c,l,u]=e(`GPUParticleAdvection`,n,`fieldPlacement`);r(`GPUParticleAdvection`,`fieldPlacement cellWidth`,l),r(`GPUParticleAdvection`,`fieldPlacement cellHeight`,u);let[d,f]=t(`GPUParticleAdvection`,n.localOrigin),p=s-d,m=c-f,h=n.spawnBounds?[n.spawnBounds[0]-d,n.spawnBounds[1]-f,n.spawnBounds[2]-d,n.spawnBounds[3]-f]:[p,m,p+l*i[0],m+u*i[1]];for(let[e,t]of[[`fieldPlacement originX - localOrigin`,s-d],[`fieldPlacement originY - localOrigin`,c-f],[`spawnBounds minX - localOrigin`,h[0]],[`spawnBounds minY - localOrigin`,h[1]],[`spawnBounds maxX - localOrigin`,h[2]],[`spawnBounds maxY - localOrigin`,h[3]]])o(`GPUParticleAdvection`,`${e} (received ${t})`,t);return a.set([s-d,c-f,l,u,n.timeStep,n.speedScale??1,n.dropRate??0,n.minimumSpeed??0,h[0],h[1],h[2],h[3]]),a}function S(e,t=new Uint32Array(4)){if(t.length<4)throw Error(`Particle advection uint32 parameter target must hold 4 elements`);for(let[t,n]of[[`seed`,e.seed],[`frame`,e.frame],[`maximumAge`,e.maximumAge]])if(!Number.isInteger(n)||n<0||n>4294967295)throw Error(`Particle advection ${t} must be a uint32 integer`);return t[0]=e.seed,t[1]=e.frame,t[2]=e.maximumAge,t[3]=+!!e.reset,t}var C=`GPUParticleAdvection`,w=class{id;particleCount;props;constructor(e){let t=l(e,[`id`,`velocities`,`fieldWidth`,`fieldHeight`,`parameters`,`uint32Parameters`,`state`,`output`]),n=t.output&&l(t.output,[`previousPositions`,`speeds`,`trails`]),r=Object.freeze({...t,state:l(t.state,[`positions`,`ages`,`generations`]),output:n&&Object.freeze({...n,trails:n.trails&&l(n.trails,[`positions`,`length`])})}),i=r.id??`particle-advection`,{fieldWidth:o,fieldHeight:s,state:c}=r,f=r.output??{},{trails:p}=f;for(let[e,t]of[[`fieldWidth`,o],[`fieldHeight`,s]])if(!Number.isInteger(t)||t<1||t>65535)throw Error(`${i} ${e} must be an integer in [1, 65535]`);if(d(r.velocities,[`float32x2`],`${i} velocities`),r.velocities.length!==o*s)throw Error(`${i} velocities must have fieldWidth * fieldHeight rows`);if(d(r.parameters,[`float32`],`${i} parameters`),r.parameters.length<12)throw Error(`${i} parameters must contain 12 float32 rows`);if(u(r.uint32Parameters,`${i} uint32Parameters`),r.uint32Parameters.length<4)throw Error(`${i} uint32Parameters must contain 4 uint32 rows`);d(c.positions,[`float32x2`],`${i} state.positions`);let m=c.positions.length;if(m<1)throw Error(`${i} needs at least one particle`);u(c.ages,`${i} state.ages`),u(c.generations,`${i} state.generations`),f.previousPositions&&d(f.previousPositions,[`float32x2`],`${i} output.previousPositions`),f.speeds&&d(f.speeds,[`float32`],`${i} output.speeds`);for(let[e,t]of[[`state.ages`,c.ages],[`state.generations`,c.generations],[`output.previousPositions`,f.previousPositions],[`output.speeds`,f.speeds]])if(t&&t.length!==m)throw Error(`${i} ${e} must have one row per particle`);if(p){if(!Number.isInteger(p.length)||p.length<1)throw Error(`${i} output.trails.length must be a positive integer`);if(d(p.positions,[`float32x2`],`${i} output.trails.positions`),p.positions.length!==m*p.length)throw Error(`${i} output.trails.positions must have particleCount * trails.length rows`)}a(i,[c.positions,c.ages,c.generations,f.previousPositions,f.speeds,p?.positions],[r.velocities,r.parameters,r.uint32Parameters]),this.id=i,this.particleCount=m,this.props=r}getCommandNodes(e){let t=this.props;f(e,this.id,[t.velocities,t.parameters,t.uint32Parameters,...Object.values(t.state),...i(t.output??{}),t.output?.trails?.positions]);let{id:r,props:a,particleCount:o}=this,{state:c}=a,l=a.output??{},{trails:u}=l;n(r,e,[a.velocities,a.parameters,a.uint32Parameters,c.positions,c.ages,c.generations,l.previousPositions,l.speeds,u?.positions]);let d=[{name:`velocities`,view:a.velocities,type:`f32`,access:`read`},{name:`parameters`,view:a.parameters,type:`f32`,access:`read`},{name:`words`,view:a.uint32Parameters,type:`u32`,access:`read`},{name:`positions`,view:c.positions,type:`f32`,access:`read_write`},{name:`ages`,view:c.ages,type:`u32`,access:`read_write`},{name:`generations`,view:c.generations,type:`u32`,access:`read_write`}];l.previousPositions&&d.push({name:`previousPositions`,view:l.previousPositions,type:`f32`,access:`read_write`}),l.speeds&&d.push({name:`speeds`,view:l.speeds,type:`f32`,access:`read_write`});let h=[p(e,{id:`${r}-step`,operation:C,variant:`step`,bindings:d,invocationCount:o,declarations:`${s}
${m(`velocities`,a.fieldWidth,a.fieldHeight)}
fn readParameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }
fn getSpeed(sample: vec2<f32>, speedScale: f32) -> f32 { return length(sample) * abs(speedScale); }`,body:`
  let extent = vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let timeStep = readParameter(4u);
  let speedScale = readParameter(5u);
  let dropRate = readParameter(6u);
  let minimumSpeed = readParameter(7u);
  let spawnMin = vec2<f32>(readParameter(8u), readParameter(9u));
  let spawnMax = vec2<f32>(readParameter(10u), readParameter(11u));
  let seed = words[wordsOffset];
  let frame = words[wordsOffset + 1u];
  let maximumAge = words[wordsOffset + 2u];
  let reset = words[wordsOffset + 3u] != 0u;
  let step = timeStep * speedScale;
  let halfStep = 0.5 * step;
  var position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  var previous = position;
  var age = ages[agesOffset + index];
  var generation = generations[generationsOffset + index];
  var respawn = reset;
  var speed = 0.0;
  if (reset) {
    generation = 0u;
  } else {
    let k1 = sampleField(position, extent);
    let middle = position + halfStep * k1.xy;
    let k2 = sampleField(middle, extent);
    let next = position + step * k2.xy;
    let landing = sampleField(next, extent);
    let dropWord = philox4x32(vec4<u32>(index, frame, 0u, 0u), vec2<u32>(seed, ${b}u)).x;
    let expired = maximumAge != 0u && age + 1u >= maximumAge;
    let tooSlow = k2.z != 0.0 && getSpeed(k2.xy, speedScale) < minimumSpeed;
    if (k1.z == 0.0 || k2.z == 0.0 || landing.z == 0.0 || expired || tooSlow ||
        philoxUnitFloat(dropWord) < dropRate) {
      respawn = true;
      generation = generation + 1u;
    } else {
      position = next;
      age = age + 1u;
      speed = getSpeed(landing.xy, speedScale);
    }
  }
  if (respawn) {
    let random = philox4x32(vec4<u32>(index, generation, 0u, 0u), vec2<u32>(seed, ${y}u));
    position = spawnMin + vec2<f32>(philoxUnitFloat(random.x), philoxUnitFloat(random.y)) * (spawnMax - spawnMin);
    previous = position;
    age = 0u;
    if (reset) {
      age = min(u32(floor(philoxUnitFloat(random.z) * f32(maximumAge))), max(maximumAge, 1u) - 1u);
    }
    let landing = sampleField(position, extent);
    speed = select(0.0, getSpeed(landing.xy, speedScale), landing.z != 0.0);
  }
  positions[positionsOffset + 2u * index] = position.x;
  positions[positionsOffset + 2u * index + 1u] = position.y;
  ages[agesOffset + index] = age;
  generations[generationsOffset + index] = generation;
  ${l.previousPositions?`previousPositions[previousPositionsOffset + 2u * index] = previous.x;
  previousPositions[previousPositionsOffset + 2u * index + 1u] = previous.y;`:`_ = previous;`}
  ${l.speeds?`speeds[speedsOffset + index] = speed;`:`_ = speed;`}`})];return u&&h.push(p(e,{id:`${r}-trails`,operation:C,variant:`trails`,bindings:[{name:`words`,view:a.uint32Parameters,type:`u32`,access:`read`},{name:`positions`,view:c.positions,type:`f32`,access:`read`},{name:`ages`,view:c.ages,type:`u32`,access:`read`},{name:`trails`,view:u.positions,type:`f32`,access:`read_write`}],invocationCount:o,declarations:`const TRAIL_LENGTH: u32 = ${u.length}u;`,body:`
  let frame = words[wordsOffset + 1u];
  let reset = words[wordsOffset + 3u] != 0u;
  let x = positions[positionsOffset + 2u * index];
  let y = positions[positionsOffset + 2u * index + 1u];
  let base = trailsOffset + 2u * index * TRAIL_LENGTH;
  if (reset || ages[agesOffset + index] == 0u) {
    for (var slot = 0u; slot < TRAIL_LENGTH; slot = slot + 1u) {
      trails[base + 2u * slot] = x;
      trails[base + 2u * slot + 1u] = y;
    }
  } else {
    let slot = frame % TRAIL_LENGTH;
    trails[base + 2u * slot] = x;
    trails[base + 2u * slot + 1u] = y;
  }`})),h}},T=1500,E=6,D=.07,O=[.62,.42],k=h({parameters:_,caption:`Particles released in the box, advected along the wind; trails show where they went.`,createInputs:async e=>{let t=await v(e);return{...t,release:[...O],maximumSpeed:Math.max(...t.operationSpeeds)}},build(e,t){let n=t.columns*t.cellSize,r=e.upload(`velocities`,`float32x2`,t.velocities),i=e.upload(`field-speeds`,`float32`,t.speeds),a=e.allocate(`parameters`,`float32`,12),o=e.allocate(`words`,`uint32`,4),s=e.allocate(`positions`,`float32x2`,T),c=Array.from({length:E},(t,n)=>e.allocate(`frame-${n}-positions`,`float32x2`,T)),l=e.allocate(`speeds`,`float32`,T),u={positions:s.view,ages:e.allocate(`ages`,`uint32`,T).view,generations:e.allocate(`generations`,`uint32`,T).view},d=e.allocate(`reset-words`,`uint32`,4);for(let n=0;n<E;n++)e.graph.add(new w({id:`particle-advection-${n}`,velocities:r.view,fieldWidth:t.columns,fieldHeight:t.rows,parameters:a.view,uint32Parameters:n===0?d.view:o.view,state:u,output:{previousPositions:c[n].view,speeds:n===5?l.view:void 0}}));let f=e.allocate(`jump-limit`,`float32`,1),m=c.map((t,n)=>e.allocate(`trails-${n}`,`float32x4`,T));return e.graph.add({getCommandNodes:e=>m.map((t,n)=>p(e,{id:`particle-trails-${n}`,operation:`particle-trails`,bindings:[{name:`startPoints`,view:c[n].view,type:`f32`,access:`read`},{name:`endPoints`,view:(c[n+1]??s).view,type:`f32`,access:`read`},{name:`limit`,view:f.view,type:`f32`,access:`read`},{name:`trail`,view:t.view,type:`f32`,access:`read_write`}],invocationCount:T,body:`let x0 = startPoints[startPointsOffset + index * 2u];
  let y0 = startPoints[startPointsOffset + index * 2u + 1u];
  let x1 = endPoints[endPointsOffset + index * 2u];
  let y1 = endPoints[endPointsOffset + index * 2u + 1u];
  let isJump = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) > limit[limitOffset] * limit[limitOffset];
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  trail[trailOffset + index * 4u] = select(x0, missing, isJump);
  trail[trailOffset + index * 4u + 1u] = select(y0, missing, isJump);
  trail[trailOffset + index * 4u + 2u] = select(x1, missing, isJump);
  trail[trailOffset + index * 4u + 3u] = select(y1, missing, isJump);`}))}),{outputs:{speedField:i,positions:s,speeds:l,trails:m},update:e=>{let r={fieldPlacement:{origin:[0,0],cellSize:[t.cellSize,t.cellSize]},timeStep:e.timeStep,speedScale:e.speedScale,dropRate:e.dropRate,spawnBounds:[g(t.release[0]-D,0,n),g(t.release[1]-D,0,1),g(t.release[0]+D,0,n),g(t.release[1]+D,0,1)]};a.write(x(r,[t.columns,t.rows])),f.write(Float32Array.of(t.maximumSpeed*e.timeStep*e.speedScale*1.3)),d.write(S({seed:7,frame:0,maximumAge:0,reset:!0})),o.write(S({seed:7,frame:1,maximumAge:0}))}}},interaction:{kind:`place`,hint:`release particles`,rest:({toUnit:e})=>e(O),resolve(e,{inputs:t,values:n,world:r}){let i=g(e.x,D,r.width-D),a=g(e.y,D,r.height-D),o=t.release[0]!==i||t.release[1]!==a;return t.release=[i,a],{rerun:o,glyphs:[{shape:`box`,minimum:[i-D,a-D],maximum:[i+D,a+D],dashed:!0},{shape:`crosshair`,at:[i,a]}],readout:`release (${i.toFixed(2)}, ${a.toFixed(2)}) · timeStep ${n.timeStep}`}}},draw:({inputs:e,outputs:t,values:n})=>[{layer:`raster`,context:!0,values:t.speedField,columns:e.columns,rows:e.rows,smoothing:!0},...t.trails.map(e=>({layer:`lines`,segments:e,radius:.9,color:[1,1,1,.22]})),{layer:`dots`,positions:t.positions,values:t.speeds,ramp:`sequential`,range:[0,e.maximumSpeed*n.speedScale],radius:2.4}]});export{k as default};