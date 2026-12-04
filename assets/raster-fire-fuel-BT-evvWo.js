import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,I as n,M as r,N as i,O as a,j as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as c,m as l}from"./raster-band-utils-CSuUYOxG.js";import{t as u}from"./validate-writable-import-handles-G4nkyxoD.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{d as p,m,s as h,t as g,u as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as v}from"./raster-storage-preflight-7PdhsIKy.js";import{l as y,p as b}from"./wgsl-common-BKrfDSni.js";import{a as x,n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{t as C}from"./raster-band-CkYV6eRc.js";import{t as w}from"./gpu-raster-grid-Czdi1kaA.js";import{n as T}from"./define-run-CmSjKmXo.js";import{qt as E}from"./entry-preview-BpX85BBF.js";var D=.015625,O=1e4,k=.0625;function A(e,t=new Float32Array(3)){let n=`getGPURasterFireFuelParameterValues`;c(n,t,3);let{fuelBedDepthMeters:r,surfaceAreaToVolumePerMeter:i,moistureOfExtinction:a}=e;return s(n,`fuelBedDepthMeters`,r,D,2),s(n,`surfaceAreaToVolumePerMeter`,i,100,O),s(n,`moistureOfExtinction`,a,k,1),t[0]=r,t[1]=i,t[2]=a,t}var j=`GPURasterFireFuel`,M=1e-6,N=10,P=20,F=1,I=2**-63,L=`
const METERS_PER_FOOT: f32 = 0.3048;
const SECONDS_PER_MINUTE: f32 = 60.0;
`,R=`
fn isInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

// The state stores [no-wind rate in m/s, wind coefficient, slope coefficient, reaction intensity].
// Rate -1 denotes invalid data and rate 0 denotes valid but nonburnable fuel.
fn computeFuelBed(load: f32, moisture: f32, depth: f32, surfaceArea: f32, extinction: f32) -> vec4f {
  let invalidBed = vec4f(-1.0, 0.0, 0.0, 0.0);
  let hasFuelLoad = (bitcast<u32>(load) & 0x7fffffffu) != 0u;
  if (!isInRange(load, 0.0, ${_(N)}) ||
      (hasFuelLoad && load < ${_(M)}) ||
      !isInRange(moisture, 0.0, 1.0) ||
      !isInRange(depth, ${_(D)}, ${_(2)}) ||
      !isInRange(surfaceArea, ${_(100)}, ${_(O)}) ||
      !isInRange(extinction, ${_(k)}, ${_(1)})) {
    return invalidBed;
  }

  let loadPoundsPerSquareFoot = load * (METERS_PER_FOOT * METERS_PER_FOOT / 0.45359237);
  let depthFeet = depth / METERS_PER_FOOT;
  let packing = loadPoundsPerSquareFoot / (depthFeet * 32.0);
  if (packing >= 1.0) { return invalidBed; }
  if (!hasFuelLoad || moisture >= extinction) { return vec4f(0.0); }

  let surfaceAreaPerFoot = surfaceArea * METERS_PER_FOOT;
  let optimalPacking = 3.348 * pow(surfaceAreaPerFoot, -0.8189);
  let relativePacking = packing / optimalPacking;
  let surfacePower = pow(surfaceAreaPerFoot, 1.5);
  let maximumReactionVelocity = surfacePower / (495.0 + 0.0594 * surfacePower);
  let reactionShape = 133.0 * pow(surfaceAreaPerFoot, -0.7913);
  let reactionVelocity = maximumReactionVelocity * exp(
    reactionShape * (log(relativePacking) + (1.0 - relativePacking))
  );
  let moistureRatio = moisture / extinction;
  // Take the difference before dividing so the rounded ratio cannot change the moisture deficit.
  let moistureDeficit = (extinction - moisture) / extinction;
  let moistureDamping = moistureDeficit * (1.0 + moistureRatio * (3.52 * moistureRatio - 1.59));
  let mineralDamping = 0.174 * pow(0.01, -0.19);
  let reactionPerLoad = reactionVelocity * (1.0 - 0.0555) * 8000.0 * moistureDamping * mineralDamping;
  let reactionIntensity = reactionPerLoad * loadPoundsPerSquareFoot;
  let propagatingFlux = exp((0.792 + 0.681 * sqrt(surfaceAreaPerFoot)) * (packing + 0.1)) /
    (192.0 + 0.2595 * surfaceAreaPerFoot);
  let effectiveHeating = exp(-138.0 / surfaceAreaPerFoot);
  let preignitionHeat = 250.0 + 1116.0 * moisture;
  // The dry load cancels from reaction intensity divided by bulk density.
  let baseRate = reactionPerLoad * propagatingFlux * depthFeet / (effectiveHeating * preignitionHeat) *
    (METERS_PER_FOOT / SECONDS_PER_MINUTE);
  let windDecay = 0.715 * exp(-0.000359 * surfaceAreaPerFoot);
  let windCoefficient = 7.47 * exp(-0.133 * pow(surfaceAreaPerFoot, 0.55)) * pow(relativePacking, -windDecay);
  let slopeCoefficient = 5.275 * pow(packing, -0.3);
  // Subnormal rates or intensities are too small to survive consistently across GPU stages.
  let minimumNormal = 0x1p-126f;
  if (!isFiniteValue(baseRate) || baseRate < minimumNormal ||
      !isFiniteValue(reactionIntensity) || reactionIntensity < minimumNormal ||
      !isFiniteValue(windCoefficient) || windCoefficient <= 0.0 || !isFiniteValue(slopeCoefficient)) {
    return invalidBed;
  }
  return vec4f(baseRate, windCoefficient, slopeCoefficient, reactionIntensity);
}
`,z=`
fn isBoundedVector(value: vec2f, maximumLength: f32, minimumNonzeroComponent: f32) -> bool {
  // Sign-cleared float32 words sort by magnitude, with infinities and NaNs beyond the finite limit.
  let componentBits = bitcast<vec2u>(value) & vec2u(0x7fffffffu);
  let largerBits = max(componentBits.x, componentBits.y);
  let smallerBits = min(componentBits.x, componentBits.y);
  let maximumBits = bitcast<u32>(maximumLength);
  if (largerBits > maximumBits ||
      (largerBits != 0u && largerBits < bitcast<u32>(minimumNonzeroComponent))) {
    return false;
  }
  // A nonzero smaller component exceeds the allowance at the axis limit even if it squares to zero.
  if (largerBits == maximumBits) { return smallerBits == 0u; }
  let larger = bitcast<f32>(largerBits);
  let smaller = bitcast<f32>(smallerBits);
  return smaller * smaller <= (maximumLength - larger) * (maximumLength + larger);
}

fn computeDirectionalSpread(bed: vec4f, wind: vec2f, grade: vec2f, surfaceArea: f32) -> vec4f {
  let invalidCell = vec4f(0.0, 1.0, 0.0, 0.0);
  if (bed.x < 0.0 ||
      !isBoundedVector(wind, ${_(P)}, ${_(I)}) ||
      !isBoundedVector(grade, ${_(F)}, 0.0)) {
    return invalidCell;
  }
  if (bed.x == 0.0) { return vec4f(0.0, 1.0, 0.0, 1.0); }

  let slopeContribution = grade * (bed.z * length(grade));
  let windSpeed = length(wind);
  let exponent = 0.02526 * pow(surfaceArea * METERS_PER_FOOT, 0.54);
  var combined = slopeContribution;
  if (windSpeed > 0.0) {
    let windFeetPerMinute = windSpeed * (SECONDS_PER_MINUTE / METERS_PER_FOOT);
    let windFactor = bed.y * pow(windFeetPerMinute, exponent);
    combined += windFactor * (wind / windSpeed);
  }
  // Original wind limit applied to the effective wind after vector addition. Inverting
  // phi = coefficient * speed^exponent gives speed = (phi / coefficient)^(1/exponent).
  let windLimit = 0.9 * bed.w;
  let factor = min(length(combined), bed.y * pow(windLimit, exponent));
  if (factor == 0.0) { return vec4f(bed.x, 1.0, 0.0, 1.0); }
  let rate = bed.x * (1.0 + factor);
  let effectiveWindFeetPerMinute = pow(factor / bed.y, 1.0 / exponent);
  let ratio = min(1.0 + 0.25 * (effectiveWindFeetPerMinute / 88.0), ${_(16)});
  let direction = guardedAtan2(combined.y, combined.x);
  if (!isFiniteValue(rate) || !isFiniteValue(ratio) || !isFiniteValue(direction)) { return invalidCell; }
  return vec4f(rate, ratio, direction, 1.0);
}
`;function B(e,t,n,r){let{fuelLoad:i,fuelMoisture:a,mask:o,parameters:s,windVelocity:c,slopeGradient:l,output:u}=n,f=d(e,`${t}-fuel-state`,`float32x4`,r),m=[[`fuelLoadValidity`,i.validity],[`fuelMoistureValidity`,a.validity],[`mask`,o]].flatMap(([e,t])=>t?[p(e,t)]:[]),_=m.map(({name:e})=>`${e}[${e}Offset + index] != 0u`).join(` && `)||`true`,v=p(`parameters`,s);return[h(e,{id:`${t}-fuel-bed`,operation:j,variant:`fuel-bed`,invocationCount:r,bindings:[v,p(`fuelLoad`,i.storage.values),p(`fuelMoisture`,a.storage.values),...m,p(`fuelState`,f,`read_write`)],declarations:`${b}\n${L}\n${R}`,body:`
  var bed = vec4f(-1.0, 0.0, 0.0, 0.0);
  if (${_}) {
    bed = computeFuelBed(fuelLoad[fuelLoadOffset + index], fuelMoisture[fuelMoistureOffset + index],
      parameters[parametersOffset], parameters[parametersOffset + 1u], parameters[parametersOffset + 2u]);
  }
  let stateWord = fuelStateOffset + 4u * index;
  fuelState[stateWord] = bed.x;
  fuelState[stateWord + 1u] = bed.y;
  fuelState[stateWord + 2u] = bed.z;
  fuelState[stateWord + 3u] = bed.w;`}),h(e,{id:`${t}-directional-spread`,operation:j,variant:`directional-spread`,invocationCount:r,bindings:[v,p(`fuelState`,f),p(`windVelocity`,c),p(`slopeGradient`,l),p(`headRate`,u.headRate,`read_write`),p(`lengthToBreadth`,u.lengthToBreadth,`read_write`),p(`headDirectionRadians`,u.headDirectionRadians,`read_write`),p(`validity`,u.validity,`read_write`)],declarations:`${b}\n${y}\n${L}\n${z}`,body:`
  let stateWord = fuelStateOffset + 4u * index;
  let windWord = windVelocityOffset + 2u * index;
  let slopeWord = slopeGradientOffset + 2u * index;
  let bed = vec4f(fuelState[stateWord], fuelState[stateWord + 1u],
    fuelState[stateWord + 2u], fuelState[stateWord + 3u]);
  let result = computeDirectionalSpread(bed,
    vec2f(windVelocity[windWord], windVelocity[windWord + 1u]),
    vec2f(slopeGradient[slopeWord], slopeGradient[slopeWord + 1u]), parameters[parametersOffset + 1u]);
  headRate[headRateOffset + index] = result.x;
  lengthToBreadth[lengthToBreadthOffset + index] = result.y;
  headDirectionRadians[headDirectionRadiansOffset + index] = result.z;
  validity[validityOffset + index] = u32(result.w);`}),g(e,{id:`${t}-approximation`,operation:j,view:u.status.approximation,type:`u32`,value:`1u`})]}var V=1073741824,H=8,U=[`approximation`],W=class{id;estimatedCommandNodeCount=3;props;cellCount;views;constructor(t){let s=f(t,[`id`,`grid`,`fuelLoad`,`fuelMoisture`,`windVelocity`,`slopeGradient`,`mask`,`parameters`,`output`]),c=s.id??`raster-fire-fuel`;this.id=c,e(c,s.grid!==null&&typeof s.grid==`object`,`grid must be an orthogonal raster grid descriptor`);let d=f(s.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(c,typeof d.affine?.[Symbol.iterator]==`function`,`grid.affine must contain six finite values`);let p=S(d),m=x(c,p);a(c,`grid cell count`,m,V),l(c,p),this.cellCount=m;let h=G(c,`fuelLoad`,s.fuelLoad),g=G(c,`fuelMoisture`,s.fuelMoisture);e(c,s.output!==null&&typeof s.output==`object`,`output must be an object containing the caller-owned result views`);let _=f(s.output,[`headRate`,`lengthToBreadth`,`headDirectionRadians`,`validity`,`status`]);e(c,_.status!==null&&typeof _.status==`object`,`output.status must provide the approximation view`),r(c,_.status,U,e=>`output.status.${String(e)} is not supported; allowed field is approximation`);let v=f(_.status,U);this.props=Object.freeze({...s,grid:p,fuelLoad:h,fuelMoisture:g,output:Object.freeze({..._,status:v})});let y=[[`fuelLoad.storage.values`,h.storage.values,`float32`,m,!1],[`fuelLoad.validity`,h.validity,`uint32`,m,!0],[`fuelMoisture.storage.values`,g.storage.values,`float32`,m,!1],[`fuelMoisture.validity`,g.validity,`uint32`,m,!0],[`windVelocity`,s.windVelocity,`float32x2`,m,!1],[`slopeGradient`,s.slopeGradient,`float32x2`,m,!1],[`mask`,s.mask,`uint32`,m,!0],[`parameters`,s.parameters,`float32`,3,!1]],b=[[`output.headRate`,_.headRate,`float32`,m,!1],[`output.lengthToBreadth`,_.lengthToBreadth,`float32`,m,!1],[`output.headDirectionRadians`,_.headDirectionRadians,`float32`,m,!1],[`output.validity`,_.validity,`uint32`,m,!1],[`output.status.approximation`,v.approximation,`uint32`,1,!1]];for(let[t,n,r,a,s]of[...y,...b])s&&n===void 0||(e(c,n!=null,`${t} must be a packed ${r} view with ${a} rows`),i(c,t,n,a),o(n,[r],`${c} ${t}`));let C=new Map(y.flatMap(([e,t])=>t?[[n(t),e]]:[]));for(let[t,r]of b){let i=n(r),a=C.get(i);e(c,a===void 0,`${t} must use a buffer distinct from ${a}`),C.set(i,t)}u(c,Object.fromEntries(b.map(([e,t])=>[e,t])),Object.fromEntries(y.map(([e,t])=>[e,t]))),this.views=[...y,...b].map(([,e])=>e)}getCommandNodes(e){let{id:n,cellCount:r,views:i}=this;return t(n,e,i),v(e,n,i,{"fire fuel state":r*16}),a(n,`storage bindings per fire fuel kernel`,H,e.device.limits.maxStorageBuffersPerShaderStage),m(e,{id:n,operation:n,bindings:[],invocationCount:r}),B(e,n,this.props,r)}};function G(t,n,r){e(t,r!=null,`${n} must be a buffer-backed float32 raster band`);let i=f(r,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]),a=i.storage?.kind;e(t,i.format===`float32`&&a===`buffer`,`${n} must be a buffer-backed float32 raster band`),e(t,typeof i.id==`string`&&i.id.length>0,`${n}.id must be a nonempty band identifier`),e(t,i.scale===void 0||i.scale===1,`${n}.scale must be 1 for physical units`),e(t,i.offset===void 0||i.offset===0,`${n}.offset must be 0 for physical units`),e(t,i.noDataValue===void 0,`${n}.noDataValue must be omitted; use ${n}.validity for missing cells`);let o=f(i.storage,[`values`]);return Object.freeze({...i,storage:Object.freeze({kind:a,...o})})}var K=48,q=32,J=[.625,.5],Y=6,X=1e3/.3048,Z=T({parameters:E,caption:`Head-fire rate in m/s over a synthetic bed with moist patches and a bare strip.`,createInputs(){let e=1536,t=new Float32Array(e),n=new Float32Array(e),r=new Float32Array(e*2);for(let i=0;i<e;i++){let e=i%K/47,a=Math.floor(i/K)/31,o=.7+.07*Math.sin(2*Math.PI*a);t[i]=Math.abs(e-o)<.025?0:1.8+.35*Math.cos(9*a),n[i]=.155+.11*Math.sin(8*e+2*Math.cos(6*a)),r[2*i]=.38*Math.cos(2*Math.PI*e),r[2*i+1]=.29*Math.sin(2*Math.PI*a)}return{load:t,moisture:n,slope:r,windColumn:(J[0]-.5)*Y,windRow:(J[1]-.5)*Y}},build(e,t){let n=w({width:K,height:q,cellSize:10}),r=t.load.length,i=e.upload(`fuel-load`,`float32`,t.load),a=e.upload(`fuel-moisture`,`float32`,t.moisture),o=e.upload(`slope-gradient`,`float32x2`,t.slope),s=e.allocate(`wind-velocity`,`float32x2`,r),c=e.allocate(`parameters`,`float32`,3),l=e.allocate(`head-rate`,`float32`,r);e.graph.add(new W({grid:n,fuelLoad:C(i.view,n,{id:`fuel-load`}),fuelMoisture:C(a.view,n,{id:`fuel-moisture`}),slopeGradient:o.view,windVelocity:s.view,parameters:c.view,output:{headRate:l.view,lengthToBreadth:e.allocate(`length-to-breadth`,`float32`,r).view,headDirectionRadians:e.allocate(`head-direction`,`float32`,r).view,validity:e.allocate(`validity`,`uint32`,r).view,status:{approximation:e.allocate(`approximation`,`uint32`,1).view}}}));let u=new Float32Array(r*2),d=new Float32Array(3);return{outputs:{fuelMoisture:a,headRate:l},update({fuelBedDepthMeters:e,moistureOfExtinction:n}){for(let e=0;e<r;e++)u[2*e]=t.windColumn,u[2*e+1]=t.windRow;s.write(u),c.write(A({fuelBedDepthMeters:e,surfaceAreaToVolumePerMeter:X,moistureOfExtinction:n},d))}}},interaction:{kind:`aim`,hint:`aim the wind`,rest:J,resolve(e,{inputs:t,world:n}){let r=Math.round((e.unitX-.5)*Y*20)/20,i=Math.round((e.unitY-.5)*Y*20)/20,a=r!==t.windColumn||i!==t.windRow;return t.windColumn=r,t.windRow=i,{rerun:a,glyphs:[{shape:`arrow`,from:[n.width/2,n.height/2],to:[e.x,e.y]}],readout:`wind ${Math.hypot(r,i).toFixed(2)} m/s`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.fuelMoisture,columns:K,rows:q,range:[0,.3]},{layer:`raster`,values:e.headRate,columns:K,rows:q,range:[0,.5],bands:12}]});export{Z as default};