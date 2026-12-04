import{C as e,N as t,O as n,j as r,v as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as o}from"./analysis-validation-error-CvcPbFHS.js";import{c as s,d as c,i as l,l as u,r as d}from"./raster-band-utils-CSuUYOxG.js";import{R as f}from"./dist-DkmyNt-b.js";import{t as p}from"./gpu-raster-DyQ7IG51.js";import{n as m}from"./construction-snapshot-DoJVhTks.js";import{b as h,s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as v}from"./raster-expansion-utils-Cvwnu3CN.js";import{t as y}from"./raster-view-validation-CV1Y_wvR.js";import{t as b}from"./terrain-incidence-wgsl-Dnnrr24e.js";import{n as x}from"./raster-grid-metadata-DO6MhI3g.js";import{o as S,p as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./raster-grid-004g_EJ0.js";import{t as T}from"./gpu-raster-grid-Czdi1kaA.js";import{n as E}from"./define-run-CmSjKmXo.js";import{Dc as D}from"./entry-preview-BpX85BBF.js";var O=Math.fround(1e-6),k=Object.freeze({invalidGeometry:1,shadow:2,grazing:4,invalidParameters:8,invalidReflectance:16,undefinedCorrection:32});function A(e={},t=new Float32Array(2)){let n=`getGPURasterTopographicCorrectionParameterValues`;u(n,t,2);let r=e.cCoefficient??0,i=e.minimumCosine??1e-4;return a(n,`cCoefficient`,r),o(n,typeof i==`number`&&Math.fround(i)>=O&&Math.fround(i)<1,`minimumCosine must be in [1e-6, 1) after float32 rounding`),t[0]=r,t[1]=i,t}var j=`GPURasterTopographicCorrection`,M=k,N=`
${w}

fn terrainSineCosine(degrees: f32) -> vec2<f32> {
  let absoluteDegrees = abs(degrees);
  let useComplement = absoluteDegrees > 45.0;
  let radians = select(absoluteDegrees, 90.0 - absoluteDegrees, useComplement) * DEGREES_TO_RADIANS;
  let squaredRadians = radians * radians;
  let sinePolynomial = fma(squaredRadians, fma(squaredRadians, fma(squaredRadians,
    fma(squaredRadians, 1.0 / 362880.0, -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), 1.0);
  let cosinePolynomial = fma(squaredRadians, fma(squaredRadians, fma(squaredRadians,
    fma(squaredRadians, fma(squaredRadians, -1.0 / 3628800.0, 1.0 / 40320.0),
      -1.0 / 720.0), 1.0 / 24.0), -0.5), 1.0);
  let sineValue = clamp(radians * sinePolynomial, 0.0, 1.0);
  let cosineValue = clamp(cosinePolynomial, 0.0, 1.0);
  let absoluteSine = select(sineValue, cosineValue, useComplement);
  return vec2<f32>(select(absoluteSine, -absoluteSine, degrees < 0.0),
    select(cosineValue, sineValue, useComplement));
}

fn terrainBearingCosine(firstBearing: f32, secondBearing: f32) -> f32 {
  let largerBearing = max(firstBearing, secondBearing);
  let smallerBearing = min(firstBearing, secondBearing);
  let difference = largerBearing - smallerBearing;
  // Across north, subtract the larger bearing from 360 first. The subtraction is exact
  // and avoids rounding the almost-full-turn difference before reducing it.
  let separation = select(difference, (360.0 - largerBearing) + smallerBearing, difference > 180.0);
  let obtuse = separation > 90.0;
  let magnitude = terrainSineCosine(select(separation, 180.0 - separation, obtuse)).y;
  return select(magnitude, -magnitude, obtuse);
}
`;function P(e,t,n,r,i,a){let o=[{name:`slopes`,view:n.slope,type:`f32`,access:`read`},{name:`aspects`,view:n.aspect,type:`f32`,access:`read`},{name:`sunAzimuths`,view:r.azimuth,type:`f32`,access:`read`},{name:`sunAltitudes`,view:r.altitude,type:`f32`,access:`read`},{name:`localCosines`,view:i,type:`f32`,access:`read_write`},{name:`horizontalCosines`,view:a,type:`f32`,access:`read_write`}];return n.validity&&o.push({name:`terrainValidity`,view:n.validity,type:`u32`,access:`read`}),g(e,{id:`${t}-incidence`,operation:j,variant:r.azimuth.length===1?`scene-sun`:`per-pixel-sun`,bindings:o,invocationCount:i.length,declarations:`${C}
${S}
${N}
${b}

fn isBearing(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value < 360.0;
}`,body:`let sunRow = ${r.azimuth.length===1?`0u`:`index`};
  let slopeDegrees = slopes[slopesOffset + index];
  let aspectDegrees = aspects[aspectsOffset + index];
  let azimuthDegrees = sunAzimuths[sunAzimuthsOffset + sunRow];
  let altitudeDegrees = sunAltitudes[sunAltitudesOffset + sunRow];
  var localCosine = getQuietNaN(index);
  var horizontalCosine = getQuietNaN(index);
  if (isFiniteValue(altitudeDegrees) && altitudeDegrees >= -90.0 && altitudeDegrees <= 90.0) {
    let solarDirection = terrainSineCosine(altitudeDegrees);
    horizontalCosine = solarDirection.x;
    if (${n.validity?`terrainValidity[terrainValidityOffset + index] != 0u && `:``}
        isFiniteValue(slopeDegrees) && slopeDegrees >= 0.0 && slopeDegrees <= 90.0 &&
        (isBearing(aspectDegrees) || (slopeDegrees == 0.0 && aspectDegrees == -1.0)) &&
        isBearing(azimuthDegrees)) {
      localCosine = horizontalCosine;
      if (slopeDegrees > 0.0) {
        let normalDirection = terrainSineCosine(slopeDegrees);
        let bearingCosine = terrainBearingCosine(azimuthDegrees, aspectDegrees);
        // Project the slope's unit normal and the sun onto their vertical and horizontal axes.
        localCosine = clamp(getTerrainIncidenceCosine(normalDirection, solarDirection, bearingCosine), -1.0, 1.0);
      }
    }
  }
  localCosines[localCosinesOffset + index] = localCosine;
  horizontalCosines[horizontalCosinesOffset + index] = horizontalCosine;`})}function F(e,t,n,r,i,a,o){let s=[{name:`reflectanceValues`,view:n,type:`f32`,access:`read`},{name:`localCosines`,view:o.incidenceCosine,type:`f32`,access:`read`},{name:`horizontalCosines`,view:a,type:`f32`,access:`read`},{name:`settings`,view:i,type:`f32`,access:`read`},{name:`correctedValues`,view:o.values,type:`f32`,access:`read_write`},{name:`correctedValidity`,view:o.validity,type:`u32`,access:`read_write`},{name:`statusWords`,view:o.status,type:`u32`,access:`read_write`}];return r&&s.push({name:`sourceValidity`,view:r,type:`u32`,access:`read`}),g(e,{id:`${t}-correct-reflectance`,operation:j,variant:`cosine-and-c`,bindings:s,invocationCount:o.values.length,declarations:`${C}
${S}
// Leave headroom for the f32 division's 2.5-ULP error when estimating the multiplication limit.
const MAXIMUM_AMPLIFIED_PRODUCT: f32 = 3.402821e38;`,body:`let reflectance = reflectanceValues[reflectanceValuesOffset + index];
  let localCosine = localCosines[localCosinesOffset + index];
  let horizontalCosine = horizontalCosines[horizontalCosinesOffset + index];
  let coefficient = settings[settingsOffset];
  let minimumCosine = settings[settingsOffset + 1u];
  let thresholdValid = isFiniteValue(minimumCosine) &&
    minimumCosine >= ${O} && minimumCosine < 1.0;
  let parametersValid = thresholdValid && isFiniteValue(coefficient);
  let reflectanceValid = isFiniteValue(reflectance)${r?` && sourceValidity[sourceValidityOffset + index] != 0u`:``};
  var statusWord = select(${M.invalidParameters}u, 0u, parametersValid) |
    select(${M.invalidReflectance}u, 0u, reflectanceValid);
  let localValid = isFiniteValue(localCosine);
  let horizontalValid = isFiniteValue(horizontalCosine);
  if (!localValid || !horizontalValid) {
    statusWord |= ${M.invalidGeometry}u;
  }
  if ((horizontalValid && horizontalCosine < 0.0) ||
      (localValid && localCosine < -select(0.0, minimumCosine, thresholdValid))) {
    statusWord |= ${M.shadow}u;
  } else if (localValid && horizontalValid && thresholdValid &&
      (abs(localCosine) <= minimumCosine || horizontalCosine <= minimumCosine)) {
    statusWord |= ${M.grazing}u;
  }
  var corrected = getQuietNaN(index);
  if (statusWord == 0u) {
    let numerator = horizontalCosine + coefficient;
    let denominator = localCosine + coefficient;
    if (isFiniteValue(numerator) && isFiniteValue(denominator) &&
        abs(denominator) > minimumCosine) {
      // Preserve the exact flat-surface identity once the divisor has been checked.
      if (numerator == denominator) {
        corrected = reflectance;
      } else {
        let gain = numerator / denominator;
        let absoluteGain = abs(gain);
        if (absoluteGain > 1.0 && abs(reflectance) > MAXIMUM_AMPLIFIED_PRODUCT / absoluteGain) {
          statusWord = ${M.undefinedCorrection}u;
        } else {
          let candidate = reflectance * gain;
          if (isFiniteValue(candidate)) {
            corrected = candidate;
          } else {
            statusWord = ${M.undefinedCorrection}u;
          }
        }
      }
    } else {
      statusWord = ${M.undefinedCorrection}u;
    }
  }
  correctedValues[correctedValuesOffset + index] = corrected;
  correctedValidity[correctedValidityOffset + index] = select(0u, 1u, statusWord == 0u);
  statusWords[statusWordsOffset + index] = statusWord;`})}var I=8,L=class{id;correctedBand;estimatedCommandNodeCount;plan;cellCount;commandNodes=new WeakMap;constructor(e){let n=m(e,[`id`,`grid`,`input`,`terrain`,`sun`,`parameters`,`output`]),c=n.id??`raster-topographic-correction`;this.id=c;let l=x(n.grid),u=Object.freeze(s(n.input)),h=m(n.terrain,[`slope`,`aspect`,`validity`]),g=m(n.sun,[`azimuth`,`altitude`]),_=m(n.output,[`incidenceCosine`,`values`,`validity`,`status`]);v(c,`input`,u),a(c,`input.scale`,u.scale??1),a(c,`input.offset`,u.offset??0);let{pixelCount:b}=new p({id:`${c} input`,metadata:l,bands:[u]});u.storage.kind===`texture`&&o(c,(u.storage.view.texture.usage&f.SAMPLE)!==0,`input.storage.view.texture.usage must include Texture.SAMPLE`);let S={id:c,contributor:`GPURasterTopographicCorrection`};r(h.slope,[`float32`],S,`terrain.slope`),r(h.aspect,[`float32`],S,`terrain.aspect`),r(g.azimuth,[`float32`],S,`sun.azimuth`),r(g.altitude,[`float32`],S,`sun.altitude`),r(n.parameters,[`float32`],S,`parameters`),r(_.incidenceCosine,[`float32`],S,`output.incidenceCosine`),r(_.values,[`float32`],S,`output.values`),r(_.validity,[`uint32`],S,`output.validity`),r(_.status,[`uint32`],S,`output.status`),h.validity!==void 0&&(r(h.validity,[`uint32`],S,`terrain.validity`),t(c,`terrain.validity`,h.validity,b));for(let[e,n]of Object.entries({"terrain.slope":h.slope,"terrain.aspect":h.aspect,"output.incidenceCosine":_.incidenceCosine,"output.values":_.values,"output.validity":_.validity,"output.status":_.status}))t(c,e,n,b);o(c,g.azimuth.length===1||g.azimuth.length===b,`sun.azimuth must have 1 or ${b} rows`),t(c,`sun.altitude`,g.altitude,g.azimuth.length),t(c,`parameters`,n.parameters,2);let C=[h.slope,h.aspect,...h.validity?[h.validity]:[],g.azimuth,g.altitude],w=d(u),T=R(u);y(c,[...C,n.parameters,...w],Object.values(_),[{inputs:C,outputs:[_.incidenceCosine]},{inputs:[n.parameters,_.incidenceCosine,...T?w:[]],outputs:[_.values,_.validity,_.status]}]),this.plan=Object.freeze({...n,grid:l,input:u,terrain:h,sun:g,output:_}),this.cellCount=b,this.correctedBand=Object.freeze({id:`${c}-reflectance`,format:`float32`,storage:Object.freeze({kind:`buffer`,values:_.values}),validity:_.validity}),this.estimatedCommandNodeCount=T?2:3,i(c,this.estimatedCommandNodeCount)}getCommandNodes(t){let r=this.commandNodes.get(t);if(r)return r;let{id:i,plan:a,cellCount:o}=this,{input:s,grid:u,parameters:d,sun:f,terrain:p,output:m}=a;c(i,t,s,[]),_(t,i,{"input.storage.values":s.storage.kind===`buffer`?s.storage.values:void 0,"input.validity":s.validity,"terrain.slope":p.slope,"terrain.aspect":p.aspect,"terrain.validity":p.validity,"sun.azimuth":f.azimuth,"sun.altitude":f.altitude,parameters:d,"output.incidenceCosine":m.incidenceCosine,"output.values":m.values,"output.validity":m.validity,"output.status":m.status});let g=o*Float32Array.BYTES_PER_ELEMENT;e(t.device,i,`scratch plane`,g,`use smaller raster tiles`);let v=t.device.limits;n(i,`scratch plane bytes`,g,v.maxBufferSize);let y=R(s);if(n(i,`correction storage bindings`,y&&!s.validity?7:8,v.maxStorageBuffersPerShaderStage),!y){let e=[[`grid.width`,u.width],[`grid.height`,u.height]];for(let[t,r]of e)n(i,`${t} conversion workgroups`,Math.ceil(r/I),v.maxComputeWorkgroupsPerDimension)}let b=h(t,`${i}-internal-horizontal-cosine`,`float32`,o),x=y?{band:s,nodes:[]}:l(t,`${i}-internal-band`,s,u,!0),S=x.band,C=Object.freeze([...x.nodes,P(t,i,p,f,m.incidenceCosine,b),F(t,i,S.storage.values,S.validity,d,b,m)]);return this.commandNodes.set(t,C),C}};function R(e){return e.storage.kind===`buffer`&&e.format===`float32`&&(e.scale??1)===1&&(e.offset??0)===0&&e.noDataValue===void 0}var z=E({parameters:D,caption:`Synthetic image at left and corrected reflectance at right. Move the assumed sun to see where the correction becomes undefined.`,createInputs(){let e=6144,t=new Float32Array(e),n=new Float32Array(e),r=new Float32Array(e),i=new Uint32Array(e),a=180/Math.PI;for(let e=0;e<64;e++){let o=1-(e+.5)/64,s=2*Math.PI*o;for(let c=0;c<96;c++){let l=(c+.5)/96,u=e*96+c,d=.84*Math.cos(2*Math.PI*(2*l+.22*Math.sin(s))),f=d*.22*Math.PI*Math.cos(s),p=Math.hypot(d,f);t[u]=Math.atan(p)*a,n[u]=p===0?-1:(Math.atan2(-d,-f)*a+360)%360,r[u]=(o>.52+.13*Math.sin(5*l)?.57:.27)*(1+d)/Math.hypot(1,p),i[u]=+(Math.hypot(l-.78,o-.7)>.055)}}return{columns:96,rows:64,slope:t,aspect:n,reflectance:r,validity:i,azimuth:Float32Array.of(270),altitude:Float32Array.of(45)}},build(e,t){let n=T({width:t.columns,height:t.rows,cellSize:1}),r=t.reflectance.length,i=e.upload(`reflectance`,`float32`,t.reflectance),a=e.upload(`input-validity`,`uint32`,t.validity),o=e.upload(`slope`,`float32`,t.slope),s=e.upload(`aspect`,`float32`,t.aspect),c=e.upload(`azimuth`,`float32`,t.azimuth),l=e.upload(`altitude`,`float32`,t.altitude),u=e.allocate(`settings`,`float32`,2),d=e.allocate(`corrected`,`float32`,r);return e.graph.add(new L({grid:n,input:{id:`reflectance`,format:`float32`,storage:{kind:`buffer`,values:i.view},validity:a.view},terrain:{slope:o.view,aspect:s.view},sun:{azimuth:c.view,altitude:l.view},parameters:u.view,output:{incidenceCosine:e.allocate(`incidence`,`float32`,r).view,values:d.view,validity:e.allocate(`corrected-validity`,`uint32`,r).view,status:e.allocate(`status`,`uint32`,r).view}})),{outputs:{raw:i,corrected:d},update(e){c.write(t.azimuth),l.write(t.altitude),u.write(A({cCoefficient:e.cCoefficient,minimumCosine:e.minimumCosine}))}}},interaction:{kind:`aim`,hint:`move the sun`,rest:[.75,.5],resolve(e,{inputs:t}){let n=Math.round(360*e.unitX)%360,r=Math.round(75-60*e.unitY),i=t.azimuth[0]!==n||t.altitude[0]!==r;return t.azimuth[0]=n,t.altitude[0]=r,{rerun:i,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`Sun ${n}° · ${r}° up`}}},draw:({inputs:e,outputs:t})=>{let{columns:n,rows:r}=e;return[{layer:`raster`,context:!0,values:t.raw,columns:n,rows:r,range:[0,.85],panel:[0,0,.49,1]},{layer:`raster`,values:t.corrected,columns:n,rows:r,range:[0,.85],panel:[.51,0,1,1]}]}});export{z as default};