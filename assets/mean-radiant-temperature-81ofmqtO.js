import{d as e,g as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{D as i,N as a,O as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./prepared-recipe-BXtVhXfU.js";import{t as f}from"./recipe-builder-1vyvzFhJ.js";import{b as p,c as m,l as h,v as g}from"./raster-band-utils-CSuUYOxG.js";import{n as _,t as v}from"./gpu-solar-irradiance-DAp2eLUD.js";import{r as y,t as b}from"./gpu-solar-shadow-mask-CIjEDTKV.js";import{n as x,t as ee}from"./gpu-terrain-cast-shadow-BFqqstTp.js";import{n as S,t as C}from"./gpu-terrain-horizon-sd2Nz2JD.js";import{r as w}from"./terrain-binding-preflight-BtK0W7sy.js";import{a as T,n as E}from"./raster-grid-metadata-DO6MhI3g.js";import{t as D}from"./gpu-raster-DyQ7IG51.js";import{i as O}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as k,t as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as j,p as M}from"./wgsl-common-BKrfDSni.js";import{r as N}from"./analysis-validation-error-CvcPbFHS.js";import{t as P}from"./raster-band-CkYV6eRc.js";import{t as F}from"./gpu-raster-grid-Czdi1kaA.js";import{n as I}from"./define-run-CmSjKmXo.js";import{i as L}from"./pointer-overlay-BrluZLp7.js";import{et as R}from"./entry-preview-BpX85BBF.js";import{s as z}from"./terrain-CcCFv0Z5.js";var B=1e3,V=1e4,H=4294967295,U=`mean-radiant-temperature`,W=[[`azimuthDegrees`,0,360],[`altitudeDegrees`,-90,90],[`directNormalIrradiance`,0,V],[`diffuseHorizontalIrradiance`,0,V],[`skyTemperatureKelvin`,0,B],[`groundTemperatureKelvin`,0,B],[`wallTemperatureKelvin`,0,B],[`skyEmissivity`,0,1,1],[`groundEmissivity`,0,1,.95],[`wallEmissivity`,0,1,.95],[`groundAlbedo`,0,1,.15],[`wallAlbedo`,0,1,.15]];function G(e,t=new Float32Array(12)){h(U,t,12);let n=W.map(([t,n,r,i])=>{let a=e[t]??i??NaN;return N(U,Number.isFinite(a)&&a>=n&&a<=r,`${t} must be finite and in [${n}, ${r}]; received ${a}`),a});return t.set(n),t}var K=`
${j}
${M}

const PI: f32 = 3.141592653589793;
const DEGREES_TO_RADIANS: f32 = PI / 180.0;
const STEFAN_BOLTZMANN: f32 = 5.670374419e-8;
const HUMAN_EMISSIVITY: f32 = 0.97;
const HUMAN_SHORTWAVE_ABSORPTION: f32 = 0.70;
const VERTICAL_WEIGHT: f32 = 0.06;
const CARDINAL_WEIGHT: f32 = 0.22;

fn thermalEmission(temperature: f32, emissivity: f32) -> f32 {
  let temperatureSquared = temperature * temperature;
  return emissivity * STEFAN_BOLTZMANN * temperatureSquared * temperatureSquared;
}

fn isInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

// The upper quarter-sphere contribution of the sky to a side plane, normalized to the
// plane's full incident hemisphere. Integrate cos²(elevation) above a uniform horizon.
// The horizontal projected sky fraction for that equivalent horizon is cos²(horizon).
fn getSideSkyFraction(horizontalSkyFraction: f32) -> f32 {
  let sineHorizon = sqrt(1.0 - horizontalSkyFraction);
  let cosineHorizon = sqrt(horizontalSkyFraction);
  let horizon = asin(sineHorizon);
  return clamp(0.5 - (horizon + sineHorizon * cosineHorizon) / PI, 0.0, 0.5);
}

fn storeTemperature(index: u32, temperature: f32, validity: u32) {
  temperatureValues[temperatureValuesOffset + index] = temperature;
  validityValues[validityValuesOffset + index] = validity;
}
`,q=`
  let firstPanelWord = directionalValuesOffset +
    index * 24u;
  let downwardTemperatureKelvin =
    directionalValues[firstPanelWord + 20u];
  if (!isInRange(downwardTemperatureKelvin, 0.0, ${B}.0)) {
    storeTemperature(index, invalidTemperature, 0u);
    return;
  }
  let skyLongwave = thermalEmission(skyTemperatureKelvin, skyEmissivity);
  let groundLongwave = thermalEmission(downwardTemperatureKelvin, groundEmissivity);
  // All of the down panel and half of each cardinal panel see the lower hemisphere.
  let lowerHemisphereWeight = VERTICAL_WEIGHT + 2.0 * CARDINAL_WEIGHT;
  var weightedLongwave = lowerHemisphereWeight * groundLongwave;
  var upwardSkyFraction = 0.0;
  var upwardObstructionReflectance = 0.0;
  var weightedCardinalSkyFraction = 0.0;
  var weightedObstructionReflectance = 0.0;
  for (var panel = 0u; panel < 5u; panel += 1u) {
    let panelWord = firstPanelWord + panel * 4u;
    let terrainFraction = directionalValues[panelWord];
    let buildingFraction = directionalValues[panelWord + 1u];
    let terrainTemperatureKelvin = directionalValues[panelWord + 2u];
    let buildingTemperatureKelvin = directionalValues[panelWord + 3u];
    let isUpward = panel == 0u;
    let upperHemisphereFraction = select(0.5, 1.0, isUpward);
    if (!isInRange(terrainFraction, 0.0, upperHemisphereFraction) ||
        !isInRange(buildingFraction, 0.0, upperHemisphereFraction) ||
        (terrainFraction > 0.0 && !isInRange(terrainTemperatureKelvin, 0.0, ${B}.0)) ||
        (buildingFraction > 0.0 && !isInRange(buildingTemperatureKelvin, 0.0, ${B}.0))) {
      storeTemperature(index, invalidTemperature, 0u);
      return;
    }
    // Adding the fractions can round an overfill down to the panel limit. If the larger
    // fraction is at least half the limit, subtracting it from the limit is exact.
    // Otherwise both fractions fit in the panel.
    let largerObstructionFraction = max(terrainFraction, buildingFraction);
    let smallerObstructionFraction = min(terrainFraction, buildingFraction);
    let remainingPanelFraction = upperHemisphereFraction - largerObstructionFraction;
    if (smallerObstructionFraction > remainingPanelFraction) {
      storeTemperature(index, invalidTemperature, 0u);
      return;
    }
    let panelSkyFraction = remainingPanelFraction - smallerObstructionFraction;
    let panelWeight = select(CARDINAL_WEIGHT, VERTICAL_WEIGHT, isUpward);
    var panelLongwave = panelSkyFraction * skyLongwave;
    if (terrainFraction > 0.0) {
      panelLongwave += terrainFraction * thermalEmission(terrainTemperatureKelvin, groundEmissivity);
    }
    if (buildingFraction > 0.0) {
      // Use open-sky irradiance for wall reflection on the upward and cardinal panels.
      let buildingLongwave = thermalEmission(buildingTemperatureKelvin, wallEmissivity) +
        (1.0 - wallEmissivity) * skyLongwave;
      panelLongwave += buildingFraction * buildingLongwave;
    }
    weightedLongwave += panelWeight * panelLongwave;

    let obstructionReflectance = terrainFraction * groundAlbedo + buildingFraction * wallAlbedo;
    weightedObstructionReflectance += panelWeight * obstructionReflectance;
    if (isUpward) {
      upwardSkyFraction = panelSkyFraction;
      upwardObstructionReflectance = obstructionReflectance;
    } else {
      weightedCardinalSkyFraction += CARDINAL_WEIGHT * panelSkyFraction;
    }
  }`,J=`
    let obstructionIllumination =
      0.5 * diffuseHorizontalIrradiance + directNormalIrradiance * horizontalSun / PI;
    let shortwaveFromAbove =
      horizontalShortwave + upwardObstructionReflectance * obstructionIllumination;
    let shortwaveFromBelow = groundAlbedo * shortwaveFromAbove;
    // Horizontal sky diffuse is already included in horizontalShortwave.
    weightedShortwave += VERTICAL_WEIGHT * horizontalShortwave +
      weightedCardinalSkyFraction * diffuseHorizontalIrradiance +
      weightedObstructionReflectance * obstructionIllumination +
      lowerHemisphereWeight * shortwaveFromBelow;`;function Y(e,t,n,r,i=!1){let a=W.flatMap(([e,t,n],a)=>(i?e===`groundTemperatureKelvin`||e===`wallTemperatureKelvin`:r&&e.startsWith(`wall`))?[]:[{name:e,minimum:t,maximum:n,lane:a}]),o=a.map(({name:e,lane:t})=>`let ${e} = settings[settingsOffset + ${t}u];`).join(`
  `),s=a.map(({name:e,minimum:t,maximum:n})=>`!isInRange(${e}, ${t}.0, ${n}.0)`).join(` ||
      `),c=i?q:`
  let sideSkyFraction = getSideSkyFraction(skyFraction);
  let sideObstructionFraction = 0.5 - sideSkyFraction;
  let skyLongwave = thermalEmission(skyTemperatureKelvin, skyEmissivity);
  let groundLongwave = thermalEmission(groundTemperatureKelvin, groundEmissivity);
  let obstructionLongwave = ${r?`groundLongwave`:`thermalEmission(wallTemperatureKelvin, wallEmissivity) + (1.0 - wallEmissivity) * skyLongwave`};
  let longwaveFromAbove = mix(obstructionLongwave, skyLongwave, skyFraction);
  let longwaveFromSide = sideSkyFraction * skyLongwave +
    sideObstructionFraction * obstructionLongwave + 0.5 * groundLongwave;
  let weightedLongwave = VERTICAL_WEIGHT * (longwaveFromAbove + groundLongwave) +
    4.0 * CARDINAL_WEIGHT * longwaveFromSide;`,l=i?J:`
    // Isotropic diffuse and azimuth-mean direct illumination of an equivalent vertical surface.
    let obstructionShortwave = ${r?`groundAlbedo`:`wallAlbedo`} *
      (0.5 * diffuseHorizontalIrradiance + directNormalIrradiance * horizontalSun / PI);
    let shortwaveFromAbove = horizontalShortwave + (1.0 - skyFraction) * obstructionShortwave;
    // Eq. (4): ground reflects total downwelling shortwave, including the obstruction reflection.
    let shortwaveFromBelow = groundAlbedo * shortwaveFromAbove;
    let diffuseFromSide = sideSkyFraction * diffuseHorizontalIrradiance +
      sideObstructionFraction * obstructionShortwave + 0.5 * shortwaveFromBelow;
    weightedShortwave += VERTICAL_WEIGHT * (shortwaveFromAbove + shortwaveFromBelow) +
      4.0 * CARDINAL_WEIGHT * diffuseFromSide;`,u=i?`upwardSkyFraction`:`skyFraction`;return`
  let invalidTemperature = getQuietNaN(index);
  let building = buildingValues[buildingValuesOffset + index];
  if (building != 0u${n===void 0?``:` || building == ${n}u`}${t?` || buildingValidity[buildingValidityOffset + index] == 0u`:``}) {
    storeTemperature(index, invalidTemperature, 0u);
    return;
  }

  let skyFraction = skyFractions[skyFractionsOffset + index];
  let visibility = sunFractions[sunFractionsOffset + index];
  ${o}
  if (!isInRange(skyFraction, 0.0, 1.0) || !isInRange(visibility, 0.0, 1.0) ||
      ${s}) {
    storeTemperature(index, invalidTemperature, 0u);
    return;
  }
${c}

  let altitude = altitudeDegrees * DEGREES_TO_RADIANS;
  let azimuth = azimuthDegrees * DEGREES_TO_RADIANS;
  let horizontalSun = select(max(cos(altitude), 0.0), 0.0, abs(altitudeDegrees) == 90.0);
  // The four cardinal planes have equal body weights. Sum the positive beam projections
  // as |east| + |north|. Visibility includes a partially risen disk.
  let cardinalBeam = directNormalIrradiance * visibility * horizontalSun *
    (abs(sin(azimuth)) + abs(cos(azimuth)));
  var weightedShortwave = CARDINAL_WEIGHT * cardinalBeam;
  if (altitudeDegrees > 0.0) {
    let horizontalShortwave = ${e?`horizontalValues[horizontalValuesOffset + index]`:`directNormalIrradiance * visibility * max(sin(altitude), 0.0) + diffuseHorizontalIrradiance * ${u}`};
    if (!isInRange(horizontalShortwave, 0.0, ${2*V}.0)) {
      storeTemperature(index, invalidTemperature, 0u);
      return;
    }${l}
  }

  // Lindberg, Holmer and Thorsson (2008), Eqs. (1)–(2), DOI 10.1007/s00484-008-0162-7.
  let absorbed = HUMAN_SHORTWAVE_ABSORPTION * weightedShortwave + HUMAN_EMISSIVITY * weightedLongwave;
  let temperature = sqrt(sqrt(absorbed / (HUMAN_EMISSIVITY * STEFAN_BOLTZMANN))) - 273.15;
  storeTemperature(index, temperature, 1u);
`}var te=class{id;output;props;cellCount;terrainOnly;constructor(e){let i=n(e,[`id`,`grid`,`buildingMask`,`obstructionModel`,`irradianceSkyViewFactor`,`directionalSurfaces`,`sunVisibility`,`horizontalIrradiance`,`parameters`,`output`]),u=i.id??`mean-radiant-temperature`;this.id=u;let d=E(i.grid);this.cellCount=T(u,d);let f=i.obstructionModel??`urban`;N(u,f===`urban`||f===`terrain-only`,`obstructionModel must be urban or terrain-only`),this.terrainOnly=f===`terrain-only`;let{directionalSurfaces:p}=i;if(p!==void 0){N(u,!this.terrainOnly,`directionalSurfaces requires obstructionModel to be 'urban' or omitted`),c(p,[`float32x4`],`${u} directionalSurfaces`);let e=this.cellCount*6;o(u,`directionalSurfaces binding word count`,t(p)+e*4,H),a(u,`directionalSurfaces`,p,e)}let m=n(i.buildingMask,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),h=n(m.storage,[`kind`,`values`]),_=Object.freeze({...m,storage:h});N(u,m.format===`uint32`&&h.kind===`buffer`,`buildingMask must be a packed uint32 buffer band`),N(u,(m.scale??1)===1&&(m.offset??0)===0,`buildingMask scale and offset must be 1 and 0`),m.noDataValue!==void 0&&s(u,`buildingMask.noDataValue`,m.noDataValue,0,4294967295);let v=n(i.output,[`temperature`,`validity`,`status`]),y=r(u,v.status,[`approximation`]);this.output=Object.freeze({...v,status:y}),this.props=Object.freeze({...i,grid:d,buildingMask:_,output:this.output});for(let[e,t,n]of[[`buildingMask.storage.values`,h.values,`uint32`],[`irradianceSkyViewFactor`,i.irradianceSkyViewFactor,`float32`],[`sunVisibility`,i.sunVisibility,`float32`],[`output.temperature`,this.output.temperature,`float32`],[`output.validity`,this.output.validity,`uint32`],...m.validity?[[`buildingMask.validity`,m.validity,`uint32`]]:[],...i.horizontalIrradiance?[[`horizontalIrradiance`,i.horizontalIrradiance,`float32`]]:[]])c(t,[n],`${u} ${e}`),a(u,e,t,this.cellCount);new D({id:`${u} grid/buildingMask`,metadata:d,bands:[_]}),g(u,i.parameters,12),c(y.approximation,[`uint32`],`${u} output.status.approximation`),a(u,`output.status.approximation`,y.approximation,1);let b={"output.temperature":this.output.temperature,"output.validity":this.output.validity,"output.status.approximation":y.approximation};l(u,b,{"buildingMask.storage.values":h.values,"buildingMask.validity":m.validity,irradianceSkyViewFactor:i.irradianceSkyViewFactor,directionalSurfaces:p,sunVisibility:i.sunVisibility,horizontalIrradiance:i.horizontalIrradiance,parameters:i.parameters}),O(u,b,{separateDispatches:!0}),O(u,{"output.temperature":this.output.temperature,"output.validity":this.output.validity},{strictAlignedBindings:!0})}getCommandNodes(e){let{id:t,props:n,output:r}=this,{buildingMask:a,irradianceSkyViewFactor:s,sunVisibility:c,horizontalIrradiance:l,directionalSurfaces:u,parameters:d}=n,f=[{name:`buildingValues`,view:a.storage.values,type:`u32`,access:`read`},{name:`skyFractions`,view:s,type:`f32`,access:`read`},{name:`sunFractions`,view:c,type:`f32`,access:`read`},{name:`settings`,view:d,type:`f32`,access:`read`},{name:`temperatureValues`,view:r.temperature,type:`f32`,access:`read_write`},{name:`validityValues`,view:r.validity,type:`u32`,access:`read_write`}];return a.validity&&f.push({name:`buildingValidity`,view:a.validity,type:`u32`,access:`read`}),l&&f.push({name:`horizontalValues`,view:l,type:`f32`,access:`read`}),u&&(f.push({name:`directionalValues`,view:u,type:`f32`,access:`read`}),o(t,`directionalSurfaces dispatch storage binding count`,f.length,e.device.limits.maxStorageBuffersPerShaderStage)),i(t,e,[...f.map(e=>e.view),r.status.approximation]),w(e,t,n),[k(e,{id:`${t}-temperature`,operation:`GPUMeanRadiantTemperature`,bindings:f,invocationCount:this.cellCount,declarations:K,body:Y(!!l,!!a.validity,a.noDataValue,this.terrainOnly,!!u)}),A(e,{id:`${t}-approximation`,operation:`GPUMeanRadiantTemperature`,view:r.status.approximation,type:`u32`,value:`1u`})]}},X=`${U}-recipe`;function ne(e,t,n={}){let r=G(e),[i,a,o,s]=r,{zFactor:c,curvatureCoefficient:l,maximumDistance:d}=n,f={zFactor:c,curvatureCoefficient:l,maximumDistance:d};for(let[e,t]of Object.entries(f))t!==void 0&&u(X,e,t);let p=n.angularRadiusDegrees??.2666;N(X,Number.isFinite(p)&&p>=0&&p<=90,`angularRadiusDegrees must be finite and in [0, 90]`);let m=Math.fround(p),h=n.solarSource??`solar-irradiance`;Z(X,h);let g=S(f,t),v={azimuthDegrees:i,altitudeDegrees:a,angularRadiusDegrees:m};switch(h){case`solar-irradiance`:return{parameters:r,horizonParameters:g,solar:{source:h,parameters:_({sampleCount:1,diffuseIrradiance:s,angularRadiusDegrees:m}),sunTable:new Float32Array([i,a,1,o])}};case`solar-shadow-mask`:return{parameters:r,horizonParameters:g,solar:{source:h,parameters:y(v)}};case`terrain-cast-shadow`:return{parameters:r,horizonParameters:g,solar:{source:h,parameters:x({...f,...v},t)}}}}function Z(e,t){N(e,t===`solar-irradiance`||t===`solar-shadow-mask`||t===`terrain-cast-shadow`,`solar source must be solar-irradiance, solar-shadow-mask or terrain-cast-shadow`)}function re(e,t){return d(e,t,ie)}function ie(t,r){let i=n(r,[`id`,`grid`,`buildingMask`,`obstructionModel`,`directionalSurfaces`,`elevation`,`parameters`,`horizonParameters`,`solar`,`output`,`maximumRadius`,`directionCount`,`cellSizeMode`]),a=i.id??X,c=E(i.grid),u=m(i.elevation),d=T(a,c);p(`${a} elevation`,u,c);let[h,g,,_,y]=c.affine;N(a,h>0&&y!==0&&g===0&&_===0,`grid.affine must have eastward columns and northward or southward axis-aligned rows`);let x=i.directionCount??16;s(a,`directionCount`,x,4,64);let{solar:S,maximumRadius:D,cellSizeMode:O,horizonParameters:k}=i,{source:A}=S;Z(a,A);let j=d*x;o(a,`horizon element count`,j,4294967295),w(t,a,{},{"horizon scratch":4*j,"per-cell irradiance and visibility scratch (per view)":4*d});let M=new f(t),P=A===`terrain-cast-shadow`?void 0:e(t,`${a}-horizon-angles`,`float32`,j),F=e(t,`${a}-sky-view`,`float32`,d),I=e(t,`${a}-sun-visibility`,`float32`,d),L=A===`solar-irradiance`?e(t,`${a}-horizontal-irradiance`,`float32`,d):void 0,R=new te({id:`${a}-exchange`,grid:c,parameters:i.parameters,buildingMask:i.buildingMask,obstructionModel:i.obstructionModel,directionalSurfaces:i.directionalSurfaces,output:i.output,irradianceSkyViewFactor:F,sunVisibility:I,horizontalIrradiance:i.directionalSurfaces===void 0?L:void 0}),z=R.output;return l(a,{"output.temperature":z.temperature,"output.validity":z.validity,"output.status.approximation":z.status.approximation},{"elevation.storage.values":u.storage.kind===`buffer`?u.storage.values:void 0,"elevation.validity":u.validity,horizonParameters:k,"solar.parameters":S.parameters,"solar.sunTable":S.source===`solar-irradiance`?S.sunTable:void 0}),M.add(new C({id:`${a}-horizon`,grid:c,elevation:u,parameters:k,directionCount:x,maximumRadius:D,cellSizeMode:O,parameterLayout:`standard`,output:P?{horizon:P,irradianceSkyViewFactor:F}:{irradianceSkyViewFactor:F}})),S.source===`solar-irradiance`&&P&&L?M.add(new v({id:`${a}-solar`,grid:c,directionCount:x,horizon:P,sunTable:S.sunTable,sampleCapacity:1,parameters:S.parameters,skyViewFactor:F,output:{insolation:L,sunHours:I}})):S.source===`solar-shadow-mask`&&P?M.add(new b({id:`${a}-solar`,grid:c,directionCount:x,horizon:P,parameters:S.parameters,output:{sunVisibility:I}})):M.add(new ee({id:`${a}-solar`,grid:c,elevation:u,maximumRadius:D,cellSizeMode:O,parameterLayout:`standard`,parameters:S.parameters,output:{sunVisibility:I}})),M.add(R),{contributors:M.contributors,outputs:z,intermediates:{irradianceSkyViewFactor:F,sunVisibility:I,horizontalIrradiance:L},status:{stages:[{stage:`terrain-horizon`,status:{}},{stage:A,status:{}},{stage:`mean-radiant-temperature`,status:z.status}]}}}var Q=72,ae=48,$=3456,oe=[[9,7,26,17,18],[34,5,48,16,14],[55,8,65,26,27],[13,26,29,41,25],[37,29,51,42,19]],se=I({parameters:R,caption:`Mean radiant temperature (°C) at street level in a synthetic neighborhood.`,createInputs(){let e=new Float32Array($),t=new Uint32Array($);for(let[n,r,i,a,o]of oe)for(let s=r;s<a;s++)e.fill(o,s*Q+n,s*Q+i),t.fill(1,s*Q+n,s*Q+i);return{columns:Q,rows:ae,heights:e,buildings:t}},build(e,t,n){let r=F({width:t.columns,height:t.rows,cellSize:2,rowDirection:`south`}),i=e=>{let t=ne({azimuthDegrees:e.azimuthDegrees,altitudeDegrees:e.altitudeDegrees,wallTemperatureKelvin:e.wallTemperatureKelvin,directNormalIrradiance:750,diffuseHorizontalIrradiance:100,skyTemperatureKelvin:275,groundTemperatureKelvin:310},r);if(t.solar.source!==`solar-irradiance`)throw Error(`Expected solar irradiance`);return{...t,solar:t.solar}},a=i(n),o=e.upload(`surface-height`,`float32`,t.heights),s=e.upload(`building-mask`,`uint32`,t.buildings),c=e.upload(`weather`,`float32`,a.parameters),l=e.upload(`horizon-parameters`,`float32`,a.horizonParameters),u=e.upload(`solar-parameters`,`float32`,a.solar.parameters),d=e.upload(`sun-table`,`float32`,a.solar.sunTable),f=e.allocate(`temperature`,`float32`,$),p=e.allocate(`validity`,`uint32`,$),m=e.allocate(`approximation`,`uint32`,1);return re(e.graph,{grid:r,elevation:P(o.view,r),buildingMask:{id:`buildings`,format:`uint32`,storage:{kind:`buffer`,values:s.view}},maximumRadius:36,parameters:c.view,horizonParameters:l.view,solar:{source:`solar-irradiance`,parameters:u.view,sunTable:d.view},output:{temperature:f.view,validity:p.view,status:{approximation:m.view}}}),{outputs:{heights:o,temperature:f},update(e){let t=i(e);c.write(t.parameters),l.write(t.horizonParameters),u.write(t.solar.parameters),d.write(t.solar.sunTable)}}},interaction:L(R,{hint:`aim the sun`,angle:`azimuthDegrees`,distance:{parameter:`altitudeDegrees`,invert:!0},readout:e=>`Sun ${e.azimuthDegrees}° · ${e.altitudeDegrees}° up`}),draw:({inputs:e,outputs:t})=>[z(e,t.heights,{context:!0,range:[0,27]}),z(e,t.temperature,{range:[20,65]})]});export{se as default};