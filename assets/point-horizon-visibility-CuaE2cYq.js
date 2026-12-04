import{i as e}from"./point-horizon-parameters-CzMHhDyf.js";import{n as t,r as n}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,j as a,v as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s}from"./gpu-terrain-viewshed-Du1TuDba.js";import{d as c,f as l,r as u,v as d}from"./raster-band-utils-CSuUYOxG.js";import{a as f,c as p,i as m,o as h,r as g,s as _}from"./gpu-point-horizon-profile-DL5BYUuM.js";import{n as v}from"./define-run-CmSjKmXo.js";import{r as y}from"./text-fVlFSh6m.js";import{n as b,r as x}from"./pointer-BJVBv5de.js";import{a as S,c as C,d as w,g as T,h as E,l as D,t as O}from"./terrain-CcCFv0Z5.js";import{J as k}from"./entry-preview-BpX85BBF.js";var A=class{id;props;model;targetsPerDispatch;estimatedCommandNodeCount;constructor(e){this.id=e.id??`point-horizon-visibility`,this.props=e;let{id:t}=this,{output:n}=e;if(this.model=h(t,e.grid,e,{}),p(t,e,e.elevation,this.model.heightReference),d(t,e.parameters,12),_(t,`observers`,e.observers,`float32x4`),_(t,`targets`,e.targets,`float32x4`),e.observers.length<1)throw Error(`${t} requires at least one observer`);if(a(n.visibility,[`uint32`],`${t} output.visibility`),n.visibility.length!==e.targets.length)throw Error(`${t} output.visibility must contain one value per target`);if(n.details&&(_(t,`output.details`,n.details,`float32x4`),n.details.length!==e.targets.length))throw Error(`${t} output.details must contain one row per target`);let r=e.targetsPerDispatch??65536;if(!Number.isInteger(r)||r<1)throw Error(`${t} targetsPerDispatch must be a positive integer`);this.targetsPerDispatch=r;let i=Math.min(r,Math.max(e.targets.length,1)),s=Math.max(Math.ceil(e.targets.length/i),1),c=this.model.layout&&!this.model.sharedPyramid?this.model.layout:null;this.estimatedCommandNodeCount=s+3+(c?c.levels.length+2:0),o(t,this.estimatedCommandNodeCount),l(t,[n.visibility,n.details],[...u(e.elevation),e.parameters,e.observers,e.targets])}getCommandNodes(e){n(e,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height,"pyramid fused parameters":t(this.props.pyramid?void 0:this.model.layout),pyramid:this.model.layout&&!this.props.pyramid?8*this.model.layout.length:0,"chunk table":256*Math.max(1,Math.ceil(this.props.targets.length/this.targetsPerDispatch))});let{id:a,props:o,model:l}=this,{output:u}=o;c(a,e,o.elevation,[]),i(a,e,[o.pyramid?.combined,o.parameters,o.observers,o.targets,u.visibility,u.details]);let d=m(e,a,l,o.elevation),p=[...d.nodes],h=[...d.bindings,{name:`settings`,view:o.parameters,type:`f32`,access:`read`},{name:`observers`,view:o.observers,type:`f32`,access:`read`},{name:`targets`,view:o.targets,type:`f32`,access:`read`},{name:`visibilityOutput`,view:u.visibility,type:`u32`,access:`read_write`}];if(u.details&&h.push({name:`detailsOutput`,view:u.details,type:`f32`,access:`read_write`}),h.length>7)throw Error(`${a} needs more than 8 storage bindings`);let _=l.projection===`web-mercator`,v=_?`let worldPixelSize = settings[settingsOffset + 1u];
  let halfLambda = PI * deltaColumn / worldPixelSize;
  let halfM = -PI * deltaRow / worldPixelSize;
  let m2 = eye.m + 2.0 * halfM;
  let meanM = eye.m + halfM;
  let cosP2 = 1.0 / coshS(m2);
  let sinHalfLambda = sinAny(halfLambda);
  let cosHalfLambda = cosAny(halfLambda);
  let sinhHalfM = sinhS(halfM);
  let haversine = eye.cosP * cosP2 * (sinhHalfM * sinhHalfM + sinHalfLambda * sinHalfLambda);
  let sphereDistance = 2.0 * EARTH_RADIUS * asinS(sqrt(min(haversine, 1.0)));
  let sinDeltaPhi = 2.0 * coshS(meanM) * sinhHalfM * eye.cosP * cosP2;
  let north = sinDeltaPhi + eye.sinP * cosP2 * 2.0 * sinHalfLambda * sinHalfLambda;
  let east = 2.0 * sinHalfLambda * cosHalfLambda * cosP2;
  let rho = sqrt(north * north + east * east);
  let sinA = east / max(rho, 1.0e-30);
  let cosA = north / max(rho, 1.0e-30);
  // Ground meters per sphere meter along this ray: the WGS84 metric at the eye, the row scale
  // of the raster-grid contributors (see POINT_HORIZON_GROUND_SCALE_WGSL).
  let groundScale = getRayGroundScale(eye, sinA, cosA);
  let distance = sphereDistance * groundScale;
  // One Web Mercator pixel along the ray at the target's latitude, in ground meters.
  let targetPixelLength = 2.0 * PI * EARTH_RADIUS * cosP2 / worldPixelSize * groundScale;`:`let deltaX = deltaColumn * settings[settingsOffset + 1u];
  let deltaY = deltaRow * settings[settingsOffset + 2u];
  let distance = sqrt(deltaX * deltaX + deltaY * deltaY);
  let sinA = deltaX / max(distance, 1.0e-30);
  let cosA = ${l.rowDirection===`south`?`-`:``}deltaY / max(distance, 1.0e-30);
  // Ground length of one pixel step along the ray (the march's pixels-per-meter is (sinA / cellX, cosA / cellY)).
  let targetPixelLength = 1.0 / length(vec2<f32>(sinA / settings[settingsOffset + 1u], cosA / settings[settingsOffset + 2u]));`,y=f(l,11),{targets:b}=o,x=g(e,{id:a,operation:`GPUPointHorizonVisibility`,itemCount:b.length,maximumChunkSize:this.targetsPerDispatch});p.push(x.writeNode);let S=u.details?`let detailsBase = detailsOutputOffset + (chunkStart[chunkStartOffset] + index) * 4u;
  detailsOutput[detailsBase] = result.details.x;
  detailsOutput[detailsBase + 1u] = result.details.y;
  detailsOutput[detailsBase + 2u] = result.details.z;
  detailsOutput[detailsBase + 3u] = result.details.w;`:``;for(let t=0;t<x.chunkCount;t++)p.push(r(e,{id:`${a}-classify-${t}`,operation:`GPUPointHorizonVisibility`,variant:l.traversal,bindings:[...h,x.getChunkStart(t)],invocationCount:x.chunkSize,workgroupSize:64,declarations:`const TARGET_COUNT: u32 = ${b.length}u;
const OBSERVER_COUNT: u32 = ${o.observers.length}u;
const HIDDEN: u32 = ${s.hidden}u;
const VISIBLE: u32 = ${s.visible}u;
const OUT_OF_RANGE: u32 = ${s.outOfRange}u;
const NO_DATA: u32 = ${s.noData}u;
const MARGINAL: u32 = ${s.marginal}u;
${y}
fn sinAny(x: f32) -> f32 { if (abs(x) > 1.6) { return sin(x); } return sinSeries(x); }
fn cosAny(x: f32) -> f32 { if (abs(x) > 1.6) { return cos(x); } return cosSeries(x); }

struct Classification { code: u32, details: vec4<f32> };

fn classifyTarget(index: u32) -> Classification {
  let notANumber = vec4<f32>(nanValue());
  let base = targetsOffset + (chunkStart[chunkStartOffset] + index) * 4u;
  let targetColumn = targets[base];
  let targetRow = targets[base + 1u];
  let targetHeight = targets[base + 2u];
  let observerValue = targets[base + 3u];
  if (!(observerValue >= 0.0 && observerValue < f32(OBSERVER_COUNT))) {
    return Classification(NO_DATA, notANumber);
  }
  let observerBase = observersOffset + u32(observerValue) * 4u;
  let observerColumn = observers[observerBase];
  let observerRow = observers[observerBase + 1u];
  let eye = makeEye(observerColumn, observerRow, observers[observerBase + 2u]);
  if (!eye.valid || !isInsideGrid(targetColumn, targetRow) || !isFiniteValue(targetHeight)) {
    return Classification(NO_DATA, notANumber);
  }
  let targetSample = sampleRelative(targetColumn, targetRow, eye.hi, eye.lo);
  if (targetSample.y == 0.0) {
    return Classification(NO_DATA, notANumber);
  }
  let relativeHeight = targetSample.x + targetHeight;
  let deltaColumn = targetColumn - observerColumn;
  let deltaRow = targetRow - observerRow;
  ${v}
  let maximumFrame = settings[settingsOffset + 3u];
  let maximumDistance = select(MAXIMUM_DISTANCE, min(maximumFrame, MAXIMUM_DISTANCE), maximumFrame > 0.0);
  if (distance > maximumDistance${_?` || sphereDistance > MAXIMUM_DISTANCE`:``}) {
    return Classification(OUT_OF_RANGE, notANumber);
  }
  if (!(distance > 0.0)) {
    return Classification(VISIBLE, notANumber);
  }
  let curvature = settings[settingsOffset];
  // A negative packed ignore distance is the derived default: one ground pixel at the target.
  let packedIgnoreDistance = settings[settingsOffset + 8u];
  let ignoreDistance = select(packedIgnoreDistance, targetPixelLength, packedIgnoreDistance < 0.0);
  let stop = distance - max(ignoreDistance, settings[settingsOffset + 9u] * distance);
  let ray = marchRay(eye, sinA, cosA, stop, stop > 0.0);
  let targetTangent = relativeHeight / distance - opaque(distance * curvature);
  let targetAngle = atanAccurate(targetTangent) * DEGREES;
  let occluderAngle = select(-90.0, atanAccurate(ray.tQ) * DEGREES, ray.tQ > -3.0e38);
  let skylineAngle = select(-90.0, atanAccurate(ray.t) * DEGREES, ray.has);
  let tolerance = settings[settingsOffset + 5u] + (settings[settingsOffset + 6u] / distance) * DEGREES;
  var code = VISIBLE;
  if (targetAngle < occluderAngle - tolerance) {
    code = HIDDEN;
  } else if (targetAngle - occluderAngle < tolerance) {
    // Not hidden, so the target is at or above the lower edge of the band: the band is
    // [occluder - tolerance, occluder + tolerance), with no gap at its lower edge.
    code = MARGINAL;
  }
  let onSkyline = code != HIDDEN && targetAngle >= skylineAngle - settings[settingsOffset + 7u];
  return Classification(code, vec4<f32>(targetAngle, occluderAngle, skylineAngle, select(0.0, 1.0, onSkyline)));
}`,body:`if (chunkStart[chunkStartOffset] + index >= TARGET_COUNT) { return; }
  let result = classifyTarget(index);
  visibilityOutput[visibilityOutputOffset + chunkStart[chunkStartOffset] + index] = result.code;
  ${S}`}));return p}},j=14,M=12e3,N=v({parameters:k,caption:`See which summits and elevated landmarks are visible from a point in the inner Grand Canyon.`,createInputs:async e=>{let t=await S(e,64,`local`),n=C(t,j,7).map(e=>[e%t.columns,Math.floor(e/t.columns)]);return{...t,peaks:n}},build(t,n){let{grid:r,band:i}=E(t,n),a=n.peaks.length,o=t.allocate(`observers`,`float32x4`,1),s=t.allocate(`targets`,`float32x4`,a),c=t.allocate(`parameters`,`float32`,12),l=t.allocate(`visibility`,`uint32`,a),u=t.allocate(`details`,`float32x4`,a),d=t.upload(`peak-positions`,`float32x2`,Float32Array.from(n.peaks.flatMap(([e,t])=>w(n,n.world,e,t)))),f=t.allocate(`observer-dot`,`float32x2`,1);return t.graph.add(new A({grid:r,elevation:i,observers:o.view,targets:s.view,cellSize:n.cellSize,maximumDistance:M,parameters:c.view,output:{visibility:l.view,details:u.view}})),{outputs:{terrainContext:T(t,n.detail),visibility:l,peakPositions:d,observerDot:f},update:t=>{let[i,a]=D(n,t.observerColumn,t.observerRow),l=w(n,n.world,i,a);o.write(Float32Array.of(i,a,t.observerHeight,0)),s.write(Float32Array.from(n.peaks.flatMap(([e,n])=>[e,n,t.targetHeight,0]))),f.write(Float32Array.from(l)),c.write(e({maximumDistance:M},r))}}},interaction:{kind:`place`,hint:`move the observer`,rest:b(k),resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=x(t,i,e),s=a(n.visibility),c=[{shape:`crosshair`,at:o.position}],l=0;return t.peaks.forEach(([e,n],r)=>{s&&s[r]===1&&(l++,c.push({shape:`line`,from:o.position,to:w(t,i,e,n)}))}),{values:{observerColumn:o.observerColumn,observerRow:o.observerRow},glyphs:c,readout:s?`observer [${o.column}, ${o.row}] · ${l} of ${t.peaks.length} summits visible`:`observer [${o.column}, ${o.row}] · ${r.observerHeight} m up`}}},draw:({outputs:e})=>[e.terrainContext,{layer:`dots`,positions:e.peakPositions,values:e.visibility,ramp:`categorical`,categories:O,radius:13},{layer:`dots`,positions:e.observerDot,radius:7,color:[1,1,1,1]},{layer:`text`,...y({corner:`bottom-left`,entries:[{label:`visible`,swatch:[.2,.85,.4]},{label:`hidden by terrain`,swatch:[.27,.1,.4]}]})}]});export{N as default};