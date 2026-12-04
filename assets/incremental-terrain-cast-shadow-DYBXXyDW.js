import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-dirty-region-invalidation-Bi3SoEk5.js";import{n}from"./gpu-terrain-cast-shadow-BFqqstTp.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as s,i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,N as u,O as d,P as f,_ as p,j as m,o as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as v,d as y,m as b,s as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as C}from"./reaction-diffusion-grid-B32UFWv_.js";import{c as w}from"./terrain-noise-parameters-CJSgKByC.js";import{a as T}from"./terrain-geomorphometry-utils-BhOWldiC.js";import{a as E,i as D,o as O}from"./gpu-terrain-horizon-sd2Nz2JD.js";import{n as k}from"./terrain-illumination-utils-l4UnRWaP.js";import{t as A}from"./gpu-raster-grid-Czdi1kaA.js";import{n as j}from"./define-run-CmSjKmXo.js";import{M,N}from"./pointer-overlay-BrluZLp7.js";import{rt as P}from"./entry-preview-BpX85BBF.js";var F=`GPUIncrementalTerrainCastShadow`,I={xMajor:5,slopeFixed:6,travelSign:7,maximumMajorSteps:8,groundStep:9,referenceCurvature:10},L=I.referenceCurvature+1,R=`const SLOPE_SCALE: i32 = ${O};`,z=`
override SHADOW_WIDTH: u32;
override SHADOW_HEIGHT: u32;
override MAXIMUM_RADIUS: u32;
override ROWS_ADVANCE_NORTH: u32;
override GRID_CELL_WIDTH: f32;
override GRID_CELL_HEIGHT: f32;

fn isShadowPacketLineConsistent(xMajor: bool, packedSlope: f32, packedTravel: f32,
                                pixelStep: f32, groundDirection: vec2<f32>) -> bool {
  let major = select(groundDirection.y, groundDirection.x, xMajor);
  let minor = select(groundDirection.x, groundDirection.y, xMajor);
  if (major == 0.0 || sign(major) != packedTravel) { return false; }
  let slope = packedSlope / f32(SLOPE_SCALE);
  // Ground direction was rounded to float32 after the packer chose the fixed-point slope.
  let matchingSlope = abs(minor / major - slope) <= 1.0 / f32(SLOPE_SCALE);
  let expectedStep = length(vec2<f32>(1.0, slope));
  // CPU hypot and GPU length can round differently. Cardinal steps are exact.
  let matchingStep = select(abs(pixelStep - expectedStep) <= 0.000001,
    pixelStep == 1.0, packedSlope == 0.0);
  return matchingSlope && matchingStep;
}

fn writeShadowDirtyBounds(bounds: vec4<u32>, firstStage: u32) {
  rayPlan[rayPlanOffset] = bounds.x;
  rayPlan[rayPlanOffset + 1u] = bounds.y;
  rayPlan[rayPlanOffset + 2u] = bounds.z;
  rayPlan[rayPlanOffset + 3u] = bounds.w;
  rayPlan[rayPlanOffset + 4u] = firstStage;
}

fn getShadowMajorStepLimit(majorExtent: u32, pixelStep: f32, groundStep: f32,
                           maximumDistance: f32) -> u32 {
  // The two distance predicates are monotone and include equality. The first step outside the
  // initial bracket is either outside the raster or larger than the pixel-radius cap.
  var included = 0u;
  var excluded = min(majorExtent - 1u, MAXIMUM_RADIUS) + 1u;
  // contract-allow: single-invocation At most nine bisections for a 256-pixel radius.
  for (var bisection = 0u; bisection < ${Math.ceil(Math.log2(257))}u; bisection++) {
    if (excluded - included <= 1u) { break; }
    let middle = (included + excluded) / 2u;
    let step = f32(middle);
    if (step * pixelStep <= f32(MAXIMUM_RADIUS) &&
        (maximumDistance <= 0.0 || step * groundStep <= maximumDistance)) {
      included = middle;
    } else {
      excluded = middle;
    }
  }
  return included;
}
`;function B(e,t){let{id:n,width:r,height:i,maximumRadius:a,rowDirection:o,cellSize:s,editBounds:c,parameters:l,rayPlan:u}=t;return x(e,{id:`${n}-footprint`,operation:F,variant:`reverse-solar-ray-bounds`,invocationCount:1,bindings:[y(`editBounds`,c),y(`solarParameters`,l),y(`rayPlan`,u,`read_write`)],declarations:`${k}
${E}
${R}
${z}`,constants:{SHADOW_WIDTH:r,SHADOW_HEIGHT:i,MAXIMUM_RADIUS:a,ROWS_ADVANCE_NORTH:Number(o===`north`),GRID_CELL_WIDTH:Math.fround(s[0]),GRID_CELL_HEIGHT:Math.fround(s[1])},body:`
  let minimum = vec2<u32>(editBounds[editBoundsOffset], editBounds[editBoundsOffset + 1u]);
  let maximum = vec2<u32>(editBounds[editBoundsOffset + 2u], editBounds[editBoundsOffset + 3u]);
  let groundCell = vec2<f32>(solarParameters[solarParametersOffset],
    solarParameters[solarParametersOffset + 1u]);
  let zFactor = solarParameters[solarParametersOffset + 2u];
  let curvature = solarParameters[solarParametersOffset + 3u];
  let maximumDistance = solarParameters[solarParametersOffset + 6u];
  let altitude = solarParameters[solarParametersOffset + 8u];
  let angularRadius = solarParameters[solarParametersOffset + 9u];
  let majorAxis = solarParameters[solarParametersOffset + 10u];
  let packedSlope = solarParameters[solarParametersOffset + 11u];
  let packedTravel = solarParameters[solarParametersOffset + 12u];
  var pixelStep = solarParameters[solarParametersOffset + 13u];
  var groundDirection = vec2<f32>(solarParameters[solarParametersOffset + 14u],
    solarParameters[solarParametersOffset + 15u]);

  // First stage 1 is invalid for this one-stage plan. The shared dirty-region producer resets
  // its diagnostics and disarms dispatch, leaving both caches untouched.
  if (any(minimum > maximum) || any(groundCell != vec2<f32>(GRID_CELL_WIDTH, GRID_CELL_HEIGHT)) ||
      any(groundCell <= vec2<f32>(0.0)) ||
      !isFiniteValue(groundCell.x + groundCell.y) || !isFiniteValue(zFactor) ||
      !isFiniteValue(curvature) || !isFiniteValue(maximumDistance) ||
      !isFiniteValue(altitude) || !isFiniteValue(angularRadius) || angularRadius != 0.0 ||
      !isFiniteValue(majorAxis) || (majorAxis != 0.0 && majorAxis != 1.0) ||
      !isFiniteValue(packedSlope) ||
      abs(packedSlope) > f32(SLOPE_SCALE) || packedSlope != floor(packedSlope) ||
      !isFiniteValue(packedTravel) || (packedTravel != -1.0 && packedTravel != 1.0) ||
      !isFiniteValue(pixelStep) || !(pixelStep >= 1.0 && pixelStep <= 2.0) ||
      !isFiniteValue(groundDirection.x) || !isFiniteValue(groundDirection.y) ||
      !isShadowPacketLineConsistent(majorAxis == 1.0, packedSlope, packedTravel, pixelStep, groundDirection)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 1u);
    return;
  }

  // Same pixel-axis mapping as the standard GPUTerrainCastShadow uniform sweep.
  var xMajor = majorAxis == 1.0;
  var slopeFixed = i32(packedSlope);
  var travelSign = i32(packedTravel);
  if (ROWS_ADVANCE_NORTH != 0u) {
    groundDirection.y = -groundDirection.y;
    slopeFixed = -slopeFixed;
    if (!xMajor) { travelSign = -travelSign; }
  }
  if (groundCell.x != groundCell.y) {
    let pixelDirection = groundDirection / groundCell;
    xMajor = abs(pixelDirection.x) >= abs(pixelDirection.y);
    let majorComponent = select(pixelDirection.y, pixelDirection.x, xMajor);
    let minorComponent = select(pixelDirection.x, pixelDirection.y, xMajor);
    if (!isFiniteValue(majorComponent) || !isFiniteValue(minorComponent) || majorComponent == 0.0) {
      writeShadowDirtyBounds(vec4<u32>(0u), 1u);
      return;
    }
    slopeFixed = i32(round((minorComponent / majorComponent) * f32(SLOPE_SCALE)));
    travelSign = select(-1, 1, majorComponent > 0.0);
    pixelStep = length(vec2<f32>(1.0, f32(slopeFixed) / f32(SLOPE_SCALE)));
  }
  let groundStep = getTerrainSweepGroundStep(groundCell, xMajor, slopeFixed);
  if (!(groundStep > 0.0) || !isFiniteValue(groundStep)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 1u);
    return;
  }

  let extent = vec2<u32>(SHADOW_WIDTH, SHADOW_HEIGHT);
  let clippedMinimum = min(minimum, extent);
  let clippedMaximum = min(maximum, extent);
  if (any(clippedMinimum >= clippedMaximum)) {
    writeShadowDirtyBounds(vec4<u32>(0u), 0u);
    return;
  }

  let majorExtent = select(SHADOW_HEIGHT, SHADOW_WIDTH, xMajor);
  var maximumMajorSteps = 0u;
  if (altitude > 0.0) {
    maximumMajorSteps = getShadowMajorStepLimit(majorExtent, pixelStep, groundStep, maximumDistance);
  }
  // For F(major) = floor(slope * major + 1/2), the change over k major steps is monotone
  // and its magnitude is at most ceil(abs(slope) * k), including the digital line phase.
  let majorReach = -travelSign * i32(maximumMajorSteps);
  let minorMagnitude = (abs(slopeFixed) * i32(maximumMajorSteps) + SLOPE_SCALE - 1) / SLOPE_SCALE;
  let minorReach = -travelSign * select(1, -1, slopeFixed < 0) * minorMagnitude;
  let reach = select(vec2<i32>(minorReach, majorReach), vec2<i32>(majorReach, minorReach), xMajor);
  let affectedMinimum = max(vec2<i32>(clippedMinimum) + min(reach, vec2<i32>(0)), vec2<i32>(0));
  let affectedMaximum = min(vec2<i32>(clippedMaximum) + max(reach, vec2<i32>(0)), vec2<i32>(extent));
  writeShadowDirtyBounds(vec4<u32>(vec2<u32>(affectedMinimum), vec2<u32>(affectedMaximum)), 0u);
  rayPlan[rayPlanOffset + ${I.xMajor}u] = select(0u, 1u, xMajor);
  rayPlan[rayPlanOffset + ${I.slopeFixed}u] = bitcast<u32>(slopeFixed);
  rayPlan[rayPlanOffset + ${I.travelSign}u] = bitcast<u32>(travelSign);
  rayPlan[rayPlanOffset + ${I.maximumMajorSteps}u] = maximumMajorSteps;
  rayPlan[rayPlanOffset + ${I.groundStep}u] = bitcast<u32>(groundStep);
  // Round the shared ranking coefficient before the cell shader multiplies it by step².
  // Keeping it in the plan prevents fast math from regrouping the product as a metric distance.
  rayPlan[rayPlanOffset + ${I.referenceCurvature}u] =
    bitcast<u32>(getTerrainSweepReferenceCurvature(curvature, groundStep));`})}function V(e){let{validity:t,noDataValue:n,scale:r=1,offset:i=0}=e,a=t?`if (elevationValidity[elevationValidityOffset + cellIndex] == 0u) { return getQuietNaN(cellIndex); }`:``,o=n!==void 0&&Number.isFinite(n)?`if (rawElevation == ${S(n)}) { return getQuietNaN(cellIndex); }`:``;return`${k}
${E}
${R}
// Standard terrain sweep phase at raster origin. All rays use the same global line family.
fn getShadowLineOffset(slopeFixed: i32, major: i32) -> i32 {
  return (slopeFixed * major + SLOPE_SCALE / 2) >> 16u;
}

fn readShadowElevation(cellIndex: u32) -> f32 {
  ${a}
  let rawElevation = elevationValues[elevationValuesOffset + cellIndex];
  ${o}
  if (!isFiniteValue(rawElevation)) { return getQuietNaN(cellIndex); }
  return rawElevation * ${S(r)} + ${S(i)};
}

fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let centerElevation = readShadowElevation(cellIndex);
  if (!isFiniteValue(centerElevation)) {
    visibilityValues[visibilityValuesOffset + cellIndex] = getQuietNaN(cellIndex);
    validityValues[validityValuesOffset + cellIndex] = 0u;
    return;
  }
  validityValues[validityValuesOffset + cellIndex] = 1u;
  let altitude = solarParameters[solarParametersOffset + 8u];
  if (altitude <= 0.0) {
    visibilityValues[visibilityValuesOffset + cellIndex] = 0.0;
    return;
  }
  let xMajor = rayPlan[rayPlanOffset + ${I.xMajor}u] != 0u;
  let slopeFixed = bitcast<i32>(rayPlan[rayPlanOffset + ${I.slopeFixed}u]);
  let travelSign = bitcast<i32>(rayPlan[rayPlanOffset + ${I.travelSign}u]);
  let maximumMajorSteps = rayPlan[rayPlanOffset + ${I.maximumMajorSteps}u];
  let groundStep = bitcast<f32>(rayPlan[rayPlanOffset + ${I.groundStep}u]);
  let majorExtent = i32(select(RASTER_HEIGHT, RASTER_WIDTH, xMajor));
  let centerMajor = i32(select(row, column, xMajor));
  let centerMinor = i32(select(column, row, xMajor));
  let line = centerMinor - getShadowLineOffset(slopeFixed, centerMajor);
  let zFactor = solarParameters[solarParametersOffset + 2u];
  let curvature = solarParameters[solarParametersOffset + 3u];
  let referenceCurvature = bitcast<f32>(rayPlan[rayPlanOffset + ${I.referenceCurvature}u]);
  var bestSteps = 0.0;
  var bestRise = 0.0;
  var bestElevation = 0.0;
  // contract-allow: single-invocation maximumMajorSteps is capped at 256 by the footprint planner.
  for (var stepIndex = 1u; stepIndex <= 256u; stepIndex++) {
    if (stepIndex > maximumMajorSteps) { break; }
    let rayMajor = centerMajor + travelSign * i32(stepIndex);
    // Check before the fixed-point product, whose signed range assumes an in-raster major.
    if (rayMajor < 0 || rayMajor >= majorExtent) { break; }
    let rayMinor = line + getShadowLineOffset(slopeFixed, rayMajor);
    let rayColumn = select(rayMinor, rayMajor, xMajor);
    let rayRow = select(rayMajor, rayMinor, xMajor);
    if (rayColumn < 0 || rayColumn >= i32(RASTER_WIDTH) ||
        rayRow < 0 || rayRow >= i32(RASTER_HEIGHT)) { break; }
    let rayElevation = readShadowElevation(u32(rayRow) * RASTER_WIDTH + u32(rayColumn));
    if (!isFiniteValue(rayElevation)) { continue; }
    let candidateSteps = f32(stepIndex);
    let candidateRise = getTerrainSweepRankRise(rayElevation, centerElevation, zFactor,
      referenceCurvature, candidateSteps);
    // Visit nearer candidates first and keep their place when tangents tie.
    if (bestSteps == 0.0 ||
        isTerrainSweepTangentGreater(candidateRise, candidateSteps, bestRise, bestSteps)) {
      bestSteps = candidateSteps;
      bestRise = candidateRise;
      bestElevation = rayElevation;
    }
  }
  var horizonAngle = 0.0;
  if (bestSteps > 0.0) {
    horizonAngle = getTerrainSweepHorizonAngle(bestElevation, centerElevation, zFactor,
      curvature, bestSteps * groundStep);
  }
  visibilityValues[visibilityValuesOffset + cellIndex] = select(0.0, 1.0, altitude > horizonAngle);
}`}var H=[`complete`,`invalidCount`,`count`],U=h(4);function W(e,t,n,r,i){m(n,[r],`${e} ${t}`,e),u(e,t,n,i)}var G=class{id;estimatedCommandNodeCount=5;props;boundViews;rowDirection;cellSize;tileCount;constructor(t){let n=i(t,[`id`,`grid`,`elevation`,`editBounds`,`parameters`,`maximumRadius`,`cellSizeMode`,`output`]);this.id=n.id??`incremental-terrain-cast-shadow`;let{id:r}=this,s=n.grid&&i(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(r,Array.isArray(s?.affine),`grid.affine must be six finite values`);let{width:l,height:u}=s;p(r,`grid.width`,l,1,D),p(r,`grid.height`,u,1,D);let{grid:m,cellCount:h,georeference:v}=w(r,s,`uniform`);C(r,m.coordinateReferenceSystem,{coordinateSpace:`planar`,metric:`native`,units:`meters`}),d(r,`grid cell count`,h,U),e(r,m.affine[0]>0&&m.affine[1]===0&&m.affine[3]===0,`grid.affine must be axis-aligned with columns advancing east`),this.rowDirection=T(r,m,void 0),this.cellSize=v.cellSize,e(r,(n.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform`),p(r,`maximumRadius`,n.maximumRadius,1,256),g(r,this.estimatedCommandNodeCount),e(r,!!n.elevation,`elevation must supply a float32 buffer band`);let y=i(n.elevation,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),b=y.storage&&i(y.storage,[`kind`,`values`]);e(r,y.format===`float32`&&b?.kind===`buffer`,`elevation must be a float32 buffer band`);let x=Object.freeze({...y,storage:b});e(r,!!x.id,`elevation.id must be a nonempty band identifier`);let{noDataValue:S,scale:E=1,offset:O=0}=x;e(r,Number.isFinite(Math.fround(E))&&Number.isFinite(Math.fround(O)),`elevation.scale and elevation.offset must be finite as float32`),e(r,S===void 0||Number.isNaN(S)||Number.isFinite(Math.fround(S)),`elevation.noDataValue must be finite as float32 or NaN`),W(r,`elevation.storage.values`,x.storage.values,`float32`,h),x.validity!==void 0&&W(r,`elevation.validity`,x.validity,`uint32`,h),W(r,`editBounds`,n.editBounds,`uint32`,4),W(r,`parameters`,n.parameters,`float32`,16),e(r,!!n.output,`output must supply caches, bounds, mask and status`);let k=i(n.output,[`sunVisibility`,`validity`,`pixelBounds`,`tileMask`,`status`]);e(r,!!k.status,`output.status must supply complete, invalidCount and count`);let A=a(r,k.status,H);for(let e of H)W(r,`output.status.${e}`,A[e],`uint32`,1);let j=Object.freeze({...k,status:A});this.tileCount=Math.ceil(l/8)*Math.ceil(u/8),W(r,`output.sunVisibility`,j.sunVisibility,`float32`,h),W(r,`output.validity`,j.validity,`uint32`,h),W(r,`output.pixelBounds`,j.pixelBounds,`uint32`,4),W(r,`output.tileMask`,j.tileMask,`uint32`,this.tileCount),e(r,!j.sunVisibility.buffer.transient&&!j.validity.buffer.transient,`output.sunVisibility and output.validity must use imported persistent raster caches`);let M={editBounds:n.editBounds,parameters:n.parameters,"elevation.storage.values":x.storage.values,"elevation.validity":x.validity},N={"output.sunVisibility":j.sunVisibility,"output.validity":j.validity},P={"output.pixelBounds":j.pixelBounds,"output.status.complete":A.complete,"output.status.invalidCount":A.invalidCount,"output.status.count":A.count},F={"output.tileMask":j.tileMask},I={...N,...P,...F};_(r,I,M),c(r,I,{separateDispatches:!0}),_(r,{...P,...F},N),c(r,N,{strictAlignedBindings:!0}),c(r,P,{strictAlignedBindings:!0}),f(r,F,{"output.pixelBounds":j.pixelBounds}),o(r,I,M),this.boundViews=Object.freeze({...M,...I}),this.props=Object.freeze({...n,grid:m,elevation:x,output:j})}getCommandNodes(e){let{id:n,props:i}=this,{grid:{width:a,height:o},elevation:c,editBounds:u,parameters:f,maximumRadius:p,output:m}=i;s(e,n,this.boundViews);let h=e.device.limits,g=L*Uint32Array.BYTES_PER_ELEMENT;d(n,`shadow ray plan byteLength`,g,h.maxBufferSize),l(e.device,n,`shadow ray plan`,g,`use a device that supports the shadow ray plan`),d(n,`dirty tile storage bindings`,c.validity?7:6,h.maxStorageBuffersPerShaderStage),d(n,`dirty tile workgroup size`,Math.max(64,v(this.tileCount)),Math.min(h.maxComputeWorkgroupSizeX,h.maxComputeInvocationsPerWorkgroup)),b(e,{id:n,operation:F,invocationCount:this.tileCount*64,workgroupSize:64,bindings:[]});let _=r(e,`${n}-ray-plan`,`uint32`,L),y=e.createDataView(_.buffer,{format:`uint32`,length:5}),x=[{name:`rayPlan`,view:_,kind:`auxiliary`,access:`read`},{name:`solarParameters`,view:f,kind:`auxiliary`,access:`read`},{name:`elevationValues`,view:c.storage.values,kind:`raster`,access:`read`},{name:`visibilityValues`,view:m.sunVisibility,kind:`raster`,access:`read_write`},{name:`validityValues`,view:m.validity,kind:`raster`,access:`read_write`}];c.validity&&x.push({name:`elevationValidity`,view:c.validity,kind:`raster`,access:`read`});let S=new t({id:`${n}-dirty-region`,width:a,height:o,parameters:y,stages:[{radius:0,source:V(c),bindings:x}],output:{stages:[{pixelBounds:m.pixelBounds,tileMask:m.tileMask,status:{count:m.status.count}}],status:{complete:m.status.complete,invalidCount:m.status.invalidCount}}}).getCommandNodes(e);return[B(e,{id:n,width:a,height:o,maximumRadius:p,rowDirection:this.rowDirection,cellSize:this.cellSize,editBounds:u,parameters:f,rayPlan:_}),...S]}},K=48,q=32,J=2,Y=6,X=12,Z=[5,12,19,26].flatMap(e=>[5,11,17,23,29,35,41].map(t=>({column:t,row:e}))),Q=Z[X],$=j({parameters:P,caption:`Move the wall on a synthetic DEM and watch its hard shadow update across tiles.`,createInputs:({world:e})=>({site:X,sites:N(Z.flatMap(({column:t,row:n})=>[(t+J/2)*e.width/K,(1-(n+Y/2)/q)*e.height]))}),build(e,t){let r=A({width:K,height:q,cellSize:4}),i=1536,a=new Float32Array(i),o=e.allocate(`elevation`,`float32`,i),s=e.allocate(`edit-bounds`,`uint32`,4),c=e.allocate(`solar`,`float32`,16),l=e.allocate(`sun-visibility`,`float32`,i),u=Math.ceil(K/8)*Math.ceil(q/8),d=e.allocate(`affected-bounds`,`uint32`,4);e.graph.add(new G({grid:r,elevation:{id:`elevation`,format:`float32`,storage:{kind:`buffer`,values:o.view}},editBounds:s.view,parameters:c.view,maximumRadius:24,output:{sunVisibility:l.view,validity:e.allocate(`validity`,`uint32`,i).view,pixelBounds:d.view,tileMask:e.allocate(`tile-mask`,`uint32`,u).view,status:{count:e.allocate(`tile-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}}));let f,p,m;return{outputs:{elevation:o,sunVisibility:l},update:({altitudeDegrees:e,maximumDistance:i})=>{let l=Z[t.site],{column:u,row:d}=l;if(l!==f){a.fill(0);for(let e=0;e<Y;e++){let t=(d+e)*K+u;a.fill(e<Y/2?16:28,t,t+J)}o.write(a)}let h=e!==p||i!==m;h&&c.write(n({azimuthDegrees:90,altitudeDegrees:e,angularRadiusDegrees:0,maximumDistance:i},r));let g=!f||h?[0,0,K,q]:[Math.min(u,f.column),Math.min(d,f.row),Math.max(u,f.column)+J,Math.max(d,f.row)+Y];s.write(Uint32Array.from(g)),f=l,p=e,m=i}}},interaction:{kind:`place`,hint:`move the wall`,rest:[(Q.column+J/2)/K,(Q.row+Y/2)/q],resolve(e,{inputs:t,world:n}){let r=M(t.sites,e.x,e.y,t.site),i=r!==t.site;t.site=r;let{column:a,row:o}=Z[r];return{rerun:i,glyphs:[{shape:`box`,minimum:[a/K*n.width,(1-(o+Y)/q)*n.height],maximum:[(a+J)/K*n.width,(1-o/q)*n.height]}],readout:`wall at cell ${a}, ${o}`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.elevation,columns:K,rows:q,range:[0,28]},{layer:`raster`,values:e.sunVisibility,columns:K,rows:q,ramp:`grey`,range:[0,1],alpha:.88}]});export{$ as default};