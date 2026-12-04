import{D as e,I as t,M as n,N as r,O as i,_ as a,j as o,v as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as l}from"./analysis-validation-error-CvcPbFHS.js";import{d as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{c as f,i as p,m}from"./raster-band-utils-CSuUYOxG.js";import{a as h,n as g}from"./raster-grid-metadata-DO6MhI3g.js";import{r as _}from"./raster-storage-preflight-7PdhsIKy.js";import{t as v}from"./reaction-diffusion-grid-B32UFWv_.js";import{rt as y}from"./dist-DkmyNt-b.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{d as x,o as S,s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{t as E}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as ee}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as te}from"./raster-band-CkYV6eRc.js";import{t as ne}from"./gpu-raster-grid-Czdi1kaA.js";import{n as D}from"./define-run-CmSjKmXo.js";import{a as re}from"./pointer-overlay-BrluZLp7.js";import{fu as O}from"./entry-preview-BpX85BBF.js";import{t as k}from"./bands-B1XJ904f.js";var A=2**24,ie=2**23,ae=1024,oe=2**25,j=2**24,M={columnCourant:0,rowCourant:1,spongeWidth:2,layerCourant:3},se=2**100,ce=2**40,N=`acoustic-wave-field`,P=2**-32,F=2**32,I=2**-16,L=2**-126;function R(e,t,n){l(e,t!=null,`volume must supply depth and layerSpacing`);let r=d(t,[`depth`,`layerSpacing`]);return a(e,`volume.depth`,r.depth,1,ie),a(e,`volume cell count`,n*r.depth,1,ie),c(e,`volume.layerSpacing`,r.layerSpacing,L),r}function z(e,t){l(e,t!=null,`grid must supply dimensions and an affine`);let n=d(t,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);return l(e,Array.isArray(n.affine)&&n.affine.length===6,`grid affine must be six finite values`),g(n)}function B(e,t,n){let r=N,i=z(r,t);h(r,i);let o=V(r,i,e);l(r,n!=null,`frame must supply spongeWidth`);let{affine:s,spongeWidth:c}=n;if(a(r,`spongeWidth`,c,0,o.maximumSpongeWidth),s===void 0)return new Float32Array([o.maximumColumnCourant,o.maximumRowCourant,c]);let u=z(r,{...i,affine:s});h(r,u);let d=H(r,u,o.speedTimeStep,o.maximumSpacing);return l(r,d.columnSpacing>=o.columnSpacing&&d.rowSpacing>=o.rowSpacing,`active grid.affine column and row spacings must be at least the declared grid spacings`),new Float32Array([d.columnCourant,d.rowCourant,c])}function V(e,t,n,r){let{timeStep:i,maximumFrequency:a,minimumSoundSpeed:o,maximumSoundSpeed:s}=n,u=n.maximumPropagationWavelengths??16;c(e,`timeStep`,i,L),c(e,`maximumFrequency`,a,L),c(e,`maximumPropagationWavelengths`,u,L,16),c(e,`minimumSoundSpeed`,o,P,F);let d=Math.fround(o);c(e,`maximumSoundSpeed`,s,d,F);let f=Math.fround(s);l(e,d>=f*I,`minimumSoundSpeed / maximumSoundSpeed must be at least ${I}`);let p=f*i,m=s*i,h=d/(a*16),{columnSpacing:g,rowSpacing:_,columnCourant:v,rowCourant:y,layerCourant:b}=H(e,t,p,h,r&&{layerSpacing:r.layerSpacing,hostSpeedTimeStep:m}),x=r?Math.min(o,d)/Math.max(s,f):1,S=Math.floor(u*x/(a*i));l(e,S>=1,r?`maximumPropagationWavelengths * (minimumSoundSpeed / maximumSoundSpeed) / (maximumFrequency * timeStep) floored to steps must be at least 1`:`maximumPropagationWavelengths / (maximumFrequency * timeStep) floored to steps must be at least 1`);let C=Math.min(S,j);return{minimumSoundSpeed:d,maximumSoundSpeed:f,speedTimeStep:p,hostSpeedTimeStep:m,columnSpacing:g,rowSpacing:_,maximumSpacing:h,minimumCourant:Math.max(L,Math.fround(p/h)),maximumColumnCourant:v,maximumRowCourant:y,maximumLayerCourant:b,maximumSpongeWidth:Math.floor(Math.min(t.width,t.height,r?.depth??1/0)/2),maximumElapsedSteps:C,propagationLimitsRun:S===C,cursorLimitsRun:j===C}}function H(e,t,n,r,i){m(e,t);let[a,o,,s,u]=t.affine,d=Math.hypot(a,s),f=Math.hypot(o,u),p=n/d,h=n/f,g=Math.fround(p),_=Math.fround(h),v;if(!i)l(e,Math.hypot(p,h)<=1&&Math.hypot(g,_)<=1,`timeStep, maximumSoundSpeed and grid.affine must satisfy the 2D CFL limit c · dt · hypot(1/columnSpacing, 1/rowSpacing) <= 1`);else{let{hostSpeedTimeStep:t,layerSpacing:r}=i,a=n/r;v=Math.fround(a),l(e,Math.hypot(t/d,t/f,t/r)<=1&&Math.hypot(g,_,v)<=1,`timeStep, maximumSoundSpeed, grid.affine and volume.layerSpacing must satisfy the 3D CFL limit c · dt · hypot(1/columnSpacing, 1/rowSpacing, 1/layerSpacing) <= 1`),c(e,`timeStep, maximumSoundSpeed and volume.layerSpacing layer Courant coefficient`,a,L)}return c(e,`timeStep, maximumSoundSpeed and grid.affine column Courant coefficient`,p,L),c(e,`timeStep, maximumSoundSpeed and grid.affine row Courant coefficient`,h,L),l(e,Math.max(d,f)<=r,`maximumFrequency, minimumSoundSpeed and grid.affine must allow at least 16 cells per shortest wavelength on both axes`),i&&l(e,i.layerSpacing<=r,`maximumFrequency, minimumSoundSpeed and volume.layerSpacing must allow at least 16 cells per shortest wavelength on the layer axis`),{columnSpacing:d,rowSpacing:f,columnCourant:g,rowCourant:_,layerCourant:v}}var U=`
const COMPLETED_STEPS = 0u;
const AVAILABLE_STEPS = 1u;
const TRIAL_FAILED = 2u;
const INITIAL_VALID = 3u;
`,le=`
override WIDTH: u32;
override HEIGHT: u32;

fn hasNextColumn(cell: u32) -> bool {
  return cell % WIDTH + 1u < WIDTH;
}
fn hasNextRow(cell: u32) -> bool {
  return cell / WIDTH + 1u < HEIGHT;
}
`,W=`
fn isUsableAmplitude(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;`,ue=`${W}
  return magnitude <= bitcast<u32>(0x1p${Math.log2(se)}f);
}
`,de=`${W}
  return magnitude <= bitcast<u32>(0x1p${Math.log2(ce)}f);
}
`,fe=`
${le}
${ue}
${w}
override MINIMUM_SOUND_SPEED: f32;
override MAXIMUM_SOUND_SPEED: f32;

fn isInitialCellUsable(cell: u32, speed: f32) -> bool {
  if (speedValidity[speedValidityOffset + cell] == 0u ||
      !isFiniteValue(speed) || speed < MINIMUM_SOUND_SPEED || speed > MAXIMUM_SOUND_SPEED) {
    return false;
  }
  if (!isUsableAmplitude(pressure[pressureOffset + cell])) { return false; }
  let faceWord = velocityOffset + 2u * cell;
  if (hasNextColumn(cell) && !isRigid(cell + 1u) &&
      !isUsableAmplitude(velocity[faceWord])) { return false; }
  if (hasNextRow(cell) && !isRigid(cell + WIDTH) &&
      !isUsableAmplitude(velocity[faceWord + 1u])) { return false; }
  return true;
}
`,G=`fn getDampedUpdate(current: f32, increment: f32, halfDrag: f32) -> f32 {
  // Form the net change before adding it to the state. Rounding 1 - halfDrag first
  // can erase drag even when the combined pressure or velocity decrement is representable.
  return current + (increment - 2.0 * halfDrag * current) / (1.0 + halfDrag);
}`,K=`
${le}
${U}
${ue}
${`
fn getWaveCourant() -> vec2<f32> {
  return vec2<f32>(
    parameters[parametersOffset + ${M.columnCourant}u],
    parameters[parametersOffset + ${M.rowCourant}u]
  );
}

// Coordinates are in the affine's raster basis. Sample damping at the same staggered
// position as its state variable. Centered drag is dissipative in the leapfrog energy.
fn getSpongeHalfDrag(position: vec2<f32>, courant: vec2<f32>) -> f32 {
  let width = parameters[parametersOffset + ${M.spongeWidth}u];
  if (width == 0.0) { return 0.0; }
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  let edgeDistance = min(position, extent - position);
  let depth = max(0.0, 1.0 - min(edgeDistance.x, edgeDistance.y) / width);
  return (3.0 * max(courant.x, courant.y) / width) * depth * depth;
}

${G}

fn getCellCenter(cell: u32) -> vec2<f32> {
  return vec2<f32>(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
}
`}
var<workgroup> workgroupFailed: atomic<u32>;

fn isOpen(cell: u32) -> bool {
  return speedCoefficient[speedCoefficientOffset + cell] > 0.0;
}
`,pe=`
${K}

fn advanceVelocity(cell: u32) -> bool {
  let trialWord = trialVelocityOffset + 2u * cell;
  var columnVelocity = 0.0;
  var rowVelocity = 0.0;
  if (isOpen(cell)) {
    let courant = getWaveCourant();
    let pressureHere = pressure[pressureOffset + cell];
    let center = getCellCenter(cell);
    let faceWord = velocityOffset + 2u * cell;
    if (hasNextColumn(cell) && isOpen(cell + 1u)) {
      let gradient = pressure[pressureOffset + cell + 1u] - pressureHere;
      let halfDrag = getSpongeHalfDrag(center + vec2<f32>(0.5, 0.0), courant);
      columnVelocity = getDampedUpdate(velocity[faceWord], -courant.x * gradient, halfDrag);
    }
    if (hasNextRow(cell) && isOpen(cell + WIDTH)) {
      let gradient = pressure[pressureOffset + cell + WIDTH] - pressureHere;
      let halfDrag = getSpongeHalfDrag(center + vec2<f32>(0.0, 0.5), courant);
      rowVelocity = getDampedUpdate(velocity[faceWord + 1u], -courant.y * gradient, halfDrag);
    }
  }
  trialVelocity[trialWord] = columnVelocity;
  trialVelocity[trialWord + 1u] = rowVelocity;
  return !isUsableAmplitude(columnVelocity) || !isUsableAmplitude(rowVelocity);
}
`,me=`
${K}
${E}
${ee}

fn roundWaveFlux(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn getWeightedWaveDivergence(east: f32, west: f32, south: f32, north: f32, courant: vec2<f32>) -> f32 {
  // The validated Courant coefficient is positive. Its runtime sign bit is zero and
  // forces the float32 rounding needed to recover each error even with contraction or reassociation.
  let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
  let columnDifference = roundWaveFlux(east - west, roundingMask);
  let rowDifference = roundWaveFlux(south - north, roundingMask);
  let columnFlux = roundWaveFlux(courant.x * columnDifference, roundingMask);
  let rowFlux = roundWaveFlux(courant.y * rowDifference, roundingMask);
  let divergence = roundWaveFlux(columnFlux + rowFlux, roundingMask);

  // Combine the leading fluxes and their small corrections separately so opposing
  // fluxes can cancel before the remaining signal is added back.
  let differenceError = courant.x * getAdditionRoundingError(east, -west, columnDifference)
    + courant.y * getAdditionRoundingError(south, -north, rowDifference);
  let productError = getMultiplicationRoundingError(courant.x, columnDifference, columnFlux)
    + getMultiplicationRoundingError(courant.y, rowDifference, rowFlux);
  let sumError = getAdditionRoundingError(columnFlux, rowFlux, divergence);
  return divergence + (sumError + (productError + differenceError));
}

fn advancePressure(cell: u32) -> bool {
  var nextPressure = 0.0;
  if (isOpen(cell)) {
    let courant = getWaveCourant();
    let faceWord = trialVelocityOffset + 2u * cell;
    let east = trialVelocity[faceWord];
    let south = trialVelocity[faceWord + 1u];
    var west = 0.0;
    var north = 0.0;
    if (cell % WIDTH != 0u) { west = trialVelocity[faceWord - 2u]; }
    if (cell >= WIDTH) { north = trialVelocity[faceWord - 2u * WIDTH + 1u]; }
    let divergence = getWeightedWaveDivergence(east, west, south, north, courant);
    let pressureIncrement = -speedCoefficient[speedCoefficientOffset + cell] * divergence;
    let current = pressure[pressureOffset + cell];
    let halfDrag = getSpongeHalfDrag(getCellCenter(cell), courant);
    nextPressure = getDampedUpdate(current, pressureIncrement, halfDrag);
    if (halfDrag > 0.0 && all(vec4f(east, west, south, north) == vec4f(0.0))) {
      let isolated = (!hasNextColumn(cell) || !isOpen(cell + 1u)) &&
        (cell % WIDTH == 0u || !isOpen(cell - 1u)) &&
        (!hasNextRow(cell) || !isOpen(cell + WIDTH)) &&
        (cell < WIDTH || !isOpen(cell - WIDTH));
      if (isolated) {
        // With no open face, the sponge is the only change. Recover an exact decrement
        // if the device's approximate division missed one, without changing rounded quotients.
        let divisor = 1.0 + halfDrag;
        let decrement = (2.0 * halfDrag) * current;
        let quotient = decrement / divisor;
        let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
        let product = roundWaveFlux(quotient * divisor, roundingMask);
        let error = getMultiplicationRoundingError(quotient, divisor, product);
        let residual = (decrement - product) - error;
        let corrected = roundWaveFlux(quotient + residual / divisor, roundingMask);
        let correctedProduct = roundWaveFlux(corrected * divisor, roundingMask);
        // Below this bound the product error helper can return zero without certifying exactness.
        if (abs(decrement) >= 0x1p-79f && correctedProduct == decrement &&
            getMultiplicationRoundingError(corrected, divisor, correctedProduct) == 0.0) {
          nextPressure = current - corrected;
        }
      }
    }
  }
  trialPressure[trialPressureOffset + cell] = nextPressure;
  return !isUsableAmplitude(nextPressure);
}
`,he=`
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupFailed) != 0u) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
  }
`,q=`
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;

fn getVolumeDimensions() -> vec3<u32> {
  return vec3<u32>(WIDTH, HEIGHT, DEPTH);
}

fn getVolumeStrides() -> vec3<u32> {
  return vec3<u32>(1u, WIDTH, WIDTH * HEIGHT);
}

fn getWaveVoxel(cell: u32) -> vec3<u32> {
  return (vec3<u32>(cell) / getVolumeStrides()) % getVolumeDimensions();
}
`,ge=`
${q}
${de}
${w}
override MINIMUM_SOUND_SPEED: f32;
override MAXIMUM_SOUND_SPEED: f32;

fn isInitialCellUsable(cell: u32, speed: f32) -> bool {
  if (speedValidity[speedValidityOffset + cell] == 0u ||
      !isFiniteValue(speed) || speed < MINIMUM_SOUND_SPEED || speed > MAXIMUM_SOUND_SPEED) {
    return false;
  }
  if (!isUsableAmplitude(pressure[pressureOffset + cell])) { return false; }
  let position = getWaveVoxel(cell);
  let dimensions = getVolumeDimensions();
  let strides = getVolumeStrides();
  let faceWord = velocityOffset + 3u * cell;
  for (var axis = 0u; axis < 3u; axis++) {
    if (position[axis] + 1u < dimensions[axis] && !isRigid(cell + strides[axis]) &&
        !isUsableAmplitude(velocity[faceWord + axis])) { return false; }
  }
  return true;
}
`,_e=`
${q}
${U}
${de}
${G}
var<workgroup> workgroupFailed: atomic<u32>;

fn isOpen(cell: u32) -> bool {
  return speedCoefficient[speedCoefficientOffset + cell] > 0.0;
}

fn getVolumeCourant() -> vec3<f32> {
  return vec3<f32>(
    parameters[parametersOffset + ${M.columnCourant}u],
    parameters[parametersOffset + ${M.rowCourant}u],
    parameters[parametersOffset + ${M.layerCourant}u]
  );
}

fn getVolumeSpongeHalfDrag(position: vec3<f32>, courant: vec3<f32>) -> f32 {
  let width = parameters[parametersOffset + ${M.spongeWidth}u];
  if (width == 0.0) { return 0.0; }
  let extent = vec3<f32>(getVolumeDimensions());
  let edgeDistance = min(position, extent - position);
  let nearestFace = min(min(edgeDistance.x, edgeDistance.y), edgeDistance.z);
  let spongeDepth = max(0.0, 1.0 - nearestFace / width);
  let maximumCourant = max(max(courant.x, courant.y), courant.z);
  return (3.0 * maximumCourant / width) * spongeDepth * spongeDepth;
}
`,ve=`
${_e}

fn advanceVelocity(cell: u32) -> bool {
  let trialWord = trialVelocityOffset + 3u * cell;
  let position = getWaveVoxel(cell);
  let dimensions = getVolumeDimensions();
  let strides = getVolumeStrides();
  let courant = getVolumeCourant();
  let center = vec3<f32>(position) + vec3<f32>(0.5);
  var failed = false;
  for (var axis = 0u; axis < 3u; axis++) {
    var nextVelocity = 0.0;
    if (isOpen(cell) && position[axis] + 1u < dimensions[axis] && isOpen(cell + strides[axis])) {
      let gradient = pressure[pressureOffset + cell + strides[axis]] - pressure[pressureOffset + cell];
      var faceCenter = center;
      faceCenter[axis] += 0.5;
      let halfDrag = getVolumeSpongeHalfDrag(faceCenter, courant);
      nextVelocity = getDampedUpdate(velocity[velocityOffset + 3u * cell + axis], -courant[axis] * gradient, halfDrag);
    }
    trialVelocity[trialWord + axis] = nextVelocity;
    failed = failed || !isUsableAmplitude(nextVelocity);
  }
  return failed;
}
`,ye=`
${_e}
${E}
${ee}

fn roundVolumeWaveFlux(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn advancePressure(cell: u32) -> bool {
  var nextPressure = 0.0;
  if (isOpen(cell)) {
    let position = getWaveVoxel(cell);
    let strides = getVolumeStrides();
    let courant = getVolumeCourant();
    let faceWord = trialVelocityOffset + 3u * cell;
    // The positive Courant has a zero sign bit. The runtime bit operations force rounding
    // before the residual formulas, as in the 2D stencil.
    let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
    var divergence = 0.0;
    var correction = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
      let positiveVelocity = trialVelocity[faceWord + axis];
      var negativeVelocity = 0.0;
      if (position[axis] > 0u) {
        negativeVelocity = trialVelocity[faceWord - 3u * strides[axis] + axis];
      }
      let difference = roundVolumeWaveFlux(positiveVelocity - negativeVelocity, roundingMask);
      let flux = roundVolumeWaveFlux(courant[axis] * difference, roundingMask);
      let summed = roundVolumeWaveFlux(divergence + flux, roundingMask);
      correction += getAdditionRoundingError(divergence, flux, summed)
        + getMultiplicationRoundingError(courant[axis], difference, flux)
        + courant[axis] * getAdditionRoundingError(positiveVelocity, -negativeVelocity, difference);
      divergence = summed;
    }
    let pressureIncrement = -speedCoefficient[speedCoefficientOffset + cell] * (divergence + correction);
    let center = vec3<f32>(position) + vec3<f32>(0.5);
    nextPressure = getDampedUpdate(pressure[pressureOffset + cell], pressureIncrement, getVolumeSpongeHalfDrag(center, courant));
  }
  trialPressure[trialPressureOffset + cell] = nextPressure;
  return !isUsableAmplitude(nextPressure);
}
`,J=`GPUAcousticWaveField`,Y=64,be=2,xe=0,Se=1,Ce=2,we=3,Te=4,X=3,Ee=15,De=`
fn armWaveSlot(roundWord: u32, slot: u32) {
  let templateWord = dispatchTemplateOffset + slot * ${X}u;
  let destinationWord = dispatchOffset + roundWord + slot * ${X}u;
  dispatch[destinationWord] = dispatchTemplate[templateWord];
  dispatch[destinationWord + 1u] = dispatchTemplate[templateWord + 1u];
  dispatch[destinationWord + 2u] = dispatchTemplate[templateWord + 2u];
}
fn armWaveTrial(roundWord: u32) {
  armWaveSlot(roundWord, ${xe}u);
  armWaveSlot(roundWord, ${Se}u);
  armWaveSlot(roundWord, ${Ce}u);
}
fn armWaveCommit(roundWord: u32) {
  armWaveSlot(roundWord, ${we}u);
  armWaveSlot(roundWord, ${Te}u);
}`;function Oe(e){return e>0?Math.ceil((e+1)/2)*Ee:0}function ke(e,t,n,r,i,a){let{grid:o,volume:s,soundSpeed:c,rigidWall:l,state:d,sources:f,stepCount:m,parameters:h,output:g}=n,{width:_,height:v}=o,{pressure:E,peakPressure:ee,validity:te,receivers:ne,status:D}=g,{particleVelocity:re,elapsedStepCount:O}=d,k=v*(s?.depth??1),A=_*k,ie=s?3:2,ae=s?`
  velocity[velocityOffset + faceWord + 2u] = trialVelocity[trialVelocityOffset + faceWord + 2u];`:``,oe=p(e,`${t}-sound-speed`,c,s?{...o,height:k}:o,`reuse-canonical`),j=u(e,`${t}-speed-coefficient`,`float32`,A),se=u(e,`${t}-invalid-cells`,`uint32`,A),ce=u(e,`${t}-run-state`,`uint32`,4),N=Oe(m),P=N?{tables:[`even`,`odd`].map(n=>u(e,`${t}-dispatch-${n}`,`uint32`,N,y.STORAGE|y.INDIRECT)),template:S(e,{id:`${t}-dispatch-template`,operation:J,shapes:[[A,Y],[i.length,Y],[1,be],[A,Y],[a.length,Y]]})}:void 0,F=x(`parameters`,h),I=x(`control`,ce),L=x(`control`,ce,`read_write`),R=x(`control`,ce,`atomic`),z=x(`speedCoefficient`,j),B=x(`pressure`,E),V=x(`velocity`,re),H=x(`elapsed`,O),le=x(`invalidCount`,D.invalidCount,`read_write`),W=l?[x(`rigidWall`,l)]:[],G=`fn isRigid(cell: u32) -> bool {
  return ${l?`rigidWall[rigidWallOffset + cell] != 0u`:`false`};
}`,K={WIDTH:_,HEIGHT:v};s&&(K.DEPTH=s.depth);let q=Ae(`SOURCE_CELLS`,i),_e=Ae(`RECEIVER_CELLS`,a),X=[...oe.nodes,C(e,{id:`${t}-prepare-cells`,operation:J,invocationCount:A,bindings:[x(`speed`,oe.band.storage.values),x(`speedValidity`,oe.band.validity),...W,B,V,x(`speedCoefficient`,j,`read_write`),x(`invalidCells`,se,`read_write`)],declarations:`${G}\n${s?ge:fe}`,constants:{...K,MINIMUM_SOUND_SPEED:r.minimumSoundSpeed,MAXIMUM_SOUND_SPEED:r.maximumSoundSpeed},body:`
  speedCoefficient[speedCoefficientOffset + index] = 0.0;
  invalidCells[invalidCellsOffset + index] = 0u;
  if (isRigid(index)) { return; }
  let soundSpeed = speed[speedOffset + index];
  if (!isInitialCellUsable(index, soundSpeed)) {
    invalidCells[invalidCellsOffset + index] = 1u;
    return;
  }
  let relativeSpeed = soundSpeed / MAXIMUM_SOUND_SPEED;
  speedCoefficient[speedCoefficientOffset + index] = relativeSpeed * relativeSpeed;`}),...new b({id:`${t}-count-invalid-cells`,input:se,output:D.invalidCount,operation:`sum`}).getCommandNodes(e)];if(l&&f&&X.push(C(e,{id:`${t}-validate-source-cells`,operation:J,invocationCount:i.length,bindings:[...W,x(`invalidCount`,D.invalidCount,`atomic`)],declarations:`${q}\n${G}`,body:`
  if (isRigid(SOURCE_CELLS[index])) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
  }`})),P){let[n,r]=P.tables;X.push(C(e,{id:`${t}-clear-dispatch`,operation:J,invocationCount:N,bindings:[x(`evenDispatch`,n,`read_write`),x(`oddDispatch`,r,`read_write`),P.template.binding],body:`
  evenDispatch[evenDispatchOffset + index] = 0u;
  oddDispatch[oddDispatchOffset + index] = 0u;
  if (index == 0u) { ${P.template.armWGSL} }`}))}let ke={STEP_COUNT:m,MAXIMUM_ELAPSED_STEPS:r.maximumElapsedSteps,MINIMUM_COURANT:r.minimumCourant,MAXIMUM_COLUMN_COURANT:r.maximumColumnCourant,MAXIMUM_ROW_COURANT:r.maximumRowCourant,MAXIMUM_SPONGE_WIDTH:r.maximumSpongeWidth};r.maximumLayerCourant!==void 0&&(ke.MAXIMUM_LAYER_COURANT=r.maximumLayerCourant);let Q=s?`
  let layerCourant = parameters[parametersOffset + ${M.layerCourant}u];`:``,je=s?`
    && isFiniteValue(layerCourant) && layerCourant >= MINIMUM_COURANT
    && layerCourant <= MAXIMUM_LAYER_COURANT`:``;if(X.push(C(e,{id:`${t}-initialize`,operation:J,invocationCount:1,bindings:[H,le,L,F,...P?[x(`dispatch`,P.tables[0],`read_write`),x(`dispatchTemplate`,P.template.view)]:[]],declarations:`
${U}
${w}
${P?De:``}
override STEP_COUNT: u32;
override MAXIMUM_ELAPSED_STEPS: u32;
override MINIMUM_COURANT: f32;
override MAXIMUM_COLUMN_COURANT: f32;
override MAXIMUM_ROW_COURANT: f32;
override MAXIMUM_SPONGE_WIDTH: f32;${s?`
override MAXIMUM_LAYER_COURANT: f32;`:``}

fn hasUsableWaveParameters() -> bool {
  let columnCourant = parameters[parametersOffset + ${M.columnCourant}u];
  let rowCourant = parameters[parametersOffset + ${M.rowCourant}u];
  let spongeWidth = parameters[parametersOffset + ${M.spongeWidth}u];${Q}
  return isFiniteValue(columnCourant) && columnCourant >= MINIMUM_COURANT
    && columnCourant <= MAXIMUM_COLUMN_COURANT
    && isFiniteValue(rowCourant) && rowCourant >= MINIMUM_COURANT
    && rowCourant <= MAXIMUM_ROW_COURANT${je}
    && isFiniteValue(spongeWidth) && spongeWidth >= 0.0 && spongeWidth <= MAXIMUM_SPONGE_WIDTH
    && spongeWidth == floor(spongeWidth);
}`,constants:ke,body:`
  let elapsedSteps = elapsed[elapsedOffset];
  if (elapsedSteps > MAXIMUM_ELAPSED_STEPS) { invalidCount[invalidCountOffset] += 1u; }
  if (!hasUsableWaveParameters()) { invalidCount[invalidCountOffset] += 1u; }
  let initialValid = invalidCount[invalidCountOffset] == 0u;
  var availableSteps = 0u;
  if (initialValid) { availableSteps = min(STEP_COUNT, MAXIMUM_ELAPSED_STEPS - elapsedSteps); }
  control[controlOffset + INITIAL_VALID] = u32(initialValid);
  control[controlOffset + COMPLETED_STEPS] = 0u;
  control[controlOffset + AVAILABLE_STEPS] = availableSteps;
  control[controlOffset + TRIAL_FAILED] = 0u;
  ${P?`if (availableSteps > 0u) { armWaveTrial(0u); }`:``}`}),C(e,{id:`${t}-initialize-peak-and-validity`,operation:J,invocationCount:A,bindings:[I,z,B,x(`peak`,ee,`read_write`),x(`validity`,te,`read_write`)],declarations:`${U}\n${T}`,body:`
  let usable = control[controlOffset + INITIAL_VALID] != 0u
    && speedCoefficient[speedCoefficientOffset + index] > 0.0;
  validity[validityOffset + index] = u32(usable);
  if (usable) {
    peak[peakOffset + index] = abs(pressure[pressureOffset + index]);
  } else {
    peak[peakOffset + index] = getNaN();
  }`})),P){let{tables:n,template:r}=P,o=x(`dispatchTemplate`,r.view),c=u(e,`${t}-trial-velocity`,s?`float32x3`:`float32x2`,A),l=u(e,`${t}-trial-pressure`,`float32`,A),d=x(`trialVelocity`,c),p=x(`trialPressure`,l,`read_write`);for(let r=0;r<m;r++){let u=n[r%2],m=n[(r+1)%2],h={invocationCount:A,workgroupSize:Y,guardIndex:!1,...Z(t,u,r,xe),constants:K};X.push(C(e,{id:`${t}-velocity-${r}`,operation:J,variant:`advance-velocity`,...h,bindings:[B,V,z,F,x(`trialVelocity`,c,`read_write`),R],declarations:s?ve:pe,body:`
  if (index < INVOCATION_COUNT && advanceVelocity(index)) { atomicOr(&workgroupFailed, 1u); }
  ${he}`}),C(e,{id:`${t}-pressure-${r}`,operation:J,variant:`advance-pressure`,...h,bindings:[B,z,F,d,p,R],declarations:s?ye:me,body:`
  if (index < INVOCATION_COUNT && advancePressure(index)) { atomicOr(&workgroupFailed, 1u); }
  ${he}`})),f&&X.push(C(e,{id:`${t}-inject-sources-${r}`,operation:J,variant:`inject-sources`,invocationCount:i.length,workgroupSize:Y,...Z(t,u,r,Se),bindings:[H,x(`waveforms`,f.samples),p,R],declarations:`
${q}
${U}
${s?de:ue}
override SAMPLE_COUNT: u32;`,constants:{SAMPLE_COUNT:f.sampleCount},body:`
  let elapsedSteps = elapsed[elapsedOffset];
  if (elapsedSteps >= SAMPLE_COUNT) { return; }
  let sampleIndex = waveformsOffset + elapsedSteps * INVOCATION_COUNT + index;
  let sourceIncrement = waveforms[sampleIndex];
  if (!isUsableAmplitude(sourceIncrement)) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
    return;
  }
  let cellWord = trialPressureOffset + SOURCE_CELLS[index];
  let sourcedPressure = trialPressure[cellWord] + sourceIncrement;
  if (!isUsableAmplitude(sourcedPressure)) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
    return;
  }
  trialPressure[cellWord] = sourcedPressure;`})),X.push(C(e,{id:`${t}-accept-${r}`,operation:J,variant:`accept-step`,invocationCount:1,workgroupSize:be,...Z(t,u,r,Ce),bindings:[L,x(`dispatch`,m,`read_write`),o,x(`elapsed`,O,`read_write`)],declarations:`${U}\n${De}`,body:`
  if (control[controlOffset + TRIAL_FAILED] != 0u) { return; }
  let completed = control[controlOffset + COMPLETED_STEPS] + 1u;
  control[controlOffset + COMPLETED_STEPS] = completed;
  elapsed[elapsedOffset] += 1u;
  let nextRoundWord = (completed / 2u) * ${Ee}u;
  armWaveCommit(nextRoundWord);
  if (completed < control[controlOffset + AVAILABLE_STEPS]) { armWaveTrial(nextRoundWord); }`}),C(e,{id:`${t}-commit-${r}`,operation:J,variant:`commit-state`,invocationCount:A,workgroupSize:Y,...Z(t,m,r+1,we),bindings:[x(`trialPressure`,l),d,z,x(`pressure`,E,`read_write`),x(`velocity`,re,`read_write`),x(`peak`,ee,`read_write`)],body:`
  let pressureHere = trialPressure[trialPressureOffset + index];
  pressure[pressureOffset + index] = pressureHere;
  let faceWord = ${ie}u * index;
  velocity[velocityOffset + faceWord] = trialVelocity[trialVelocityOffset + faceWord];
  velocity[velocityOffset + faceWord + 1u] = trialVelocity[trialVelocityOffset + faceWord + 1u];${ae}
  if (speedCoefficient[speedCoefficientOffset + index] > 0.0) {
    let peakWord = peakOffset + index;
    peak[peakWord] = max(peak[peakWord], abs(pressureHere));
  }`})),ne&&X.push(C(e,{id:`${t}-receivers-${r}`,operation:J,variant:`gather-receivers`,invocationCount:a.length,workgroupSize:Y,...Z(t,m,r+1,Te),bindings:[B,z,I,x(`receiverSamples`,ne.samples,`read_write`)],declarations:`
${_e}
${U}
${T}`,body:`
  let cell = RECEIVER_CELLS[index];
  let step = control[controlOffset + COMPLETED_STEPS] - 1u;
  let sampleWord = receiverSamplesOffset + step * INVOCATION_COUNT + index;
  if (speedCoefficient[speedCoefficientOffset + cell] > 0.0) {
    receiverSamples[sampleWord] = pressure[pressureOffset + cell];
  } else {
    receiverSamples[sampleWord] = getNaN();
  }`}))}}return X.push(C(e,{id:`${t}-publish-status`,operation:J,invocationCount:1,bindings:[I,x(`stepCount`,D.stepCount,`read_write`),x(`complete`,D.complete,`read_write`),x(`approximation`,D.approximation,`read_write`),x(`propagationLimitReached`,D.propagationLimitReached,`read_write`),x(`cursorLimitReached`,D.cursorLimitReached,`read_write`),x(`numericalFailure`,D.numericalFailure,`read_write`)],declarations:`
${U}
override STEP_COUNT: u32;
override PROPAGATION_LIMITS_RUN: bool;
override CURSOR_LIMITS_RUN: bool;`,constants:{STEP_COUNT:m,PROPAGATION_LIMITS_RUN:Number(r.propagationLimitsRun),CURSOR_LIMITS_RUN:Number(r.cursorLimitsRun)},body:`
  let completed = control[controlOffset + COMPLETED_STEPS];
  let available = control[controlOffset + AVAILABLE_STEPS];
  let initialValid = control[controlOffset + INITIAL_VALID] != 0u;
  stepCount[stepCountOffset] = completed;
  complete[completeOffset] = u32(initialValid && completed == STEP_COUNT);
  approximation[approximationOffset] = u32(initialValid);
  let elapsedLimitReached = initialValid && completed == available && available < STEP_COUNT;
  propagationLimitReached[propagationLimitReachedOffset] = u32(elapsedLimitReached && PROPAGATION_LIMITS_RUN);
  cursorLimitReached[cursorLimitReachedOffset] = u32(elapsedLimitReached && CURSOR_LIMITS_RUN);
  numericalFailure[numericalFailureOffset] = control[controlOffset + TRIAL_FAILED];`})),X}function Z(e,t,n,r){let i=Math.floor(n/2)*Ee+r*X;return{condition:{id:`${e}-dispatch-${n}-${r}`,source:`gpu`,mode:`indirect`,buffer:t.buffer,byteOffset:t.byteOffset+i*4},extraResources:[{buffer:t,usage:`indirect`}]}}function Ae(e,t){if(!t.length)return``;let n=t.map(e=>`${e}u`).join(`, `);return`const ${e} = array<u32, ${t.length}>(${n});`}var Q=[`stepCount`,`complete`,`invalidCount`,`approximation`,`propagationLimitReached`,`cursorLimitReached`,`numericalFailure`],je=8,Me=class{id;estimatedCommandNodeCount;maximumElapsedSteps;plan;props;sourceCells;receiverCells;views;constructor(e){let r=d(e,[`id`,`grid`,`volume`,`spatialContext`,`cellSizeMode`,`soundSpeed`,`rigidWall`,`parameters`,`state`,`sources`,`stepCount`,`timeStep`,`minimumSoundSpeed`,`maximumSoundSpeed`,`maximumFrequency`,`maximumPropagationWavelengths`,`output`]),i=r.id??(r.volume===void 0?`acoustic-wave-field`:`acoustic-wave-volume`);this.id=i;let c=z(i,r.grid),u=h(i,c),f=r.volume===void 0?void 0:R(i,r.volume,u),p=u*(f?.depth??1);f||a(i,`grid cell count`,p,1,A),l(i,c.pixelInterpretation===`area`||c.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`),l(i,(r.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' for planar ground spacing`),v(i,c.coordinateReferenceSystem,r.spatialContext),this.plan=V(i,c,r,f),this.maximumElapsedSteps=this.plan.maximumElapsedSteps,$(i,`parameters`,r.parameters,`float32`,f?4:3),a(i,`stepCount`,r.stepCount,0,ae);let m=Ne(i,r.soundSpeed,p),{rigidWall:g}=r;g!==void 0&&$(i,`rigidWall`,g,`uint32`,p),l(i,r.state!=null,`state must supply particleVelocity and elapsedStepCount`);let _=d(r.state,[`particleVelocity`,`elapsedStepCount`]);$(i,`state.particleVelocity`,_.particleVelocity,f?`float32x3`:`float32x2`,p),$(i,`state.elapsedStepCount`,_.elapsedStepCount,`uint32`,1),l(i,r.output!=null,`output must supply pressure, peakPressure, validity and status`);let y=d(r.output,[`pressure`,`peakPressure`,`validity`,`receivers`,`status`]);$(i,`output.pressure`,y.pressure,`float32`,p),$(i,`output.peakPressure`,y.peakPressure,`float32`,p),$(i,`output.validity`,y.validity,`uint32`,p),l(i,y.status!=null,`output.status must supply ${Q.join(`, `)}`),n(i,y.status,Q,e=>`output.status.${String(e)} is unsupported (allowed: ${Q.join(`, `)})`);let b=d(y.status,Q);for(let e of Q)$(i,`output.status.${e}`,b[e],`uint32`,1);let x=r.sources&&d(r.sources,[`locations`,`sampleCount`,`samples`]),S=y.receivers&&d(y.receivers,[`locations`,`samples`]);if(this.sourceCells=Pe(i,`sources`,x?.locations,c,f,!!x),this.receiverCells=Pe(i,`output.receivers`,S?.locations,c,f,!!S),l(i,new Set(this.sourceCells).size===this.sourceCells.length,`sources.locations must use distinct cells`),x){a(i,`sources.sampleCount`,x.sampleCount,1,j);let e=x.sampleCount*this.sourceCells.length;a(i,`sources.samples row count`,e,1,oe),$(i,`sources.samples`,x.samples,`float32`,e)}if(S){o(S.samples,[`float32`],`${i} output.receivers.samples`,i);let e=Math.max(1,this.receiverCells.length*r.stepCount);l(i,S.samples.length>=e,`output.receivers.samples must have at least ${e} rows`)}let C=[m.storage.values,m.validity,g,x?.samples,r.parameters],w=new Map;for(let e of C)e&&w.set(t(e),`a read-only input`);let T=[[`output.pressure`,y.pressure],[`state.particleVelocity`,_.particleVelocity],[`state.elapsedStepCount`,_.elapsedStepCount]];for(let[e,t]of T)l(i,!t.buffer.transient,`${e} must use an imported nontransient buffer for replay`);let E=[...T,[`output.peakPressure`,y.peakPressure],[`output.validity`,y.validity],[`output.receivers.samples`,S?.samples],...Q.map(e=>[`output.status.${e}`,b[e]])];for(let[e,n]of E){if(!n)continue;let r=t(n),a=w.get(r);l(i,a===void 0,`${e} must use a distinct buffer from ${a}`),w.set(r,e)}this.views=[...C,...E.map(([,e])=>e)].filter(e=>e!==void 0),this.estimatedCommandNodeCount=9+Number(r.stepCount>0)+Number(!!x)+r.stepCount*(4+Number(!!x)+Number(!!S)),s(i,this.estimatedCommandNodeCount),this.props={...r,grid:c,volume:f,soundSpeed:m,state:_,sources:x,output:{...y,receivers:S,status:b}}}getCommandNodes(t){let{id:n,props:r,plan:a,sourceCells:o,receiverCells:s,views:c}=this;e(n,t,c);let{grid:l,soundSpeed:u,volume:d}=r,f=l.height*(d?.depth??1),p=u.validity===void 0||u.noDataValue!==void 0||u.scale!==void 0||u.offset!==void 0;if(p){let e=je*t.device.limits.maxComputeWorkgroupsPerDimension;i(n,`grid.width for soundSpeed calibration`,l.width,e),i(n,d?`grid.height × volume.depth for soundSpeed calibration`:`grid.height for soundSpeed calibration`,f,e)}let m=l.width*f;return _(t,n,c,{"calibrated soundSpeed and validity":p?m*4:0,"cell speed coefficients and invalid-count flags":m*4,"trial pressure":r.stepCount?m*4:0,"trial particle velocity":r.stepCount?m*(d?12:8):0,"submission control":16,"indirect dispatch template":r.stepCount?60:0,"each indirect dispatch table":Oe(r.stepCount)*4}),ke(t,n,r,a,o,s)}};function $(e,t,n,i,a){o(n,[i],`${e} ${t}`,e),r(e,t,n,a)}function Ne(e,t,n){let r=t&&d(t,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);l(e,r?.storage!=null,`soundSpeed must be a float32 buffer band`);let i=f(r);return l(e,i.format===`float32`&&i.storage.kind===`buffer`,`soundSpeed must be a float32 buffer band`),l(e,typeof i.id==`string`&&i.id.length>0,`soundSpeed.id must be a nonempty string`),i.scale!==void 0&&c(e,`soundSpeed.scale`,i.scale),i.offset!==void 0&&c(e,`soundSpeed.offset`,i.offset),i.noDataValue!==void 0&&!Number.isNaN(i.noDataValue)&&c(e,`soundSpeed.noDataValue`,i.noDataValue),$(e,`soundSpeed.storage.values`,i.storage.values,`float32`,n),i.validity!==void 0&&$(e,`soundSpeed.validity`,i.validity,`uint32`,n),i}function Pe(e,t,n,r,i,o){return o?(l(e,Array.isArray(n),`${t}.locations must be an array`),a(e,`${t}.locations length`,n.length,1,256),Array.from(n,(n,o)=>{let s=`${t}.locations[${o}]`;l(e,n!=null,`${s} must supply ${i?`column, row and layer`:`column and row`}`);let c=d(n,[`column`,`row`]);a(e,`${s}.column`,c.column,0,r.width-1),a(e,`${s}.row`,c.row,0,r.height-1);let u=c.row*r.width+c.column;if(!i)return u;let{layer:f=NaN}=d(n,[`layer`]);return a(e,`${s}.layer`,f,0,i.depth-1),f*r.width*r.height+u})):[]}var Fe={timeStep:.625,minimumSoundSpeed:.75,maximumSoundSpeed:1,maximumFrequency:.046875},Ie=D({parameters:O,rebuildOn:[`stepCount`],buildCache:5,caption:`A pressure pulse reflects from the grid edge and slows in the medium on the right.`,createInputs({aspect:e}){let t=Math.max(25,Math.min(93,Math.round(61/e))),n=Float32Array.from({length:61*t},(e,n)=>{let r=n%61-15,i=Math.floor(n/61)-(t-1)/2;return Math.exp(-(r**2+i**2)/162)});return{columns:61,rows:t,initialPressure:n,rawSpeed:Float32Array.from(n,(e,t)=>+(t%61<32))}},build(e,{columns:t,rows:n,initialPressure:r,rawSpeed:i},{stepCount:a}){let o=ne({width:t,height:n,cellSize:1}),s=r.length,c=e.upload(`medium`,`float32`,i),l=e.allocate(`pressure`,`float32`,s),u=e.allocate(`velocity`,`float32x2`,s),d=e.allocate(`elapsed`,`uint32`,1),f=e.allocate(`parameters`,`float32`,3),p=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new Me({...Fe,grid:o,stepCount:a,soundSpeed:te(c.view,o,{scale:.25,offset:.75}),parameters:f.view,state:{particleVelocity:u.view,elapsedStepCount:d.view},output:{pressure:l.view,peakPressure:e.allocate(`peak`,`float32`,s).view,validity:e.allocate(`validity`,`uint32`,s).view,status:{stepCount:p(`steps`),invalidCount:p(`invalid`),complete:p(`complete`),approximation:p(`approximation`),propagationLimitReached:p(`propagation-limit`),cursorLimitReached:p(`cursor-limit`),numericalFailure:p(`numerical-failure`)}}}));let m=new Float32Array(2*s),h=Uint32Array.of(0);return{outputs:{medium:c,pressure:l},update:({spongeWidth:e})=>{l.write(r),u.write(m),d.write(h),f.write(B(Fe,o,{spongeWidth:e}))}}},interaction:re(O,{kind:`pad`,hint:`adjust edge absorption`,x:`spongeWidth`,decorate:({spongeWidth:e},t,{inputs:n,world:r})=>{let i=e/n.columns*r.width,a=e/n.rows*r.height;return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]},{shape:`box`,minimum:[i,a],maximum:[r.width-i,r.height-a],dashed:!0}]}}}),draw:({inputs:e,outputs:t})=>[k(e,t.medium,{context:!0,range:[0,1]}),k(e,t.pressure,{ramp:`diverging`,range:[-.4,.4],smoothing:!0})]});export{Ie as default};