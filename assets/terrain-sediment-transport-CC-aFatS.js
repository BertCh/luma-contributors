import{f as e,r as t}from"./raster-grid-004g_EJ0.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{D as r,I as i,N as a,O as o,_ as s,j as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{E as d,a as f,b as p,m,w as h,y as g}from"./terrain-surface-runoff-kernels-CVdSe6r8.js";import{rt as _}from"./dist-DkmyNt-b.js";import{d as v,n as y,r as b}from"./construction-snapshot-DoJVhTks.js";import{n as ee}from"./raster-grid-metadata-DO6MhI3g.js";import{t as x}from"./terrain-hydraulic-erosion-nodes-CEm1I_s2.js";import{t as S}from"./gpu-reduction-3lRYdrui.js";import{d as C,m as w,o as T,s as E,t as te,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as ne,n as O,r as re,t as k}from"./terrain-hydraulic-erosion-material-pb0NwwKy.js";import{r as ie}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as A}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{h as j,p as ae,r as M}from"./wgsl-common-BKrfDSni.js";import{t as N}from"./local-operations-parameters-Drm-9OYX.js";import{t as P}from"./gpu-raster-arithmetic-D0l9OKk_.js";import{t as F}from"./raster-band-CkYV6eRc.js";import{t as I}from"./gpu-raster-grid-Czdi1kaA.js";import{n as L}from"./define-run-CmSjKmXo.js";import{a as oe}from"./pointer-overlay-BrluZLp7.js";import{vt as R}from"./entry-preview-BpX85BBF.js";var z=`GPUTerrainSedimentTransport`,B=2**21,V=Math.fround(1e-6),H=1e8,U=1e8,W=1e8,G=1e5,K=0x2386f280000000,q=2**-126,se=2**-126,ce=2**-126,J={timeStep:[4,1,Math.fround(1e-6),1e6],sedimentCapacity:[5,.01,0,1e6],erosionRate:[6,1,0,1e6],depositionRate:[7,1,0,1e6],maximumBedChange:[8,.01,0,1e6],dryDepth:[9,1e-5,Math.fround(1e-8),U],massTolerance:[10,1e-4,0,0x56bc7600000000000]},le=[`initialMaterial`,`storedMaterial`,`outflow`,`residual`],ue=[`rainIn`,`infiltrationLoss`,`bedExchange`],de=[`rainfall`,`infiltration`,`rainfallConcentration`,`depthRemainder`];function fe(e,r,i){n(e,Array.isArray(r.affine),`grid.affine must contain six finite values`);let a=d(e,r,i);o(e,`grid cell count`,a,B);let{cellSize:s,northEdge:c,southEdge:l}=t(r);for(let[t,n]of s.entries())u(e,`grid.affine axis ${t} spacing`,Math.fround(n),i===`uniform`?V:2**-126,H);return u(e,`grid.affine first row edge`,Math.fround(c)),u(e,`grid.affine last row edge`,Math.fround(l)),a}function pe(t,n,r=`uniform`){fe(z,n,r);let i=new Float32Array(11);e(i,n,{cellSizeIndex:0,northEdgeIndex:2});for(let e of Object.keys(J)){let[n,r,a,o]=J[e],s=t[e]??r;u(z,e,s,a,o),i[n]=s}return i}var Y=D,me=Object.entries(J).map(([e,[t,,n,r]])=>({getter:`get${e[0].toUpperCase()}${e.slice(1)}`,slot:t,minimum:n,maximum:r})),X=`
${ae}
${me.map(({getter:e,slot:t})=>`fn ${e}() -> f32 { return settings[settingsOffset + ${t}u]; }`).join(`
`)}
fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn hasUsableSettings() -> bool {
  return ${me.map(({getter:e,minimum:t,maximum:n})=>`inRange(${e}(), ${Y(t)}, ${Y(n)})`).join(` &&
    `)};
}
fn hasUsableDuration(duration: f32) -> bool {
  return inRange(duration, ${Y(J.timeStep[2])}, ${Y(J.timeStep[3])});
}
`,he=`
fn hasUsableSpacing(cell: u32) -> bool {
  let spacing = getGroundCellSize(cell / WIDTH);
  return inRange(spacing.x, ${Y(V)}, ${Y(H)}) &&
    inRange(spacing.y, ${Y(V)}, ${Y(H)});
}
`;function ge(e){return`
fn getStepDuration() -> f32 {
  return ${e?`durationValues[durationValuesOffset]`:`getTimeStep()`};
}
`}function _e(e,t){let n=e.noDataValue;return n===void 0||Number.isNaN(n)?`isNanValue(${t})`:`isNanValue(${t}) || ${t} == ${Y(n)}`}function ve(e,t){return`
  let bed = inputBed[inputBedOffset + index];
  let suspended = inputSediment[inputSedimentOffset + index];
  let address = stateOffset + 3u * index;
  let hasGeometry = hasUsableSpacing(index);
  let hasBed = !(${e.validity?`mask[maskOffset + index] == 0u || `:``}${_e(e,`bed`)});
  let usable = hasGeometry &&
    inRange(bed, -${Y(W)}, ${Y(W)}) &&
    inRange(suspended, 0.0, ${Y(U)});
  state[address] = bed;
  state[address + 1u] = suspended;
  state[address + 2u] = select(0.0, 1.0, hasBed && usable);
  flags[flagsOffset + index] = u32(!hasGeometry || (hasBed && !usable));
  if (hasBed && usable) {
    let area = getCellArea(index);
    accumulateMaterialProduct(INITIAL_MATERIAL, bed, area);
    accumulateMaterialProduct(INITIAL_MATERIAL, suspended, area);${t===void 0?``:`\n    accumulateMaterialProduct(${t}u, bed, area);`}
  }
`}var ye=`
fn loadCellState(cell: u32) -> vec3f {
  let address = stateOffset + 3u * cell;
  return vec3f(state[address], state[address + 1u], state[address + 2u]);
}
`,be=j+M;function xe(e,t,n=!1,r=!1){return`
  let address = flowOffset + 4u * index;
  flow[address] = 0.0;
  flow[address + 1u] = 0.0;
  flow[address + 2u] = 0.0;
  flow[address + 3u] = 0.0;
  if (loadCellState(index).z == 0.0) { return; }
  let waterDepth = depthValues[depthValuesOffset + index];
  if (${e.validity?`depthMask[depthMaskOffset + index] == 0u || `:``}${_e(e,`waterDepth`)}) {
    return;
  }
  if (!inRange(waterDepth, 0.0, ${Y(U)})) {
    flow[address + 3u] = 2.0;
    return;
  }
  flow[address] = waterDepth;
  flow[address + 3u] = 1.0;${n?`
  flow[address + 1u] = loadCellState(index).y;`:``}${r?`
  let correction = depthRemainder[depthRemainderOffset + index];
  if (!inRange(waterDepth + correction, 0.0, ${Y(U)})) {
    flow[address + 3u] = 2.0;
    return;
  }
  flow[address + 2u] = correction;`:``}
  ${t?`
  if (waterDepth > getDryDepth()) {
    let velocityAddress = velocityValuesOffset + 2u * index;
    let columnSpeed = velocityValues[velocityAddress];
    let rowSpeed = velocityValues[velocityAddress + 1u];
    let limit = ${Y(G)};
    if (!inRange(columnSpeed, -limit, limit) || !inRange(rowSpeed, -limit, limit)) {
      flow[address + 3u] = 2.0;
      return;
    }
    flow[address + 1u] = columnSpeed;
    flow[address + 2u] = rowSpeed;
  }`:``}
`}var Se=`
fn loadFlow(cell: u32) -> vec4f {
  let address = flowOffset + 4u * cell;
  return vec4f(flow[address], flow[address + 1u], flow[address + 2u], flow[address + 3u]);
}
`;function Ce(e){return`
  let address = facesOffset + 3u * index;
  faces[address] = 0.0;
  faces[address + 1u] = 0.0;
  faces[address + 2u] = 0.0;
  let duration = getStepDuration();
  let cells = getFaceCells(index);
  if (cells.x == NO_CELL || cells.y == NO_CELL || !hasUsableDuration(duration)) { return; }
  let first = loadFlow(cells.x);
  let second = loadFlow(cells.y);
  if (first.w != 1.0 || second.w != 1.0) { return; }
  let width = getFaceGeometry(index, cells).x;
  if (!inRange(width, ${Y(V)}, ${Y(H)})) {
    faces[address] = 3.0;
    return;
  }
  ${e?`
  let columnNormal = index < COLUMN_FACE_COUNT;
  let direction = 0.5 * select(first.z, first.y, columnNormal) +
    0.5 * select(second.z, second.y, columnNormal);
  `:`
  let direction = waterDischarge[waterDischargeOffset + index];
  let limit = ${Y(K)};
  if (!inRange(direction, -limit, limit)) {
    faces[address] = 3.0; // Invalid forcing, distinct from a Courant violation.
    return;
  }`}
  let directionBits = bitcast<u32>(direction);
  if ((directionBits & 0x7fffffffu) == 0u) { return; }
  let positive = (directionBits & 0x80000000u) == 0u;
  let donor = select(cells.y, cells.x, positive);
  let donorDepth = select(second.x, first.x, positive);
  let dryDonor = donorDepth <= getDryDepth();
  let area = getCellArea(donor);
  let orientation = select(-1.0, 1.0, positive);
  ${e?`
  if (dryDonor) { return; }
  let fraction = abs(direction) * duration * (width / area);
  let unitDischarge = direction * donorDepth;
  `:`
  let movedDepth = abs(direction) * duration / area;
  if (donorDepth == 0.0 || movedDepth > donorDepth) {
    faces[address] = 2.0 * orientation;
    return;
  }
  let fraction = movedDepth / donorDepth;
  let unitDischarge = direction / width;
  `}
  // Use a finite sentinel for a face whose upstream Courant number is already too large.
  if (fraction > 1.0) {
    faces[address] = 2.0 * orientation;
    return;
  }
  faces[address] = fraction * orientation;
  // Prescribed outflow still spends water below the sediment dry threshold.
  if (dryDonor) { return; }
  let donorSediment = loadCellState(donor).y;
  let transfer = fraction * (donorSediment * area);
  let hasSediment = (bitcast<u32>(donorSediment) & 0x7fffffffu) != 0u;
  if (hasSediment && transfer < ${Y(q)}) {
    faces[address] = 3.0;
    return;
  }
  faces[address + 1u] = transfer * orientation;
  faces[address + 2u] = unitDischarge;
`}function we(e=A){return e+`
fn loadFace(face: u32) -> vec3f {
  let address = facesOffset + 3u * face;
  return vec3f(faces[address], faces[address + 1u], faces[address + 2u]);
}

// Centre-to-centre differences across valid bed neighbours give a central or one-sided slope.
fn getBedSlope(cell: u32, centerBed: f32, lowerFace: u32, upperFace: u32) -> f32 {
  let lower = getFaceCells(lowerFace);
  let upper = getFaceCells(upperFace);
  var lowerBed = centerBed;
  var upperBed = centerBed;
  var distance = 0.0;
  if (lower.x != NO_CELL) {
    let neighbour = loadCellState(lower.x);
    if (neighbour.z != 0.0) {
      lowerBed = neighbour.x;
      distance += getFaceGeometry(lowerFace, vec2u(lower.x, cell)).y;
    }
  }
  if (upper.y != NO_CELL) {
    let neighbour = loadCellState(upper.y);
    if (neighbour.z != 0.0) {
      upperBed = neighbour.x;
      distance += getFaceGeometry(upperFace, vec2u(cell, upper.y)).y;
    }
  }
  if (distance == 0.0) { return 0.0; }
  return (upperBed - lowerBed) / distance;
}

fn getDischargeMagnitude(unitDischarge: vec2f) -> f32 {
  let scale = max(abs(unitDischarge.x), abs(unitDischarge.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(unitDischarge / scale);
}

fn exceedsDonorBudget(outward: vec4f) -> bool {
  let columnTotal = outward.x + outward.y;
  let rowTotal = outward.z + outward.w;
  let total = columnTotal + rowTotal;
  // Farther than four ulps below one, the rounding of these three additions cannot change the
  // comparison. The same margin above one also covers the larger spacing immediately above it.
  if (abs(total - 1.0) > 0x1p-22) { return total > 1.0; }
  let columnError = getAdditionRoundingError(outward.x, outward.y, columnTotal);
  let rowError = getAdditionRoundingError(outward.z, outward.w, rowTotal);
  let totalError = getAdditionRoundingError(columnTotal, rowTotal, total);
  let difference = total - 1.0;
  let excess = difference + totalError;
  let axisError = columnError + rowError;
  // Compare the rounded terms first. If they tie, compare their remainders as well.
  if (excess != -axisError) { return excess > -axisError; }
  return getAdditionRoundingError(difference, totalError, excess) >
    -getAdditionRoundingError(columnError, rowError, axisError);
}
`}var Te=`
  let address = trialOffset + 2u * index;
  let current = loadCellState(index);
  let bed = current.x;
  let suspended = current.y;
  trial[address] = bed;
  trial[address + 1u] = suspended;`,Ee=`
  let faceIndices = getCellFaces(index);
  let west = loadFace(faceIndices.x);
  let east = loadFace(faceIndices.y);
  let lowerRow = loadFace(faceIndices.z);
  let upperRow = loadFace(faceIndices.w);`;function De(e,t=!1,n=!1){return`${n?``:Te}
  flags[flagsOffset + index] = 0u;
  let localFlow = loadFlow(index);${n?`
  let flowAddress = flowOffset + 4u * index;
  flow[flowAddress + 3u] = 0.0;`:``}${t?``:`
  if (localFlow.w == 0.0) { return; }`}
  if (localFlow.w == 2.0) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }${Ee}
  // Reverse lower-face signs to express signed outward amounts for this cell.
  let fractions = vec4f(-west.x, east.x, -lowerRow.x, upperRow.x);
  if (any(abs(fractions) > vec4f(2.0))) {
    flags[flagsOffset + index] = 1u;
    return;
  }${t?`
  if (localFlow.w == 0.0) { return; }`:``}
  if (${t?`any(abs(fractions) == vec4f(2.0))`:`exceedsDonorBudget(max(fractions, vec4f(0.0)))`}) {
    flags[flagsOffset + index] = 2u;
    return;
  }
  let outwardVolumes = vec4f(-west.y, east.y, -lowerRow.y, upperRow.y);
  let area = getCellArea(index);
  let sent = dot(max(outwardVolumes, vec4f(0.0)), vec4f(1.0)) / area;
  let received = dot(max(-outwardVolumes, vec4f(0.0)), vec4f(1.0)) / area;
  // An accepted Courant number precludes a negative remainder in exact arithmetic.
  ${t?`var retained = max(0.0, localFlow.y - sent);
  if (sent > 0.0 && sent >= 0.5 * localFlow.y) {
    let outgoingDepths = getSedimentOutgoingDepths(index, area, duration);
    let remainingWater = addRunoffFaceChanges(localFlow.xz, -outgoingDepths);
    let retainedDepth = max(0.0, remainingWater.x + remainingWater.y);
    let retainedFraction = retainedDepth / localFlow.x;
    if (retainedDepth > 0.0 && retainedFraction < MINIMUM_SOURCED_WATER_FRACTION) {
      flags[flagsOffset + index] = 1u;
      return;
    }
    // Near drawdown, apply the concentration to the residual water before rounding suspension.
    retained = localFlow.y * retainedFraction;
  }
  let advected = retained + received;`:`let advected = max(0.0, suspended - sent) + received;`}${n?Oe:Ae(e)}`}var Oe=`
  // Tier B projects the signed face changes before clamping roundoff at zero.
  let movedDepths = duration * getSedimentOutwardDischarge(index) / area;
  let projected = addRunoffFaceChanges(localFlow.xz, -movedDepths);
  let transported = select(vec2f(0.0), projected, projected.x + projected.y >= 0.0);
  flow[flowAddress] = transported.x;
  flow[flowAddress + 1u] = advected;
  flow[flowAddress + 2u] = transported.y;
  flow[flowAddress + 3u] = 1.0;
`;function ke(){return`${Te}
  let localFlow = loadFlow(index);
  if (localFlow.w == 0.0) { return; }
  if (localFlow.w == 2.0) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }${Ee}
  let advected = localFlow.y;${Ae(!1)}`}function Ae(e){return`
  var capacity = 0.0;
  if (localFlow.x > getDryDepth()) {
    let gradient = vec2f(
      getBedSlope(index, bed, faceIndices.x, faceIndices.y),
      getBedSlope(index, bed, faceIndices.z, faceIndices.w)
    );
    let squaredSlope = dot(gradient, gradient);
    let sine = sqrt(squaredSlope / (1.0 + squaredSlope));
    let unitDischarge = ${e?`localFlow.x * localFlow.yz`:`0.5 * vec2f(west.z, lowerRow.z) + 0.5 * vec2f(east.z, upperRow.z)`};
    capacity = getSedimentCapacity() * sine * getDischargeMagnitude(unitDischarge);
  }
  // Mei et al. (2007), eqs. 10–12, adapted to depth times capacity and bounded relaxation.
  // Positive exchange is erosion. The next pass uses the stored, rounded bed proposal.
  let gap = capacity - advected;
  let rate = select(getDepositionRate(), getErosionRate(), gap > 0.0);
  let bedLimit = getMaximumBedChange();
  let exchange = clamp(gap * min(1.0, rate * duration), -min(advected, bedLimit), bedLimit);
  trial[address] = bed - exchange;
  trial[address + 1u] = advected;
`}var je=A+`
// Called only for a rounded bed update that overshoots the available material or the cap.
fn moveBedOneFloatTowardPrevious(value: f32, previous: f32) -> f32 {
  if (value == 0.0) {
    return bitcast<f32>((bitcast<u32>(previous) & 0x80000000u) | 1u);
  }
  let bits = bitcast<u32>(value);
  let incrementBits = (previous > value) == (value > 0.0);
  return bitcast<f32>(select(bits - 1u, bits + 1u, incrementBits));
}

fn getRepresentedExchange(previousBed: f32, proposedBed: f32) -> vec2f {
  let rounded = previousBed - proposedBed;
  return vec2f(rounded, getAdditionRoundingError(previousBed, -proposedBed, rounded));
}

fn exceedsExchangeLimit(exchange: vec2f, bedLimit: f32, suspended: f32) -> bool {
  let deposition = exchange.x < 0.0;
  let magnitude = abs(exchange.x);
  let error = select(exchange.y, -exchange.y, deposition);
  let limit = select(bedLimit, min(bedLimit, suspended), deposition);
  return magnitude > limit || (magnitude == limit && error > 0.0);
}
`,Me=`
  let current = loadCellState(index);
  if (current.z == 0.0 || flags[flagsOffset + index] != 0u) { return; }
  let address = trialOffset + 2u * index;
  let bed = current.x;
  let advected = trial[address + 1u];
  let bedLimit = getMaximumBedChange();
  var nextBed = trial[address];
  // This subtraction uses two stored float32 values. Keeping the proposal in a separate pass
  // prevents shader reassociation from substituting the unrounded exchange.
  var representedExchange = getRepresentedExchange(bed, nextBed);
  if (exceedsExchangeLimit(representedExchange, bedLimit, advected)) {
    nextBed = moveBedOneFloatTowardPrevious(nextBed, bed);
    representedExchange = getRepresentedExchange(bed, nextBed);
  }
  if (exceedsExchangeLimit(representedExchange, bedLimit, advected)) {
    nextBed = bed;
    representedExchange = vec2f(0.0);
  }
  let roundedSuspended = advected + representedExchange.x;
  let suspensionError = getAdditionRoundingError(advected, representedExchange.x, roundedSuspended);
  let nextSuspended = roundedSuspended + (suspensionError + representedExchange.y);
  if (!inRange(nextBed, -${Y(W)}, ${Y(W)}) ||
      !inRange(nextSuspended, 0.0, ${Y(U)})) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  trial[address] = nextBed;
  trial[address + 1u] = nextSuspended;
`,Ne=`
  let destination = stateOffset + 3u * index;
  let source = trialOffset + 2u * index;
  state[destination] = trial[source];
  state[destination + 1u] = trial[source + 1u];
`;function Pe(e){return`
  let current = loadCellState(index);
  let usable = current.z == 1.0;
  validityOut[validityOutOffset + index] = u32(usable);
  bedOut[bedOutOffset + index] = select(getNaN(), current.x, usable);
  sedimentOut[sedimentOutOffset + index] = select(getNaN(), current.y, usable);
  if (usable) {
    let area = getCellArea(index);
    accumulateMaterialProduct(STORED_MATERIAL, current.x, area);
    accumulateMaterialProduct(STORED_MATERIAL, current.y, area);${e===void 0?``:`\n    accumulateMaterialProduct(${e}u, -current.x, area);`}
  }
`}var Fe=3,Z=4,Ie=2*re,Q=D,Le=`
fn loadFlow(cell: u32) -> vec4f {
  let address = flowOffset + 6u * cell;
  return vec4f(flow[address], flow[address + 1u], flow[address + 5u], flow[address + 4u]);
}
`,Re=`
const MINIMUM_SOURCED_WATER_FRACTION: f32 = ${Q(ce)};
`,ze=f+m+Re+`
fn getSedimentOutwardDischarge(cell: u32) -> vec4f {
  let neighbours = getCellFaces(cell);
  return vec4f(
    -waterDischarge[waterDischargeOffset + neighbours.x],
    waterDischarge[waterDischargeOffset + neighbours.y],
    -waterDischarge[waterDischargeOffset + neighbours.z],
    waterDischarge[waterDischargeOffset + neighbours.w]
  );
}

fn getSedimentOutgoingDepths(cell: u32, area: f32, duration: f32) -> vec4f {
  return max(duration * getSedimentOutwardDischarge(cell), vec4f(0.0)) / area;
}
`;function Be(e){let t=t=>e[t]?`${t}[${t}Offset + index]`:`0.0`;return`
  let address = sourcedFlowOffset + 6u * index;
  let current = loadFlow(index);
  sourcedFlow[address] = 0.0;
  sourcedFlow[address + 1u] = current.y;
  sourcedFlow[address + 2u] = 0.0;
  sourcedFlow[address + 3u] = 0.0;
  sourcedFlow[address + 4u] = current.w;
  sourcedFlow[address + 5u] = 0.0;
  let duration = getStepDuration();
  if (current.w != 1.0 || !hasUsableDuration(duration)) { return; }

  let rainRate = ${t(`rainfall`)};
  let infiltrationRate = ${t(`infiltration`)};
  let rainDepth = rainRate * duration;
  let infiltrationCapacity = infiltrationRate * duration;
  let rainConcentration = ${t(`rainfallConcentration`)};
  let start = ${e.sourceOrder===`after-advection`?`current.xz`:`vec2f(current.x, ${t(`depthRemainder`)})`};
  let supplied = addRunoffChange(start, rainDepth);
  let rainMaterial = rainDepth * rainConcentration;
  let mixed = current.y + rainMaterial;
  let limit = ${Q(U)};
  let transferFloor = ${Q(se)};
  if (rainRate < 0.0 || infiltrationRate < 0.0 ||
      !inRange(start.x + start.y, 0.0, limit) || !inRange(rainDepth, 0.0, limit) ||
      !isFiniteValue(infiltrationCapacity) ||
      !isFiniteValue(rainConcentration) || rainConcentration < 0.0 ||
      !inRange(supplied.x, 0.0, limit) || !inRange(mixed, 0.0, limit) ||
      (rainDepth > 0.0 && rainConcentration > 0.0 && rainMaterial < transferFloor)) {
    sourcedFlow[address + 4u] = 2.0;
    return;
  }

  // Match runoff's source order and retain the low word for near-total face export.
  let exhaustsSupply = infiltrationCapacity > supplied.x ||
    (infiltrationCapacity == supplied.x && supplied.y <= 0.0);
  var mobileWater = supplied;
  var infiltrated = 0.0;
  var mobileSediment = mixed;
  if (supplied.x > 0.0 && infiltrationRate > 0.0) {
    if (exhaustsSupply) {
      // The commit books the two unrounded input terms individually on full drawdown.
      infiltrated = -1.0;
      mobileSediment = 0.0;
      mobileWater = vec2f(0.0);
    } else {
      mobileWater = addRunoffChange(supplied, -infiltrationCapacity);
      let keepSmallerShare = infiltrationCapacity > 0.5 * supplied.x;
      let fraction = select(infiltrationCapacity, mobileWater.x, keepSmallerShare) / supplied.x;
      if (mixed > 0.0 && fraction < MINIMUM_SOURCED_WATER_FRACTION) {
        sourcedFlow[address + 4u] = 2.0;
        return;
      }
      let smallerMaterial = mixed * fraction;
      infiltrated = select(smallerMaterial, mixed - smallerMaterial, keepSmallerShare);
      mobileSediment = select(mixed - smallerMaterial, smallerMaterial, keepSmallerShare);
    }
  }
  sourcedFlow[address] = mobileWater.x;
  sourcedFlow[address + 1u] = mobileSediment;
  sourcedFlow[address + 2u] = rainMaterial;
  sourcedFlow[address + 3u] = infiltrated;
  sourcedFlow[address + 5u] = mobileWater.y;
`}var Ve=`
  let address = facesOffset + 3u * index;
  faces[address] = 0.0;
  faces[address + 1u] = 0.0;
  faces[address + 2u] = 0.0;
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }
  let discharge = waterDischarge[waterDischargeOffset + index];
  let dischargeLimit = ${Q(K)};
  let dischargeBits = bitcast<u32>(discharge);
  if ((dischargeBits & 0x7fffffffu) == 0u) { return; }
  let cells = getFaceCells(index);
  if (!inRange(discharge, -dischargeLimit, dischargeLimit) || cells.x == NO_CELL || cells.y == NO_CELL) {
    faces[address] = 3.0;
    return;
  }
  let first = loadFlow(cells.x);
  let second = loadFlow(cells.y);
  if (first.w != 1.0 || second.w != 1.0) {
    faces[address] = 3.0;
    return;
  }
  let width = getFaceGeometry(index, cells).x;
  if (!inRange(width, ${Q(V)}, ${Q(H)})) {
    faces[address] = 3.0;
    return;
  }
  let positive = (dischargeBits & 0x80000000u) == 0u;
  let donor = select(cells.y, cells.x, positive);
  let donorFlow = select(second, first, positive);
  let orientation = select(-1.0, 1.0, positive);
  let area = getCellArea(donor);
  let outgoingDepths = getSedimentOutgoingDepths(donor, area, duration);
  let totalDepth = (outgoingDepths.x + outgoingDepths.y) + (outgoingDepths.z + outgoingDepths.w);
  let donorDepth = donorFlow.x;
  let budgetRoundoff = 0x1p-20 * max(donorDepth, totalDepth);
  let remainingWater = addRunoffFaceChanges(donorFlow.xz, -outgoingDepths);
  if (donorDepth == 0.0 || remainingWater.x + remainingWater.y < -budgetRoundoff) {
    faces[address] = 2.0 * orientation;
    return;
  }
  // If runoff accepted a roundoff-sized excess, dilute all exports from this donor equally.
  let movedDepth = duration * abs(discharge) / area;
  let fraction = movedDepth / max(donorDepth, totalDepth);
  let material = fraction * (donorFlow.y * area);
  if (donorFlow.y > 0.0 && (fraction < MINIMUM_SOURCED_WATER_FRACTION ||
      material < ${Q(q)})) {
    faces[address] = 3.0;
    return;
  }
  faces[address] = fraction * orientation;
  faces[address + 1u] = material * orientation;
  faces[address + 2u] = discharge / width;
`;function He(e){return`
  let waterAddress = flowOffset + 6u * index;
  if (flow[waterAddress + 4u] == 1.0) {
    let area = getCellArea(index);
    let rain = flow[waterAddress + 2u];
    let infiltrated = flow[waterAddress + 3u];
    accumulateMaterialProduct(${Fe}u, rain, area);
    if (infiltrated < 0.0) {
      let startingSuspension = ${e?`transportedFlow[transportedFlowOffset + 4u * index + 1u]`:`state[stateOffset + 3u * index + 1u]`};
      accumulateMaterialProduct(${Z}u, startingSuspension, area);
      accumulateMaterialProduct(${Z}u, rain, area);
    } else {
      accumulateMaterialProduct(${Z}u, infiltrated, area);
    }
  }
`}var Ue=`
  let initial = readMaterial(0u);
  let stored = readMaterial(1u);
  let delta = combineMaterial(stored, initial, true);
  let afterRain = combineMaterial(delta, readMaterial(${Fe}u), true);
  let closure = combineMaterial(afterRain, readMaterial(${Z}u), false);
  let initialBits = encodeMaterial(initial);
  let storedBits = encodeMaterial(stored);
  let residualBits = encodeMaterial(closure);
  initialMaterial[initialMaterialOffset] = bitcast<f32>(initialBits);
  storedMaterial[storedMaterialOffset] = bitcast<f32>(storedBits);
  outflow[outflowOffset] = 0.0;
  residual[residualOffset] = bitcast<f32>(residualBits);
  let finiteLedger = all((vec3u(initialBits, storedBits, residualBits) &
    vec3u(0x7fffffffu)) < vec3u(0x7f800000u));
  let usable = control[controlOffset] == 0u && finiteLedger;
  let negativeClosure = (closure[MATERIAL_DIGITS - 1u] >> 31u) != 0u;
  var magnitude = closure;
  if (negativeClosure) {
    var zero: Material;
    magnitude = combineMaterial(zero, closure, true);
  }
  let toleranceBits = bitcast<u32>(getMassTolerance()) & 0x7fffffffu;
  let exceedsTolerance = getMaterialFloatBits(magnitude, 0u, true) > toleranceBits;
  control[controlOffset] = select(1u, 0u, usable);
  control[controlOffset + 2u] = u32(usable && exceedsTolerance);
`,We={rainIn:Fe,infiltrationLoss:Z,bedExchange:5};function Ge(e,t,r,i,a,s){let{elevation:c,grid:l,output:u,flowSteps:d}=r,{status:m}=u,h=d.some(e=>e.waterSources),_=ue.filter(e=>m.massBalance[e]),y=m.massBalance.bedExchange?5:void 0,b=_.length?Ie:re,ee=x(i),D=[[i],[a],...ee];o(t,`sediment storage bindings per shader stage`,h?8:7,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);for(let[n,r]of D)w(e,{id:t,operation:z,bindings:[],invocationCount:n,workgroupSize:r});let A=Float32Array.BYTES_PER_ELEMENT;ie(e,t,s,{"sediment state":A*3*i,"sediment validation flags":A*i,"sediment material bins":A*b,"sediment flow cells":d.length?A*4*i:0,...h?{"sediment sourced flow cells":A*6*i}:{},"sediment face transfers":d.length?A*3*a:0,"sediment trial state":d.length?A*2*i:0,"sediment dispatch table":A*3*D.length});let j=[],ae=`${t}-internal`,M=(t,n,r)=>v(e,`${ae}-${t}`,n,r),N=C,P=(e,t)=>N(e,t,`read_write`),F=(n,r)=>{j.push(E(e,{id:`${t}-${n}`,operation:z,...r}))},I=M(`state`,`float32`,3*i),L=M(`cell-failure`,`uint32`,i),oe=M(`any-cell-failure`,`uint32`,1),R=M(`control`,`uint32`,4),B=M(`material-bins`,`uint32`,b),V=N(`materialBins`,B,`atomic`),H=T(e,{id:`${ae}-dispatch`,operation:z,shapes:D}),U=N(`settings`,r.parameters),W=r.cellSizeMode??`uniform`,G=p(l.width,l.height)+g(W),K=X+G+ye,q=t=>new S({id:`${ae}-${t}`,input:L,output:oe,operation:`max`}).getCommandNodes(e);if(j.push(te(e,{id:`${t}-clear-material`,operation:z,view:B,type:`u32`,value:`0u`})),F(`initialize-cells`,{invocationCount:i,bindings:[N(`inputBed`,c.storage.values),N(`inputSediment`,r.sediment),...c.validity?[N(`mask`,c.validity)]:[],U,P(`state`,I),P(`flags`,L),V],declarations:X+be+G+he+k,body:ve(c,y)}),j.push(...q(`check-initial-state`)),F(`initialize-run`,{invocationCount:1,bindings:[U,N(`failure`,oe),P(`control`,R),H.binding],declarations:X,body:`
  let usable = failure[failureOffset] == 0u && hasUsableSettings()${W===`geographic`?` && inRange(settings[settingsOffset + 2u], -90.0, 90.0) && inRange(settings[settingsOffset + 3u], -90.0, 90.0)`:``};
  control[controlOffset] = u32(!usable);
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = 0u;
  control[controlOffset + 3u] = 0u;
  ${H.armWGSL}
  if (!usable) { ${H.disarmWGSL} }
`}),d.length){let e=M(`flow-cells`,`float32`,4*i),r=h?M(`sourced-flow-cells`,`float32`,6*i):void 0,o=M(`faces`,`float32`,3*a),s=M(`trial`,`float32`,2*i),c=H.getGate(0);for(let[l,u]of d.entries()){let d=`step-${l}`,{depth:p,waterSources:m}=u,h=u.timeStep?[N(`durationValues`,u.timeStep)]:[],g=ge(!!u.timeStep),_=u.velocity!==void 0,v=m!==void 0,y=m?.sourceOrder===`after-advection`,b=y?m?.depthRemainder:void 0,x=v&&!y,S=x&&r?r:e,C=x?Le:Se;F(`${d}-prepare-flow`,{invocationCount:i,bindings:[N(`state`,I),N(`depthValues`,p.storage.values),...p.validity?[N(`depthMask`,p.validity)]:[],...u.velocity?[N(`velocityValues`,u.velocity)]:[],...b?[N(`depthRemainder`,b)]:[],U,P(`flow`,e)],declarations:X+be+ye,body:xe(p,_,v,!!b),...c});let w=()=>{m&&r&&F(`${d}-apply-water-sources`,{invocationCount:i,bindings:[U,...h,N(`flow`,e),P(`sourcedFlow`,r),...de.flatMap(e=>{if(y&&e===`depthRemainder`)return[];let t=m[e];return t?[N(e,t)]:[]})],declarations:X+Se+g+f+Re,body:Be(m),...c})};x&&w(),F(`${d}-face-flux`,{invocationCount:a,bindings:[U,...h,N(`state`,I),N(`flow`,S),...u.faceDischarge?[N(`waterDischarge`,u.faceDischarge)]:[],P(`faces`,o)],declarations:K+C+g+(v?ze:``),body:v?Ve:Ce(_),...H.getGate(1)}),F(`${d}-${y?`advect`:`trial`}`,{invocationCount:i,bindings:[U,...h,N(`state`,I),y?P(`flow`,S):N(`flow`,S),N(`faces`,o),...y?[]:[P(`trial`,s)],P(`flags`,L),...v&&u.faceDischarge?[N(`waterDischarge`,u.faceDischarge)]:[]],declarations:K+C+we(v?ze:void 0)+g,body:De(_,v,y),...c}),y&&r&&(w(),F(`${d}-trial`,{invocationCount:i,bindings:[U,...h,N(`state`,I),N(`flow`,r),N(`faces`,o),P(`trial`,s),P(`flags`,L)],declarations:K+Le+we()+g,body:ke(),...c})),F(`${d}-apply-exchange`,{invocationCount:i,bindings:[U,N(`state`,I),P(`trial`,s),P(`flags`,L)],declarations:X+ye+je,body:Me,...c});let T=q(`${d}-check-trial`);n(t,T.length===ee.length,`GPUReduction must match the documented 256-row hierarchy and finalizer`);for(let[e,r]of T.entries()){n(t,r.type===`compute`,`GPUReduction step nodes must be compute nodes`);let i=H.getGate(e+2);j.push({...r,condition:i.condition,resources:[...r.resources??[],...i.extraResources]})}F(`${d}-accept`,{invocationCount:1,bindings:[U,...h,...m?[N(`runoffComplete`,m.status.complete),N(`runoffSteps`,m.status.iterationCount)]:[],N(`failure`,oe),P(`control`,R),H.binding],declarations:X+g,body:`
  if (control[controlOffset] != 0u) { return; }
  let code = failure[failureOffset];${v?`
  let runoffAccepted = runoffComplete[runoffCompleteOffset] == 1u && runoffSteps[runoffStepsOffset] == 1u;`:``}
  if (code != 0u || !hasUsableDuration(getStepDuration())${v?` || !runoffAccepted`:``}) {
    control[controlOffset] = 1u;
    control[controlOffset + 3u] = u32(code == 2u${v?` && runoffAccepted`:``});
    ${H.disarmWGSL}
    return;
  }
  control[controlOffset + 1u] += 1u;
`}),F(`${d}-commit`,{invocationCount:i,bindings:[N(`trial`,s),P(`state`,I),...v&&r?[U,N(`flow`,r),V]:[],...y?[N(`transportedFlow`,e)]:[]],declarations:v?G+k:void 0,body:(v?He(y):``)+Ne,...c})}}return F(`publish-cells`,{invocationCount:i,bindings:[U,N(`state`,I),V,P(`bedOut`,u.elevation),P(`sedimentOut`,u.sediment),P(`validityOut`,u.validity)],declarations:G+ye+be+k,body:Pe(y)}),F(`publish-material`,{invocationCount:1,bindings:[U,N(`materialBins`,B),P(`control`,R),...le.map(e=>P(e,m.massBalance[e]))],declarations:X+O,body:h?Ue:ne}),_.length&&F(`publish-external-material`,{invocationCount:1,bindings:[N(`materialBins`,B),..._.flatMap(e=>{let t=m.massBalance[e];return t?[P(e,t)]:[]})],declarations:O,body:_.map(e=>`${e}[${e}Offset] = bitcast<f32>(encodeMaterial(readMaterial(${We[e]}u)));`).join(`
`)}),F(`publish-status`,{invocationCount:1,bindings:[N(`control`,R),P(`complete`,m.complete),P(`approximation`,m.approximation),P(`validity`,m.validity),P(`stepCount`,m.stepCount),P(`cflExceeded`,m.cflExceeded),P(`massBalanceExceeded`,m.massBalanceExceeded)],body:`
  let usable = control[controlOffset] == 0u;
  let exceeded = control[controlOffset + 2u] != 0u;
  let steps = control[controlOffset + 1u];
  complete[completeOffset] = u32(usable && !exceeded && steps == ${d.length}u);
  approximation[approximationOffset] = 1u;
  validity[validityOffset] = u32(usable);
  stepCount[stepCountOffset] = steps;
  cflExceeded[cflExceededOffset] = control[controlOffset + 3u];
  massBalanceExceeded[massBalanceExceededOffset] = u32(exceeded);
`}),j}var Ke=[`complete`,`approximation`,`validity`,`stepCount`,`cflExceeded`,`massBalanceExceeded`],qe=[...Ke,`massBalance`];function Je(e,t,r){n(e,r!=null,`${t} must supply a raster band`);let i=y(r,[`id`,`format`,`storage`,`scale`,`offset`,`noDataValue`,`validity`]),a=i.storage&&y(i.storage,[`kind`,`values`]);return n(e,i.format===`float32`&&a?.kind===`buffer`,`${t} must use float32 buffer storage`),n(e,typeof i.id==`string`&&i.id.length>0,`${t}.id must be nonempty`),n(e,(i.scale===void 0||i.scale===1)&&(i.offset===void 0||i.offset===0),`${t} scale and offset must be 1 and 0 when supplied`),i.noDataValue!==void 0&&!Number.isNaN(i.noDataValue)&&u(e,`${t}.noDataValue`,i.noDataValue,-34028234663852886e22,34028234663852886e22),{...i,storage:a}}function Ye(e,t,r,i){let a=`${t}.waterSources`;n(e,typeof r==`object`&&!!r,`${a} must supply runoff inputs`);let o=y(r,[`sourceOrder`,`rainfall`,`infiltration`,`rainfallConcentration`,`depthRemainder`,`status`]);return n(e,o.sourceOrder===void 0||o.sourceOrder===`before-advection`||o.sourceOrder===`after-advection`,`${a}.sourceOrder must be 'before-advection' or 'after-advection'`),n(e,o.rainfall!==void 0||o.infiltration!==void 0,`${a} must supply rainfall or infiltration`),n(e,o.rainfallConcentration===void 0||o.rainfall!==void 0,`${a}.rainfallConcentration requires rainfall`),n(e,i!=null,`${t}.timeStep is required with waterSources`),n(e,o.status!=null&&typeof o.status==`object`,`${a}.status must supply runoff complete and iterationCount views`),{...o,status:y(o.status,[`complete`,`iterationCount`])}}var Xe=class{id;estimatedCommandNodeCount;props;cellCount;faceCount;views;constructor(e){let t=y(e,[`id`,`grid`,`cellSizeMode`,`elevation`,`sediment`,`flowSteps`,`parameters`,`output`]),r=t.id??`GPUTerrainSedimentTransport`,o=t.cellSizeMode??`uniform`;n(r,t.grid!=null,`grid must supply raster metadata`);let u=y(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);n(r,Array.isArray(u.affine),`grid.affine must contain six finite values`);let d=ee(u),f=fe(r,d,o),p=h(d.width,d.height),m=Je(r,`elevation`,t.elevation),g=t.flowSteps;n(r,Array.isArray(g),`flowSteps must supply an ordered array`);let v=g.length;s(r,`flowSteps.length`,v,0,128);let S=[];for(let e=0;e<v;e++){let t=g[e],i=`flowSteps[${e}]`;n(r,t!=null,`${i} must supply a depth and flow field`);let a=y(t,[`depth`,`velocity`,`faceDischarge`,`timeStep`,`waterSources`]),o=Je(r,`${i}.depth`,a.depth),{velocity:s,faceDischarge:c,timeStep:l,waterSources:u}=a;if(s!==void 0)n(r,c===void 0,`${i} must supply exactly one of velocity and faceDischarge`),n(r,u===void 0,`${i}.waterSources requires faceDischarge forcing`),S.push({depth:o,velocity:s,timeStep:l});else{n(r,c!==void 0,`${i} must supply exactly one of velocity and faceDischarge`);let e=u===void 0?void 0:Ye(r,i,u,l);S.push({depth:o,faceDischarge:c,timeStep:l,waterSources:e})}}n(r,t.output!=null,`output must supply elevation, sediment, validity and status`);let C=y(t.output,[`elevation`,`sediment`,`validity`,`status`]);n(r,C.status!=null&&typeof C.status==`object`,`output.status must supply sediment status views`);let w=b(r,C.status,qe);n(r,w.massBalance!=null&&typeof w.massBalance==`object`,`output.status.massBalance must supply material volume views`);let T={...w,massBalance:b(r,w.massBalance,[...le,...ue],`output.status.massBalance`)},E={...C,status:T},te={},D=new Map,ne,O=(e,t,o,s)=>{a(r,e,t,s),c(t,[o],{id:r,contributor:z},e),n(r,(t.buffer.usage&_.STORAGE)!==0,`${e} must include Buffer.STORAGE`),ne??=t.buffer.graph,n(r,t.buffer.graph===ne,`${e} must belong to the same graph as elevation`);let l=i(t),u=D.get(l);e.startsWith(`output.`)&&n(r,u===void 0,`${e} must use a distinct physical buffer; conflicts with ${u}`),D.set(l,e),te[e]=t},re=(e,t)=>{O(`${e}.storage.values`,t.storage.values,`float32`,f),t.validity!==void 0&&O(`${e}.validity`,t.validity,`uint32`,f)};re(`elevation`,m),O(`sediment`,t.sediment,`float32`,f),O(`parameters`,t.parameters,`float32`,11);for(let[e,t]of S.entries()){let n=`flowSteps[${e}]`;re(`${n}.depth`,t.depth),t.velocity===void 0?O(`${n}.faceDischarge`,t.faceDischarge,`float32`,p):O(`${n}.velocity`,t.velocity,`float32x2`,f),t.timeStep!==void 0&&O(`${n}.timeStep`,t.timeStep,`float32`,1);let r=t.waterSources;if(r){for(let e of de){let t=r[e];t!==void 0&&O(`${n}.waterSources.${e}`,t,`float32`,f)}for(let e of[`complete`,`iterationCount`])O(`${n}.waterSources.status.${e}`,r.status[e],`uint32`,1)}}O(`output.elevation`,E.elevation,`float32`,f),O(`output.sediment`,E.sediment,`float32`,f),O(`output.validity`,E.validity,`uint32`,f);for(let e of Ke)O(`output.status.${e}`,T[e],`uint32`,1);for(let e of le)O(`output.status.massBalance.${e}`,T.massBalance[e],`float32`,1);let k=S.filter(e=>e.waterSources).length,ie=S.filter(e=>e.waterSources?.sourceOrder===`after-advection`).length,A=!1;for(let e of ue){let t=T.massBalance[e],i=`output.status.massBalance.${e}`;n(r,k===0||t!==void 0,`${i} is required with waterSources`),t!==void 0&&(O(i,t,`float32`,1),A=!0)}let j=x(f).length;this.estimatedCommandNodeCount=6+j+S.length*(6+j)+k+ie+Number(A),l(r,this.estimatedCommandNodeCount),this.id=r,this.cellCount=f,this.faceCount=p,this.views=te,this.props={...t,grid:d,cellSizeMode:o,elevation:m,flowSteps:S,output:E}}getCommandNodes(e){return r(this.id,e,Object.values(this.views)),Ge(e,this.id,this.props,this.cellCount,this.faceCount,this.views)}},Ze=56,Qe=32,$=1792,$e=8,et={columns:Ze,rows:Qe},tt=L({parameters:R,caption:`Bed change after 2 s of prescribed flow. Blue is erosion and red is deposition.`,createInputs(){let e=new Float32Array($),t=new Float32Array($),n=new Float32Array($),r=new Float32Array(2*$);for(let i=0;i<$;i++){let a=i%Ze/55,o=Math.floor(i/Ze)/31,s=2*Math.PI*(a-.1),c=o-(.5+.14*Math.sin(s)),l=Math.exp(-((c/.13)**2)),u=1.2/(1+Math.exp(28*(a-.52)));e[i]=.2+1.8*(1-a)+u+6*c**2,t[i]=.35*l*Math.exp(-(((a-.24)/.15)**2)),n[i]=.45*l,r[2*i]=.72*l,r[2*i+1]=.32*Math.cos(s)*l}return{elevation:e,sediment:t,depth:n,velocity:r}},build(e,t){let n=I({width:Ze,height:Qe,cellSize:.5}),r=e.upload(`initial-elevation`,`float32`,t.elevation),i=e.upload(`initial-sediment`,`float32`,t.sediment),a=e.upload(`water-depth`,`float32`,t.depth),o=e.upload(`velocity`,`float32x2`,t.velocity),s=e.allocate(`parameters`,`float32`,11),c=e.allocate(`elevation`,`float32`,$),l=e.allocate(`sediment`,`float32`,$),u=e.allocate(`validity`,`uint32`,$),d=t=>e.allocate(t,`uint32`,1).view,f=t=>e.allocate(t,`float32`,1).view,p={depth:F(a.view,n,{id:`depth`}),velocity:o.view};e.graph.add(new Xe({grid:n,elevation:F(r.view,n,{id:`bed`}),sediment:i.view,flowSteps:Array.from({length:$e},()=>p),parameters:s.view,output:{elevation:c.view,sediment:l.view,validity:u.view,status:{complete:d(`complete`),approximation:d(`approximation`),validity:d(`status-validity`),stepCount:d(`step-count`),cflExceeded:d(`cfl-exceeded`),massBalanceExceeded:d(`mass-balance-exceeded`),massBalance:{initialMaterial:f(`initial-material`),storedMaterial:f(`stored-material`),outflow:f(`outflow`),residual:f(`residual`)}}}}));let m=e.allocate(`bed-change`,`float32`,$),h=e.upload(`subtract-parameters`,`float32`,N({operation:`subtract`}));return e.graph.add(new P({cellCount:$,a:c.view,b:r.view,parameters:h.view,output:{values:m.view}})),{outputs:{original:r,change:m},update:({sedimentCapacity:e,depositionRate:t})=>{s.write(pe({timeStep:.25,sedimentCapacity:e,depositionRate:t,maximumBedChange:.1},n))}}},interaction:oe(R,{kind:`pad`,hint:`capacity and deposition`,x:`sedimentCapacity`,y:`depositionRate`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`raster`,...et,values:e.original,context:!0,ramp:`grey`,hillshade:.8,elevation:10,range:[.2,5],smoothing:!0},{layer:`raster`,...et,values:e.change,ramp:`diverging`,range:[-.3,.3],alpha:.8,smoothing:!0}]});export{tt as default};