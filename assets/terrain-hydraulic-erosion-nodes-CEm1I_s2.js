import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-reduction-3lRYdrui.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{p as r}from"./wgsl-common-BKrfDSni.js";import{d as i,o as a,s as o,t as s,u as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as l,r as u}from"./raster-grid-utils-CJiC51Z9.js";import{i as d,r as f,u as p}from"./raster-grid-004g_EJ0.js";import{_ as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g}from"./raster-grid-metadata-DO6MhI3g.js";import{m as _,p as v}from"./raster-band-utils-CSuUYOxG.js";import{i as y,n as ee,r as te,t as b}from"./terrain-hydraulic-erosion-material-pb0NwwKy.js";var x=[`initialMaterial`,`storedMaterial`,`outflow`,`residual`],S=Math.fround(1e-6),C=1e10,w=10000000331813535e16,T=25e7,E=`GPUTerrainHydraulicErosion`,D=2**22,O={timeStep:[4,.05,Math.fround(1e-6),60],rainfallRate:[5,0,0,10],pipeArea:[6,1,0,1e6],sedimentCapacity:[7,1,0,1e3],dissolutionRate:[8,1,0,1e3],depositionRate:[9,1,0,1e3],evaporationRate:[10,.01,0,1e3],dryDepth:[11,1e-5,Math.fround(1e-8),1],talusAngle:[12,35,0,89],thermalRate:[13,1,0,1e3],massTolerance:[14,.001,0,1/0]};function k(e,t,n=`uniform`){A(E,t,n);let r=new Float32Array(15);u(r,t);for(let t of Object.keys(O)){let[n,i,a,o]=O[t],s=e[t]??i;h(E,t,s,a,o),r[n]=s}return r}function A(e,t,r){n(e,t!=null,`grid must supply raster metadata`),n(e,t.affine!=null,`grid affine must be six finite values`);let i=D;m(e,`grid.width`,t.width,1,i),m(e,`grid.height`,t.height,1,i),m(e,`grid cell count`,t.width*t.height,1,i);let a=g(e,t);p(e,r),_(e,t),v(e,t,r),n(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let{cellSize:o,northEdge:s,southEdge:c}=f(t);h(e,`grid.affine first row edge`,s),h(e,`grid.affine last row edge`,c),r===`geographic`?n(e,Math.abs(s)<=90&&Math.abs(c)<=90,`grid.affine geographic row edges must lie in [-90, 90] degrees`):r===`web-mercator`&&(h(e,`grid.affine first row edge`,s,-25e7,T),h(e,`grid.affine last row edge`,c,-25e7,T));let l={cellSize:[Math.fround(o[0]),Math.fround(o[1])],northEdge:Math.fround(s),southEdge:Math.fround(c)},u=[.5];if(r!==`uniform`&&(h(e,`grid.affine column coefficient`,l.cellSize[0],0,w),h(e,`grid.affine row coefficient`,l.cellSize[1],0,w),u.push(t.height-.5),l.northEdge!==l.southEdge)){let e=t.height*l.northEdge/(l.northEdge-l.southEdge);u.push(Math.max(0,Math.min(t.height-1,Math.floor(e)))+.5)}for(let i of u){let[a,o]=d(r,l,i,t.height);if(r===`geographic`){let r=Math.fround(l.northEdge+(l.southEdge-l.northEdge)*(i/t.height));n(e,Math.abs(r)<90,`grid.affine geographic column spacing must be positive at rounded row centers`)}h(e,`grid.affine column spacing`,a,S,C),h(e,`grid.affine row spacing`,o,S,C)}return a}var j=`
fn isFiniteVector(value: vec4f) -> bool {
  return all((bitcast<vec4u>(value) & vec4u(0x7fffffffu)) < vec4u(0x7f800000u));
}
`;function M(e){return`get${e[0].toUpperCase()}${e.slice(1)}`}var N=Object.entries(O).map(([e,[t]])=>`fn ${M(e)}() -> f32 { return settings[settingsOffset + ${t}u]; }`).join(`
`);function ne(e){let t=Object.entries(O).map(([e,[,,t,n]])=>{let r=`${M(e)}()`,i=Number.isFinite(n)?` && ${r} <= ${c(n)}`:``;return`isFiniteValue(${r}) && ${r} >= ${c(t)}${i}`});return t.push(`isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])`),e&&t.push(`abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0`),t.join(` &&
    `)}function re(e){let t=e===`geographic`?90:T,n=e===`uniform`?C:w;return`
fn hasUsableAffine() -> bool {
  if (!isFiniteValue(settings[settingsOffset + 2u]) ||
      !isFiniteValue(settings[settingsOffset + 3u])) { return false; }
  let columnSpacing = settings[settingsOffset];
  let rowSpacing = settings[settingsOffset + 1u];
  return isFiniteValue(columnSpacing) && isFiniteValue(rowSpacing) &&
    columnSpacing > 0.0 && rowSpacing > 0.0 &&
    columnSpacing <= ${c(n)} &&
    rowSpacing <= ${c(n)} ${e===`uniform`?``:`
    && abs(settings[settingsOffset + 2u]) <= ${c(t)}
    && abs(settings[settingsOffset + 3u]) <= ${c(t)}`};
}

fn getCellSpacing(cell: u32) -> vec2f {
  return getGroundCellSizeAtRowCoordinate(f32(cell / GRID_WIDTH) + 0.5);
}

fn getCellArea(cell: u32) -> f32 {
  let spacing = getCellSpacing(cell);
  return spacing.x * spacing.y;
}

fn hasUsableSpacing(cell: u32) -> bool {
  if (!hasUsableAffine()) { return false; }
  let spacing = getCellSpacing(cell);
  return all(spacing >= vec2f(${c(S)})) &&
    all(spacing <= vec2f(${c(C)}));
}
`}var P=`
fn isActive(cell: u32) -> bool {
  if (cell == 0xffffffffu) { return false; }
  return ledger[ledgerOffset + 3u * cell + 2u] != 0.0;
}
`;function ie(e){return`
  let elevation = bed[bedOffset + index];
  let initialSediment = sediment[sedimentOffset + index];
  let activeCell = ${e?`mask[maskOffset + index] != 0u && `:``}isFiniteValue(elevation);
  let previousWater = water[waterOffset + index];
  let previousPipes = getPreviousFlux(index);
  let invalidState = !isFiniteValue(previousWater) || previousWater < 0.0 ||
    !isFiniteValue(initialSediment) || initialSediment < 0.0 ||
    !isFiniteVector(previousPipes) || any(previousPipes < vec4f(0.0));
  let account = ledgerOffset + 3u * index;
  ledger[account] = elevation;
  ledger[account + 1u] = initialSediment;
  ledger[account + 2u] = select(0.0, 1.0, activeCell);
  flags[flagsOffset + index] = select(0u, 1u, !hasUsableSpacing(index) || (activeCell && invalidState));
`}function F(e){return`
fn ${e===`previousFlux`?`getPreviousFlux`:`getTrialFlux`}(cell: u32) -> vec4f {
  let offset = ${e}Offset + cell * ${e===`previousFlux`?4:8}u;
  return vec4f(${e}[offset], ${e}[offset + 1u], ${e}[offset + 2u], ${e}[offset + 3u]);
}
`}var I=`
const MAXIMUM_FINITE: f32 = 0x1.fffffep127;
const SAFE_QUOTIENT_FACTOR: f32 = 0x1.fffff8p-1;

fn checkedProduct(first: f32, second: f32, failed: ptr<function, u32>) -> f32 {
  // Division in WGSL can round. Leave four binary32 ulps of headroom in this guard.
  if (abs(second) > 1.0) {
    if (abs(first) > (MAXIMUM_FINITE / abs(second)) * SAFE_QUOTIENT_FACTOR) {
      *failed = 1u;
      return 0.0;
    }
  }
  return first * second;
}

fn checkedDivide(numerator: f32, denominator: f32, failed: ptr<function, u32>) -> f32 {
  if (denominator == 1.0) { return numerator; }
  if (denominator <= 0.0) {
    *failed = 1u;
    return 0.0;
  }
  if (denominator < 1.0) {
    if (abs(numerator) > (MAXIMUM_FINITE * denominator) * SAFE_QUOTIENT_FACTOR) {
      *failed = 1u;
      return 0.0;
    }
  }
  return numerator / denominator;
}

fn checkedSum(first: f32, second: f32, failed: ptr<function, u32>) -> f32 {
  if ((first > 0.0 && second > 0.0) || (first < 0.0 && second < 0.0)) {
    if (max(abs(first), abs(second)) > MAXIMUM_FINITE * 0.5) {
      let halfSum = 0.5 * first + 0.5 * second;
      // Compare its stored binary32 magnitude before scaling back. The bit use makes the
      // rounded half-sum observable and prevents reassociation into the unchecked add.
      if ((bitcast<u32>(halfSum) & 0x7fffffffu) > 0x7effffffu) {
        *failed = 1u;
        return 0.0;
      }
      return halfSum * 2.0;
    }
  }
  return first + second;
}

fn checkedLength(vector: vec2f, failed: ptr<function, u32>) -> f32 {
  let largest = max(abs(vector.x), abs(vector.y));
  if (largest == 0.0) { return 0.0; }
  let normal = vector / largest;
  return checkedProduct(largest, sqrt(dot(normal, normal)), failed);
}

fn getVolumeFraction(volume: f32, available: f32) -> f32 {
  // Callers supply a positive denominator. Preserve the exact full-volume endpoint.
  if (volume >= available) { return 1.0; }
  return min(1.0, volume / available);
}
`;function L(e){return`
  let pipeOffset = trialFluxOffset + index * 8u;
  var flux = vec4f(0.0);
  var failed = 0u;
  var rainedDepth = 0.0;
  var available = 0.0;
  var remainingDepth = 0.0;
  var sentVolume = 0.0;
  if (isActive(index)) {
    let previous = getPreviousFlux(index);
    let duration = getTimeStep();
    let rainDepth = getRainfallRate() * duration;
    rainedDepth = checkedSum(water[waterOffset + index], rainDepth, &failed);
    let area = getCellArea(index);
    available = checkedProduct(rainedDepth, area, &failed);
    let elevation = bed[bedOffset + index];
    let acceleration = duration * getPipeArea() * 9.81;
    var proposedVolumes = vec4f(0.0);
    for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
      let direction = 2u * pipeIndex;
      let neighbor = getD8Neighbor(index, direction);
      if (${e?`neighbor == GRID_NONE || `:``}isActive(neighbor)) {
        var proposed = previous[pipeIndex];
        if (acceleration > 0.0) {
          // A uniform rain increment cancels between interior cells.
          var head = rainedDepth;
          if (neighbor != GRID_NONE) {
            let bedDifference = checkedSum(elevation, -bed[bedOffset + neighbor], &failed);
            let waterDifference = water[waterOffset + index] - water[waterOffset + neighbor];
            head = checkedSum(bedDifference, waterDifference, &failed);
          }
          let distance = getD8Distance(direction, index / GRID_WIDTH);
          let increment = checkedProduct(checkedDivide(head, distance, &failed), acceleration, &failed);
          proposed = checkedSum(proposed, increment, &failed);
        }
        flux[pipeIndex] = max(0.0, proposed);
        let proposedVolume = checkedProduct(flux[pipeIndex], duration, &failed);
        proposedVolumes[pipeIndex] = proposedVolume;
        sentVolume = checkedSum(sentVolume, proposedVolume, &failed);
      }
    }
    if (sentVolume > available) {
      let demanded = sentVolume;
      sentVolume = 0.0;
      for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
        // Normalize the pipe's share first so a tiny budget does not underflow the scale.
        let share = getVolumeFraction(proposedVolumes[pipeIndex], demanded);
        let remainingVolume = max(0.0, available - sentVolume);
        let targetVolume = min(remainingVolume, available * share);
        var rate = checkedDivide(targetVolume, duration, &failed);
        var volume = checkedProduct(rate, duration, &failed);
        // Leave enough room for division and multiplication rounding at the budget edge.
        if (volume > remainingVolume) {
          rate = min(rate * SAFE_QUOTIENT_FACTOR, bitcast<f32>(bitcast<u32>(rate) - 1u));
          volume = checkedProduct(rate, duration, &failed);
          if (volume > remainingVolume) {
            rate = 0.0;
            volume = 0.0;
          }
        }
        flux[pipeIndex] = rate;
        sentVolume = checkedSum(sentVolume, volume, &failed);
      }
    }
    // Store the donor balance in its own pass. Incoming flow is added only after
    // this rounded value has gone through storage, so the compiler cannot reassociate it.
    remainingDepth = rainedDepth;
    if (sentVolume > 0.0) {
      remainingDepth = checkedDivide(max(0.0, available - sentVolume), area, &failed);
    }
  }
  trialFlux[pipeOffset] = flux.x;
  trialFlux[pipeOffset + 1u] = flux.y;
  trialFlux[pipeOffset + 2u] = flux.z;
  trialFlux[pipeOffset + 3u] = flux.w;
  trialFlux[pipeOffset + 4u] = available;
  trialFlux[pipeOffset + 5u] = remainingDepth;
  trialFlux[pipeOffset + 6u] = rainedDepth;
  trialFlux[pipeOffset + 7u] = sentVolume;
  flags[flagsOffset + index] = failed;
`}var ae=`
fn getBedGradient(cell: u32, positiveDirection: u32, failed: ptr<function, u32>) -> f32 {
  let negativeDirection = positiveDirection + 4u;
  let positive = getD8Neighbor(cell, positiveDirection);
  let negative = getD8Neighbor(cell, negativeDirection);
  let elevation = bed[bedOffset + cell];
  var first = elevation;
  var last = elevation;
  var distance = 0.0;
  if (isActive(positive)) {
    last = bed[bedOffset + positive];
    distance += getD8Distance(positiveDirection, cell / GRID_WIDTH);
  }
  if (isActive(negative)) {
    first = bed[bedOffset + negative];
    distance += getD8Distance(negativeDirection, cell / GRID_WIDTH);
  }
  if (distance == 0.0) { return 0.0; }
  return checkedDivide(checkedSum(last, -first, failed), distance, failed);
}

`,oe=`
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  let elevation = bed[bedOffset + index];
  let oldSediment = sediment[sedimentOffset + index];
  let area = getCellArea(index);
  let spacing = getCellSpacing(index);
  let pipeOffset = trialFluxOffset + 8u * index;
  let rainedDepth = trialFlux[pipeOffset + 6u];
  let outgoing = getTrialFlux(index);
  var incoming = vec4f(0.0);
  var exteriorVolume = 0.0;
  let duration = getTimeStep();
  var depth = trialFlux[pipeOffset + 5u];
  for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
    let neighbor = getD8Neighbor(index, 2u * pipeIndex);
    if (isActive(neighbor)) {
      let rate = getTrialFlux(neighbor)[(pipeIndex + 2u) % 4u];
      incoming[pipeIndex] = rate;
      let volume = checkedProduct(rate, duration, &failed);
      depth = checkedSum(depth, checkedDivide(volume, area, &failed), &failed);
    } else if (neighbor == GRID_NONE) {
      exteriorVolume = checkedSum(exteriorVolume, checkedProduct(outgoing[pipeIndex], duration, &failed), &failed);
    }
  }

  let meanDepth = 0.5 * rainedDepth + 0.5 * depth;
  var speed = vec2f(0.0);
  if (meanDepth > getDryDepth()) {
    let net = outgoing - incoming;
    let columnFlow = checkedSum(0.5 * net.x, -0.5 * net.z, &failed);
    let rowFlow = checkedSum(0.5 * net.y, -0.5 * net.w, &failed);
    speed.x = checkedDivide(columnFlow, checkedProduct(meanDepth, spacing.y, &failed), &failed);
    speed.y = checkedDivide(rowFlow, checkedProduct(meanDepth, spacing.x, &failed), &failed);
  }
  var capacity = 0.0;
  if (getSedimentCapacity() > 0.0 && any(speed != vec2f(0.0))) {
    let gradient = vec2f(getBedGradient(index, 0u, &failed), getBedGradient(index, 2u, &failed));
    let slope = checkedLength(gradient, &failed);
    let capacityFactor = getSedimentCapacity() * sin(atan(slope));
    capacity = checkedProduct(checkedLength(speed, &failed), capacityFactor, &failed);
  }
  let rate = select(getDepositionRate(), getDissolutionRate(), capacity > oldSediment);
  let relaxation = min(1.0, rate * duration);
  let difference = oldSediment - capacity;
  let bedChange = difference * relaxation;
  // Round suspension from the closer endpoint and apply the bed change independently.
  var newSediment = 0.0;
  if (relaxation == 1.0) {
    newSediment = capacity;
  } else if (relaxation > 0.5) {
    newSediment = checkedSum(capacity, difference * (1.0 - relaxation), &failed);
  } else {
    newSediment = checkedSum(oldSediment, -bedChange, &failed);
  }

  let exchangeWord = exchangeOffset + 4u * index;
  let wetVolume = trialFlux[pipeOffset + 4u];
  var exportedFraction = 0.0;
  if (wetVolume > 0.0) {
    exportedFraction = getVolumeFraction(exteriorVolume, wetVolume);
  }
  exchange[exchangeWord] = checkedSum(elevation, bedChange, &failed);
  exchange[exchangeWord + 1u] = depth * max(0.0, 1.0 - getEvaporationRate() * duration);
  exchange[exchangeWord + 2u] = newSediment;
  exchange[exchangeWord + 3u] = exportedFraction;
  let velocityOffset = trialVelocityOffset + 2u * index;
  trialVelocity[velocityOffset] = speed.x;
  trialVelocity[velocityOffset + 1u] = speed.y;
  flags[flagsOffset + index] = failed;
`,R=`
fn canTransfer(origin: u32, direction: u32) -> bool {
  if (!isActive(getD8Neighbor(origin, direction))) { return false; }
  if (direction % 2u == 0u) { return true; }
  // A diagonal cannot cross the corner of an impermeable cell.
  return isActive(getD8Neighbor(origin, (direction + 7u) % 8u)) &&
    isActive(getD8Neighbor(origin, (direction + 1u) % 8u));
}
`,se=`
struct SedimentRouting {
  faceBlend: f32,
  bilinearFraction: f32,
}

fn getSedimentRouting(donor: u32) -> SedimentRouting {
  let pipeOffset = trialFluxOffset + 8u * donor;
  let available = trialFlux[pipeOffset + 4u];
  let sent = trialFlux[pipeOffset + 7u];
  let exported = exchange[exchangeOffset + 4u * donor + 3u];
  // Ramp up face transport after the outgoing water exceeds the retained water.
  if (sent <= 0.5 * available) { return SedimentRouting(0.0, 1.0 - exported); }
  let retained = max(0.0, available - sent) / available;
  let bilinearBlend = min(1.0, 2.0 * retained);
  let faceBlend = 1.0 - bilinearBlend;
  // Blend the retained shares directly to preserve a small remainder near full discharge.
  return SedimentRouting(faceBlend, bilinearBlend * (1.0 - exported) + faceBlend * retained);
}

fn getDisplacement(cell: u32) -> vec2f {
  let offset = trialVelocityOffset + 2u * cell;
  let speed = vec2f(trialVelocity[offset], trialVelocity[offset + 1u]);
  let spacingPerStep = getCellSpacing(cell) / getTimeStep();
  return clamp(speed, -spacingPerStep, spacingPerStep) / spacingPerStep;
}

fn getWeight(displacement: vec2f, direction: u32) -> f32 {
  let offset = vec2f(f32(getD8ColumnOffset(direction)), f32(getD8RowOffset(direction)));
  let factors = select(max(vec2f(0.0), displacement * offset), vec2f(1.0) - abs(displacement), offset == vec2f(0.0));
  return factors.x * factors.y;
}

fn getRemappedDepth(donor: u32, direction: u32, failed: ptr<function, u32>) -> f32 {
  let routing = getSedimentRouting(donor);
  let suspended = exchange[exchangeOffset + 4u * donor + 2u];
  let bilinear = (suspended * routing.bilinearFraction) * getWeight(getDisplacement(donor), direction);
  if (routing.faceBlend == 0.0 || direction % 2u != 0u) { return bilinear; }
  let pipeOffset = trialFluxOffset + 8u * donor;
  let volume = checkedProduct(trialFlux[pipeOffset + direction / 2u], getTimeStep(), failed);
  let faceFraction = routing.faceBlend * getVolumeFraction(volume, trialFlux[pipeOffset + 4u]);
  return checkedSum(bilinear, suspended * faceFraction, failed);
}
`,ce=`
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  let source = exchangeOffset + 4u * index;
  let area = getCellArea(index);
  let routing = getSedimentRouting(index);
  let bilinearDepth = exchange[source + 2u] * routing.bilinearFraction;
  let displacement = getDisplacement(index);
  let center = vec2f(1.0) - abs(displacement);
  var retainedDepth = bilinearDepth * center.x * center.y;
  var incomingDepth = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (!canTransfer(index, direction)) {
      let blockedDepth = bilinearDepth * getWeight(displacement, direction);
      retainedDepth = checkedSum(retainedDepth, blockedDepth, &failed);
    }
    let reciprocal = (direction + 4u) % 8u;
    if (isActive(neighbor) && canTransfer(neighbor, reciprocal)) {
      let neighborArea = getCellArea(neighbor);
      let contribution = getRemappedDepth(neighbor, reciprocal, &failed);
      incomingDepth = checkedSum(incomingDepth, checkedProduct(contribution, neighborArea / area, &failed), &failed);
    }
  }
  let trial = nextOffset + 4u * index;
  next[trial] = exchange[source];
  next[trial + 1u] = exchange[source + 1u];
  next[trial + 2u] = checkedSum(retainedDepth, incomingDepth, &failed);
  // Stage exported depth. The material ledger multiplies it by cell area in integers.
  next[trial + 3u] = exchange[source + 2u] * exchange[source + 3u];
  flags[flagsOffset + index] = failed;
`,le=`
  if (!isActive(index)) { return; }
  let elevation = exchange[exchangeOffset + 4u * index];
  let area = getCellArea(index);
  var failed = flags[flagsOffset + index];
  let talus = tan(radians(getTalusAngle()));
  let relaxation = min(1.0, getThermalRate() * getTimeStep());
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    var volume = 0.0;
    if (isActive(neighbor) && canTransfer(index, direction)) {
      let distance = getD8Distance(direction, index / GRID_WIDTH);
      let drop = checkedSum(elevation, -exchange[exchangeOffset + 4u * neighbor], &failed);
      let excess = max(0.0, drop) - talus * distance;
      // Divide by twice the stencil degree to bound the simultaneous per-edge relaxation.
      volume = checkedProduct(max(0.0, excess) * (relaxation / 16.0), min(area, getCellArea(neighbor)), &failed);
    }
    thermalTransfers[thermalTransfersOffset + 8u * index + direction] = volume;
  }
  flags[flagsOffset + index] = failed;
`,ue=`
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  var change = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    let outgoing = thermalTransfers[thermalTransfersOffset + 8u * index + direction];
    var incoming = 0.0;
    if (isActive(neighbor)) {
      incoming = thermalTransfers[thermalTransfersOffset + 8u * neighbor + (direction + 4u) % 8u];
    }
    change = checkedSum(change, incoming - outgoing, &failed);
  }
  let trial = nextOffset + 4u * index;
  next[trial] = checkedSum(next[trial], checkedDivide(change, getCellArea(index), &failed), &failed);
  flags[flagsOffset + index] = failed;
`,de=`
  if (!isActive(index)) { return; }
  let trial = nextOffset + 4u * index;
  let velocityOffset = trialVelocityOffset + 2u * index;
  let usable = isFiniteVector(getTrialFlux(index)) &&
    isFiniteVector(vec4f(next[trial], next[trial + 1u], next[trial + 2u], next[trial + 3u])) &&
    isFiniteValue(trialVelocity[velocityOffset]) && isFiniteValue(trialVelocity[velocityOffset + 1u]);
  flags[flagsOffset + index] |= select(1u, 0u, usable);
`,fe=`
  let account = ledgerOffset + 3u * index;
  if (ledger[account + 2u] == 0.0) { return; }
  let trial = nextOffset + 4u * index;
  bed[bedOffset + index] = next[trial];
  water[waterOffset + index] = next[trial + 1u];
  sediment[sedimentOffset + index] = next[trial + 2u];
  accumulateMaterialProduct(EXPORTED_MATERIAL, next[trial + 3u], getCellArea(index));
`,pe=`
  if (!isActive(index)) { return; }
  let flux = getTrialFlux(index);
  let pipeOffset = previousFluxOffset + 4u * index;
  previousFlux[pipeOffset] = flux.x;
  previousFlux[pipeOffset + 1u] = flux.y;
  previousFlux[pipeOffset + 2u] = flux.z;
  previousFlux[pipeOffset + 3u] = flux.w;
  let velocityWord = 2u * index;
  velocity[velocityOffset + velocityWord] = trialVelocity[trialVelocityOffset + velocityWord];
  velocity[velocityOffset + velocityWord + 1u] = trialVelocity[trialVelocityOffset + velocityWord + 1u];
`,z=256;function B(e){let t=[];do t.push([e,z]),e=Math.ceil(e/z);while(e>1);return t.push([1]),t}function V(c,u,d,f){let{grid:p,output:m,parameters:h,stepCount:g}=d,{elevation:_,waterDepth:v,sediment:x,outflowFlux:S,velocity:C,status:w}=m,T=w.massBalance,D=d.cellSizeMode??`uniform`,O=[],k=(t,n,r)=>e(c,`${u}-${t}`,n,r),A=i,M=(e,t)=>i(e,t,`read_write`),z=(e,t)=>{O.push(o(c,{id:`${u}-${e}`,operation:E,...t}))},V=l({width:p.width,height:p.height,cellSizeMode:D})+re(D),H=r+N,U=V+P,W=U+N+I,me=d.boundary===`open`,G=_.storage.values,K=k(`ledger`,`float32`,3*f),q=k(`cell-failure`,`uint32`,f),J=k(`any-cell-failure`,`uint32`,1),Y=k(`run-control`,`uint32`,3),X=k(`material-bins`,`uint32`,te);O.push(s(c,{id:`${u}-clear-material`,operation:E,view:X,type:`u32`,value:`0u`}));let Z=B(f),Q=a(c,{id:`${u}-dispatch`,operation:E,shapes:[[f],...Z]}),$=e=>new t({id:`${u}-${e}`,input:q,output:J,operation:`max`}).getCommandNodes(c);if(z(`initialize-cells`,{invocationCount:f,bindings:[A(`bed`,G),A(`water`,v),A(`sediment`,x),A(`previousFlux`,S),A(`settings`,h),..._.validity?[A(`mask`,_.validity)]:[],M(`ledger`,K),M(`flags`,q)],declarations:V+j+F(`previousFlux`),body:ie(!!_.validity)}),O.push(...$(`check-initial-state`)),z(`initialize-run`,{invocationCount:1,bindings:[A(`settings`,h),A(`failure`,J),M(`control`,Y),Q.binding],declarations:H,body:`
  let usable = failure[failureOffset] == 0u && ${ne(D===`geographic`)};
  control[controlOffset] = select(1u, 0u, usable);
  control[controlOffset + 1u] = 0u;
  if (usable) {
    ${Q.armWGSL}
  } else {
    ${Q.disarmWGSL}
  }`}),g>0){let e=k(`trial-hydraulics`,`float32`,8*f),t=k(`hydraulic-exchange`,`float32`,4*f),a=k(`trial-velocity`,`float32`,2*f),o=k(`trial-state`,`float32`,4*f),s=d.thermalErosion?k(`thermal-transfers`,`float32`,8*f):void 0,c=Q.getGate(0);for(let l=0;l<g;l++){let d=`step-${l}`;z(`${d}-virtual-pipes`,{invocationCount:f,bindings:[A(`bed`,G),A(`water`,v),A(`previousFlux`,S),A(`ledger`,K),A(`settings`,h),M(`trialFlux`,e),M(`flags`,q)],declarations:W+F(`previousFlux`),body:L(me),...c}),z(`${d}-hydraulic-exchange`,{invocationCount:f,bindings:[A(`bed`,G),A(`sediment`,x),A(`ledger`,K),A(`settings`,h),A(`trialFlux`,e),M(`exchange`,t),M(`trialVelocity`,a),M(`flags`,q)],declarations:W+ae+F(`trialFlux`),body:oe,...c}),z(`${d}-remap-sediment`,{invocationCount:f,bindings:[A(`ledger`,K),A(`settings`,h),A(`exchange`,t),A(`trialVelocity`,a),A(`trialFlux`,e),M(`flags`,q),M(`next`,o)],declarations:W+R+se,body:ce,...c}),s&&(z(`${d}-thermal-transfers`,{invocationCount:f,bindings:[A(`ledger`,K),A(`settings`,h),A(`exchange`,t),M(`flags`,q),M(`thermalTransfers`,s)],declarations:W+R,body:le,...c}),z(`${d}-thermal-gather`,{invocationCount:f,bindings:[A(`ledger`,K),A(`settings`,h),A(`thermalTransfers`,s),M(`flags`,q),M(`next`,o)],declarations:U+I,body:ue,...c})),z(`${d}-validate-trial`,{invocationCount:f,bindings:[A(`ledger`,K),A(`next`,o),A(`trialFlux`,e),A(`trialVelocity`,a),M(`flags`,q)],declarations:P+r+j+F(`trialFlux`),body:de,...c});let p=$(`${d}-check-trial`);n(u,p.length===Z.length,`GPUReduction must match the documented 256-row hierarchy and finalizer`);for(let[e,t]of p.entries()){n(u,t.type===`compute`,`GPUReduction step nodes must be compute nodes`);let r=Q.getGate(e+1);O.push({...t,condition:r.condition,resources:[...t.resources??[],...r.extraResources]})}z(`${d}-accept`,{invocationCount:1,bindings:[A(`failure`,J),M(`control`,Y),Q.binding],body:`
  if (control[controlOffset] != 0u) { return; }
  if (failure[failureOffset] != 0u) {
    control[controlOffset] = 1u;
    ${Q.disarmWGSL}
    return;
  }
  control[controlOffset + 1u] += 1u;`}),z(`${d}-commit-state`,{invocationCount:f,bindings:[A(`next`,o),A(`ledger`,K),M(`bed`,G),M(`water`,v),M(`sediment`,x),A(`settings`,h),i(`materialBins`,X,`atomic`)],declarations:V+b,body:fe,...c}),z(`${d}-commit-flow`,{invocationCount:f,bindings:[A(`ledger`,K),A(`trialFlux`,e),A(`trialVelocity`,a),M(`previousFlux`,S),M(`velocity`,C)],declarations:P+F(`trialFlux`),body:pe,...c})}}return z(`accumulate-material`,{invocationCount:f,bindings:[A(`bed`,G),A(`sediment`,x),A(`ledger`,K),A(`settings`,h),i(`materialBins`,X,`atomic`)],declarations:U+b,body:`
  if (!isActive(index) || !hasUsableSpacing(index)) { return; }
  let account = ledgerOffset + 3u * index;
  let initialSediment = ledger[account + 1u];
  let storedSediment = sediment[sedimentOffset + index];
  let area = getCellArea(index);
  accumulateMaterialProduct(INITIAL_MATERIAL, ledger[account], area);
  accumulateMaterialProduct(STORED_MATERIAL, bed[bedOffset + index], area);
  if (isFiniteValue(initialSediment) && isFiniteValue(storedSediment)) {
    accumulateMaterialProduct(INITIAL_MATERIAL, initialSediment, area);
    accumulateMaterialProduct(STORED_MATERIAL, storedSediment, area);
  }`}),z(`publish-material`,{invocationCount:1,bindings:[A(`settings`,h),A(`materialBins`,X),M(`control`,Y),M(`initialMaterial`,T.initialMaterial),M(`storedMaterial`,T.storedMaterial),M(`outflow`,T.outflow),M(`residual`,T.residual)],declarations:H+ee,body:y}),z(`publish-status`,{invocationCount:1,bindings:[A(`control`,Y),M(`complete`,w.complete),M(`approximation`,w.approximation),M(`iterations`,w.iterationCount),M(`validity`,w.validity),M(`massBalanceExceeded`,w.massBalanceExceeded)],body:`
  let usable = control[controlOffset] == 0u;
  let exceeded = control[controlOffset + 2u] != 0u;
  complete[completeOffset] = select(0u, 1u, usable && !exceeded);
  approximation[approximationOffset] = 1u;
  iterations[iterationsOffset] = control[controlOffset + 1u];
  validity[validityOffset] = select(0u, 1u, usable);
  massBalanceExceeded[massBalanceExceededOffset] = select(0u, 1u, exceeded);`}),O}export{k as a,E as i,V as n,A as o,x as r,B as t};