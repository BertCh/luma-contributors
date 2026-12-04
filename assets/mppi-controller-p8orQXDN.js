import{d as e,n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{t as i}from"./gpu-segmented-reduction-CKOHljCl.js";import{n as a}from"./raster-grid-metadata-DO6MhI3g.js";import{a as o,i as s,s as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as y}from"./particle-footprint-parameters-B5MvDCHV.js";import{t as b}from"./reaction-diffusion-grid-B32UFWv_.js";import{t as x}from"./counter-random-stream-kernels-8i3rYjhA.js";import{a as S,p as C,s as w,t as T}from"./wgsl-common-BKrfDSni.js";import{r as E}from"./analysis-validation-error-CvcPbFHS.js";import{n as D}from"./define-run-CmSjKmXo.js";import{Yt as O}from"./entry-preview-BpX85BBF.js";var k=`mppi-controller`,A=8192,j=2**20,M=2**-20,N=1e6;function P(e,t,n){d(e,`stepCount`,t,1,128),d(e,`rolloutCount`,n,1,A)}function F(e,t=new Uint32Array(14)){let{initialPosition:[n,r],goalPosition:[i,a],timeStep:o,maximumVelocity:s,noiseStandardDeviation:c,temperature:l,fieldWeight:u=1,goalWeight:f=1,minimumClearance:p=0,preferredClearance:m=p,seed:g,scenario:_=0}=e,v=k;return E(v,t.length>=14,`destination must contain at least 14 uint32 words`),h(v,`initialPosition[0]`,n),h(v,`initialPosition[1]`,r),h(v,`goalPosition[0]`,i),h(v,`goalPosition[1]`,a),h(v,`timeStep`,o,M),h(v,`maximumVelocity`,s,M,N),c!==0&&E(v,typeof c==`number`&&Math.fround(c)>=M&&Math.fround(c)<=1e6,`noiseStandardDeviation must be zero or in [${M}, ${N}] in float32`),h(v,`temperature`,l,M),h(v,`fieldWeight`,u,0),h(v,`goalWeight`,f,0),h(v,`minimumClearance`,p,0),h(v,`preferredClearance`,m,Math.fround(p)),d(v,`seed`,g,0,4294967295),d(v,`scenario`,_,0,4294967295),new Float32Array(t.buffer,t.byteOffset,12).set([n,r,i,a,o,s,c,l,u,f,p,m]),t[12]=g,t[13]=_,t}function ee(e,t,n){let[r,i,,a,o]=t,s=(e,t,n)=>{let r=Math.abs(e)+Math.abs(t)+n;return Math.abs(e+t-n)+2**-48*r},c=Math.max(s(n[0]*r,n[1]*a,1)+s(n[0]*i,n[1]*o,0),s(n[2]*r,n[3]*a,0)+s(n[2]*i,n[3]*o,1));return E(e,c<=.25,`grid.affine must have an inverse with a float32 packing residual norm at most 0.25`),c/(1-c)*(1+2**-20)}var I=`
${C}

override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const MAXIMUM_STEP_PIXELS = 4.0;
// Uncertainty is capped at 1/8 pixel per endpoint. A closed interval narrower than
// five pixels (four plus two uncertainty margins and local rounding) touches at most six cells.
const MAXIMUM_PIXEL_ERROR = 0.125;
const MAXIMUM_SWEEP_AXIS_CELLS = 6i;
// 16 unit roundoffs cover the short products and sums in float32. The absolute
// floor also covers optional flush-to-zero of subnormals.
const RELATIVE_ROUNDING = ${2**-20};
const MINIMUM_ROUNDING = ${2**-120};

struct PixelOffset {
  position: vec2<f32>,
  error: vec2<f32>,
}

fn isFinitePosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}

fn getWorldRounding(value: vec2<f32>) -> vec2<f32> {
  return abs(value) * RELATIVE_ROUNDING + vec2<f32>(MINIMUM_ROUNDING);
}

fn isSignedAxis(coefficients: vec2<f32>) -> bool {
  let absolute = abs(coefficients);
  return (absolute.x == 1.0 && absolute.y == 0.0) ||
    (absolute.x == 0.0 && absolute.y == 1.0);
}

fn getPixelOffset(world: vec2<f32>, worldError: vec2<f32>) -> PixelOffset {
  let column = vec2<f32>(model[modelOffset], model[modelOffset + 1u]);
  let row = vec2<f32>(model[modelOffset + 2u], model[modelOffset + 3u]);
  let columnTerms = column * world;
  let rowTerms = row * world;
  let position = vec2<f32>(columnTerms.x + columnTerms.y, rowTerms.x + rowTerms.y);
  let magnitudes = vec2<f32>(
    abs(columnTerms.x) + abs(columnTerms.y), abs(rowTerms.x) + abs(rowTerms.y)
  );
  // A signed identity row neither rounds a product nor combines two nonzero terms.
  let arithmeticError = select(
    magnitudes * RELATIVE_ROUNDING + vec2<f32>(MINIMUM_ROUNDING),
    vec2<f32>(0.0), vec2<bool>(isSignedAxis(column), isSignedAxis(row))
  );
  let transformedInputError = vec2<f32>(dot(abs(column), worldError), dot(abs(row), worldError));
  let roundingError = arithmeticError + transformedInputError;
  let magnitudeBound = abs(position) + roundingError;
  let inverseError = model[modelOffset + 11u] * max(magnitudeBound.x, magnitudeBound.y);
  return PixelOffset(position, (roundingError + vec2<f32>(inverseError + MINIMUM_ROUNDING)) *
    (1.0 + RELATIVE_ROUNDING));
}

fn isBoundedPixelOffset(pixel: PixelOffset) -> bool {
  return isFinitePosition(pixel.position) && isFinitePosition(pixel.error) &&
    all(pixel.error <= vec2<f32>(MAXIMUM_PIXEL_ERROR));
}

fn isInsideGrid(anchor: vec2<i32>, pixel: PixelOffset) -> bool {
  if (!isBoundedPixelOffset(pixel)) { return false; }
  let extent = vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT));
  let padding = pixel.error + vec2<f32>(RELATIVE_ROUNDING);
  return all(pixel.position - padding >= vec2<f32>(-anchor)) &&
    all(pixel.position + padding < vec2<f32>(extent - anchor));
}

// The candidate box already overlaps the segment on both coordinate axes.
// Test the remaining separating axis, perpendicular to the segment, against
// a cell enlarged in both coordinates to include the endpoint uncertainty.
fn mayTouchCell(
  first: vec2<f32>, second: vec2<f32>, cell: vec2<i32>, padding: vec2<f32>
) -> bool {
  let displacement = second - first;
  let fromStart = vec2<f32>(cell) + vec2<f32>(0.5) - first;
  let firstProduct = displacement.x * fromStart.y;
  let secondProduct = displacement.y * fromStart.x;
  let radius = dot(abs(displacement.yx), vec2<f32>(0.5) + padding);
  let rounding = RELATIVE_ROUNDING * (1.0 + abs(firstProduct) + abs(secondProduct) + radius);
  return abs(firstProduct - secondProduct) <= radius + rounding;
}

fn isSweepPassable(
  anchor: vec2<i32>, first: PixelOffset, second: PixelOffset, clearance: f32
) -> bool {
  if (!isInsideGrid(anchor, first) || !isInsideGrid(anchor, second)) { return false; }
  let padding = max(first.error, second.error) + vec2<f32>(RELATIVE_ROUNDING);
  let extent = vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT));
  let lower = max(-anchor,
    vec2<i32>(ceil(min(first.position, second.position) - padding)) - vec2<i32>(1));
  let upper = min(extent - vec2<i32>(1) - anchor,
    vec2<i32>(floor(max(first.position, second.position) + padding)));
  for (var rowOffset = 0i; rowOffset < MAXIMUM_SWEEP_AXIS_CELLS; rowOffset += 1i) {
    let row = lower.y + rowOffset;
    if (row > upper.y) { break; }
    for (var columnOffset = 0i; columnOffset < MAXIMUM_SWEEP_AXIS_CELLS; columnOffset += 1i) {
      let column = lower.x + columnOffset;
      if (column > upper.x) { break; }
      let cell = vec2<i32>(column, row);
      if (mayTouchCell(first.position, second.position, cell, padding) &&
          !isPassable(readCellValue(vec2<u32>(anchor + cell)), clearance)) {
        return false;
      }
    }
  }
  return true;
}
`,L=`override ROLLOUT_COUNT: u32;`,R=`const SUM_PREFIX_LENGTH = 3u;`,z=`
fn getSetting(word: u32) -> f32 {
  return bitcast<f32>(settings[settingsOffset + word]);
}
`;function te(e){return`
${L}
override STEP_COUNT: u32;
${z}
${x}
${w}
${S}
${I}

const MINIMUM_POSITIVE = ${M};
const MAXIMUM_VELOCITY = ${N}.0;
// Application-specific draw tags in the registered counterRandomStream purpose.
const VELOCITY_X_DRAW = 0x4d505000u;
const VELOCITY_Y_DRAW = 0x4d505001u;

fn readCellValue(cell: vec2<u32>) -> f32 {
  let rowIndex = cell.y * GRID_WIDTH + cell.x;
  ${e.hasValidity?`if (fieldValidity[fieldValidityOffset + rowIndex] == 0u) { return -1.0; }`:``}
  let rawValue = fieldValues[fieldValuesOffset + rowIndex];
  if (!isFiniteValue(rawValue)${e.hasNoData?` || rawValue == model[modelOffset + 8u]`:``}) {
    return -1.0;
  }
  let value = rawValue * model[modelOffset + 6u] + model[modelOffset + 7u];
  return select(-1.0, value, isFiniteValue(value) && value >= 0.0);
}

fn isPassable(value: f32, clearance: f32) -> bool {
  ${e.distanceField?`return value > clearance;`:`return value >= 0.0;`}
}

fn getFieldCost(value: f32, preferredClearance: f32) -> f32 {
  ${e.distanceField?`let shortfall = max(0.0, preferredClearance - value); return shortfall * shortfall;`:`return value;`}
}
`}function ne(e){return`
  // Keep the running, terminal and likelihood terms separate until the common costs are removed.
  let initialPosition = vec2<f32>(getSetting(0u), getSetting(1u));
  let goalPosition = vec2<f32>(getSetting(2u), getSetting(3u));
  let timeStep = getSetting(4u);
  let maximumVelocity = getSetting(5u);
  let noiseScale = getSetting(6u);
  let temperature = getSetting(7u);
  let fieldWeight = getSetting(8u);
  let goalWeight = getSetting(9u);
  let minimumClearance = getSetting(10u);
  let preferredClearance = getSetting(11u);
  let seed = settings[settingsOffset + 12u];
  let scenario = settings[settingsOffset + 13u];
  let origin = vec2<f32>(model[modelOffset + 4u], model[modelOffset + 5u]);
  let bound = vec2<f32>(maximumVelocity);
  let missing = getQuietNaN();
  let worldFromOrigin = initialPosition - origin;
  let originError = vec2<f32>(model[modelOffset + 9u], model[modelOffset + 10u]);
  let originSubtractionError = select(
    getWorldRounding(worldFromOrigin), vec2<f32>(MINIMUM_ROUNDING), origin == vec2<f32>(0.0));
  var pixel = getPixelOffset(worldFromOrigin, originError + originSubtractionError);
  var anchor = vec2<i32>(0);
  var admissible = isFinitePosition(worldFromOrigin) && isFinitePosition(goalPosition) &&
    isBoundedPixelOffset(pixel) && all(pixel.position >= vec2<f32>(0.0)) &&
    all(pixel.position < vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT))) &&
    isFiniteValue(timeStep) && timeStep >= MINIMUM_POSITIVE &&
    isFiniteValue(maximumVelocity) && maximumVelocity >= MINIMUM_POSITIVE && maximumVelocity <= MAXIMUM_VELOCITY &&
    isFiniteValue(noiseScale) &&
    (noiseScale == 0.0 || (noiseScale >= MINIMUM_POSITIVE && noiseScale <= MAXIMUM_VELOCITY)) &&
    isFiniteValue(temperature) && temperature >= MINIMUM_POSITIVE &&
    isFiniteValue(fieldWeight) && fieldWeight >= 0.0 &&
    isFiniteValue(goalWeight) && goalWeight >= 0.0 &&
    isFiniteValue(minimumClearance) && minimumClearance >= 0.0 &&
    isFiniteValue(preferredClearance) && preferredClearance >= minimumClearance;
  if (admissible) {
    anchor = vec2<i32>(floor(pixel.position));
    pixel.position -= vec2<f32>(anchor);
    admissible = isSweepPassable(anchor, pixel, pixel, minimumClearance);
  }
  ${e?`
  let trajectoryBase = trajectoriesOffset + 2u * index * (STEP_COUNT + 1u);
  trajectories[trajectoryBase] = select(missing, initialPosition.x, admissible);
  trajectories[trajectoryBase + 1u] = select(missing, initialPosition.y, admissible);
  `:``}
  var displacement = vec2<f32>(0.0);
  var runningEnergy = 0.0;
  var likelihood = 0.0;
  var referenceCellCost = 0.0;
  if (admissible && fieldWeight > 0.0) {
    referenceCellCost = getFieldCost(readCellValue(vec2<u32>(anchor)), preferredClearance);
  }
  let runningScale = timeStep * fieldWeight;
  var step = 0u;
  for (; step < STEP_COUNT && admissible; step += 1u) {
    let controlRow = controlsOffset + 2u * step;
    let inputControl = vec2<f32>(controls[controlRow], controls[controlRow + 1u]);
    if (!isFinitePosition(inputControl)) { admissible = false; break; }
    let nominal = clamp(inputControl, -bound, bound);
    var proposed = nominal;
    var correction = 0.0;
    if (noiseScale > 0.0) {
      let standardNoise = vec2<f32>(
        counterRandomNormal(CounterRandomKey(seed, scenario, index, step, VELOCITY_X_DRAW)),
        counterRandomNormal(CounterRandomKey(seed, scenario, index, step, VELOCITY_Y_DRAW))
      );
      proposed += noiseScale * standardNoise;
      // log(q/p) for Gaussian means nominal and zero, omitting the common
      // |nominal|^2 / (2 * noiseScale^2) since it cancels in normalized weights.
      correction = dot(nominal, standardNoise) / noiseScale;
    }
    let velocity = clamp(proposed, -bound, bound);
    let worldStep = timeStep * velocity;
    let pixelStep = getPixelOffset(worldStep, getWorldRounding(worldStep));
    let nextPixel = PixelOffset(pixel.position + pixelStep.position,
      (pixel.error + pixelStep.error + vec2<f32>(RELATIVE_ROUNDING)) * (1.0 + RELATIVE_ROUNDING));
    let nextDisplacement = displacement + worldStep;
    let worldPosition = initialPosition + nextDisplacement;
    if (!isFinitePosition(worldPosition) || any(abs(pixelStep.position) > vec2<f32>(MAXIMUM_STEP_PIXELS)) ||
        !isSweepPassable(anchor, pixel, nextPixel, minimumClearance)) {
      admissible = false;
      break;
    }
    let anchorStep = vec2<i32>(floor(nextPixel.position));
    let nextAnchor = anchor + anchorStep;
    likelihood += correction;
    if (fieldWeight > 0.0) {
      let cellCost = getFieldCost(readCellValue(vec2<u32>(nextAnchor)), preferredClearance);
      // Unscaled weighted products must be finite in float32 even when division would rescue them.
      if (!isFiniteValue(runningScale) || !isFiniteValue(runningScale * cellCost)) {
        admissible = false;
        break;
      }
      runningEnergy += (runningScale * (cellCost - referenceCellCost)) / temperature;
    }
    if (!isFiniteValue(runningEnergy) || !isFiniteValue(likelihood)) { admissible = false; break; }
    let controlIndex = proposalsOffset + 2u * (step * ROLLOUT_COUNT + index);
    proposals[controlIndex] = proposed.x;
    proposals[controlIndex + 1u] = proposed.y;
    displacement = nextDisplacement;
    anchor = nextAnchor;
    pixel = PixelOffset(nextPixel.position - vec2<f32>(anchorStep), nextPixel.error);
    ${e?`
    let positionIndex = trajectoryBase + 2u * (step + 1u);
    trajectories[positionIndex] = worldPosition.x;
    trajectories[positionIndex + 1u] = worldPosition.y;
    `:``}
  }
  ${e?`
  for (var unwrittenStep = step; unwrittenStep < STEP_COUNT; unwrittenStep += 1u) {
    let positionIndex = trajectoryBase + 2u * (unwrittenStep + 1u);
    trajectories[positionIndex] = missing;
    trajectories[positionIndex + 1u] = missing;
  }
  `:``}
  var terminalEnergy = 0.0;
  if (admissible && goalWeight > 0.0) {
    let difference = (initialPosition - goalPosition) + displacement;
    let weightedTerminal = goalWeight * dot(difference, difference);
    admissible = isFiniteValue(weightedTerminal);
    terminalEnergy = weightedTerminal / temperature;
  }
  admissible = admissible && isFiniteValue(terminalEnergy);
  scoreParts[scorePartsOffset + index] = select(0xffffffffu, getOrderedKey(runningEnergy), admissible);
  scoreParts[scorePartsOffset + ROLLOUT_COUNT + index] = select(0xffffffffu, getOrderedKey(terminalEnergy), admissible);
  scoreParts[scorePartsOffset + 2u * ROLLOUT_COUNT + index] = bitcast<u32>(likelihood);
`}var re=`
${L}
${T}
${S}
${C}
`,ie=`
  let runningKey = scoreParts[scorePartsOffset + index];
  var scoreKey = 0xffffffffu;
  if (runningKey != 0xffffffffu) {
    let terminalKey = scoreParts[scorePartsOffset + ROLLOUT_COUNT + index];
    let likelihood = bitcast<f32>(scoreParts[scorePartsOffset + 2u * ROLLOUT_COUNT + index]);
    let running = decodeOrderedKey(runningKey) - decodeOrderedKey(costMinima[costMinimaOffset]);
    let terminal = decodeOrderedKey(terminalKey) - decodeOrderedKey(costMinima[costMinimaOffset + 1u]);
    let energy = (running + terminal) + likelihood;
    if (isFiniteValue(energy)) { scoreKey = getOrderedKey(energy); }
  }
  scores[scoresOffset + index] = scoreKey;
`,ae=`
${L}
${R}
${T}
${C}
`,oe=`
  let rollout = index % ROLLOUT_COUNT;
  let groupIndex = index / ROLLOUT_COUNT;
  let scoreKey = scores[scoresOffset + rollout];
  let admissible = scoreKey != 0xffffffffu;
  var weight = 0.0;
  if (admissible) {
    let exponent = decodeOrderedKey(minimumScore[minimumScoreOffset]) - decodeOrderedKey(scoreKey);
    if (isFiniteValue(exponent)) {
      weight = exp(min(0.0, exponent));
    }
  }
  if (groupIndex == 0u) {
    contributions[contributionsOffset + rollout] = weight;
    contributions[contributionsOffset + ROLLOUT_COUNT + rollout] = weight * weight;
    contributions[contributionsOffset + 2u * ROLLOUT_COUNT + rollout] = select(0.0, 1.0, admissible);
    return;
  }
  let controlComponent = proposalsOffset + 2u * ((groupIndex - 1u) * ROLLOUT_COUNT + rollout);
  let contributionIndex = contributionsOffset + (SUM_PREFIX_LENGTH + 2u * (groupIndex - 1u)) * ROLLOUT_COUNT + rollout;
  var weightedControl = vec2<f32>(0.0);
  if (weight > 0.0) {
    weightedControl = weight * vec2<f32>(proposals[controlComponent], proposals[controlComponent + 1u]);
  }
  contributions[contributionIndex] = weightedControl.x;
  contributions[contributionIndex + ROLLOUT_COUNT] = weightedControl.y;
`,se=`
  let mass = sums[sumsOffset];
  let complete = mass > 0.0;
  var normalizedWeight = 0.0;
  if (complete) {
    normalizedWeight = contributions[contributionsOffset + index] / mass;
  }
  weights[weightsOffset + index] = normalizedWeight;
  if (index == 0u) {
    let admissibleCount = u32(sums[sumsOffset + 2u]);
    var support = 0.0;
    if (complete) {
      support = clamp(mass * mass / sums[sumsOffset + 1u], 1.0, f32(admissibleCount));
    }
    effectiveSupport[effectiveSupportOffset] = support;
    resultComplete[resultCompleteOffset] = select(0u, 1u, complete);
    invalidCount[invalidCountOffset] = ROLLOUT_COUNT - admissibleCount;
    approximation[approximationOffset] = select(0u, 1u, complete);
  }
`,ce=`
${R}
${z}
${w}
`,le=`
  let mass = sums[sumsOffset];
  var control = vec2<f32>(getQuietNaN());
  if (mass > 0.0) {
    let bound = vec2<f32>(getSetting(5u));
    let sumIndex = sumsOffset + SUM_PREFIX_LENGTH + 2u * index;
    control = clamp(vec2<f32>(sums[sumIndex], sums[sumIndex + 1u]) / mass, -bound, bound);
  }
  updatedControls[updatedControlsOffset + 2u * index] = control.x;
  updatedControls[updatedControlsOffset + 2u * index + 1u] = control.y;
`,B=`GPUMPPIController`,V=256,ue=[`complete`,`invalidCount`,`approximation`],de=class{id;estimatedCommandNodeCount=12;props;model;constructor(e){let r=t(e,[`id`,`grid`,`spatialContext`,`field`,`fieldMode`,`stepCount`,`rolloutCount`,`controls`,`parameters`,`output`]),i=r.id??`mppi-controller`;this.id=i;let o=a(r.grid),c=t(r.field,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),l=t(c.storage,[`kind`,`values`]),_=t(r.output,[`controls`,`weights`,`effectiveSupport`,`trajectories`,`status`]),v=n(i,_.status,ue);b(i,o.coordinateReferenceSystem,r.spatialContext);let x={...r,grid:o,field:{...c,storage:l},output:{..._,status:v}};this.props=x;let{stepCount:S,rolloutCount:C,fieldMode:w}=x;P(i,S,C),d(i,`grid.width`,o.width,1,j),d(i,`grid.height`,o.height,1,j),d(i,`grid cell count`,o.width*o.height,1,4294967295),E(i,o.pixelInterpretation===`area`,`grid.pixelInterpretation must be 'area'`),E(i,w===`cost`||w===`distance`,`fieldMode must be 'cost' or 'distance'`),E(i,c.format===`float32`&&l.kind===`buffer`,`field must be a float32 buffer band`),E(i,typeof c.id==`string`&&c.id.length>0,`field.id must be a nonempty string`);let T=y(i,o.affine),D=ee(i,o.affine,T);h(i,`grid.affine[2]`,o.affine[2]),h(i,`grid.affine[5]`,o.affine[5]);let O=Math.abs(o.affine[2])<2**-126?0:Math.fround(o.affine[2]),k=Math.abs(o.affine[5])<2**-126?0:Math.fround(o.affine[5]);h(i,`field.scale`,c.scale??1),h(i,`field.offset`,c.offset??0);let A=c.noDataValue;A!==void 0&&E(i,typeof A==`number`&&(!Number.isFinite(A)||Number.isFinite(Math.fround(A))),`field.noDataValue must be representable in float32`),this.model=Float32Array.of(...T,O,k,c.scale??1,c.offset??0,A??NaN,Math.abs(o.affine[2]-O)*(1+2**-20),Math.abs(o.affine[5]-k)*(1+2**-20),D);let M=o.width*o.height,N=[[`field.storage.values`,l.values,`float32`,M],...c.validity?[[`field.validity`,c.validity,`uint32`,M]]:[],[`controls`,x.controls,`float32x2`,S],[`parameters`,x.parameters,`uint32`,14],[`output.controls`,_.controls,`float32x2`,S],[`output.weights`,_.weights,`float32`,C],[`output.effectiveSupport`,_.effectiveSupport,`float32`,1],..._.trajectories?[[`output.trajectories`,_.trajectories,`float32x2`,C*(S+1)]]:[],[`output.status.complete`,v.complete,`uint32`,1],[`output.status.invalidCount`,v.invalidCount,`uint32`,1],[`output.status.approximation`,v.approximation,`uint32`,1]];for(let[e,t,n,r]of N)f(t,[n],`${i} ${e}`,i),u(i,e,t,r);let F=H(x),I=U(x.output);m(i,I,F),g(i,I,F),s(i,I,{separateDispatches:!0}),s(i,{"output.weights":_.weights,"output.effectiveSupport":_.effectiveSupport,"output.status.complete":v.complete,"output.status.invalidCount":v.invalidCount,"output.status.approximation":v.approximation}),p(i,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:a}=this,{controls:s,parameters:u,field:d,fieldMode:f,grid:p,output:m,rolloutCount:h,stepCount:g}=a,{limits:y}=t.device;o(t,n,{...H(a),...U(m)}),E(n,y.maxComputeWorkgroupSizeX>=V&&y.maxComputeInvocationsPerWorkgroup>=V,`rollout reductions require ${V} invocations per workgroup in X`);let b=Math.max(7,6+Number(!!d.validity)+Number(!!m.trajectories));E(n,y.maxStorageBuffersPerShaderStage>=b,`field and output ports require a device with ${b} storage bindings per stage`);let x=3+2*g,S=x*h;l(t.device,n,`contribution scratch`,S*Float32Array.BYTES_PER_ELEMENT,`reduce stepCount or rolloutCount`),l(t.device,n,`segment offsets`,(x+1)*Uint32Array.BYTES_PER_ELEMENT,`reduce stepCount`);let C=c(t,`${n}-model`,this.model),w=c(t,`${n}-segments`,Uint32Array.from({length:x+1},(e,t)=>t*h)),T=e(t,`${n}-score-parts`,`uint32`,3*h),D=t.createDataView(T.buffer,{format:`uint32`,length:2*h}),O=t.createDataView(w.parameters.buffer,{format:`uint32`,length:3}),k=e(t,`${n}-cost-minima`,`uint32`,2),A=e(t,`${n}-scores`,`uint32`,h),j=e(t,`${n}-minimum-score`,`uint32`,1),M=e(t,`${n}-proposals`,`float32x2`,g*h),N=e(t,`${n}-contributions`,`float32`,S),P=e(t,`${n}-sums`,`float32`,x),F={ROLLOUT_COUNT:h},ee=new i({id:`${n}-minimize-cost-components`,input:D,segmentOffsets:O,output:k,operation:`min`}),I=new r({id:`${n}-minimize-score`,input:A,output:j,operation:`min`}),R=new i({id:`${n}-sum-contributions`,input:N,segmentOffsets:w.parameters,output:P,operation:`sum`});return[...C.nodes,...w.nodes,v(t,{id:`${n}-integrate`,operation:B,variant:`integrate`,invocationCount:h,constants:{...F,STEP_COUNT:g,GRID_WIDTH:p.width,GRID_HEIGHT:p.height},bindings:[_(`settings`,u),_(`model`,C.parameters),_(`controls`,s),_(`fieldValues`,d.storage.values),...d.validity?[_(`fieldValidity`,d.validity)]:[],_(`proposals`,M,`read_write`),_(`scoreParts`,T,`read_write`),...m.trajectories?[_(`trajectories`,m.trajectories,`read_write`)]:[]],declarations:te({distanceField:f===`distance`,hasValidity:!!d.validity,hasNoData:Number.isFinite(d.noDataValue)}),body:ne(!!m.trajectories)}),...ee.getCommandNodes(t),v(t,{id:`${n}-center-scores`,operation:B,variant:`center-scores`,invocationCount:h,constants:F,bindings:[_(`scoreParts`,T),_(`costMinima`,k),_(`scores`,A,`read_write`)],declarations:re,body:ie}),...I.getCommandNodes(t),v(t,{id:`${n}-weight-contributions`,operation:B,variant:`weight-contributions`,invocationCount:(g+1)*h,constants:F,bindings:[_(`scores`,A),_(`minimumScore`,j),_(`proposals`,M),_(`contributions`,N,`read_write`)],declarations:ae,body:oe}),...R.getCommandNodes(t),v(t,{id:`${n}-publish-weights`,operation:B,variant:`publish-weights`,invocationCount:h,constants:F,bindings:[_(`contributions`,N),_(`sums`,P),_(`weights`,m.weights,`read_write`),_(`effectiveSupport`,m.effectiveSupport,`read_write`),_(`resultComplete`,m.status.complete,`read_write`),_(`invalidCount`,m.status.invalidCount,`read_write`),_(`approximation`,m.status.approximation,`read_write`)],declarations:L,body:se}),v(t,{id:`${n}-publish-controls`,operation:B,variant:`publish-controls`,invocationCount:g,bindings:[_(`settings`,u),_(`sums`,P),_(`updatedControls`,m.controls,`read_write`)],declarations:ce,body:le})]}};function H(e){return{controls:e.controls,parameters:e.parameters,"field.storage.values":e.field.storage.values,"field.validity":e.field.validity}}function U(e){return{"output.controls":e.controls,"output.weights":e.weights,"output.effectiveSupport":e.effectiveSupport,"output.trajectories":e.trajectories,"output.status.complete":e.status.complete,"output.status.invalidCount":e.status.invalidCount,"output.status.approximation":e.status.approximation}}var W=8,G=7,K=10,q=8,J=16,Y=1,X=5,Z=257,Q=[11.25,4.375],$=[20.5,5.375],fe=D({parameters:O,createInputs({world:e,seed:t}){let n=Float32Array.from({length:56},(e,t)=>1+t%5*.25),r=new Uint32Array(n.length).fill(1);return n[26]=0,n[34]=-99,n[20]=10,r[20]=0,n[28]=NaN,{world:e,seed:t,clearance:n,validity:r,display:n.map((e,t)=>r[t]&&Number.isFinite(e)&&e!==-99?.5*e+.125:0),goalPosition:$}},build(e,t){let n=e.upload(`clearance`,`float32`,t.clearance),r=e.upload(`validity`,`uint32`,t.validity),i=e.upload(`nominal`,`float32x2`,Float32Array.of(2,0,2,0,2,0,2,0,2,0)),a=e.allocate(`settings`,`uint32`,14),o=e.upload(`display-clearance`,`float32`,t.display),s=e.allocate(`updated-controls`,`float32x2`,X),c=e.allocate(`weights`,`float32`,Z),l=e.allocate(`trajectories`,`float32x2`,Z*6),u=e.allocate(`effective-support`,`float32`,1),d=e.allocate(`complete`,`uint32`,1),f=e.allocate(`invalid-count`,`uint32`,1),p=e.allocate(`approximation`,`uint32`,1);return e.graph.add(new de({grid:{width:W,height:G,affine:[2,0,K,0,-1,q],pixelInterpretation:`area`},field:{id:`clearance`,format:`float32`,storage:{kind:`buffer`,values:n.view},validity:r.view,scale:.5,offset:.125,noDataValue:-99},fieldMode:`distance`,stepCount:X,rolloutCount:Z,controls:i.view,parameters:a.view,output:{controls:s.view,weights:c.view,effectiveSupport:u.view,trajectories:l.view,status:{complete:d.view,invalidCount:f.view,approximation:p.view}}})),{outputs:{display:o,weights:c,trajectories:l,support:u,complete:d},update:({temperature:e,noiseStandardDeviation:n})=>a.write(F({initialPosition:Q,goalPosition:t.goalPosition,timeStep:.75,maximumVelocity:2.5,noiseStandardDeviation:n,temperature:e,minimumClearance:.25,preferredClearance:1,fieldWeight:.75,goalWeight:.375,seed:t.seed>>>0,scenario:2309737967}))}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a]=await Promise.all([n(t.trajectories),n(t.weights)]),o=new Float32Array(i.buffer,i.byteOffset,2*Z*6),s=new Float32Array(a.buffer,a.byteOffset,Z),c=[],l=[];for(let t=0;t<Z;t++){let n=2*t*6;for(let r=0;r<X;r++){let i=n+2*r,a=i+2;if(!Number.isFinite(o[i])||!Number.isFinite(o[a]))break;c.push((o[i]-K)/J*e.world.width,(o[i+1]-Y)/G*e.world.height,(o[a]-K)/J*e.world.width,(o[a+1]-Y)/G*e.world.height),l.push(s[t])}}return c.length===0?null:{segments:r(`rollout-segments`,`float32x4`,Float32Array.from(c)),weights:r(`segment-weights`,`float32`,Float32Array.from(l))}},draw:({outputs:e,extra:t})=>[{layer:`raster`,context:!0,values:e.display,columns:W,rows:G,range:[0,1.25]},...t?[{layer:`lines`,segments:t.segments,alpha:.14,radius:.7},{layer:`lines`,segments:t.segments,segmentValues:t.weights,range:[0,.04],fade:!0,radius:1.25}]:[]],interaction:{kind:`place`,hint:`move the goal`,rest:[($[0]-K)/J,(q-$[1])/G],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=[K+e.unitX*J,q-e.unitY*G],o=a[0]!==t.goalPosition[0]||a[1]!==t.goalPosition[1];t.goalPosition=a;let s=i(n.complete)?.[0],c=i(n.support)?.[0];return{rerun:o,glyphs:[{shape:`dot`,at:[(Q[0]-K)/J*r.width,(Q[1]-Y)/G*r.height]},{shape:`crosshair`,at:[e.x,e.y]}],readout:s===0?`No admissible rollout`:c===void 0?`goalPosition`:`Effective support ${c.toFixed(1)}`}}},caption:`Brighter paths carry more weight. Faint paths include rejected prefixes.`});export{fe as default};