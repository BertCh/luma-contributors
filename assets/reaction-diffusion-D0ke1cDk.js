import{D as e,I as t,N as n,O as r,_ as i,j as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{c as l,i as u,m as d}from"./raster-band-utils-CSuUYOxG.js";import{t as f}from"./reaction-diffusion-grid-B32UFWv_.js";import{d as p,n as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,n as g}from"./raster-grid-metadata-DO6MhI3g.js";import{r as _}from"./raster-storage-preflight-7PdhsIKy.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{d as y,o as ee,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as x}from"./wgsl-common-BKrfDSni.js";import{t as S}from"./gpu-raster-grid-Czdi1kaA.js";import{n as C}from"./define-run-CmSjKmXo.js";import{B as w,V as T}from"./pointer-overlay-BrluZLp7.js";import{t as E}from"./channel-BRqBNcsA.js";import{yc as D}from"./entry-preview-BpX85BBF.js";import{t as O}from"./bands-B1XJ904f.js";var k=2**24,A=2048,j=2**120,M=1,N=2**-126,P={timeStep:0,diffusionU:1,diffusionV:2,feed:3,kill:4,inverseColumnSpacingSquared:5,inverseRowSpacingSquared:6},F=`reaction-diffusion`;function I(e,t,n){let{timeStep:r,diffusionU:i,diffusionV:a,feed:o=.02,kill:c=.059}=e;s(F,`timeStep`,r,N,M),s(F,`diffusionU`,i,0),s(F,`diffusionV`,a,0),s(F,`feed`,o,0,1),s(F,`kill`,c,0,1),t&&h(F,t);let[l,u]=R(F,t,n);return new Float32Array([r,i,a,o,c,l,u])}function L(e,t,n,r,i){s(e,`maximumTimeStep`,t,N,M),s(e,`maximumDiffusivity`,n,0);let[a,o]=R(e,r,i),l=Math.fround(t),u=Math.fround(n),d=l*u*a,f=l*u*o;return c(e,d+f<=.5&&Math.fround(d)+Math.fround(f)<=.5,`maximumTimeStep and maximumDiffusivity must satisfy the explicit diffusion limit dt · D · (1/columnSpacing² + 1/rowSpacing²) ≤ 0.5`),{timeStep:l,diffusivity:u,maximumInverseColumnSpacingSquared:a,maximumInverseRowSpacingSquared:o}}function R(e,t,n){if(f(e,t?.coordinateReferenceSystem,n),!t)return[1,1];d(e,t);let[r,i,,a,o]=t.affine,c=Math.fround(1/Math.hypot(r,a)**2),l=Math.fround(1/Math.hypot(i,o)**2);return s(e,`grid.affine inverse squared column spacing`,c,N),s(e,`grid.affine inverse squared row spacing`,l,N),[c,l]}function z(e,t,n=[]){i(F,`width`,e,1,k),i(F,`height`,t,1,k),i(F,`width × height`,e*t,1,k);let r=Math.ceil(Math.hypot(e-1,t-1));for(let a of n)i(F,`seed.column`,a.column,0,e-1),i(F,`seed.row`,a.row,0,t-1),i(F,`seed.radius`,a.radius,0,r);let a=new Float32Array(2*e*t);for(let e=0;e<a.length;e+=2)a[e]=1;for(let{column:r,row:i,radius:o}of n){let n=Math.min(t-1,i+o),s=Math.min(e-1,r+o);for(let t=Math.max(0,i-o);t<=n;t++)for(let n=Math.max(0,r-o);n<=s;n++)if((n-r)**2+(t-i)**2<=o**2){let r=2*(t*e+n);a[r]=.5,a[r+1]=.25}}return a}var B=`GPUReactionDiffusion`,V=64,H=`
${x}
fn isUsableConcentration(word: u32) -> bool {
  const maximumConcentration = 0x1p${Math.log2(j)}f;
  // Float comparisons may flush subnormals. Only the negative-zero word may have its sign set.
  return word <= bitcast<u32>(maximumConcentration) || word == 0x80000000u;
}
fn isUsableState(words: vec2<u32>) -> bool {
  return isUsableConcentration(words.x) && isUsableConcentration(words.y);
}
fn isUsableRate(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= 1.0;
}
`,U=`
struct ReactionDiffusionFactor {
  fraction: f32,
  exponent: i32,
}

fn splitReactionDiffusionFactor(value: f32, bits: u32) -> ReactionDiffusionFactor {
  if (bits < 0x00800000u) {
    // frexp is defined for normal values only. Convert the nonzero subnormal significand
    // as a small integer and account for its 2^-149 unit in the exponent.
    let parts = frexp(f32(bits));
    return ReactionDiffusionFactor(parts.fract, parts.exp - 149);
  }
  let parts = frexp(value);
  return ReactionDiffusionFactor(parts.fract, parts.exp);
}

fn getReactionDiffusionProduct(factors: vec4<f32>) -> f32 {
  let bits = bitcast<vec4<u32>>(factors) & vec4<u32>(0x7fffffffu);
  if (any(bits == vec4<u32>(0u))) { return 0.0; }
  // Every intermediate and final product is normal in this common range, in any order.
  if (all(factors >= vec4<f32>(0x1p-24f)) && all(factors <= vec4<f32>(0x1p24f))) {
    return (factors.x * factors.y) * (factors.z * factors.w);
  }
  let first = splitReactionDiffusionFactor(factors.x, bits.x);
  let second = splitReactionDiffusionFactor(factors.y, bits.y);
  let third = splitReactionDiffusionFactor(factors.z, bits.z);
  let fourth = splitReactionDiffusionFactor(factors.w, bits.w);
  let product = frexp((first.fraction * second.fraction) * (third.fraction * fourth.fraction));
  let exponent = first.exponent + second.exponent + third.exponent + fourth.exponent + product.exp;
  if (exponent > 124) { return 0x1p124f; }
  if (exponent < -125) { return 0.0; }
  return ldexp(product.fract, exponent);
}
`,te=`
override WIDTH: i32;
override HEIGHT: i32;
override PERIODIC: bool;
${H}
${U}
var<workgroup> workgroupFailed: atomic<u32>;

fn getNeighbor(column: i32, row: i32, center: vec2<f32>) -> vec2<f32> {
  var neighborColumn = column;
  var neighborRow = row;
  if (PERIODIC) {
    neighborColumn = (column + WIDTH) % WIDTH;
    neighborRow = (row + HEIGHT) % HEIGHT;
  } else if (column < 0 || row < 0 || column >= WIDTH || row >= HEIGHT) {
    return center;
  }
  let cell = u32(neighborRow * WIDTH + neighborColumn);
  if (!cellIncluded(cell)) { return center; }
  let word = currentOffset + 2u * cell;
  return bitcast<vec2<f32>>(vec2<u32>(current[word], current[word + 1u]));
}

fn getWeightedNeighbor(
  weight: vec2<f32>, neighbor: vec2<f32>, timeStep: f32, diffusivity: vec2<f32>, metric: f32
) -> vec2<f32> {
  var weighted = weight * neighbor;
  // A nonzero coefficient can underflow even though its product with the neighbor is normal.
  // In that case, combine all four factors before scaling back to a concentration.
  if (weight.x == 0.0 && (bitcast<u32>(diffusivity.x) & 0x7fffffffu) != 0u) {
    weighted.x = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusivity.x, metric, neighbor.x));
  }
  if (weight.y == 0.0 && (bitcast<u32>(diffusivity.y) & 0x7fffffffu) != 0u) {
    weighted.y = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusivity.y, metric, neighbor.y));
  }
  return weighted;
}

fn getRetainedCenter(center: f32, diffusionWeight: f32, timeStep: f32, lossRate: f32) -> f32 {
  if (diffusionWeight == 0.0) {
    // At the diffusion limit a tiny loss coefficient can still remove a normal concentration.
    return -getReactionDiffusionProduct(vec4<f32>(timeStep, lossRate, center, 1.0));
  }
  let retainedWeight = fma(-timeStep, lossRate, diffusionWeight);
  return sign(retainedWeight) *
    getReactionDiffusionProduct(vec4<f32>(abs(retainedWeight), center, 1.0, 1.0));
}

fn advanceCell(cell: u32) -> bool {
  let currentWord = currentOffset + 2u * cell;
  let nextWord = nextStateOffset + 2u * cell;
  let raw = vec2<u32>(current[currentWord], current[currentWord + 1u]);
  if (!cellIncluded(cell)) {
    nextState[nextWord] = raw.x;
    nextState[nextWord + 1u] = raw.y;
    return false;
  }

  let center = bitcast<vec2<f32>>(raw);
  let column = i32(cell) % WIDTH;
  let row = i32(cell) / WIDTH;
  let left = getNeighbor(column - 1, row, center);
  let right = getNeighbor(column + 1, row, center);
  let above = getNeighbor(column, row - 1, center);
  let below = getNeighbor(column, row + 1, center);
  let timeStep = coefficients[coefficientsOffset];
  let columnWeight = vec2<f32>(coefficients[coefficientsOffset + 1u], coefficients[coefficientsOffset + 2u]);
  let rowWeight = vec2<f32>(coefficients[coefficientsOffset + 3u], coefficients[coefficientsOffset + 4u]);
  let diffusivity = vec2<f32>(coefficients[coefficientsOffset + 5u], coefficients[coefficientsOffset + 6u]);
  let columnMetric = coefficients[coefficientsOffset + 7u];
  let rowMetric = coefficients[coefficientsOffset + 8u];
  // A face with the same concentration has exactly zero flux. Keep its weight in
  // the center coefficient, including reflected faces at edges and masks.
  let zero = vec2<f32>(0.0);
  let leftDiffers = left != center;
  let rightDiffers = right != center;
  let aboveDiffers = above != center;
  let belowDiffers = below != center;
  let columnOutflow = select(zero, columnWeight, leftDiffers) + select(zero, columnWeight, rightDiffers);
  let rowOutflow = select(zero, rowWeight, aboveDiffers) + select(zero, rowWeight, belowDiffers);
  // Subtract the greater axis outflow first to preserve the residual near the CFL limit.
  let centerWeight = max(zero,
    (vec2<f32>(1.0) - max(columnOutflow, rowOutflow)) - min(columnOutflow, rowOutflow));
  let incoming =
    getWeightedNeighbor(columnWeight, select(zero, left, leftDiffers), timeStep, diffusivity, columnMetric)
    + getWeightedNeighbor(columnWeight, select(zero, right, rightDiffers), timeStep, diffusivity, columnMetric)
    + getWeightedNeighbor(rowWeight, select(zero, above, aboveDiffers), timeStep, diffusivity, rowMetric)
    + getWeightedNeighbor(rowWeight, select(zero, below, belowDiffers), timeStep, diffusivity, rowMetric);
  let rateWord = ratesOffset + 2u * cell;
  let feed = rates[rateWord];
  let kill = rates[rateWord + 1u];
  let transfer = getReactionDiffusionProduct(vec4<f32>(timeStep, center.x, center.y, center.y));
  let feedSource = getReactionDiffusionProduct(vec4<f32>(timeStep, feed, 1.0, 1.0));
  // Combine loss with the coefficient before multiplying by the old concentration.
  // Source terms then never share a sum with the large terms that cancel in the coefficient.
  let retainedU = getRetainedCenter(center.x, centerWeight.x, timeStep, feed);
  let retainedV = getRetainedCenter(center.y, centerWeight.y, timeStep, feed + kill);
  let candidate = vec2<f32>(
    retainedU + incoming.x + (feedSource - transfer),
    retainedV + incoming.y + transfer
  );
  let packed = bitcast<vec2<u32>>(candidate);
  if (!isUsableState(packed)) { return true; }
  nextState[nextWord] = packed.x;
  nextState[nextWord + 1u] = packed.y;
  return false;
}
`;function W(e,t,n){return{name:e,view:t,type:`u32`,access:n}}function ne(e,t,n,r){let{grid:i,state:a,output:o,mask:s,rateRaster:c,stepCount:l}=n,{width:d,height:f}=i,m=d*f,{alternate:h,status:g}=o,_=c&&u(e,`${t}-feed`,c.feed,i,!0),x=c&&u(e,`${t}-kill`,c.kill,i,!0),S=p(e,`${t}-cell-rates`,`float32x2`,m),C=p(e,`${t}-invalid-cells`,`uint32`,m),w=p(e,`${t}-run-state`,`uint32`,3),T=p(e,`${t}-step-coefficients`,`float32`,9),E=ee(e,{id:`${t}-dispatch`,operation:B,shapes:[[m,V]]}),D=y(`parameters`,n.parameters),O=y(`control`,w),k=y(`control`,w,`read_write`),A=s?[y(`mask`,s)]:[],j=`fn cellIncluded(cell: u32) -> bool {
    return ${s?`mask[maskOffset + cell] != 0u`:`true`};
  }`,M=!!(_&&x),N=_&&x?[y(`feedValues`,_.band.storage.values),y(`killValues`,x.band.storage.values),y(`feedValidity`,_.band.validity),y(`killValidity`,x.band.validity)]:[D],F=[..._?.nodes??[],...x?.nodes??[],b(e,{id:`${t}-validate-cells`,operation:B,invocationCount:m,bindings:[W(`state`,a,`read`),...A,...N,y(`rates`,S,`read_write`),y(`invalid`,C,`read_write`)],declarations:`${H}\n${j}`,body:`
  let rateWord = ratesOffset + 2u * index;
  invalid[invalidOffset + index] = 0u;
  rates[rateWord] = 0.0;
  rates[rateWord + 1u] = 0.0;
  if (!cellIncluded(index)) { return; }
  let stateWord = stateOffset + 2u * index;
  let concentration = vec2<u32>(state[stateWord], state[stateWord + 1u]);
  ${M?`let feed = feedValues[feedValuesOffset + index];
  let kill = killValues[killValuesOffset + index];
  let ratesPresent = feedValidity[feedValidityOffset + index] != 0u
    && killValidity[killValidityOffset + index] != 0u;`:`let feed = parameters[parametersOffset + ${P.feed}u];
  let kill = parameters[parametersOffset + ${P.kill}u];
  let ratesPresent = true;`}
  rates[rateWord] = feed;
  rates[rateWord + 1u] = kill;
  let cellsUsable = isUsableState(concentration)${M?` && ratesPresent && isUsableRate(feed) && isUsableRate(kill)`:``};
  invalid[invalidOffset + index] = u32(!cellsUsable);`}),...new v({id:`${t}-invalid-count`,input:C,output:g.invalidCount,operation:`sum`}).getCommandNodes(e),b(e,{id:`${t}-initialize`,operation:B,invocationCount:1,bindings:[D,k,E.binding,y(`coefficients`,T,`read_write`),y(`invalidCount`,g.invalidCount)],declarations:`
  override MAXIMUM_TIME_STEP: f32;
  override MAXIMUM_DIFFUSIVITY: f32;
  override MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED: f32;
  override MAXIMUM_INVERSE_ROW_SPACING_SQUARED: f32;
  ${H}
  ${U}`,constants:{MAXIMUM_TIME_STEP:r.timeStep,MAXIMUM_DIFFUSIVITY:r.diffusivity,MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED:r.maximumInverseColumnSpacingSquared,MAXIMUM_INVERSE_ROW_SPACING_SQUARED:r.maximumInverseRowSpacingSquared},body:`
  let timeStep = parameters[parametersOffset + ${P.timeStep}u];
  let diffusionU = parameters[parametersOffset + ${P.diffusionU}u];
  let diffusionV = parameters[parametersOffset + ${P.diffusionV}u];
  let columnMetric = parameters[parametersOffset + ${P.inverseColumnSpacingSquared}u];
  let rowMetric = parameters[parametersOffset + ${P.inverseRowSpacingSquared}u];
  var validSettings = isFiniteValue(timeStep) && timeStep >= 0x1p-126f && timeStep <= MAXIMUM_TIME_STEP
    && isFiniteValue(diffusionU) && diffusionU >= 0.0 && diffusionU <= MAXIMUM_DIFFUSIVITY
    && isFiniteValue(diffusionV) && diffusionV >= 0.0 && diffusionV <= MAXIMUM_DIFFUSIVITY
    && isFiniteValue(columnMetric) && columnMetric >= 0x1p-126f
    && columnMetric <= MAXIMUM_INVERSE_COLUMN_SPACING_SQUARED
    && isFiniteValue(rowMetric) && rowMetric >= 0x1p-126f
    && rowMetric <= MAXIMUM_INVERSE_ROW_SPACING_SQUARED${M?``:`
    && isUsableRate(parameters[parametersOffset + ${P.feed}u])
    && isUsableRate(parameters[parametersOffset + ${P.kill}u])`};
  if (validSettings) {
    let columnU = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionU, columnMetric, 1.0));
    let columnV = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionV, columnMetric, 1.0));
    let rowU = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionU, rowMetric, 1.0));
    let rowV = getReactionDiffusionProduct(vec4<f32>(timeStep, diffusionV, rowMetric, 1.0));
    validSettings = columnU + rowU <= 0.5 && columnV + rowV <= 0.5;
    coefficients[coefficientsOffset] = timeStep;
    coefficients[coefficientsOffset + 1u] = columnU;
    coefficients[coefficientsOffset + 2u] = columnV;
    coefficients[coefficientsOffset + 3u] = rowU;
    coefficients[coefficientsOffset + 4u] = rowV;
    coefficients[coefficientsOffset + 5u] = diffusionU;
    coefficients[coefficientsOffset + 6u] = diffusionV;
    coefficients[coefficientsOffset + 7u] = columnMetric;
    coefficients[coefficientsOffset + 8u] = rowMetric;
  }
  let runEnabled = validSettings && invalidCount[invalidCountOffset] == 0u;
  control[controlOffset] = 0u;
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = u32(runEnabled);
  if (runEnabled) { ${E.armWGSL} } else { ${E.disarmWGSL} }`})];for(let r=0;r<l;r++){let[i,o]=r%2==0?[a,h]:[h,a];F.push(b(e,{id:`${t}-step-${r}`,operation:B,variant:`euler-step`,invocationCount:m,workgroupSize:V,guardIndex:!1,...E.getGate(0),bindings:[W(`current`,i,`read`),W(`nextState`,o,`read_write`),y(`rates`,S),y(`coefficients`,T),y(`control`,w,`atomic`),...A],declarations:`${j}\n${te}`,constants:{WIDTH:d,HEIGHT:f,PERIODIC:Number(n.boundary===`periodic`)},body:`
  if (index < INVOCATION_COUNT && advanceCell(index)) {
    atomicOr(&workgroupFailed, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupFailed) != 0u) {
    atomicOr(&control[controlOffset + 1u], 1u);
  }`}),b(e,{id:`${t}-commit-${r}`,operation:B,variant:`commit-step`,invocationCount:1,bindings:[k,E.binding],body:`
  if (control[controlOffset + 2u] == 0u) { return; }
  if (control[controlOffset + 1u] == 0u) {
    control[controlOffset] += 1u;
  } else {
    control[controlOffset + 2u] = 0u;
    ${E.disarmWGSL}
  }`}))}return F.push(b(e,{id:`${t}-publish-status`,operation:B,invocationCount:1,bindings:[O,E.binding,y(`iterationCount`,g.iterationCount,`read_write`),y(`complete`,g.complete,`read_write`)],declarations:`override STEP_COUNT: u32;`,constants:{STEP_COUNT:l},body:`
  let completed = control[controlOffset];
  iterationCount[iterationCountOffset] = completed;
  complete[completeOffset] = u32(control[controlOffset + 2u] != 0u && completed == STEP_COUNT);
  if ((completed & 1u) != 0u) { ${E.armWGSL} } else { ${E.disarmWGSL} }`}),b(e,{id:`${t}-publish-state`,operation:B,invocationCount:m,workgroupSize:V,...E.getGate(0),bindings:[W(`latest`,h,`read`),W(`state`,a,`read_write`)],body:`
  let component = 2u * index;
  state[stateOffset + component] = latest[latestOffset + component];
  state[stateOffset + component + 1u] = latest[latestOffset + component + 1u];`})),F}var G=[`iterationCount`,`invalidCount`,`complete`],re=8,ie=class{id;estimatedCommandNodeCount;props;cellCount;plan;constructor(e){let n=m(e,[`id`,`grid`,`spatialContext`,`cellSizeMode`,`state`,`mask`,`rateRaster`,`parameters`,`maximumTimeStep`,`maximumDiffusivity`,`boundary`,`stepCount`,`output`]),r=n.id??`reaction-diffusion`;this.id=r;let a=g(n.grid),s=h(r,a);i(r,`grid cell count`,s,1,k),c(r,a.pixelInterpretation===`area`||a.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`),c(r,(n.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' for planar ground spacing`),this.plan=L(r,n.maximumTimeStep,n.maximumDiffusivity,a,n.spatialContext);let l=n.boundary??`no-flux`;c(r,l===`no-flux`||l===`periodic`,`boundary must be 'no-flux' or 'periodic'`),i(r,`stepCount`,n.stepCount,0,A);let u=n.rateRaster&&m(n.rateRaster,[`feed`,`kill`]),d=u&&{feed:K(r,`rateRaster.feed`,u.feed,s),kill:K(r,`rateRaster.kill`,u.kill,s)},f=m(n.output,[`alternate`,`status`]);ae(r,f.status);let p=m(f.status,G);q(r,`parameters`,n.parameters,`float32`,7),n.mask!==void 0&&q(r,`mask`,n.mask,`uint32`,s),q(r,`state`,n.state,`float32x2`,s),q(r,`output.alternate`,f.alternate,`float32x2`,s);for(let e of G)q(r,`output.status.${e}`,p[e],`uint32`,1);let _=[n.parameters,n.mask,d?.feed.storage.values,d?.feed.validity,d?.kill.storage.values,d?.kill.validity],v=new Map;for(let e of _)e&&v.set(t(e),`a read-only input`);for(let[e,i]of[[`state`,n.state],[`output.alternate`,f.alternate],...G.map(e=>[`output.status.${e}`,p[e]])]){let n=t(i),a=v.get(n);c(r,!a,`${e} must use a distinct buffer from ${a}`),v.set(n,e)}this.cellCount=s,this.estimatedCommandNodeCount=8+2*n.stepCount+(d?2:0),o(r,this.estimatedCommandNodeCount),this.props={...n,grid:a,boundary:l,rateRaster:d,output:{...f,status:p}}}getCommandNodes(t){let{id:n,props:i,cellCount:a}=this,{state:o,mask:s,rateRaster:c,parameters:l,output:u}=i,d=[o,s,l,u.alternate,...Object.values(u.status),c?.feed.storage.values,c?.feed.validity,c?.kill.storage.values,c?.kill.validity];if(e(n,t,d),c){let e=re*t.device.limits.maxComputeWorkgroupsPerDimension;r(n,`grid.width with rateRaster`,i.grid.width,e,`published raster neighborhood dispatch`),r(n,`grid.height with rateRaster`,i.grid.height,e,`published raster neighborhood dispatch`)}return _(t,n,d,{"packed cell rates":a*8,"invalid cell flags and reduction levels":a*4,"run state":12,"step coefficients":36,"indirect dispatch":12}),ne(t,n,i,this.plan)}};function ae(e,t){c(e,!!t,`output.status must provide ${G.join(`, `)}`);for(let n=t;n&&n!==Object.prototype;n=Object.getPrototypeOf(n))for(let r of Reflect.ownKeys(n))(n===t||r!==`constructor`)&&c(e,G.some(e=>r===e),`output.status.${String(r)} is unsupported (allowed: ${G.join(`, `)})`)}function K(e,t,n,r){let i=n&&m(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`,`verticalDatum`]);c(e,!!i?.storage,`${t} must be a float32 buffer band`);let a=l(i);return c(e,a.format===`float32`&&a.storage.kind===`buffer`,`${t} must be a float32 buffer band`),c(e,typeof a.id==`string`&&a.id.length>0,`${t}.id must be a nonempty string`),a.scale!==void 0&&s(e,`${t}.scale`,a.scale),a.offset!==void 0&&s(e,`${t}.offset`,a.offset),a.noDataValue!==void 0&&!Number.isNaN(a.noDataValue)&&s(e,`${t}.noDataValue`,a.noDataValue),q(e,`${t}.storage.values`,a.storage.values,`float32`,r),a.validity!==void 0&&q(e,`${t}.validity`,a.validity,`uint32`,r),a}function q(e,t,r,i,o){a(r,[i],`${e} ${t}`,e),n(e,t,r,o)}var J=72,Y=60,X=5,Z=5,Q=1,$={column:34,row:30},oe=C({parameters:D,caption:`Species V after 300 time steps on a periodic grid.`,createInputs:()=>({columns:J,rows:Y,seed:{...$}}),build(e,{columns:t,rows:n,seed:r}){let i=S({width:t,height:n,cellSize:1}),a=t*n,o=e.allocate(`state`,`float32x2`,a),s=e.allocate(`initial-species-v`,`float32`,a),c=e.allocate(`parameters`,`float32`,7);return e.graph.add(new ie({grid:i,state:o.view,parameters:c.view,maximumTimeStep:1,maximumDiffusivity:.16,stepCount:300,boundary:`periodic`,output:{alternate:e.allocate(`alternate`,`float32x2`,a).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{initialSpeciesV:s,speciesV:E(e,o,1,`species-v`,2)},update:({feed:e,kill:l})=>{let u=z(t,n,[{...r,radius:X},{column:r.column+Z,row:r.row+Q,radius:X}]);o.write(u),s.write(Float32Array.from({length:a},(e,t)=>u[2*t+1])),c.write(I({timeStep:1,diffusionU:.16,diffusionV:.08,feed:e,kill:l},i))}}},interaction:{kind:`place`,hint:`move seed disks`,rest:[($.column+.5)/J,($.row+.5)/Y],resolve(e,{inputs:{columns:t,rows:n,seed:r},world:i}){let a=[0,0,i.width,i.height],o=w(t,n,a,e.x,e.y),s=Math.min(t-1-X-Z,Math.max(X,o.column)),c=Math.min(n-1-X-Q,Math.max(X,o.row)),l=s!==r.column||c!==r.row;return Object.assign(r,{column:s,row:c}),{rerun:l,glyphs:[{shape:`crosshair`,at:T(t,n,a,s,c)}],readout:`Seed cell ${s}, ${c}`}}},draw:({inputs:e,outputs:t})=>[O(e,t.initialSpeciesV,{context:!0,range:[0,.4]}),O(e,t.speciesV,{range:[0,.4],smoothing:!0})]});export{oe as default};