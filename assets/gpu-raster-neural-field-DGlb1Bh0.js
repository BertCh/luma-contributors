import{b as e,f as t,i as n,r}from"./spatial-context-DmS4L1rK.js";import{r as i,t as a}from"./gpu-adam-step-DXERoAHf.js";import{C as o,I as s,N as c,O as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as h,n as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{a as v,i as y,n as b,o as x,r as S,s as C,t as w}from"./fitting-utils-gmvZEPcI.js";import{t as T}from"./gpu-sort-DJW-ayr2.js";import{i as E,n as D,r as O,t as k}from"./philox-random-CF1QEW4n.js";import{s as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as j,i as M}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as ee,i as N,u as te,y as ne}from"./raster-band-utils-CSuUYOxG.js";import{a as P,n as re}from"./raster-grid-metadata-DO6MhI3g.js";import{rt as F}from"./dist-DkmyNt-b.js";import{t as ie}from"./gpu-compaction-By9Qv3eQ.js";import{t as ae}from"./gpu-reduction-3lRYdrui.js";import{a as I,c as L,r as R,s as z,t as oe}from"./gpu-dense-network-BZMaqTP6.js";import{r as B}from"./analysis-validation-error-CvcPbFHS.js";import{p as V,r as se}from"./wgsl-common-BKrfDSni.js";import{n as ce}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as le}from"./temporal-context-xddVhAJD.js";function ue(e,t){for(let[n,r]of[[`seedLow`,e[0]],[`seedHigh`,e[1]],[`epoch`,t]])u(`fitting-minibatch-order`,n,r,0,4294967295);return new Uint32Array([e[0],e[1],t])}var H=[`id`,`rowCount`,`parameters`,`output`],de=[`order`],fe=class{id;props;estimatedCommandNodeCount=128;constructor(e){let t=Object.freeze({...g(e,H),output:g(e.output,de)});this.id=t.id??`fitting-minibatch-order`,this.props=t,u(this.id,`rowCount`,t.rowCount,0,S),x(this.id,`parameters`,t.parameters,`uint32`,3),x(this.id,`output.order`,t.output.order,`uint32`,t.rowCount),C(this.id,[t.output.order],[t.parameters]),f(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this;if(v(t,e,[n.parameters,n.output.order]),n.rowCount===0)return[];let r=h(e,`${t}-keys`,`uint32`,n.rowCount),i=h(e,`${t}-indices`,`uint32`,n.rowCount),a=h(e,`${t}-sorted-keys`,`uint32`,n.rowCount);return[A(e,{id:`${t}-keys`,operation:`GPUFittingMinibatchOrder`,variant:`philox-epoch-keys`,invocationCount:n.rowCount,bindings:[{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`keys`,view:r,type:`u32`,access:`read_write`},{name:`indices`,view:i,type:`u32`,access:`read_write`}],declarations:D,body:`let key = vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  keys[keysOffset + index] = philox4x32(
    vec4<u32>(index, parameters[parametersOffset + 2u], 0u, ${k.fittingMinibatchOrder.id}u), key).x;
  indices[indicesOffset + index] = index;`}),...new T({id:`${t}-sort`,keys:r,values:i,outputKeys:a,outputValues:n.output.order,keyBits:32}).getCommandNodes(e)]}},pe=8192,me=`raster-neural-field`,he=16,ge=4,_e=512,U=32,ve=2**-11,ye=2**-14,be=2**20,xe=be,Se=4096;function W(e,t,n=!1){let r=t?.bandCount,i=t?.encoding,a=t?.hiddenWidths,o=t?.coordinateFrame,s=t?.temporalLayout,c=s===`aligned-frames`,d=o===void 0?`planar`:o;u(e,`model.bandCount`,r,1,he);let f=i?.kind;B(e,f===`fourier`||f===`siren`,`model.encoding.kind must be fourier or siren`),B(e,d===`planar`||n&&d===`unit-sphere`,n?`model.coordinateFrame must be planar or unit-sphere`:`model.coordinateFrame must be planar`),B(e,d!==`unit-sphere`||f===`siren`,`model.encoding.kind must be siren for a unit-sphere coordinateFrame`),B(e,s===void 0||n&&c,n?`model.temporalLayout must be aligned-frames or omitted`:`model.temporalLayout must be omitted`),B(e,Array.isArray(a),`model.hiddenWidths must be an array`),u(e,`model.hiddenWidths.length`,a.length,+(f===`siren`),ge);let p=f===`fourier`?i.frequencyCount:0;f===`fourier`&&u(e,`model.encoding.frequencyCount`,p,1,256);let m=Object.freeze([...Array.from(a,(t,n)=>(u(e,`model.hiddenWidths[${n}]`,t,1,_e),Object.freeze({width:t,activation:f===`siren`?`sine`:`tanh`}))),Object.freeze({width:r,activation:`identity`})]),h=(d===`unit-sphere`?3:2)+Number(c),g=p?2*p:h,_=L(e,g,m),v=h*p,y=_.parameterCount+v;l(e,`storedParameterCount (including Fourier coefficients)`,y,b);let x=Object.freeze({featureCount:g,parameterCount:_.parameterCount,frequencyValueCount:v,storedParameterCount:y,controlCount:2*m.length+1}),S=Object.freeze({bandCount:r,hiddenWidths:Object.freeze(m.slice(0,-1).map(e=>e.width)),encoding:Object.freeze(f===`fourier`?{kind:f,frequencyCount:p}:{kind:`siren`}),...o===void 0?{}:{coordinateFrame:d},...c?{temporalLayout:s}:{}});return Object.freeze({layout:x,denseLayout:_,layers:m,bandCount:r,frequencyCount:p,coordinateFrame:d,coordinateWidth:h,temporal:c,model:S})}function Ce(e,t={}){let n=me,{denseLayout:r,frequencyCount:i,coordinateWidth:a,temporal:o}=W(n,e,!0),{seed:s=[0,0],frequencyScale:c,sineFrequency:l}=t;u(n,`seed[0]`,s[0],0,4294967295),u(n,`seed[1]`,s[1],0,4294967295),B(n,i>0||c===void 0,`frequencyScale is only supported for fourier`),B(n,i===0||l===void 0,`sineFrequency is only supported for siren`);let d=Math.fround(c??.5);B(n,d>0&&d<=U,`frequencyScale must be in (0, ${U}] in float32`);let f=Math.fround(l??12);B(n,f>=R&&f<=1e6,`sineFrequency must be in [1e-6, 1e6] in float32`);let p=r.layers.map(()=>f),m=z(r,s,{scheme:i?`glorot`:`siren`,sineFrequencies:p}),h=I(r,{sineFrequencies:p}),g=ue(s,0);if(!i)return{initialWeights:m,denseControls:h,minibatchParameters:g};let _=new Float32Array(a*i);for(let e=0;e<i;e++){let[t,n,r,i]=O([e,0,2,k.fittingMinibatchOrder.id],s),c=d*Math.sqrt(-2*Math.log(E(t))),l=2*Math.PI*E(n),u=a*e;if(_[u]=c*Math.cos(l),_[u+1]=c*Math.sin(l),o){let e=d*Math.sqrt(-2*Math.log(E(r))),t=2*Math.PI*E(i);_[u+2]=e*Math.cos(t)}}return{initialWeights:m,denseControls:h,minibatchParameters:g,frequencies:_}}function we(e){return!e.validity||e.scale!==void 0||e.offset!==void 0||e.noDataValue!==void 0}function G(e){let t=new DataView(new ArrayBuffer(8));return e.map(e=>{t.setFloat64(0,e);let n=t.getBigUint64(0),r=n>>52n&2047n,i=n&4503599627370495n,a=r===0n?i:(i|1n<<52n)<<r-1n;return n>>63n==0n?a:-a})}function K([e,t,,n,r]){return e*r-n*t}function q(e,t,n,r){if(e===0n)return 0;let i=e<0n,a=t<0n,o=i?-e:e,s=a?-t:t,c=o.toString(2).length-s.toString(2).length,l=c>=0?o<s<<BigInt(c):o<<BigInt(-c)<s,u=Math.max(r,c-Number(l)-(n-1)),d=u<0?o<<BigInt(-u):o,f=u>0?s<<BigInt(u):s,p=d/f,m=d%f*2n,h=m>f||m===f&&(p&1n)!=0n;return(i===a?1:-1)*Number(p+BigInt(h))*2**u}function J(e,t,n=`grid`){let r=P(e,t);l(e,`${n} cell count`,r,be),B(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`${n}.pixelInterpretation must be area or point`);let i=q(K(G(t.affine)),1n<<2n*1074n,53,-1074);return B(e,Number.isFinite(i)&&i!==0,`${n}.affine must have a finite nonzero determinant`),r}function Y(e,t=e){let n=me;J(n,e),J(n,t,`referenceGrid`),ne(n,t,e,!1);let[r,i,a,o,s,c]=G(e.affine),l=G(t.affine),[u,d,f,p,m,h]=l,g=K(l),_=g*BigInt(t.width),v=g*BigInt(t.height),y=(e,t)=>m*e-d*t,b=(e,t)=>u*t-p*e,x=y(r,o),S=y(i,s),C=b(r,o),w=b(i,s),T=a-f,E=c-h,D=e.pixelInterpretation===`area`?1n:0n,O=t.pixelInterpretation===`point`?g:0n,k=2n*y(T,E)+D*(x+S)+O,A=2n*b(T,E)+D*(C+w)+O,j=(e,t)=>q(e,t,24,-149),M=new Float32Array([j(2n*x,_),j(2n*S,_),j(k-_,_),j(2n*C,v),j(2n*w,v),j(A-v,v)]);return B(n,M.every(Number.isFinite),`grid parameters must be finite in float32`),M.map(e=>e+0)}function Te(e,t){let n=t.coordinateReferenceSystem,r=n?.authority,i=typeof r==`string`?r.trim().toUpperCase():void 0;B(e,n===void 0||i===`EPSG:4326`||i===`OGC:CRS84`,`grid.coordinateReferenceSystem.authority must be EPSG:4326 or OGC:CRS84 when supplied`);let[a,o,s,c,l,u]=G(t.affine),d=t.pixelInterpretation===`area`?1n:0n,f=1n<<1075n,p=180n*f,m=2n*p,h=((2n*s+d*(a+o)+p)%m+m)%m-p,g=2n*u+d*(c+l),_=2n*BigInt(t.width-1),v=2n*BigInt(t.height-1),y=f>>40n;for(let[t,n,r,i,s]of[[`longitude`,h,a,o,720],[`latitude`,g,c,l,90]]){let a=_*r,o=v*i,c=BigInt(s)*f+y,l=t===`longitude`?` after wrapping the first center`:``;B(e,[n,n+a,n+o,n+a+o].every(e=>e>=-c&&e<=c),`grid.affine cell-center ${t} must be in [-${s}, ${s}] degrees${l}`)}let b=Float32Array.from([2n*a,2n*o,h,2n*c,2n*l,g],e=>q(e,f,24,-149)+0);return B(e,b.every(Number.isFinite),`grid.affine spherical parameters must be finite in float32`),b}function Ee(e,t,n,r){let i=r?.coordinateWidth??(n===`unit-sphere`?3:2);return`${t?`
  let count = eligibleCount[eligibleCountOffset];
  let activeCount = min(count, BATCH_SIZE);
  // Repeat a live coordinate for padding so the dense network's phase checks see only
  // coordinates already evaluated in this batch. Padding still has zero loss and adjoint.
  let sampleIndex = select(0u, index, index < activeCount);
  let ${r?`observationIndex`:`cell`} = eligible[eligibleOffset + ((iterations[iterationsOffset] * BATCH_SIZE + sampleIndex) % count)];
  batchCells[batchCellsOffset + index] = ${r?`observationIndex`:`cell`};${r?`\n  let cell = observationIndex % ${r.cellCount}u;`:``}`:`let cell = index;`}${r?`
  let frameIndex = ${t?`observationIndex / ${r.cellCount}u`:`0u`};
  coordinates[coordinatesOffset + ${i}u * index + ${i-1}u] =
    normalizedTimes[normalizedTimesOffset + frameIndex];`:``}
  let column = f32(cell % ${e}u);
  let row = f32(cell / ${e}u);${n===`unit-sphere`?X(i):`
  coordinates[coordinatesOffset + ${i}u * index] = column * grid[gridOffset]
    + row * grid[gridOffset + 1u] + grid[gridOffset + 2u];
  coordinates[coordinatesOffset + ${i}u * index + 1u] = column * grid[gridOffset + 3u]
    + row * grid[gridOffset + 4u] + grid[gridOffset + 5u];`}`}var De=`
fn writeInvalidSphereCoordinate(coordinateOffset: u32) {
  atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
  coordinates[coordinateOffset] = 0.0;
  coordinates[coordinateOffset + 1u] = 0.0;
  coordinates[coordinateOffset + 2u] = 0.0;
}
`;function X(e){return`
  let coordinateOffset = coordinatesOffset + ${e}u * index;
  let longitudeWords = vec3u(grid[gridOffset], grid[gridOffset + 1u], grid[gridOffset + 2u]);
  let latitudeWords = vec3u(grid[gridOffset + 3u], grid[gridOffset + 4u], grid[gridOffset + 5u]);
  const MAXIMUM_FINITE_BITS: u32 = 0x7f7fffffu;
  // 2^100 leaves room for both products by indices below 2^20 and their sum with the origin.
  // A zero-index term can have any finite coefficient because its product is zero.
  const MAXIMUM_ACTIVE_COEFFICIENT_BITS: u32 = 0x71800000u;
  let activeTerms = vec3<bool>(column != 0.0, row != 0.0, true);
  let coefficientLimits = select(
    vec3u(MAXIMUM_FINITE_BITS), vec3u(MAXIMUM_ACTIVE_COEFFICIENT_BITS), activeTerms
  );
  const MAGNITUDE_MASK: vec3u = vec3u(0x7fffffffu);
  if (any((longitudeWords & MAGNITUDE_MASK) > coefficientLimits) ||
      any((latitudeWords & MAGNITUDE_MASK) > coefficientLimits)) {
    writeInvalidSphereCoordinate(coordinateOffset);
    return;
  }
  let longitudeAffine = bitcast<vec3f>(select(vec3u(0u), longitudeWords, activeTerms));
  let latitudeAffine = bitcast<vec3f>(select(vec3u(0u), latitudeWords, activeTerms));
  let longitude = column * longitudeAffine.x + row * longitudeAffine.y + longitudeAffine.z;
  let latitude = column * latitudeAffine.x + row * latitudeAffine.y + latitudeAffine.z;
  const LATITUDE_TOLERANCE: f32 = ${ye};
  const LONGITUDE_LIMIT: f32 = ${720+ve};
  if (abs(longitude) > LONGITUDE_LIMIT || abs(latitude) > 90.0 + LATITUDE_TOLERANCE) {
    writeInvalidSphereCoordinate(coordinateOffset);
    return;
  }
  if (abs(latitude) >= 90.0) {
    coordinates[coordinateOffset] = 0.0;
    coordinates[coordinateOffset + 1u] = 0.0;
    coordinates[coordinateOffset + 2u] = sign(latitude);
    return;
  }
  // Reduce longitude before converting to radians. The quadrant formulas keep trig arguments
  // within [-pi/2, pi/2] and give the same coordinates at both spellings of the seam.
  let remainder = longitude % 360.0;
  let wrappedLongitude = remainder - select(0.0, 360.0, remainder >= 180.0)
    + select(0.0, 360.0, remainder < -180.0);
  let absoluteLongitude = abs(wrappedLongitude);
  let acuteLongitude = min(absoluteLongitude, 180.0 - absoluteLongitude);
  const RADIANS_PER_DEGREE: f32 = 0.017453292519943295;
  let colatitude = (90.0 - abs(latitude)) * RADIANS_PER_DEGREE;
  // Near a pole, sin(t) = t within t^3/6. For t <= 2^-12 this is below 2.5e-12,
  // so even small nonzero components are resolved without relying on sin's absolute error bound.
  var radial = colatitude;
  if (colatitude > 0.000244140625) {
    radial = sin(colatitude);
  }
  let cosineLongitude = select(1.0, -1.0, absoluteLongitude > 90.0)
    * sin((90.0 - acuteLongitude) * RADIANS_PER_DEGREE);
  let sineLongitude = sign(wrappedLongitude) * sin(acuteLongitude * RADIANS_PER_DEGREE);
  coordinates[coordinateOffset] = radial * cosineLongitude;
  coordinates[coordinateOffset + 1u] = radial * sineLongitude;
  coordinates[coordinateOffset + 2u] = sin(latitude * RADIANS_PER_DEGREE);`}var Oe=ce;function ke(e){return`${e===void 0?`
  let origin = vec2u(normalization[normalizationOffset], normalization[normalizationOffset + 1u]);
  let endpoint = vec2u(normalization[normalizationOffset + 2u], normalization[normalizationOffset + 3u]);`:`
  let origin = rasterAxisWords(0u);
  let endpoint = rasterAxisWords(${e-1}u);
  // One invocation persists the range. Every invocation reads the source times directly.
  if (index == 0u) {
    normalization[normalizationOffset] = origin.x;
    normalization[normalizationOffset + 1u] = origin.y;
    normalization[normalizationOffset + 2u] = endpoint.x;
    normalization[normalizationOffset + 3u] = endpoint.y;
  }`}
  let instant = rasterAxisWords(index);
  let outputWord = normalizedTimesOffset + index;
  normalizedTimes[outputWord] = 0.0;
  if (timeWordsCompare(endpoint, origin) <= 0i) {
    atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
    return;
  }${e===void 0?``:`
  if (index > 0u) {
    if (timeWordsCompare(instant, rasterAxisWords(index - 1u)) <= 0i) {
      atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
      return;
    }
  }`}
  if (timeWordsCompare(instant, origin) == 0i) { return; }
  if (timeWordsCompare(instant, endpoint) == 0i) {
    normalizedTimes[outputWord] = 1.0;
    return;
  }
  normalizedTimes[outputWord] = timeWordsDifferenceToF32(instant, origin) /
    timeWordsDifferenceToF32(endpoint, origin);`}var Ae=`
  let activeCount = min(eligibleCount[eligibleCountOffset], BATCH_SIZE);
  if (index >= activeCount * BAND_COUNT) {
    adjoints[adjointsOffset + index] = 0.0;
    magnitudes[magnitudesOffset + index] = 0u;
    return;
  }
  let residual = predictions[predictionsOffset + index] - targets[targetsOffset + index];
  if (!isFiniteValue(residual)) {
    atomicStore(&lossInvalid[lossInvalidOffset], 1u);
    magnitudes[magnitudesOffset + index] = 0u;
    adjoints[adjointsOffset + index] = 0.0;
    return;
  }
  magnitudes[magnitudesOffset + index] = bitcast<u32>(residual) & 0x7fffffffu;
  adjoints[adjointsOffset + index] = residual * (2.0 / f32(activeCount * BAND_COUNT));`,je=`
fn canHaveSubnormalLoss(largestExponent: i32) -> bool {
  // Below this interval every square is below half a subnormal ULP. Above it, even
  // the largest square alone divided by the maximum 65536 terms gives a normal mean.
  return largestExponent >= -75 && largestExponent <= -55;
}
`,Me=`
fn accumulateExactLoss(bits: u32) {
  let exponentBits = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let low = significand & 0xffffu;
  let high = significand >> 16u;
  let lowSquare = low * low;
  let middle = (lowSquare >> 16u) + 2u * low * high;
  let highSquare = high * high + (middle >> 16u);
  let digits = array<u32, 3>(lowSquare & 0xffffu, middle & 0xffffu, highSquare);
  // Normal float32 values have a significand in units of 2^(exponentBits - 150).
  // Their exact squares therefore start at bit 2 * (exponentBits - 1) in the sum.
  let shift = 2u * (max(exponentBits, 1u) - 1u);
  let firstDigit = exactLossOffset + shift / 16u;
  var carry = 0u;
  for (var digit = 0u; digit < 3u; digit++) {
    let shifted = (digits[digit] << (shift % 16u)) | carry;
    let value = shifted & 0xffffu;
    if (value != 0u) { atomicAdd(&exactLoss[firstDigit + digit], value); }
    carry = shifted >> 16u;
  }
  if (carry != 0u) { atomicAdd(&exactLoss[firstDigit + 3u], carry); }
}
`,Ne=`
fn roundExactLoss(count: u32) -> f32 {
  // At most 65536 terms contribute to each digit. Even with incoming carry,
  // 65536 * 65535 + 65535 fits in u32.
  var digits: array<u32, 13>;
  var carry = 0u;
  var sticky = false;
  for (var digit = 0u; digit < 12u; digit++) {
    let sum = exactLoss[exactLossOffset + digit] + carry;
    digits[digit] = sum & 0xffffu;
    carry = sum >> 16u;
    if (digit < 9u) { sticky = sticky || digits[digit] != 0u; }
  }
  digits[12u] = carry;
  // Divide the upper digits by count. Digit 9 starts at bit 144, five bits below
  // the float32 subnormal quantum (bit 149). The lower digits only affect ties.
  var quotient = 0u;
  var remainder = 0u;
  for (var end = 13u; end > 9u; end--) {
    let dividend = (remainder << 16u) | digits[end - 1u];
    quotient = (quotient << 16u) | (dividend / count);
    remainder = dividend % count;
  }
  let retained = quotient >> 5u;
  let roundBits = quotient & 31u;
  let roundUp = roundBits > 16u ||
    (roundBits == 16u && (sticky || remainder != 0u || (retained & 1u) != 0u));
  return bitcast<f32>(retained + u32(roundUp));
}
`,Pe=`
  let bits = magnitudes[magnitudesOffset + index];
  if (bits == 0u) {
    lossTerms[lossTermsOffset + index] = 0.0;
    return;
  }
  let residual = getAdamMagnitudeParts(bitcast<f32>(bits));
  let largest = getAdamMagnitudeParts(bitcast<f32>(maximum[maximumOffset]));
  if (canHaveSubnormalLoss(largest.exponent)) { accumulateExactLoss(bits); }
  let exponentDifference = residual.exponent - largest.exponent;
  // Such terms cannot affect the float32 sum, even if every other term is this small.
  if (exponentDifference < -64) {
    lossTerms[lossTermsOffset + index] = 0.0;
    return;
  }
  let scaled = ldexp(residual.significand, exponentDifference);
  lossTerms[lossTermsOffset + index] = scaled * scaled;`;function Fe(e,t,n=!1){let r=n?3:2;return`
  let row = index / ${e}u;
  let frequency = index % ${e}u;
  let horizontal = coordinates[coordinatesOffset + ${r}u * row];
  let vertical = coordinates[coordinatesOffset + ${r}u * row + 1u];
  let columnFrequency = frequencies[frequenciesOffset + ${r}u * frequency];
  let rowFrequency = frequencies[frequenciesOffset + ${r}u * frequency + 1u];${n?`
  let time = coordinates[coordinatesOffset + 3u * row + 2u];
  let timeFrequency = frequencies[frequenciesOffset + 3u * frequency + 2u];`:``}
  let cycles = horizontal * columnFrequency + vertical * rowFrequency${n?` + time * timeFrequency`:``};
  const TWO_PI: f32 = 6.283185307179586;
  if (!isFiniteValue(cycles) || abs(cycles) > ${t}.0 / TWO_PI) {
    features[featuresOffset + 2u * index] = getNaN();
    features[featuresOffset + 2u * index + 1u] = getNaN();
    return;
  }
  var fractionalCycles = cycles;
  if (abs(cycles) > 0.5) {
    // Keep the fractional bits of the float32 significand. This amounts to reducing modulo one
    // before radians, and prevents a compiler from distributing TWO_PI over the subtraction.
    let bits = bitcast<u32>(cycles);
    let exponentBits = (bits >> 23u) & 0xffu;
    let fractionalBitCount = 150u - exponentBits;
    let cycleUnit = 1u << fractionalBitCount;
    let significand = (bits & 0x007fffffu) | 0x00800000u;
    let remainder = significand & (cycleUnit - 1u);
    let centered = i32(remainder) - select(0, i32(cycleUnit), remainder > (cycleUnit >> 1u));
    let sign = select(1.0, -1.0, (bits & 0x80000000u) != 0u);
    fractionalCycles = sign * ldexp(f32(centered), -i32(fractionalBitCount));
  }
  // 32-bit pi rounds up. Keep arguments strictly within the trigonometric accuracy interval.
  const INNER_PI: f32 = 3.141592502593994;
  let phase = clamp(fractionalCycles * TWO_PI, -INNER_PI, INNER_PI);
  features[featuresOffset + 2u * index] = cos(phase);
  features[featuresOffset + 2u * index + 1u] = sin(phase);`}var Ie=`GPURasterNeuralField`,Le=256;function Z(e,t){return{name:e,view:t,type:t.format===`float32`?`f32`:`u32`,access:`read`}}function Q(e,t){return{name:e,view:t,type:t.format===`float32`?`f32`:`u32`,access:`read_write`}}function Re(e,t){return{name:`grid`,view:e,type:t?`u32`:`f32`,access:`read`}}function ze(e){return{name:`coordinateInvalid`,view:e,type:`atomic<u32>`,access:`read_write`}}function $(e,t){return A(e,{...t,operation:Ie})}function Be(e,t,n,r,i,a,o){return $(e,{id:`${t}-normalize-time`,variant:o?`normalize-acquisition-axis`:`normalize-query-time`,invocationCount:n.length,bindings:[Z(`acquisitionTimes`,n),o?Q(`normalization`,r):Z(`normalization`,r),Q(`normalizedTimes`,i),ze(a)],declarations:Oe,body:ke(o?n.length:void 0)})}function Ve(e,t,n,r,i,a,o){return a?[$(e,{id:`${t}-fourier`,variant:`reduce-fourier-phase-before-trigonometry`,invocationCount:n*r.frequencyCount,bindings:[Z(`coordinates`,i),Z(`frequencies`,a),Q(`features`,o)],declarations:V+se,body:Fe(r.frequencyCount,pe,r.temporal)})]:[]}function He(e,t,n,r,i,a,o,s,c){return new oe({id:e,rowCount:r,inputWidth:t.layout.featureCount,layers:t.layers,inputs:i,parameters:a,controls:n.denseControls,output:{predictions:o,status:{complete:s}},backward:c})}function Ue(e,t,n,r,i){let{grid:a,gridParameters:o,frequencies:s,output:c,weights:l,fitComplete:u}=n,{coordinateFrame:d,coordinateWidth:f,temporal:p}=r,m=d===`unit-sphere`,g=h(e,`${t}-coordinates`,`float32`,f*i),_=s?h(e,`${t}-features`,`float32`,r.layout.featureCount*i):g,v=h(e,`${t}-predictions`,`float32`,c.values.length),y=h(e,`${t}-network-complete`,`uint32`,1),b=m||p?h(e,`${t}-${m?`coordinate-invalid`:`internal-time-invalid`}`,`uint32`,1):void 0,x=p?h(e,`${t}-internal-normalized-times`,`float32`,1):void 0,S=b?`
        && coordinateInvalid[coordinateInvalidOffset] == 0u`:``;return[...b?[$(e,{id:`${t}-reset-coordinate-invalid`,variant:`reset-coordinate-certificate`,invocationCount:1,bindings:[Q(`coordinateInvalid`,b)],body:`coordinateInvalid[coordinateInvalidOffset] = 0u;`})]:[],...x&&b?[Be(e,t,n.queryTime,n.timeNormalization,x,b,!1)]:[],$(e,{id:`${t}-coordinates`,variant:`grid-cell-centers`,invocationCount:i,bindings:[Re(o,m),Q(`coordinates`,g),...m&&b?[ze(b)]:[],...x?[Z(`normalizedTimes`,x)]:[]],declarations:m?De:void 0,body:Ee(a.width,!1,d,p?{cellCount:i,coordinateWidth:f}:void 0)}),...Ve(e,t,i,r,g,s,_),...He(t+`-network`,r,n,i,_,l,v,y).getCommandNodes(e),$(e,{id:`${t}-certificate`,variant:`decode-certificate`,invocationCount:1,bindings:[Z(`networkComplete`,y),...u?[Z(`fitComplete`,u)]:[],...b?[Z(`coordinateInvalid`,b)]:[],Q(`complete`,c.status.complete),Q(`approximation`,c.status.approximation)],body:`complete[completeOffset] = u32(networkComplete[networkCompleteOffset] == 1u
        ${u?`&& fitComplete[fitCompleteOffset] == 1u`:``}${S});
      approximation[approximationOffset] = 1u;`}),$(e,{id:`${t}-publish`,variant:`publish-certified-predictions`,invocationCount:v.length,bindings:[Z(`complete`,c.status.complete),Z(`predictions`,v),Q(`values`,c.values)],declarations:se,body:`values[valuesOffset + index] = select(getNaN(),
        predictions[predictionsOffset + index], complete[completeOffset] == 1u);`})]}function We(e,t,n,r,o){let{grid:s,gridParameters:c,initialWeights:l,frequencies:u,batchSize:d,maximumIterations:f,output:p,frames:m}=n,{status:g,weights:_,lossHistory:v}=p,{bandCount:y,coordinateFrame:b,coordinateWidth:x,layout:S}=r,C=[],w=(n,r)=>h(e,`${t}-${n}`,`float32`,r),T=(n,r)=>h(e,`${t}-${n}`,`uint32`,r),E=t=>$(e,t),D=m?.observationTimes.length??1,O=o*D,k=T(`order`,O),A=T(`selected`,O),j=T(`eligible`,O),M=T(`eligible-count`,1),ee=w(`first-moment`,S.parameterCount),te=w(`second-moment`,S.parameterCount),ne=w(`optimizer-parameters`,6),P=w(`loss`,1),re=w(`loss-total`,1),I=T(`loss-invalid`,1),L=T(`exact-loss`,12),R=m?w(`internal-normalized-times`,D):void 0,z=m?T(`internal-time-invalid`,1):void 0;m&&R&&z&&C.push(E({id:`${t}-reset-time-invalid`,variant:`reset-time-certificate`,invocationCount:1,bindings:[Q(`timeInvalid`,z)],body:`timeInvalid[timeInvalidOffset] = 0u;`}),Be(e,t,m.observationTimes,p.timeNormalization,R,z,!0));let oe=n.bands.map((n,r)=>{let{band:i,nodes:a}=N(e,`${t}-band-${r}`,n,s,`reuse-canonical`);return{values:i.storage.values,validity:i.validity,nodes:a}});if(C.push(...oe.flatMap(e=>e.nodes),...new fe({id:`${t}-minibatch-order`,rowCount:O,parameters:n.minibatchParameters,output:{order:k}}).getCommandNodes(e)),m){let{values:e,mask:n}=m;C.push(E({id:`${t}-select-observations`,variant:`joint-frame-band-validity`,invocationCount:O,bindings:[Z(`order`,k),Z(`frameValues`,e),...n?[Z(`mask`,n)]:[],Q(`selected`,A)],declarations:V,body:`let observationIndex = order[orderOffset + index];
      var eligibleObservation = ${n?`mask[maskOffset + observationIndex] != 0u`:`true`};
      let valueOffset = frameValuesOffset + observationIndex * ${y}u;
      for (var bandIndex = 0u; bandIndex < ${y}u; bandIndex++) {
        eligibleObservation = eligibleObservation && isFiniteValue(frameValues[valueOffset + bandIndex]);
      }
      selected[selectedOffset + index] = u32(eligibleObservation);`}))}for(let[e,n]of oe.entries())C.push(E({id:`${t}-select-${e}`,variant:`joint-band-validity`,invocationCount:o,bindings:[Z(`order`,k),Z(`bandValidity`,n.validity),Z(`bandValues`,n.values),Q(`selected`,A)],declarations:V,body:`let cell = order[orderOffset + index];
      let valid = bandValidity[bandValidityOffset + cell] != 0u && isFiniteValue(bandValues[bandValuesOffset + cell]);
      selected[selectedOffset + index] = u32(valid${e?` && selected[selectedOffset + index] != 0u`:``});`}));C.push(...new ie({id:`${t}-compact`,input:k,flags:A,output:j,count:M}).getCommandNodes(e),E({id:`${t}-reset-model`,variant:`reset-weights-and-moments`,invocationCount:S.parameterCount,bindings:[Z(`initialWeights`,l),Q(`weights`,_),Q(`firstMoment`,ee),Q(`secondMoment`,te)],body:`weights[weightsOffset + index] = initialWeights[initialWeightsOffset + index];
      firstMoment[firstMomentOffset + index] = 0.0;
      secondMoment[secondMomentOffset + index] = 0.0;`}),E({id:`${t}-reset-loss`,variant:`reset-loss-and-history`,invocationCount:v.length,bindings:[Q(`history`,v),Q(`loss`,P)],declarations:se,body:`history[historyOffset + index] = getNaN();
      if (index == 0u) { loss[lossOffset] = getNaN(); }`}),E({id:`${t}-reset-status`,variant:`reset-iteration-state`,invocationCount:1,bindings:[Q(`iterations`,g.iterationCount),Q(`converged`,g.converged),Q(`limited`,g.iterationLimitReached),Q(`invalid`,g.invalidCount)],body:`iterations[iterationsOffset] = 0u;
      converged[convergedOffset] = 0u;
      limited[limitedOffset] = 0u;
      invalid[invalidOffset] = 0u;`}),E({id:`${t}-optimizer-parameters`,variant:`plateau-only-on-full-batches`,invocationCount:6,bindings:[Z(`eligibleCount`,M),{name:`source`,view:n.adamParameters,type:`u32`,access:`read`},{name:`optimizer`,view:ne,type:`u32`,access:`read_write`}],body:`let bits = source[sourceOffset + index];
      let magnitude = bits & 0x7fffffffu;
      let validTolerance = magnitude < 0x7f800000u && (bits == magnitude || magnitude == 0u);
      let disablePlateau = index == 4u && eligibleCount[eligibleCountOffset] > ${d}u
        && validTolerance;
      optimizer[optimizerOffset + index] = select(bits, 0u, disablePlateau);`}));let ce=w(`coordinates`,x*d),le=u?w(`features`,S.featureCount*d):ce,ue=T(`batch-cells`,d),H=w(`targets`,d*y),de=w(`predictions`,H.length),pe=w(`backward-predictions`,H.length),me=T(`forward-complete`,1),he=T(`backward-complete`,1),ge=w(`adjoints`,H.length),_e=T(`residual-magnitudes`,H.length),U=T(`maximum-residual`,1),ve=w(`loss-terms`,H.length),ye=w(`parameter-gradients`,S.parameterCount),be=w(`input-gradients`,le.length),xe={weights:_,firstMoment:ee,secondMoment:te,lossHistory:v,status:{iterationCount:g.iterationCount,converged:g.converged,iterationLimitReached:g.iterationLimitReached,invalidCount:g.invalidCount}};function Se(t,n,r,i){let a=n.length;return new ae({id:t,input:n,output:r,operation:i}).getCommandNodes(e).map(e=>(a=Math.ceil(a/Le),{...e,workload:{operation:`GPUReduction`,commandCount:1,maximumWorkgroupCount:a}}))}function W(a){let l=`${t}-round-${a}`,p=b===`unit-sphere`,h=[E({id:`${l}-coordinates`,variant:`cyclic-valid-cell-minibatch`,invocationCount:d,bindings:[Re(c,p),Z(`eligible`,j),Z(`eligibleCount`,M),Z(`iterations`,g.iterationCount),Q(`coordinates`,ce),Q(`batchCells`,ue),...p?[ze(g.invalidCount)]:[],...R?[Z(`normalizedTimes`,R)]:[]],declarations:`override BATCH_SIZE: u32;`+(p?De:``),constants:{BATCH_SIZE:d},body:Ee(s.width,!0,b,R?{cellCount:o,coordinateWidth:x}:void 0)}),...m?[E({id:`${l}-gather-observations`,variant:`gather-all-frame-bands`,invocationCount:H.length,bindings:[Z(`eligibleCount`,M),Z(`batchCells`,ue),Z(`frameValues`,m.values),Q(`targets`,H)],body:`let batchRow = index / ${y}u;
        var value = 0.0;
        if (batchRow < min(${d}u, eligibleCount[eligibleCountOffset])) {
          let observationIndex = batchCells[batchCellsOffset + batchRow];
          value = frameValues[frameValuesOffset + observationIndex * ${y}u + index % ${y}u];
        }
        targets[targetsOffset + index] = value;`})]:[],...oe.map((e,t)=>E({id:`${l}-gather-${t}`,variant:`gather-calibrated-targets`,invocationCount:d,bindings:[Z(`eligibleCount`,M),Z(`batchCells`,ue),Z(`bandValues`,e.values),Q(`targets`,H)],body:`var value = 0.0;
        if (index < min(${d}u, eligibleCount[eligibleCountOffset])) {
          value = bandValues[bandValuesOffset + batchCells[batchCellsOffset + index]];
        }
        targets[targetsOffset + index * ${y}u + ${t}u] = value;`})),...Ve(e,l,d,r,ce,u,le),...He(`${l}-forward`,r,n,d,le,_,de,me).getCommandNodes(e),E({id:`${l}-reset-loss-invalid`,variant:`reset-loss-certificate-and-exact-digits`,invocationCount:L.length,bindings:[Q(`lossInvalid`,I),Q(`exactLoss`,L)],body:`exactLoss[exactLossOffset + index] = 0u;
        if (index == 0u) { lossInvalid[lossInvalidOffset] = 0u; }`}),E({id:`${l}-masked-residual`,variant:`residual-magnitudes-and-adjoints`,invocationCount:H.length,bindings:[Z(`eligibleCount`,M),Z(`predictions`,de),Z(`targets`,H),Q(`adjoints`,ge),Q(`magnitudes`,_e),{name:`lossInvalid`,view:I,type:`atomic<u32>`,access:`read_write`}],constants:{BATCH_SIZE:d,BAND_COUNT:y},declarations:V+`override BATCH_SIZE: u32; override BAND_COUNT: u32;`,body:Ae}),...Se(`${l}-max-residual`,_e,U,`max`),E({id:`${l}-scaled-loss-terms`,variant:`square-residuals-relative-to-largest-exponent`,invocationCount:ve.length,bindings:[Z(`magnitudes`,_e),Z(`maximum`,U),Q(`lossTerms`,ve),{name:`exactLoss`,view:L,type:`atomic<u32>`,access:`read_write`}],declarations:i+je+Me,body:Pe}),...Se(`${l}-sum-loss`,ve,re,`sum`)];return a<f&&h.push(...He(`${l}-backward`,r,n,d,le,_,pe,he,{outputGradients:ge,parameterGradients:ye,inputGradients:be}).getCommandNodes(e)),h.push(E({id:`${l}-publish-loss`,variant:`certify-loss-and-derivatives`,invocationCount:1,bindings:[Z(`forwardComplete`,me),...a<f?[Z(`backwardComplete`,he)]:[],Z(`lossInvalid`,I),Z(`eligibleCount`,M),Z(`maximum`,U),Z(`lossTotal`,re),Z(`exactLoss`,L),Q(`loss`,P)],declarations:se+i+je+Ne,body:`let valid = forwardComplete[forwardCompleteOffset] == 1u && lossInvalid[lossInvalidOffset] == 0u
        ${a<f?`&& backwardComplete[backwardCompleteOffset] == 1u`:``};
      if (!valid) {
        loss[lossOffset] = getNaN();
        return;
      }
      let activeCount = min(eligibleCount[eligibleCountOffset], ${d}u);
      let count = activeCount * ${y}u;
      let largest = getAdamMagnitudeParts(bitcast<f32>(maximum[maximumOffset]));
      if (largest.exponent < -75) {
        loss[lossOffset] = 0.0;
        return;
      }
      let scaledMean = lossTotal[lossTotalOffset] / f32(count);
      var mean = getAdamScaledMagnitude(scaledMean, 2 * largest.exponent);
      // Include the lower half of the first normal binade so rounding at the normal boundary
      // also uses the exact sum. Throughout this interval, a bitcast counts subnormal ULPs.
      if (canHaveSubnormalLoss(largest.exponent) && bitcast<u32>(mean) < 0x00c00000u) {
        mean = roundExactLoss(count);
      }
      loss[lossOffset] = mean;`})),h}function Ce(e){return E({id:`${t}-round-${e}-check-optimizer`,variant:`check-finite-optimizer-state`,invocationCount:S.parameterCount,bindings:[Z(`weights`,_),Z(`firstMoment`,ee),Z(`secondMoment`,te),{name:`invalid`,view:g.invalidCount,type:`atomic<u32>`,access:`read_write`}],declarations:V,body:`if (!(isFiniteValue(weights[weightsOffset + index]) &&
          isFiniteValue(firstMoment[firstMomentOffset + index]) &&
          isFiniteValue(secondMoment[secondMomentOffset + index]))) {
          atomicStore(&invalid[invalidOffset], 1u);
        }`})}let we=W(0),G=Ce(0),K=Array.from(new Set([1,...[...we,G].map(e=>e.workload?.maximumWorkgroupCount??0)])),q=K.length+1,J=Math.ceil((f+1)/2),Y=[`even`,`odd`].map(n=>h(e,`${t}-${n}-round-dispatch`,`uint32`,3*q*J,F.STORAGE|F.INDIRECT)),Te=`const ROUND_GROUPS = array<u32, ${q}>(${[...K,0].map(e=>`${e}u`).join(`, `)});`;C.push(E({id:`${t}-reset-dispatches`,variant:`initialize-zero-dispatches-and-arm-first-round`,invocationCount:q*J,bindings:[Z(`eligibleCount`,M),...z?[Z(`timeInvalid`,z)]:[],Q(`evenDispatch`,Y[0]),Q(`oddDispatch`,Y[1]),Q(`invalid`,g.invalidCount)],declarations:Te,body:`let nonempty = eligibleCount[eligibleCountOffset] != 0u${z?` && timeInvalid[timeInvalidOffset] == 0u`:``};
    var firstGroups = 0u;
    if (nonempty && index < ${q}u) { firstGroups = ROUND_GROUPS[index]; }
    let commandWord = index * 3u;
    evenDispatch[evenDispatchOffset + commandWord] = firstGroups;
    oddDispatch[oddDispatchOffset + commandWord] = 0u;
    evenDispatch[evenDispatchOffset + commandWord + 1u] = 1u;
    oddDispatch[oddDispatchOffset + commandWord + 1u] = 1u;
    evenDispatch[evenDispatchOffset + commandWord + 2u] = 1u;
    oddDispatch[oddDispatchOffset + commandWord + 2u] = 1u;
    if (index == 0u) { invalid[invalidOffset] = u32(!nonempty); }`}));function X(n,r,i=!1){let a=n.workload?.maximumWorkgroupCount??0,o=i?K.length:K.indexOf(a);if(B(t,n.type===`compute`&&(i||!n.condition)&&n.workload?.commandCount===1&&o>=0&&a>0&&a<=e.device.limits.maxComputeWorkgroupsPerDimension,`training pass ${n.id} must be a single 1-D dispatch with a declared workgroup count`),n.type!==`compute`)return n;let s=Y[(r+Number(i))%2],c=3*(Math.floor(r/2)*q+o);return{...n,condition:{id:`${n.id}-round-dispatch`,source:`gpu`,mode:`indirect`,buffer:s.buffer,byteOffset:s.byteOffset+4*c},resources:[...(n.resources??[]).filter(e=>e.usage!==`indirect`),{buffer:s,usage:`indirect`}]}}for(let n=0;n<=f;n++){let r=n===0?we:W(n);C.push(...r.map(e=>X(e,n)));let[i,o]=new a({id:`${t}-round-${n}-adam`,gradients:ye,loss:P,parameters:ne,maximumIterations:f,output:xe}).getCommandNodes(e);if(C.push(X(i,n)),n===f)continue;B(t,o?.type===`compute`&&o.condition?.source===`gpu`,`GPUAdamStep update must supply its indirect dispatch`);let s=e.createDataView(o.condition.buffer,{format:`uint32`,length:1,byteOffset:o.condition.byteOffset}),c=Y[(n+1)%2],l=3*(Math.floor(n/2)*q+K.length),u=3*Math.floor((n+1)/2)*q;C.push(X(E({id:`${t}-round-${n}-copy-adam-dispatch`,variant:`forward-adam-dispatch-to-initialized-bank`,invocationCount:1,bindings:[Z(`adamDispatch`,s),Q(`nextDispatch`,c)],declarations:`override ADAM_COMMAND_WORD: u32;`,constants:{ADAM_COMMAND_WORD:l},body:`nextDispatch[nextDispatchOffset + ADAM_COMMAND_WORD] = adamDispatch[adamDispatchOffset];`}),n),X(o,n,!0),X(n===0?G:Ce(n),n),X(E({id:`${t}-round-${n}-advance`,variant:`arm-next-round-if-still-fitting`,invocationCount:K.length,workgroupSize:256,bindings:[Z(`converged`,g.converged),Z(`invalid`,g.invalidCount),Q(`nextDispatch`,c)],declarations:Te+`override NEXT_ROUND_WORD: u32;`,constants:{NEXT_ROUND_WORD:u},body:`if (converged[convergedOffset] == 0u && invalid[invalidOffset] == 0u) {
          nextDispatch[nextDispatchOffset + NEXT_ROUND_WORD + index * 3u] = ROUND_GROUPS[index];
        }`}),n))}return C.push(E({id:`${t}-certificate`,variant:`fit-certificate`,invocationCount:1,bindings:[Z(`invalid`,g.invalidCount),Q(`complete`,g.complete),Q(`approximation`,g.approximation),Q(`limited`,g.iterationLimitReached)],body:`let valid = invalid[invalidOffset] == 0u;
    complete[completeOffset] = u32(valid);
    approximation[approximationOffset] = 1u;
    if (!valid) { limited[limitedOffset] = 0u; }`})),C}var Ge={encodings:[`int64-words`],axisKinds:[`irregular`]};function Ke(e,t,n){B(e,typeof n==`object`&&!!n,`${t} must describe an irregular int64-words time axis`);let r=g(n,[`encoding`,`unit`,`epoch`,`timeZone`,`axis`]),i=r.axis?.kind;return B(e,i===`irregular`,`${t}.axis.kind must be irregular`),B(e,r.encoding===`int64-words`,`${t}.encoding must be int64-words`),Object.freeze(le(`${e} ${t}`,{...r,axis:Object.freeze({kind:i})},Ge))}function qe(e,t,n,r){B(e,typeof t==`object`&&!!t,`frames must supply frame-major values and observationTimes for model.temporalLayout aligned-frames`);let i=g(t,[`layout`,`values`,`mask`,`observationTimes`,`temporalContext`]);B(e,i.layout===`frame-major`,`frames.layout must be frame-major`),d(i.observationTimes,[`uint32x2`],`${e} frames.observationTimes`,e);let a=i.observationTimes.length;u(e,`frames.observationTimes.length`,a,2,xe);let o=n*a;u(e,`frames observation count (grid cell count times frames.observationTimes.length)`,o,2,xe),d(i.values,[`float32`],`${e} frames.values`,e),c(e,`frames.values`,i.values,o*r),i.mask!==void 0&&(d(i.mask,[`uint32`],`${e} frames.mask`,e),c(e,`frames.mask`,i.mask,o));let s=Ke(e,`frames.temporalContext`,i.temporalContext);return Object.freeze({...i,temporalContext:s})}function Je(e,t,n,r){B(e,n!==void 0,`${t} must hold ${r} packed uint32x2 rows`),d(n,[`uint32x2`],`${e} ${t}`,e),c(e,t,n,r)}var Ye=[`complete`,`approximation`],Xe=[...Ye,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],Ze=32,Qe=8,$e=536870912,et=268435456,tt=class{id;layout;estimatedCommandNodeCount;compression;fittedModel;props;shape;views;largestScratchWords;constructor(i){let a=g(i,[`id`,`mode`,`grid`,`model`,`spatialContext`,`gridParameters`,`denseControls`,`frequencies`]),o=a.id??`raster-neural-field`;this.id=o,B(o,a.mode===`fit`||a.mode===`decode`,`mode must be fit or decode`);let c=W(o,a.model,!0),{layout:d,bandCount:h,layers:v,denseLayout:b,coordinateFrame:S,temporal:C}=c,T=S===`unit-sphere`,E=T?e(o,a.spatialContext??r,n):e(o,a.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`,`none`]});B(o,!!a.grid,`grid must supply dimensions and an affine`);let D=g(a.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);B(o,Array.isArray(D.affine),`grid.affine must contain six finite values`);let O=re(D),k=J(o,O);T&&(B(o,E.datum===void 0||t(E.datum)===`EPSG:4326`,`spatialContext.datum must identify WGS84 for a unit-sphere coordinateFrame`),Te(o,O)),this.layout=d,this.shape={cellCount:k,plan:c};let A={id:o,grid:O,spatialContext:E,model:c.model,gridParameters:a.gridParameters,denseControls:a.denseControls,frequencies:a.frequencies},j={gridParameters:A.gridParameters,denseControls:A.denseControls,frequencies:A.frequencies};x(o,`gridParameters`,A.gridParameters,`float32`,6),x(o,`denseControls`,A.denseControls,`float32`,d.controlCount),B(o,!!A.frequencies==!!d.frequencyValueCount,`frequencies is required for fourier and must be omitted for siren`),A.frequencies&&x(o,`frequencies`,A.frequencies,`float32`,d.frequencyValueCount);let N={},ne=b.layers.reduce((e,t)=>e+t.inputWidth*t.width,0),P,F=1,ie=1,ae=2*k,I=0;if(a.mode===`fit`){let e=g(i,[`bands`,`frames`,`initialWeights`,`minibatchParameters`,`adamParameters`,`batchSize`,`maximumIterations`,`output`]),{batchSize:t,maximumIterations:n}=e,r=C?qe(o,e.frames,k,h):void 0;B(o,C?e.bands===void 0:e.frames===void 0,C?`bands must be omitted for model.temporalLayout aligned-frames`:`frames must be omitted unless model.temporalLayout is aligned-frames`);let a=r?k*r.observationTimes.length:k;r&&(j[`frames.values`]=r.values,j[`frames.mask`]=r.mask,j[`frames.observationTimes`]=r.observationTimes,ae=2*a),u(o,`batchSize`,t,1,Math.min(a,Se)),u(o,`maximumIterations`,n,1,512),B(o,C||Array.isArray(e.bands)&&e.bands.length===h,`bands must contain ${h} raster bands`);let s=Array.from(e.bands??[],(e,t)=>{let n=`bands[${t}]`;B(o,!!e?.storage,`${n} must be a float32 buffer band`);let r=ee(e);return B(o,r.format===`float32`&&r.storage.kind===`buffer`,`${n} must be a float32 buffer band`),te(r,O,`${o} ${n}`),x(o,`${n}.storage.values`,r.storage.values,`float32`,k),r.validity&&x(o,`${n}.validity`,r.validity,`uint32`,k),r.scale!==void 0&&m(o,`${n}.scale`,r.scale),r.offset!==void 0&&m(o,`${n}.offset`,r.offset),r.noDataValue!==void 0&&!Number.isNaN(r.noDataValue)&&m(o,`${n}.noDataValue`,r.noDataValue),j[`${n}.storage.values`]=r.storage.values,j[`${n}.validity`]=r.validity,Object.freeze({...r,format:r.format,storage:r.storage})});x(o,`initialWeights`,e.initialWeights,`float32`,d.parameterCount),x(o,`minibatchParameters`,e.minibatchParameters,`uint32`,3),x(o,`adamParameters`,e.adamParameters,`float32`,6),j.initialWeights=e.initialWeights,j.minibatchParameters=e.minibatchParameters,j.adamParameters=e.adamParameters,B(o,!!e.output,`output must supply weights, lossHistory and status`);let l=g(e.output,[`weights`,`lossHistory`,`timeNormalization`,`status`]);nt(o,l.status,Xe);let f=Object.freeze({...l,status:_(o,l.status,Xe)});x(o,`output.weights`,f.weights,`float32`,d.parameterCount),x(o,`output.lossHistory`,f.lossHistory,`float32`,n+1),N[`output.weights`]=f.weights,N[`output.lossHistory`]=f.lossHistory,r?(Je(o,`output.timeNormalization`,f.timeNormalization,2),N[`output.timeNormalization`]=f.timeNormalization):B(o,f.timeNormalization===void 0,`output.timeNormalization must be omitted unless model.temporalLayout is aligned-frames`);for(let e of Xe)N[`output.status.${e}`]=f.status[e];this.props=Object.freeze({...A,...e,mode:`fit`,bands:Object.freeze(s),frames:r,output:f}),this.fittedModel=Object.freeze({model:Object.freeze({...c.model,coordinateFrame:S}),weights:f.weights,fitComplete:f.status.complete,denseControls:A.denseControls,frequencies:A.frequencies,...T?{}:{trainingGrid:O},...r?{timeNormalization:f.timeNormalization,temporalContext:r.temporalContext}:{}}),this.compression=Object.freeze({cellCount:k,sourceValueCount:a*h,parameterCount:d.parameterCount,storedParameterCount:d.storedParameterCount,ratio:a*h/d.storedParameterCount}),P=t,F=n+1,ie=4;let p=Math.ceil(t/256),y=28+h+14*v.length,b=3*(y+1)*Math.ceil(F/2);ae=Math.max(ae,p*d.parameterCount,b),I=a*(12+2*h)+5*d.parameterCount+2*b+(r?r.observationTimes.length+1:0),this.estimatedCommandNodeCount=32+3*h+128+Ze+F*y+(C?2:0)}else{let e=g(i,[`weights`,`fitComplete`,`queryTime`,`timeNormalization`,`temporalContext`,`output`]),t;C?(Je(o,`queryTime`,e.queryTime,1),Je(o,`timeNormalization`,e.timeNormalization,2),t=Ke(o,`temporalContext`,e.temporalContext),j.queryTime=e.queryTime,j.timeNormalization=e.timeNormalization):B(o,e.queryTime===void 0&&e.timeNormalization===void 0&&e.temporalContext===void 0,`queryTime, timeNormalization and temporalContext must be omitted unless model.temporalLayout is aligned-frames`),x(o,`weights`,e.weights,`float32`,d.parameterCount),e.fitComplete&&x(o,`fitComplete`,e.fitComplete,`uint32`,1),j.weights=e.weights,j.fitComplete=e.fitComplete,B(o,!!e.output,`output must supply values and status`);let n=g(e.output,[`values`,`status`]);nt(o,n.status,Ye);let r=Object.freeze({...n,status:_(o,n.status,Ye)});x(o,`output.values`,r.values,`float32`,k*h),N[`output.values`]=r.values;for(let e of Ye)N[`output.status.${e}`]=r.status[e];this.props=Object.freeze({...A,...e,mode:`decode`,temporalContext:t,output:r}),C&&(I=2),P=k,this.estimatedCommandNodeCount=10+2*v.length+Number(T)+2*Number(C)}for(let[e,t]of Object.entries(N))e.startsWith(`output.status.`)&&x(o,e,t,`uint32`,1);M(o,N);let L=new Set;for(let[e,t]of Object.entries(N)){let n=s(t);B(o,!L.has(n),`${e} must use a distinct writable buffer`),L.add(n)}p(o,N,j),this.views={...j,...N};let R=v.reduce((e,t)=>e+t.width,0);a.mode===`decode`&&l(o,`dense decode scratch byteLength`,4*k*(2*R-h),et);let z=Math.max(d.featureCount,...v.map(e=>e.width));this.largestScratchWords=Math.max(ae,P*(C?Math.max(z,c.coordinateWidth):z)),l(o,`scratch binding byteLength`,4*this.largestScratchWords,w);let oe=8+2*d.featureCount+8*h+(C?c.coordinateWidth:0),V=ie===4?(2*Math.ceil(P/256)+3)*d.parameterCount:0,se=I+F*(P*(oe+(ie===4?12:2)*R)+V+256);l(o,`logical scratch byteLength`,4*se,$e),l(o,`multiplyAccumulateCount`,P*F*(ie*ne+(C?6:4)*c.frequencyCount),y),f(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,shape:r}=this;j(e,t,this.views);let{limits:i}=e.device;if(o(e.device,t,`neural field scratch`,4*this.largestScratchWords,`reduce grid, model or batch size`),l(t,`scratch buffer byteLength`,4*this.largestScratchWords,i.maxBufferSize),u(t,`maxComputeWorkgroupSizeX`,i.maxComputeWorkgroupSizeX,256,4294967295),u(t,`maxComputeWorkgroupSizeY`,i.maxComputeWorkgroupSizeY,16,4294967295),u(t,`maxComputeInvocationsPerWorkgroup`,i.maxComputeInvocationsPerWorkgroup,256,4294967295),u(t,`maxComputeWorkgroupStorageSize`,i.maxComputeWorkgroupStorageSize,2048,4294967295),u(t,`maxStorageBuffersPerShaderStage`,i.maxStorageBuffersPerShaderStage,n.mode===`fit`?8:5,4294967295),n.mode===`fit`){if(u(t,`maxComputeWorkgroupsPerDimension`,i.maxComputeWorkgroupsPerDimension,65535,4294967295),n.bands.some(we))for(let e of[`width`,`height`])l(t,`grid.${e} raster band conversion workgroups`,Math.ceil(n.grid[e]/Qe),i.maxComputeWorkgroupsPerDimension);return We(e,t,n,r.plan,r.cellCount)}return Ue(e,t,n,r.plan,r.cellCount)}};function nt(e,t,n){B(e,!!t,`output.status must supply ${n.join(`, `)}`),B(e,Object.keys(t).every(e=>n.includes(e)),`output.status supports only ${n.join(`, `)}`)}export{Ce as a,pe as c,Y as i,Fe as n,W as o,Se as r,J as s,tt as t};