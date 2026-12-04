import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,N as n,_ as r,j as i,w as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as u,n as d,t as f}from"./raster-grid-metadata-DO6MhI3g.js";import{r as p}from"./terrain-binding-preflight-BtK0W7sy.js";import{p as m,r as h}from"./wgsl-common-BKrfDSni.js";import{s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as _}from"./uint64-wgsl-j3I60ZlC.js";import{t as v}from"./raster-band-CkYV6eRc.js";import{t as y}from"./gpu-raster-grid-Czdi1kaA.js";import{n as b}from"./define-run-CmSjKmXo.js";import{a as x}from"./pointer-overlay-BrluZLp7.js";import{gt as S}from"./entry-preview-BpX85BBF.js";var C=`
${_}

fn slopeCalibrationExponent(word: u32) -> i32 {
  return i32(max((word >> 23u) & 255u, 1u)) - 150;
}

fn slopeCalibrationSignificand(word: u32) -> u32 {
  let implicitBit = select(0u, 0x00800000u, (word & 0x7f800000u) != 0u);
  return implicitBit | (word & 0x007fffffu);
}

// magnitude * 2^exponent, with at most 48 significant bits.
fn roundSlopeCalibrationWord(magnitude: vec2u, exponent: i32, signWord: u32) -> u32 {
  if (all(magnitude == vec2u(0u))) { return signWord; }
  let leadingBit = select(firstLeadingBit(magnitude.y), 32u + firstLeadingBit(magnitude.x),
    magnitude.x != 0u);
  // Keep 24 significant bits in normal results and use the fixed 2^-149 step for subnormals.
  let discardedCount = max(i32(leadingBit) - 23, -149 - exponent);
  if (discardedCount >= 64) { return signWord; }
  var significand: u32;
  if (discardedCount > 0) {
    let shift = u32(discardedCount);
    significand = shiftRightUint64(magnitude, shift).y;
    let truncated = shiftLeftUint64(vec2u(0u, significand), shift);
    let discarded = subtractUint64(magnitude, truncated);
    let halfway = shiftLeftUint64(vec2u(0u, 1u), shift - 1u);
    let order = compareUint64(discarded, halfway);
    significand += u32(order > 0 || (order == 0 && (significand & 1u) != 0u));
  } else {
    significand = magnitude.y << u32(-discardedCount);
  }
  let biasedExponent = exponent + discardedCount + 150;
  if (biasedExponent >= 255) { return signWord | 0x7f800000u; }
  // Include the implicit bit through addition. A rounding carry can advance the exponent.
  return signWord | ((u32(biasedExponent - 1) << 23u) + significand);
}

fn calibrateSlopeWord(rawWord: u32, scaleWord: u32, offsetWord: u32) -> u32 {
  // Integer product and rounding make the multiply observable before the add. WGSL permits
  // native multiply-add fusion and does not require native arithmetic to round to nearest.
  let product = multiplyUint32Wide(
    slopeCalibrationSignificand(rawWord), slopeCalibrationSignificand(scaleWord));
  let productWord = roundSlopeCalibrationWord(product,
    slopeCalibrationExponent(rawWord) + slopeCalibrationExponent(scaleWord),
    (rawWord ^ scaleWord) & 0x80000000u);
  if ((productWord & 0x7f800000u) == 0x7f800000u) { return productWord; }
  let productLarger = (productWord & 0x7fffffffu) >= (offsetWord & 0x7fffffffu);
  let larger = select(offsetWord, productWord, productLarger);
  let smaller = select(productWord, offsetWord, productLarger);
  let largerExponent = slopeCalibrationExponent(larger);
  // Reserve guard, round and sticky bits. Close subtraction is exact at this alignment.
  let shift = min(u32(largerExponent - slopeCalibrationExponent(smaller)), 31u);
  let largerSignificand = slopeCalibrationSignificand(larger) << 3u;
  let smallerSignificand = slopeCalibrationSignificand(smaller) << 3u;
  let sticky = u32((smallerSignificand & ((1u << shift) - 1u)) != 0u);
  let aligned = (smallerSignificand >> shift) | sticky;
  let sameSign = ((larger ^ smaller) & 0x80000000u) == 0u;
  let magnitude = select(largerSignificand - aligned, largerSignificand + aligned, sameSign);
  if (magnitude == 0u && !sameSign) { return 0u; }
  return roundSlopeCalibrationWord(vec2u(0u, magnitude), largerExponent - 3, larger & 0x80000000u);
}
`,w=`terrain-slope-stability`,T=100*2**62,E={soilDepth:0,unsaturatedUnitWeight:1,saturatedUnitWeight:2,waterUnitWeight:3,cohesion:4,frictionAngleDegrees:5,waterTableFraction:6};function D(t){let n=w;e(n,typeof t==`object`&&!!t,`settings must provide one soil record`);let r=Object.keys(E),i=new Float32Array(7);for(let e of r){let r=t[e];o(n,e,r,0,e===`waterTableFraction`?1:e===`frictionAngleDegrees`?90:1/0),i[E[e]]=r}let{soilDepth:a,unsaturatedUnitWeight:s,saturatedUnitWeight:c,waterUnitWeight:l,frictionAngleDegrees:u}=E;return e(n,i[a]>0,`soilDepth must be positive in float32`),e(n,i[s]>0,`unsaturatedUnitWeight must be positive in float32`),e(n,i[l]>0,`waterUnitWeight must be positive in float32`),e(n,i[c]>=i[s]&&i[c]>i[l],`saturatedUnitWeight must be at least unsaturatedUnitWeight and greater than waterUnitWeight in float32`),e(n,i[u]<90,`frictionAngleDegrees must be less than 90 in float32`),i}var O=Object.entries(E);function k(e,t,n,r,{slope:i,slopeUnits:a,parameters:o,scenarioBatch:s,output:c}){let l=c.status?.complete,u=[{name:`slopeValues`,view:i.storage.values,type:`u32`,access:`read`},{name:`soilValues`,view:o,type:`f32`,access:`read`},{name:`factorValues`,view:c.factorOfSafety,type:`f32`,access:`read_write`},{name:`factorValidity`,view:c.validity,type:`u32`,access:`read_write`}];i.validity&&u.push({name:`slopeValidity`,view:i.validity,type:`u32`,access:`read`}),s&&u.push({name:`batchWords`,view:s.batch,type:`u32`,access:`read`}),l&&u.push({name:`completeWord`,view:l,type:`u32`,access:`read_write`});let{noDataValue:d,scale:f=1,offset:p=0}=i,[_,v,y,b]=new Uint32Array(Float32Array.of(f,p,d??NaN,a===`percent`?T:90).buffer),x=d===void 0||Number.isNaN(d)?``:y&2147483647?` || rawSlopeWord == ${y}u`:` || (rawSlopeWord & 0x7fffffffu) == 0u`,S=_!==1065353216||!!(v&2147483647),w=S?`calibrateSlopeWord(rawSlopeWord, ${_}u, ${v}u)`:`rawSlopeWord`,E=`slopeWord ${a===`percent`?`>`:`>=`} ${b}u`,D=a===`percent`?`
  let grade = slopeValue * 0.01;
  if (grade > 1.0) {
    let inverseGrade = 1.0 / grade;
    let lengthInverse = inverseSqrt(1.0 + inverseGrade * inverseGrade);
    return vec2<f32>(lengthInverse, inverseGrade * lengthInverse);
  }
  let lengthInverse = inverseSqrt(1.0 + grade * grade);
  return vec2<f32>(grade * lengthInverse, lengthInverse);`:`
  return vec2<f32>(sin(slopeValue * DEGREES_TO_RADIANS), sin((90.0 - slopeValue) * DEGREES_TO_RADIANS));`,k=`
${s?`override CELL_COUNT: u32;`:``}
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
${h}
${m}
${S?C:``}

struct SoilParameters {
  ${O.map(([e])=>`${e}: f32,`).join(`
  `)}
}

fn hasValidSoilParameters(soil: SoilParameters) -> bool {
  return ${O.map(([e])=>`isFiniteValue(soil.${e})`).join(` &&
    `)} &&
    soil.soilDepth > 0.0 && soil.unsaturatedUnitWeight > 0.0 && soil.waterUnitWeight > 0.0 &&
    soil.saturatedUnitWeight >= soil.unsaturatedUnitWeight && soil.saturatedUnitWeight > soil.waterUnitWeight &&
    soil.cohesion >= 0.0 && soil.frictionAngleDegrees >= 0.0 && soil.frictionAngleDegrees < 90.0 &&
    soil.waterTableFraction >= 0.0 && soil.waterTableFraction <= 1.0;
}

fn getSlopeDirection(slopeValue: f32) -> vec2<f32> {
  ${D}
}

fn getSlopeStabilityFactor(cellIndex: u32, soil: SoilParameters) -> f32 {
  ${i.validity?`if (slopeValidity[slopeValidityOffset + cellIndex] == 0u) { return getNaN(); }`:``}
  let rawSlopeWord = slopeValues[slopeValuesOffset + cellIndex];
  if (!isFiniteValueBits(rawSlopeWord)${x}) { return getNaN(); }
  let slopeWord = ${w};
  // Positive float32 encodings increase with slope. The upper bound also excludes
  // negative, infinite and NaN words before any native slope arithmetic.
  if (slopeWord == 0u || ${E}) {
    return getNaN();
  }
  let direction = getSlopeDirection(bitcast<f32>(slopeWord));
  let slopeSine = direction.x;
  let slopeCosine = direction.y;
  let unsaturatedFraction = 1.0 - soil.waterTableFraction;
  let bulkUnitWeight = unsaturatedFraction * soil.unsaturatedUnitWeight +
    soil.waterTableFraction * soil.saturatedUnitWeight;
  let effectiveUnitWeight = unsaturatedFraction * soil.unsaturatedUnitWeight +
    soil.waterTableFraction * (soil.saturatedUnitWeight - soil.waterUnitWeight);

  // Divide the forces on a unit-width vertical slice by its slip-plane area. Its total bulk
  // weight drives shear. Only the effective normal stress contributes to friction.
  let bulkOverburden = soil.soilDepth * bulkUnitWeight;
  if (!isFiniteValue(bulkOverburden)) { return getNaN(); }
  let drivingStress = bulkOverburden * (slopeSine * slopeCosine);
  if (drivingStress <= 0.0) { return getNaN(); }
  let effectiveNormalStress = (soil.soilDepth * effectiveUnitWeight) * (slopeCosine * slopeCosine);
  // Form tan(phi) as sin(phi) / cos(phi), using the complementary angle for cos(phi).
  let friction = sin(soil.frictionAngleDegrees * DEGREES_TO_RADIANS) /
    sin((90.0 - soil.frictionAngleDegrees) * DEGREES_TO_RADIANS);
  return (soil.cohesion + effectiveNormalStress * friction) / drivingStress;
}
`;return g(e,{id:`${t}-screen`,operation:t,invocationCount:r,bindings:u,declarations:k,constants:s?{CELL_COUNT:n}:void 0,body:`
${s?`let scenarioLane = index / CELL_COUNT;
// The second batch word is activeScenarioCount. The first word is an absolute scenario ID for RNG.
if (scenarioLane >= batchWords[batchWordsOffset + 1u]) { return; }
let cellIndex = index % CELL_COUNT;
let soilIndex = soilValuesOffset + scenarioLane * 7u;`:`let cellIndex = index;
let soilIndex = soilValuesOffset;`}
let soil = SoilParameters(\n  ${O.map(([,e])=>`soilValues[soilIndex + ${e}u]`).join(`,
  `)}\n);
let soilValid = hasValidSoilParameters(soil);
${l?`if (index == 0u) { completeWord[completeWordOffset] = select(0u, 1u, soilValid); }`:``}
var factor = getNaN();
if (soilValid) { factor = getSlopeStabilityFactor(cellIndex, soil); }
let factorValid = isFiniteValue(factor);
factorValues[factorValuesOffset + index] = select(getNaN(), factor, factorValid);
factorValidity[factorValidityOffset + index] = select(0u, 1u, factorValid);
`})}var A=class{id;factorOfSafetyUnits=`dimensionless`;props;cellCount;outputRowCount;constructor(t){let p=s(t,[`id`,`grid`,`slope`,`slopeUnits`,`parameters`,`scenarioBatch`,`output`]),m=p.id??`terrain-slope-stability`;this.id=m,e(m,p.grid!==null&&typeof p.grid==`object`,`grid must provide raster metadata`);let h=s(p.grid,[`width`,`height`,`affine`,`coordinateReferenceSystem`,`pixelInterpretation`,`level`,`levelZeroOrigin`]);e(m,Array.isArray(h.affine),`grid.affine must be six finite values`);let g=d(h),_=u(m,g),v=p.slopeUnits===void 0?`degrees`:p.slopeUnits;e(m,v===`degrees`||v===`percent`,`slopeUnits must be degrees or percent`),e(m,p.slope!==null&&typeof p.slope==`object`,`slope must provide a float32 raster buffer band`);let y=s(p.slope,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(m,typeof y.id==`string`&&y.id.length>0,`slope.id must be a nonempty band identifier`),e(m,y.format===`float32`,`slope.format must be float32`),e(m,y.storage!==null&&typeof y.storage==`object`,`slope.storage must provide a buffer view`);let b=s(y.storage,[`kind`,`values`]);e(m,b.kind===`buffer`,`slope.storage.kind must be buffer`);let x=Object.freeze({...y,storage:b});x.scale!==void 0&&o(m,`slope.scale`,x.scale),x.offset!==void 0&&o(m,`slope.offset`,x.offset),x.noDataValue!==void 0&&!Number.isNaN(x.noDataValue)&&o(m,`slope.noDataValue`,x.noDataValue),i(x.storage.values,[`float32`],`${m} slope.storage.values`),e(m,x.storage.values.length>=_,`slope.storage.values must hold at least ${_} rows`),x.validity!==void 0&&(i(x.validity,[`uint32`],`${m} slope.validity`),e(m,x.validity.length>=_,`slope.validity must hold at least ${_} rows`));let S;p.scenarioBatch!==void 0&&(e(m,p.scenarioBatch!==null&&typeof p.scenarioBatch==`object`,`scenarioBatch must provide cellCount, scenariosPerBatch and batch`),S=s(p.scenarioBatch,[`cellCount`,`scenariosPerBatch`,`batch`]),e(m,S.cellCount===_,`scenarioBatch.cellCount must equal grid.width * grid.height (${_})`),r(m,`scenarioBatch.scenariosPerBatch`,S.scenariosPerBatch,1,Math.floor(f/Math.max(_,7))),i(S.batch,[`uint32`],`${m} scenarioBatch.batch`),n(m,`scenarioBatch.batch`,S.batch,2));let C=S?.scenariosPerBatch??1,w=_*C,T=C*7,{parameters:E}=p;i(E,[`float32`],`${m} parameters`),e(m,E.length>=T,`parameters must hold at least ${T} rows`),e(m,p.output!==null&&typeof p.output==`object`,`output must provide factorOfSafety and validity`);let D=s(p.output,[`factorOfSafety`,`validity`,`status`]);e(m,D.status===void 0||D.status!==null&&typeof D.status==`object`,`output.status must be a record of named scalar views`);let O=D.status===void 0?void 0:c(m,D.status,[`complete`]),k=Object.freeze({...D,status:O});i(k.factorOfSafety,[`float32`],`${m} output.factorOfSafety`),i(k.validity,[`uint32`],`${m} output.validity`),e(m,k.factorOfSafety.length>=w,`output.factorOfSafety must hold at least ${w} rows`),e(m,k.validity.length>=w,`output.validity must hold at least ${w} rows`);let A=O?.complete;A!==void 0&&(e(m,S===void 0,`output.status.complete requires a standalone soil record`),i(A,[`uint32`],`${m} output.status.complete`),n(m,`output.status.complete`,A,1));let j={"output.factorOfSafety":k.factorOfSafety,"output.validity":k.validity,"output.status.complete":A};a(m,j,{"slope.storage.values":x.storage.values,"slope.validity":x.validity,parameters:E,"scenarioBatch.batch":S?.batch}),l(m,j,{strictAlignedBindings:!0}),this.props=Object.freeze({id:m,grid:g,slope:x,slopeUnits:v,parameters:E,scenarioBatch:S,output:k}),this.cellCount=_,this.outputRowCount=w}getCommandNodes(e){let{slope:n,parameters:r,scenarioBatch:i,output:a}=this.props;return t(this.id,e,[n.storage.values,n.validity,r,i?.batch,a.factorOfSafety,a.validity,a.status?.complete]),p(e,this.id,{slope:n,parameters:r,scenarioBatch:i,output:a}),[k(e,this.id,this.cellCount,this.outputRowCount,this.props)]}},j=b({parameters:S,caption:`Factor of safety on a synthetic slope grid. The ramp midpoint marks 1.`,createInputs(){let e=y({width:64,height:40}),t=new Float32Array(e.width*e.height),n=new Uint32Array(t.length).fill(1);for(let r=0;r<t.length;r++){let i=r%e.width,a=Math.floor(r/e.width),o=(i-29-8*Math.sin(a/9))/14,s=23+34*Math.exp(-(o**2))+5*Math.cos(a/5);t[r]=(s-10)/2,Math.hypot((i-49)/6,(a-14)/5)<1&&(n[r]=0),Math.hypot((i-14)/5,(a-28)/4)<1&&(t[r]=.1)}return{grid:e,slopes:t,validity:n}},build(e,{grid:t,slopes:n,validity:r},i){let a=e.upload(`slope`,`float32`,n),o=e.upload(`slope-validity`,`uint32`,r),s=e.allocate(`factor-of-safety`,`float32`,n.length),c=e.allocate(`factor-validity`,`uint32`,n.length),l=e=>D({soilDepth:e.soilDepth,unsaturatedUnitWeight:16,saturatedUnitWeight:20,waterUnitWeight:10,cohesion:4,frictionAngleDegrees:45,waterTableFraction:e.waterTableFraction}),u=e.upload(`soil`,`float32`,l(i));return e.graph.add(new A({grid:t,slope:v(a.view,t,{id:`slope`,validity:o.view,scale:2,offset:10,noDataValue:.1}),parameters:u.view,output:{factorOfSafety:s.view,validity:c.view}})),{outputs:{slopeValues:a,factorOfSafety:s},update:e=>u.write(l(e))}},interaction:x(S,{kind:`pad`,hint:`adjust soil settings`,x:`waterTableFraction`,y:`soilDepth`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Water ${Math.round(100*e.waterTableFraction)}% · depth ${e.soilDepth} m`})}),draw:({inputs:{grid:e},outputs:t})=>[{layer:`raster`,context:!0,values:t.slopeValues,columns:e.width,rows:e.height,ramp:`grey`,range:[0,30]},{layer:`raster`,values:t.factorOfSafety,columns:e.width,rows:e.height,ramp:`diverging`,range:[.2,1.8]}]});export{j as default};