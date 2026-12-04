import{d as e}from"./construction-snapshot-DoJVhTks.js";import{n as t}from"./uint64-wgsl-j3I60ZlC.js";import{d as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";var i=19,a=32,o=`
const TOTAL_WORD_COUNT: u32 = 10u;
alias FlowTotal = array<u32, 10>;

fn flowFloatSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, bits >= 0x800000u);
}

fn flowFloatShift(bits: u32) -> u32 {
  return max(bits >> 23u, 1u) - 1u;
}
`;function s(t,i,s,c){let l=[],u=c,d=s.length;for(let f=0;;f++){let p=Math.ceil(d/a),m=p===1?c:e(t,`${i}-partials-${f}`,`uint32`,p*10);if(l.push(r(t,{id:`${i}-level-${f}`,operation:`GPUFlowCartogram`,invocationCount:p,bindings:[n(`input`,f===0?s:u),n(`output`,m,`read_write`)],declarations:o,body:`var sum: FlowTotal;
let first = index * ${a}u;
let end = min(first + ${a}u, ${d}u);
for (var row = first; row < end; row++) {
  ${f===0?`
  let bits = bitcast<u32>(input[inputOffset + row]);
  if (bits >= 0x7f800000u || bits == 0u) { continue; }
  let shift = flowFloatShift(bits);
  let wholeWord = shift / 32u;
  let bit = shift % 32u;
  let significand = flowFloatSignificand(bits);
  var carry = 0u;
  for (var word = wholeWord; word < TOTAL_WORD_COUNT; word++) {
    var addend = 0u;
    if (word == wholeWord) { addend = significand << bit; }
    else if (word == wholeWord + 1u && bit != 0u) { addend = significand >> (32u - bit); }
    else if (carry == 0u) { break; }`:`
  var carry = 0u;
  for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
    let addend = input[inputOffset + TOTAL_WORD_COUNT * row + word];`}
    let previous = sum[word];
    let partial = previous + addend;
    sum[word] = partial + carry;
    carry = u32(partial < previous || sum[word] < partial);
  }
}
for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
  output[outputOffset + TOTAL_WORD_COUNT * index + word] = sum[word];
}`})),p===1)return l;d=p,u=m}}var c=`
${o}
${t}
const PRODUCT_WORD_COUNT: u32 = ${i}u;
alias FlowProduct = array<u32, ${i}>;

fn multiplyFlowTotal(total: FlowTotal, value: f32) -> FlowProduct {
  var result: FlowProduct;
  let bits = bitcast<u32>(value);
  if (value <= 0.0) { return result; }
  let shift = flowFloatShift(bits);
  let wholeWord = shift / 32u;
  let bit = shift % 32u;
  let significand = flowFloatSignificand(bits);
  var carry = 0u;
  var preceding = 0u;
  for (var word = 0u; word <= TOTAL_WORD_COUNT; word++) {
    var partial = vec2u(0u, carry);
    if (word < TOTAL_WORD_COUNT) {
      partial = addUint64(multiplyUint32Wide(total[word], significand), partial);
    }
    result[wholeWord + word] = (partial.y << bit) | preceding;
    carry = partial.x;
    preceding = 0u;
    if (bit != 0u) { preceding = partial.y >> (32u - bit); }
  }
  if (bit != 0u) { result[wholeWord + TOTAL_WORD_COUNT + 1u] = preceding; }
  return result;
}

fn flowMagnitude(first: FlowProduct, second: FlowProduct) -> FlowProduct {
  var firstIsLarger = true;
  for (var next = PRODUCT_WORD_COUNT; next > 0u; next--) {
    let word = next - 1u;
    if (first[word] != second[word]) {
      firstIsLarger = first[word] > second[word];
      break;
    }
  }
  var result: FlowProduct;
  var borrow = 0u;
  for (var word = 0u; word < PRODUCT_WORD_COUNT; word++) {
    let larger = select(second[word], first[word], firstIsLarger);
    let smaller = select(first[word], second[word], firstIsLarger);
    result[word] = larger - smaller - borrow;
    borrow = u32(larger < smaller || (larger == smaller && borrow != 0u));
  }
  return result;
}

fn normalizeFlowProduct(product: FlowProduct) -> vec2f {
  for (var next = PRODUCT_WORD_COUNT; next > 0u; next--) {
    let word = next - 1u;
    let leading = product[word];
    if (leading != 0u) {
      let bit = 31u - countLeadingZeros(leading);
      var significand = f32(leading);
      if (word != 0u) { significand += f32(product[word - 1u]) * 2.3283064365386963e-10; }
      let scale = bitcast<f32>((127u - bit) << 23u);
      return vec2f(significand * scale, f32(32u * word + bit));
    }
  }
  return vec2f(0.0);
}

fn flowRelativeAreaError(area: f32, weight: f32) -> f32 {
  var originalTotal: FlowTotal;
  var weightTotal: FlowTotal;
  for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
    originalTotal[word] = originalAreaTotal[originalAreaTotalOffset + word];
    weightTotal[word] = targetWeightTotal[targetWeightTotalOffset + word];
  }
  let targetProduct = multiplyFlowTotal(originalTotal, weight);
  let actual = multiplyFlowTotal(weightTotal, area);
  let numerator = normalizeFlowProduct(flowMagnitude(actual, targetProduct));
  if (numerator.x == 0.0) { return 0.0; }
  let denominator = normalizeFlowProduct(targetProduct);
  let ratioBits = bitcast<u32>(numerator.x / denominator.x);
  let exponent = i32(ratioBits >> 23u) + i32(numerator.y - denominator.y);
  if (exponent >= 255) {
    var infinityBits = 0x7f800000u;
    return bitcast<f32>(infinityBits);
  }
  // Keep nonzero evidence observable on devices that flush subnormal float32 results.
  if (exponent <= 0) { return bitcast<f32>(0x00800000u); }
  return bitcast<f32>((u32(exponent) << 23u) | (ratioBits & 0x7fffffu));
}
`;export{s as n,c as t};