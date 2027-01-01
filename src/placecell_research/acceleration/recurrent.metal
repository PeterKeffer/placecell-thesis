#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Keep matrix accumulators, the LSTM cell and backward carries in FP32.
#ifdef MIXED_PRECISION
using Scalar = half;
using Tile = simdgroup_half8x8;
#else
using Scalar = float;
using Tile = simdgroup_float8x8;
#endif

// Each threadgroup projects a tile of 16 sequences onto the same eight output channels.
// Weights are [channel block, input, gate, 8]. Split the input into contiguous ranges.
template <uint K, uint Gates, uint Parts>
inline void project(device const Scalar *x, device const Scalar *weight,
                    threadgroup float *partial, uint block, uint simd) {
    Tile a[2], b;
    simdgroup_float8x8 acc[2 * Gates];
    for (uint j = 0; j < 2 * Gates; ++j)
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    constexpr uint chunk = K / Parts;
    weight += block * K * Gates * 8;
    for (uint k = simd * chunk; k < (simd + 1) * chunk; k += 8) {
        simdgroup_load(a[0], x + k, K);
        simdgroup_load(a[1], x + k + 8 * K, K);
        for (uint g = 0; g < Gates; ++g) {
            simdgroup_load(b, weight + (k * Gates + g) * 8, Gates * 8);
            for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[g * 2 + j], a[j], b, acc[g * 2 + j]);
        }
    }
    for (uint j = 0; j < 2 * Gates; ++j)
        simdgroup_store(acc[j], partial + simd * Gates * 128 + j * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint Gates, uint Parts>
inline float combine(threadgroup const float *partial, uint i, uint gate = 0) {
    float sum = partial[gate * 128 + i];
    for (uint j = 1; j < Parts; ++j)
        sum += partial[(j * Gates + gate) * 128 + i];
    return sum;
}

inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }

// The cell state may exceed the finite range of Metal's fast tanh.
inline float saturated_tanh(float x) { return tanh(clamp(x, -16.f, 16.f)); }

kernel void lstm_forward(device const Scalar *weight, device Scalar *gates, device float *cells,
                         device Scalar *hidden, constant uint &t,
                         uint2 block [[threadgroup_position_in_grid]],
                         uint2 grid [[threadgroups_per_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint H = 1024, K = 4 * H;
    uint batch = grid.y * 16, start = t * batch + block.y * 16;
    threadgroup float part[4 * 4 * 128];
    project<H, 4, 4>(hidden + start * H, weight, part, block.x, simd);
    uint row = start + tid / 8, col = block.x * 8 + tid % 8;
    uint h = row * H + col, g = row * K + col;
    float input = sigmoid(gates[g] + combine<4, 4>(part, tid, 0));
    float forget = sigmoid(gates[g + H] + combine<4, 4>(part, tid, 1));
    float candidate = saturated_tanh(gates[g + 2 * H] + combine<4, 4>(part, tid, 2));
    float output = sigmoid(gates[g + 3 * H] + combine<4, 4>(part, tid, 3));
    float next = forget * cells[h] + input * candidate;
    hidden[h + batch * H] = output * saturated_tanh(next);
    cells[h + batch * H] = next;
    gates[g] = input;
    gates[g + H] = forget;
    gates[g + 2 * H] = candidate;
    gates[g + 3 * H] = output;
}

kernel void gru_forward(device const Scalar *weight, device Scalar *gates, device Scalar *projection,
                        device Scalar *hidden, device const Scalar *bias, constant uint &t,
                        uint2 block [[threadgroup_position_in_grid]],
                        uint2 grid [[threadgroups_per_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint H = 512, K = 3 * H;
    uint batch = grid.y * 16, start = t * batch + block.y * 16;
    threadgroup float part[4 * 3 * 128];
    project<H, 3, 4>(hidden + start * H, weight, part, block.x, simd);
    uint row = start + tid / 8, col = block.x * 8 + tid % 8;
    uint h = row * H + col, g = row * K + col;
    float r = sigmoid(gates[g] + (combine<3, 4>(part, tid, 0) + bias[col]));
    float z = sigmoid(gates[g + H] + (combine<3, 4>(part, tid, 1) + bias[col + H]));
    float q = combine<3, 4>(part, tid, 2) + bias[col + 2 * H];
    float n = saturated_tanh(gates[g + 2 * H] + r * q);
    hidden[h + batch * H] = (1.f - z) * n + z * hidden[h];
    gates[g] = r;
    gates[g + H] = z;
    gates[g + 2 * H] = n;
    projection[h] = q;
}

// Backpropagate the next step's gate gradients before differentiating the current gates.
kernel void lstm_backward(device const Scalar *weight, device const Scalar *gates,
                          device const float *cells, device const Scalar *dy,
                          device float *dc, device Scalar *dg, constant uint &t, constant uint &steps,
                          uint2 block [[threadgroup_position_in_grid]],
                          uint2 grid [[threadgroups_per_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint H = 1024, K = 4 * H;
    uint batch = grid.y * 16, start = t * batch + block.y * 16;
    threadgroup float part[2 * 128];
    if (t + 1 < steps)
        project<K, 1, 2>(dg + (start + batch) * K, weight, part, block.x, simd);
    for (uint i = tid; i < 128; i += 64) {
        uint row = i / 8, col = block.x * 8 + i % 8;
        uint p = (block.y * 16 + row) * H + col, h = t * batch * H + p, g = (start + row) * K + col;
        float dh = dy[h] + (t + 1 < steps ? combine<1, 2>(part, i) : 0.f);
        float input = gates[g], forget = gates[g + H], candidate = gates[g + 2 * H], output = gates[g + 3 * H];
        float y = saturated_tanh(cells[h + batch * H]);
        float d = dc[p] + dh * output * (1.f - y * y);
        dc[p] = d * forget;
        dg[g] = d * candidate * input * (1.f - input);
        dg[g + H] = d * cells[h] * forget * (1.f - forget);
        dg[g + 2 * H] = d * input * (1.f - candidate * candidate);
        dg[g + 3 * H] = dh * y * output * (1.f - output);
    }
}

kernel void gru_backward(device const Scalar *weight, device const Scalar *gates,
                         device const Scalar *projection, device const Scalar *hidden,
                         device const Scalar *dy, device float *carry, device Scalar *dp, device Scalar *dq,
                         constant uint &t, constant uint &steps,
                         uint2 block [[threadgroup_position_in_grid]],
                         uint2 grid [[threadgroups_per_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint H = 512, K = 3 * H;
    uint batch = grid.y * 16, start = t * batch + block.y * 16;
    threadgroup float part[4 * 128];
    if (t + 1 < steps)
        project<K, 1, 4>(dq + (start + batch) * K, weight, part, block.x, simd);
    uint row = tid / 8, col = block.x * 8 + tid % 8;
    uint p = (block.y * 16 + row) * H + col, h = t * batch * H + p, g = (start + row) * K + col;
    float dh = dy[h] + (t + 1 < steps ? carry[p] + combine<1, 4>(part, tid) : 0.f);
    float r = gates[g], z = gates[g + H], n = gates[g + 2 * H];
    float dn = dh * (1 - z) * (1 - n * n);
    float dz = dh * (hidden[h] - n) * z * (1 - z);
    float dr = dn * projection[h] * r * (1 - r);
    dp[g] = dr;
    dp[g + H] = dz;
    dp[g + 2 * H] = dn;
    dq[g] = dr;
    dq[g + H] = dz;
    dq[g + 2 * H] = dn * r;
    carry[p] = dh * z;
}
