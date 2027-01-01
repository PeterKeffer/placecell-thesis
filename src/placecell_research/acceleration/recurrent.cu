// Layout: [time, batch tile, gate, channel, 16]. A block computes four channels.
constexpr int H = LSTM ? 1024 : 512;
constexpr int G = LSTM ? 4 : 3;
constexpr int B = 16;
constexpr int S = H * B;

template<int K, int Groups>
__device__ __forceinline__ void project(const float4* x, const float4* weight,
                                        float (&result)[Groups]) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int group = tid / (32 * WARPS);
    weight += (blockIdx.x * Groups + group) * K;
    float acc[4][4] = {};

    // A warp covers eight input coordinates and all sixteen sequences.
    #pragma unroll 4
    for (int k = tid / 4 % (8 * WARPS); k < K; k += 8 * WARPS) {
        float4 v = x[k * 4 + lane % 4];
        float4 w = weight[k];
        float inputs[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc[0][b] += w.x * inputs[b];
            acc[1][b] += w.y * inputs[b];
            acc[2][b] += w.z * inputs[b];
            acc[3][b] += w.w * inputs[b];
        }
    }

    // Reduce over input coordinates while distributing batch entries among lanes.
    __shared__ float partial[WARPS * Groups][64];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = acc[i][0] + __shfl_xor_sync(0xffffffff, acc[i][0], 16);
        float b = acc[i][1] + __shfl_xor_sync(0xffffffff, acc[i][1], 16);
        float c = acc[i][2] + __shfl_xor_sync(0xffffffff, acc[i][2], 16);
        float d = acc[i][3] + __shfl_xor_sync(0xffffffff, acc[i][3], 16);
        a = (lane & 8 ? c : a) + __shfl_xor_sync(0xffffffff, lane & 8 ? a : c, 8);
        b = (lane & 8 ? d : b) + __shfl_xor_sync(0xffffffff, lane & 8 ? b : d, 8);
        a = (lane & 4 ? b : a) + __shfl_xor_sync(0xffffffff, lane & 4 ? a : b, 4);
        if (lane < 16) partial[tid / 32][i * B + lane] = a;
    }
    __syncthreads();
    if (tid >= 64) return;
    const int source = tid / 16 * 16 + tid % 4 * 4 + (tid / 4) % 4;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        #pragma unroll
        for (int w = 0; w < WARPS; ++w)
            result[g] += partial[g * WARPS + w][source];
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

extern "C" __global__ void forward_step(const float4* weight, float* gates, float* state,
                                        float* hidden, const float* bias, int t) {
    const int tile = t * gridDim.y + blockIdx.y;
    float q[G] = {};
    if (t > 0) project<H, G>((const float4*)(hidden + tile * S), weight, q);
    if (threadIdx.x >= 64) return;
    const int p = blockIdx.x * 64 + threadIdx.x;
    const int h = tile * S + p;
    const int g = tile * G * S + p;
#if LSTM
    float i = sigmoid(gates[g] + q[0]);
    float f = sigmoid(gates[g + S] + q[1]);
    float n = tanhf(gates[g + 2*S] + q[2]);
    float o = sigmoid(gates[g + 3*S] + q[3]);
    float c = f * state[h] + i * n;
    state[h + gridDim.y * S] = c;
    hidden[h + gridDim.y * S] = o * tanhf(c);
    gates[g] = i;
    gates[g + S] = f;
    gates[g + 2*S] = n;
    gates[g + 3*S] = o;
#else
    float r = sigmoid(gates[g] + (q[0] + bias[p/B]));
    float z = sigmoid(gates[g + S] + (q[1] + bias[p/B + H]));
    float v = q[2] + bias[p/B + 2*H];
    float n = tanhf(gates[g + 2*S] + r * v);
    hidden[h + gridDim.y * S] = (1.f - z) * n + z * hidden[h];
    gates[g] = r;
    gates[g + S] = z;
    gates[g + 2*S] = n;
    state[h] = v;
#endif
}

extern "C" __global__ void backward_step(const float4* weight, const float* gates,
        const float* state, const float* hidden, const float* dy, float* carry,
        float* dp, float* dq, int t, int steps) {
    const int tile = t * gridDim.y + blockIdx.y;
    float q[1] = {};
    if (t + 1 < steps)
        project<G*H, 1>((const float4*)(dq + (tile + gridDim.y) * G*S), weight, q);
    if (threadIdx.x >= 64) return;
    const int p = blockIdx.x * 64 + threadIdx.x;
    const int h = tile * S + p;
    const int g = tile * G * S + p;
    float dh = dy[h] + q[0];
#if LSTM
    float i = gates[g], f = gates[g + S], n = gates[g + 2*S], o = gates[g + 3*S];
    float y = tanhf(state[h + gridDim.y * S]);
    float dc = carry[blockIdx.y * S + p] + dh * o * (1.f - y*y);
    carry[blockIdx.y * S + p] = dc * f;
    dp[g] = dc * n * i * (1.f - i);
    dp[g + S] = dc * state[h] * f * (1.f - f);
    dp[g + 2*S] = dc * i * (1.f - n*n);
    dp[g + 3*S] = dh * y * o * (1.f - o);
#else
    dh += carry[blockIdx.y * S + p];
    float r = gates[g], z = gates[g + S], n = gates[g + 2*S];
    float dn = dh * (1.f - z) * (1.f - n*n);
    float dz = dh * (hidden[h] - n) * z * (1.f - z);
    float dr = dn * state[h] * r * (1.f - r);
    dp[g] = dq[g] = dr;
    dp[g + S] = dq[g + S] = dz;
    dp[g + 2*S] = dn;
    dq[g + 2*S] = dn * r;
    carry[blockIdx.y * S + p] = dh * z;
#endif
}
