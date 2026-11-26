"""Generate Metal library for single-primitive MegaMoESConvOp (concurrent up||gate + fused swiglu + combine_sconv)."""

import sys
from hashlib import sha256
from pathlib import Path

from mlx_dspark import inkling_kernels as K

source = [
    "#include <metal_stdlib>\nusing namespace metal;\nusing float16_t = half;\n",
    K._HEADER,
]

# 1. Router GEMV (bf16 x @ bf16 gate^T -> fp32 logits [R, 128])
source.append(r"""
kernel void turbo_router_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant int& R [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int H = 2304;
    constexpr int E = 128;
    const int row = int(tgid.z);
    const int e = int(tgid.y) * 4 + int(sg);
    if (row >= R || e >= E) return;
    const device uint16_t* xp = (const device uint16_t*)x + size_t(row) * H;
    const device uint16_t* gp = (const device uint16_t*)gate + size_t(e) * H;
    float acc = 0.0f;
    for (int k = int(lane) * 4; k < H; k += 128) {
        const float4 xv = as_type<float4>(uint4(*(const device packed_ushort4*)(xp + k)) << 16);
        const float4 gv = as_type<float4>(uint4(*(const device packed_ushort4*)(gp + k)) << 16);
        acc += (xv.x * gv.x + xv.y * gv.y) + (xv.z * gv.z + xv.w * gv.w);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[size_t(row) * E + e] = acc;
}
""")

# 2. Compact route kernels for rows 1..8
for rows in range(1, 9):
    name = f"turbo_route_{rows}"
    body = K._route_source(128, 8, rows, 8.0)
    body = body.replace(
        "threadgroup int tg_expert[R];", "threadgroup int tg_expert[R], sorted[R];"
    )
    body = body.replace("eids[pos] = mine;", "sorted[pos] = mine; eids[pos] = mine;")
    body += """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint u = 0;
        for (uint first = 0; first < R; ) {
            uint end = first + 1;
            while (end < R && sorted[end] == sorted[first]) ++end;
            runs[3 * u] = uint(sorted[first]);
            runs[3 * u + 1] = first;
            runs[3 * u + 2] = end - first;
            ++u;
            first = end;
        }
        count[0] = u;
    }"""
    source.append(f"""kernel void {name}(
        device const float* logits [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        device int* eids [[buffer(2)]],
        device int* src [[buffer(3)]],
        device int* order [[buffer(4)]],
        device float* wts [[buffer(5)]],
        device uint* runs [[buffer(6)]],
        device uint* count [[buffer(7)]],
        uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
        {body}
    }}""")

# 3. Compact fixed-grid expert projection kernels (bits in (4, 8), N in (1152, 2304))
for bits, gs in ((4, 16), (8, 32)):
    for ki, n in ((2304, 1152), (1152, 2304)):
        name = f"turbo_proj_{bits}_{n}"
        body = K._SOURCE_RUN
        body = body.replace("const int R = int(eids_shape[0]);", "")
        body = body.replace("const int K = x_shape[x_ndim - 1];", "")
        lo = body.index("const int expert")
        hi = body.index("const int out_row", lo)
        body = (
            body[:lo]
            + """for (uint u = first; u < count[0]; u += groups.z) {
            const int expert = int(runs[3 * u]);
            const int first = int(runs[3 * u + 1]);
            const int end = first + int(runs[3 * u + 2]);
        """
            + body[hi:]
            + "\n}"
        )
        source.append(f"""kernel void {name}(
            device const bfloat* x [[buffer(0)]],
            device const uint* w [[buffer(1)]],
            device const uchar* s [[buffer(2)]],
            device const float* g [[buffer(3)]],
            device const int* eids [[buffer(4)]],
            device const int* src [[buffer(5)]],
            device const int* dst [[buffer(6)]],
            device const uint* runs [[buffer(7)]],
            device const uint* count [[buffer(8)]],
            device bfloat* out [[buffer(9)]],
            constant int& R [[buffer(10)]],
            uint3 groups [[threadgroups_per_grid]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
            using T = bfloat;
            constexpr int K = {ki}, OUT_N = {n}, BITS = {bits}, GS = {gs};
            constexpr bool FAST = {str(K.fast_variant(bits, ki)).lower()};
            constexpr bool HAS_GS = {str(bits == 4).lower()};
            {body}
        }}""")

# 4. Native Metal softcapped SwiGLU (bit-exact to mlx_vlm._softcapped_swiglu)
source.append(r"""
kernel void turbo_softcapped_swiglu(
    device const bfloat* up [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant int& N [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) >= N) return;
    const float g = float(gate[i]);
    const float u = float(up[i]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    const float sig = (g < 0.0f) ? y : (1.0f - y);
    const float tg = metal::precise::tanh(g / 4.0f) * 4.0f;
    const float tu = metal::precise::tanh(u / 25.0f);
    out[i] = bfloat(((tg * sig) * tu) * 25.0f);
}
""")

# 5. Fused combine_routes + mlp_sconv + residual (chain and tree, bit-exact)
for is_tree in (False, True):
    name = "turbo_combine_sconv_tree" if is_tree else "turbo_combine_sconv_chain"
    tap = (
        "int p = int(cidx[t * 4 + j]) - 3;"
        if is_tree
        else "int p = int(t) + j - 3;"
    )
    extra_arg = "device const int* cidx [[buffer(7)]]," if is_tree else ""
    p_idx = 8 if is_tree else 7
    source.append(f"""
struct SConvParams {{
    int L;
    int C;
    float divisor;
    int state_s1;
    int res_s1;
}};
kernel void {name}(
    device const bfloat* d [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* weight [[buffer(3)]],
    device const float* res [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device float* window [[buffer(6)]],
    {extra_arg}
    constant SConvParams& P [[buffer({p_idx})]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {{
    constexpr int TOPK = 8;
    constexpr int W = 4;
    const uint c_local = tid.x;
    const uint t = tid.y;
    const uint c = tgid.x * 32 + c_local;
    const int C = P.C;
    const int L = P.L;
    threadgroup float tg_h[8][32];
    float h_bf = 0.0f;
    if (int(c) < C && int(t) < L) {{
        float acc = 0.0f;
        for (int j = 0; j < TOPK; ++j) {{
            const size_t r = size_t(t) * TOPK + j;
            const float prod = static_cast<float>(d[r * C + c]) * wts[r];
            acc = prod + acc;
        }}
        h_bf = static_cast<float>(static_cast<bfloat>(acc));
        tg_h[t][c_local] = h_bf;
        window[(W - 1 + t) * C + c] = h_bf;
        if (t == 0) {{
            for (int s = 0; s < W - 1; ++s) {{
                window[s * C + c] = state[size_t(s) * P.state_s1 + c];
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(c) >= C || int(t) >= L) return;
    float value = 0.0f;
    for (int j = 0; j < W; ++j) {{
        {tap}
        float xv = p < 0
            ? state[size_t(p + W - 1) * P.state_s1 + c]
            : tg_h[p][c_local];
        float w = weight[size_t(c) * W + j];
        value = value + xv * w;
    }}
    float conv = float(bfloat((value + h_bf) / P.divisor));
    conv = conv + res[size_t(t) * P.res_s1 + c];
    out[size_t(t) * C + c] = bfloat(conv);
}}
""")

text = "\n".join(source)
# Note: SConvParams was declared twice if we emit in loop; fix by declaring once above loop!
text = text.replace(
    "\nstruct SConvParams {\n    int L;\n    int C;\n    float divisor;\n    int state_s1;\n    int res_s1;\n};\nkernel void turbo_combine_sconv_tree",
    "\nkernel void turbo_combine_sconv_tree",
)
Path(sys.argv[1]).write_text(
    'constexpr char turbo_shader_key[] = "itmoe_'
    + sha256(text.encode()).hexdigest()[:16]
    + '";\n'
    + 'constexpr char turbo_shader_source[] = R"ITMOE('
    + text
    + ')ITMOE";\n'
)
