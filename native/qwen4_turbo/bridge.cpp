// Isolated zero-allocation, L2/SLC-scratch C++/Metal primitives for Qwen4-35B-A3B:
//   1. Qwen4MegaMoEHCOp: route + pipelined shared_expert(8b) + compact active-run routed MoE(6b)
//                        + fused reduce_shared + hc_inject (+ optional next hc_norm)
//   2. Qwen4HyperConnOp: optional hc_inject_norm -> L2 scratch NORMED -> hc_down -> L2 scratch WLOW -> hc_up_mix
//   3. Qwen4GDNCoreOp:   strided conv+silu+qknorm + parallel ba_gates -> L2 scratch Q/K/V/G/BETA
//                        -> packed_hist -> L2 scratch OUT -> rms_norm_gated
#include "qwen4_shaders.h"
#include <mlx/allocator.h>
#include <mlx/array.h>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <mlx/transforms.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;
using mx::array;
using Arrays = std::vector<array>;

namespace MoeScratch {
constexpr int64_t EIDS   = 0;        // 128 * 4 = 512 B
constexpr int64_t SRC    = 512;      // 512 B
constexpr int64_t DST    = 1024;     // 512 B
constexpr int64_t WTS    = 1536;     // 512 B
constexpr int64_t RUNS   = 2048;     // 128 * 3 * 4 = 1536 B
constexpr int64_t COUNT  = 3584;     // 16 B
constexpr int64_t SGATE  = 3840;     // 32 B
constexpr int64_t SH_INT = 4096;     // 16 * 512 * 2 = 16384 B
constexpr int64_t SH_OUT = 20480;    // 16 * 2048 * 2 = 65536 B
constexpr int64_t SH_GU  = 86016;    // 16 * 1024 * 2 = 32768 B
constexpr int64_t DATA   = 118784;   // dynamic INTER + ROUTED
constexpr size_t  TOTAL  = 819200;
}

namespace HCScratch {
// WLOW [16, 256] bf16 = 8192 B, NORMED [16, 8192] bf16 = 262144 B
constexpr int64_t WLOW   = 0;
constexpr int64_t NORMED = 8192;
constexpr size_t  TOTAL  = 278528;
}

namespace GDNScratch {
// R <= 16:
//   Q    [16, 16, 128] bf16 = 65536 B
//   K    [16, 16, 128] bf16 = 65536 B
//   V    [16, 32, 128] bf16 = 131072 B
//   OUT  [16, 32, 128] bf16 = 131072 B
//   G    [16, 32]      fp32 = 2048 B
//   BETA [16, 32]      bf16 = 1024 B
constexpr int64_t Q    = 0;
constexpr int64_t K    = 65536;
constexpr int64_t V    = 131072;
constexpr int64_t OUT  = 262144;
constexpr int64_t G    = 393216;
constexpr int64_t BETA = 395264;
constexpr size_t  TOTAL = 401408;
}

static const MTL::Buffer* shared_moe_scratch() {
    static array scratch = []() {
        array a({int(MoeScratch::TOTAL)}, mx::uint8, nullptr, {});
        a.set_data(mx::allocator::malloc(MoeScratch::TOTAL));
        return a;
    }();
    return static_cast<const MTL::Buffer*>(scratch.buffer().ptr());
}

static const MTL::Buffer* shared_hc_scratch() {
    static array scratch = []() {
        array a({int(HCScratch::TOTAL)}, mx::uint8, nullptr, {});
        a.set_data(mx::allocator::malloc(HCScratch::TOTAL));
        return a;
    }();
    return static_cast<const MTL::Buffer*>(scratch.buffer().ptr());
}

static const MTL::Buffer* shared_gdn_scratch() {
    static array scratch = []() {
        array a({int(GDNScratch::TOTAL)}, mx::uint8, nullptr, {});
        a.set_data(mx::allocator::malloc(GDNScratch::TOTAL));
        return a;
    }();
    return static_cast<const MTL::Buffer*>(scratch.buffer().ptr());
}

static MTL::ComputePipelineState* get_pipe(mx::Device dev, const std::string& name) {
    auto& metal = mx::metal::device(dev);
    auto lib = metal.get_library(
        qwen4_shader_key,
        mx::fast::CompileOptions{},
        [] { return std::string(qwen4_shader_source); });
    return metal.get_kernel(name, lib);
}

static array make_weight_view(const array& owner, mx::Stream stream) {
    auto view = mx::as_strided(owner, {8}, {1}, 0, stream);
    mx::eval({owner, view});
    if (view.buffer().ptr() != owner.buffer().ptr() || view.offset() != owner.offset()) {
        throw std::runtime_error("weight view does not alias owner buffer");
    }
    return view;
}

// ========================= 1. Qwen4MegaMoEHCOp =========================

struct MoePipelines {
    MTL::ComputePipelineState* route;
    MTL::ComputePipelineState* sgate;
    MTL::ComputePipelineState* sh_swiglu;
    MTL::ComputePipelineState* mma_pipe;
    MTL::ComputePipelineState* shared_gu;
    MTL::ComputePipelineState* shared_dn;
    MTL::ComputePipelineState* moe_gu;
    MTL::ComputePipelineState* moe_dn;
    MTL::ComputePipelineState* reduce_inj;
};

class Qwen4MegaMoEHCOp final : public mx::Primitive {
    MoePipelines pipes_;
    const MTL::Buffer* scratch_;
    int rows_;
    int routes_;
    int slots_;
    int has_next_norm_;

  public:
    Qwen4MegaMoEHCOp(
        mx::Stream stream,
        MoePipelines pipes,
        const MTL::Buffer* scratch,
        int rows,
        int slots,
        bool has_next_norm)
        : Primitive(stream),
          pipes_(pipes),
          scratch_(scratch),
          rows_(rows),
          routes_(rows * 8),
          slots_(slots),
          has_next_norm_(has_next_norm ? 1 : 0) {}

    const char* name() const override { return "Qwen4MegaMoEHCOp"; }

    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("Qwen4MegaMoEHCOp requires GPU stream");
    }

    void eval_gpu(const Arrays& in, Arrays& out) override {
        auto& enc = mx::metal::get_command_encoder(stream());
        for (auto& a : out) {
            a.set_data(mx::allocator::malloc(a.nbytes()));
        }

        const int64_t blk_inter = ((int64_t(routes_) * 512 * 2 + 255) / 256) * 256;
        const int64_t off_inter  = MoeScratch::DATA;
        const int64_t off_routed = off_inter + blk_inter;

        // Stage 1: route + shared_gate_up (+ sgate), pipelined
        enc.set_compute_pipeline_state(pipes_.route);
        enc.set_input_array(in[1], 0);
        enc.set_input_array(in[21], 1);
        enc.set_buffer(scratch_, 2, MoeScratch::EIDS);
        enc.set_buffer(scratch_, 3, MoeScratch::SRC);
        enc.set_buffer(scratch_, 4, MoeScratch::DST);
        enc.set_buffer(scratch_, 5, MoeScratch::WTS);
        enc.set_buffer(scratch_, 6, MoeScratch::RUNS);
        enc.set_buffer(scratch_, 7, MoeScratch::COUNT);
        enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

        const bool use_mma = (rows_ >= 4 && pipes_.mma_pipe != nullptr);
        if (use_mma) {
            enc.set_compute_pipeline_state(pipes_.sgate);
            enc.set_input_array(in[0], 0);
            enc.set_input_array(in[2], 1);
            enc.set_buffer(scratch_, 2, MoeScratch::SGATE);
            enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));

            const int k_sgu = 2048;
            const int n_sgu = 1024;
            const int m_rows = rows_;
            enc.set_compute_pipeline_state(pipes_.mma_pipe);
            enc.set_input_array(in[12], 0);
            enc.set_input_array(in[13], 1);
            enc.set_input_array(in[14], 2);
            enc.set_input_array(in[0], 3);
            enc.set_buffer(scratch_, 4, MoeScratch::SH_GU);
            enc.set_bytes(k_sgu, 5);
            enc.set_bytes(n_sgu, 6);
            enc.set_bytes(m_rows, 7);
            enc.dispatch_threadgroups(MTL::Size(64, 1, 1), MTL::Size(32, 4, 1));
            enc.barrier();
        } else {
            enc.set_compute_pipeline_state(pipes_.shared_gu);
            enc.set_input_array(in[0], 0);
            enc.set_input_array(in[12], 1);
            enc.set_input_array(in[13], 2);
            enc.set_input_array(in[14], 3);
            enc.set_input_array(in[2], 4);
            enc.set_buffer(scratch_, 5, MoeScratch::SH_INT);
            enc.set_buffer(scratch_, 6, MoeScratch::SGATE);
            if (rows_ == 1) {
                enc.dispatch_threadgroups(MTL::Size(1, 129, 1), MTL::Size(32, 4, 1));
            } else {
                enc.dispatch_threadgroups(MTL::Size(1, 65, 1), MTL::Size(32, 2, 1));
            }
            enc.barrier();
        }

        // Stage 2: compact routed gate_up_6bit + (sh_swiglu if use_mma else shared_down_8bit)
        enc.set_compute_pipeline_state(pipes_.moe_gu);
        enc.set_input_array(in[0], 0);
        enc.set_input_array(in[3], 1);
        enc.set_input_array(in[4], 2);
        enc.set_input_array(in[5], 3);
        enc.set_input_array(in[6], 4);
        enc.set_input_array(in[7], 5);
        enc.set_input_array(in[8], 6);
        enc.set_buffer(scratch_, 7, MoeScratch::SRC);
        enc.set_buffer(scratch_, 8, MoeScratch::DST);
        enc.set_buffer(scratch_, 9, MoeScratch::RUNS);
        enc.set_buffer(scratch_, 10, MoeScratch::COUNT);
        enc.set_buffer(scratch_, 11, off_inter);
        enc.dispatch_threadgroups(MTL::Size(1, 64, slots_), MTL::Size(32, 4, 1));

        if (use_mma) {
            enc.set_compute_pipeline_state(pipes_.sh_swiglu);
            enc.set_buffer(scratch_, 0, MoeScratch::SH_GU);
            enc.set_buffer(scratch_, 1, MoeScratch::SH_INT);
            enc.dispatch_threadgroups(MTL::Size(rows_, 2, 1), MTL::Size(256, 1, 1));
        } else {
            enc.set_compute_pipeline_state(pipes_.shared_dn);
            enc.set_buffer(scratch_, 0, MoeScratch::SH_INT);
            enc.set_input_array(in[15], 1);
            enc.set_input_array(in[16], 2);
            enc.set_input_array(in[17], 3);
            enc.set_buffer(scratch_, 4, MoeScratch::SH_OUT);
            enc.dispatch_threadgroups(MTL::Size(1, 128, 1), MTL::Size(32, 4, 1));
        }
        enc.barrier();

        // Stage 3: compact routed down_6bit (+ shared_down_8bit if use_mma)
        enc.set_compute_pipeline_state(pipes_.moe_dn);
        enc.set_buffer(scratch_, 0, off_inter);
        enc.set_input_array(in[9], 1);
        enc.set_input_array(in[10], 2);
        enc.set_input_array(in[11], 3);
        enc.set_buffer(scratch_, 4, MoeScratch::DST);
        enc.set_buffer(scratch_, 5, MoeScratch::RUNS);
        enc.set_buffer(scratch_, 6, MoeScratch::COUNT);
        enc.set_buffer(scratch_, 7, off_routed);
        enc.dispatch_threadgroups(MTL::Size(1, 128, slots_), MTL::Size(32, 4, 1));

        if (use_mma) {
            const int k_sdn = 512;
            const int n_sdn = 2048;
            const int m_rows = rows_;
            enc.set_compute_pipeline_state(pipes_.mma_pipe);
            enc.set_input_array(in[15], 0);
            enc.set_input_array(in[16], 1);
            enc.set_input_array(in[17], 2);
            enc.set_buffer(scratch_, 3, MoeScratch::SH_INT);
            enc.set_buffer(scratch_, 4, MoeScratch::SH_OUT);
            enc.set_bytes(k_sdn, 5);
            enc.set_bytes(n_sdn, 6);
            enc.set_bytes(m_rows, 7);
            enc.dispatch_threadgroups(MTL::Size(128, 1, 1), MTL::Size(32, 4, 1));
        }
        enc.barrier();

        // Stage 4: fused reduce_shared + hc_inject (+ optional next hc_norm)
        enc.set_compute_pipeline_state(pipes_.reduce_inj);
        enc.set_buffer(scratch_, 0, off_routed);
        enc.set_buffer(scratch_, 1, MoeScratch::WTS);
        enc.set_buffer(scratch_, 2, MoeScratch::SH_OUT);
        enc.set_buffer(scratch_, 3, MoeScratch::SGATE);
        enc.set_input_array(in[18], 4);
        enc.set_input_array(in[19], 5);
        enc.set_input_array(in[20], 6);
        enc.set_input_array(in[21], 7);
        enc.set_output_array(out[0], 8);
        enc.set_output_array(has_next_norm_ ? out[1] : out[0], 9);
        enc.set_bytes(has_next_norm_, 10);
        enc.dispatch_threadgroups(MTL::Size(rows_ * 4, 1, 1), MTL::Size(256, 1, 1));
        enc.barrier();
    }
};

class TurboMoEHCLayer {
    mx::Device dev_;
    mx::Stream stream_;
    const MTL::Buffer* scratch_;
    int slots_cap_;
    bool has_next_norm_;
    array gate_w_f32_;
    array sgate_w_;
    array gw_, gs_, gb_;
    array uw_, us_, ub_;
    array dw_, ds_, db_;
    array sgu_w_, sgu_s_, sgu_b_;
    array sdn_w_, sdn_s_, sdn_b_;
    array next_norm_w_;
    std::vector<array> ones_masks_;
    std::vector<MoePipelines> pipes_by_row_;

  public:
    TurboMoEHCLayer(
        int slots_cap,
        const array& gate_w_f32,
        const array& sgate_w,
        const array& gw, const array& gs, const array& gb,
        const array& uw, const array& us, const array& ub,
        const array& dw, const array& ds, const array& db,
        const array& sgu_w, const array& sgu_s, const array& sgu_b,
        const array& sdn_w, const array& sdn_s, const array& sdn_b,
        const nb::object& next_norm_w_opt)
        : dev_(mx::Device::gpu),
          stream_(mx::default_stream(dev_)),
          scratch_(shared_moe_scratch()),
          slots_cap_(slots_cap),
          has_next_norm_(!next_norm_w_opt.is_none()),
          gate_w_f32_(mx::contiguous(gate_w_f32, false, stream_)),
          sgate_w_(mx::contiguous(sgate_w, false, stream_)),
          gw_(make_weight_view(gw, stream_)),
          gs_(make_weight_view(gs, stream_)),
          gb_(make_weight_view(gb, stream_)),
          uw_(make_weight_view(uw, stream_)),
          us_(make_weight_view(us, stream_)),
          ub_(make_weight_view(ub, stream_)),
          dw_(make_weight_view(dw, stream_)),
          ds_(make_weight_view(ds, stream_)),
          db_(make_weight_view(db, stream_)),
          sgu_w_(make_weight_view(sgu_w, stream_)),
          sgu_s_(make_weight_view(sgu_s, stream_)),
          sgu_b_(make_weight_view(sgu_b, stream_)),
          sdn_w_(make_weight_view(sdn_w, stream_)),
          sdn_s_(make_weight_view(sdn_s, stream_)),
          sdn_b_(make_weight_view(sdn_b, stream_)),
          next_norm_w_(
              has_next_norm_
                  ? nb::cast<array>(next_norm_w_opt)
                  : mx::zeros({8}, mx::bfloat16, stream_)) {
        mx::eval({gate_w_f32_, sgate_w_, next_norm_w_});
        auto* p_mgu = get_pipe(dev_, "qwen4_moe_gate_up_6bit");
        auto* p_mdn = get_pipe(dev_, "qwen4_moe_down_6bit");
        auto* p_red = get_pipe(dev_, "qwen4_moe_reduce_inject_norm");
        auto* p_sh_swiglu = get_pipe(dev_, "qwen4_shared_swiglu");
        auto& metal = mx::metal::device(dev_);
        MTL::ComputePipelineState* p_mma_tm1 = nullptr;
        MTL::ComputePipelineState* p_mma_tm2 = nullptr;
        try {
            p_mma_tm1 = metal.get_kernel("affine_qmv_mma_bfloat16_t_gs_64_b_8_wk_4_bn_16_tm_1");
            p_mma_tm2 = metal.get_kernel("affine_qmv_mma_bfloat16_t_gs_64_b_8_wk_4_bn_16_tm_2");
        } catch (...) {
            p_mma_tm1 = nullptr;
            p_mma_tm2 = nullptr;
        }
        ones_masks_.reserve(17);
        pipes_by_row_.resize(17);
        ones_masks_.push_back(mx::ones({1}, mx::uint8, stream_));
        for (int r = 1; r <= 16; ++r) {
            auto om = mx::ones({r}, mx::uint8, stream_);
            mx::eval({om});
            ones_masks_.push_back(om);
            const auto rs = std::to_string(r);
            pipes_by_row_[r] = {
                get_pipe(dev_, "qwen4_route_" + rs),
                get_pipe(dev_, "qwen4_sgate_" + rs),
                p_sh_swiglu,
                (r >= 4) ? ((r <= 8) ? p_mma_tm1 : p_mma_tm2) : nullptr,
                get_pipe(dev_, "qwen4_shared_gu_sgate_" + rs),
                get_pipe(dev_, "qwen4_shared_down_" + rs),
                p_mgu,
                p_mdn,
                p_red,
            };
        }
    }

    std::pair<array, nb::object> forward(
        const array& x,
        const array& h,
        const array& inject_m,
        const nb::object& row_mask_opt) const {
        const int rows = (x.ndim() == 3) ? int(x.shape(1)) : int(x.shape(0));
        if (rows < 1 || rows > 16) {
            throw std::invalid_argument("rows must be in 1..16");
        }
        const array x2 = (x.ndim() == 2) ? x : mx::reshape(x, {rows, 2048}, stream_);
        // Keep transpose_b=true (non-contiguous transpose view) to match nn.Linear GEMM order.
        const array logits = mx::matmul(
            mx::astype(x2, mx::float32, stream_),
            mx::transpose(gate_w_f32_, stream_),
            stream_);
        const array mask_arr = row_mask_opt.is_none()
            ? ones_masks_[rows]
            : nb::cast<array>(row_mask_opt);
        const int slots = std::min(slots_cap_, rows * 8);
        Arrays inputs{
            x2, logits, sgate_w_,
            gw_, gs_, gb_,
            uw_, us_, ub_,
            dw_, ds_, db_,
            sgu_w_, sgu_s_, sgu_b_,
            sdn_w_, sdn_s_, sdn_b_,
            h, inject_m, next_norm_w_, mask_arr,
        };
        auto op = std::make_shared<Qwen4MegaMoEHCOp>(
            stream_, pipes_by_row_[rows], scratch_, rows, slots, has_next_norm_);
        if (has_next_norm_) {
            auto outs = array::make_arrays(
                {{1, rows, 8192}, {1, rows, 8192}},
                {mx::bfloat16, mx::bfloat16},
                op,
                std::move(inputs));
            return {outs[0], nb::cast(outs[1])};
        }
        auto outs = array::make_arrays(
            {{1, rows, 8192}},
            {mx::bfloat16},
            op,
            std::move(inputs));
        return {outs[0], nb::none()};
    }
};

// ========================= 2. Qwen4HyperConnOp =========================

struct HCPipelines {
    MTL::ComputePipelineState* inj_norm;
    MTL::ComputePipelineState* down;
    MTL::ComputePipelineState* up_mix;
};

class Qwen4HyperConnOp final : public mx::Primitive {
    HCPipelines pipes_;
    const MTL::Buffer* scratch_;
    int rows_;
    int n_down_;
    int use_combine_;
    bool with_inject_;

  public:
    Qwen4HyperConnOp(
        mx::Stream stream,
        HCPipelines pipes,
        const MTL::Buffer* scratch,
        int rows,
        bool use_combine,
        bool with_inject)
        : Primitive(stream),
          pipes_(pipes),
          scratch_(scratch),
          rows_(rows),
          n_down_(use_combine ? 260 : 256),
          use_combine_(use_combine ? 1 : 0),
          with_inject_(with_inject) {}

    const char* name() const override { return "Qwen4HyperConnOp"; }

    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("Qwen4HyperConnOp requires GPU stream");
    }

    // Without inject:
    //   in:  [0]=normed, [1..3]=dn_w/s/b, [4..6]=up_w/s/b
    //   out: [0]=mix, ([1]=inject if combine)
    // With inject:
    //   in:  [0]=h, [1]=x_sub, [2]=prev_inj, [3]=norm_w, [4..6]=dn_w/s/b, [7..9]=up_w/s/b
    //   out: [0]=h_out, [1]=mix, [2]=inject
    void eval_gpu(const Arrays& in, Arrays& out) override {
        auto& enc = mx::metal::get_command_encoder(stream());
        for (auto& a : out) {
            a.set_data(mx::allocator::malloc(a.nbytes()));
        }

        if (with_inject_) {
            enc.set_compute_pipeline_state(pipes_.inj_norm);
            enc.set_input_array(in[0], 0);
            enc.set_input_array(in[1], 1);
            enc.set_input_array(in[2], 2);
            enc.set_input_array(in[3], 3);
            enc.set_output_array(out[0], 4);
            enc.set_buffer(scratch_, 5, HCScratch::NORMED);
            enc.dispatch_threadgroups(MTL::Size(rows_ * 4, 1, 1), MTL::Size(256, 1, 1));
            enc.barrier();

            enc.set_compute_pipeline_state(pipes_.down);
            enc.set_buffer(scratch_, 0, HCScratch::NORMED);
            enc.set_input_array(in[4], 1);
            enc.set_input_array(in[5], 2);
            enc.set_input_array(in[6], 3);
            enc.set_buffer(scratch_, 4, HCScratch::WLOW);
            enc.set_output_array(out[2], 5);
            enc.set_bytes(n_down_, 6);
            enc.set_bytes(use_combine_, 7);
            if (rows_ == 1) {
                enc.dispatch_threadgroups(MTL::Size(1, n_down_, 1), MTL::Size(32, 1, 1));
            } else {
                enc.dispatch_threadgroups(MTL::Size(1, (n_down_ + 3) / 4, 1), MTL::Size(32, 1, 1));
            }
            enc.barrier();

            enc.set_compute_pipeline_state(pipes_.up_mix);
            enc.set_buffer(scratch_, 0, HCScratch::WLOW);
            enc.set_buffer(scratch_, 1, HCScratch::NORMED);
            enc.set_input_array(in[7], 2);
            enc.set_input_array(in[8], 3);
            enc.set_input_array(in[9], 4);
            enc.set_output_array(out[1], 5);
            if (rows_ == 1) {
                enc.dispatch_threadgroups(MTL::Size(1, 512, 1), MTL::Size(32, 4, 1));
            } else {
                enc.dispatch_threadgroups(MTL::Size(1, 64, 1), MTL::Size(32, 4, 1));
            }
            enc.barrier();
        } else {
            enc.set_compute_pipeline_state(pipes_.down);
            enc.set_input_array(in[0], 0);
            enc.set_input_array(in[1], 1);
            enc.set_input_array(in[2], 2);
            enc.set_input_array(in[3], 3);
            enc.set_buffer(scratch_, 4, HCScratch::WLOW);
            enc.set_output_array(use_combine_ ? out[1] : out[0], 5);
            enc.set_bytes(n_down_, 6);
            enc.set_bytes(use_combine_, 7);
            if (rows_ == 1) {
                enc.dispatch_threadgroups(MTL::Size(1, n_down_, 1), MTL::Size(32, 1, 1));
            } else {
                enc.dispatch_threadgroups(MTL::Size(1, (n_down_ + 3) / 4, 1), MTL::Size(32, 1, 1));
            }
            enc.barrier();

            enc.set_compute_pipeline_state(pipes_.up_mix);
            enc.set_buffer(scratch_, 0, HCScratch::WLOW);
            enc.set_input_array(in[0], 1);
            enc.set_input_array(in[4], 2);
            enc.set_input_array(in[5], 3);
            enc.set_input_array(in[6], 4);
            enc.set_output_array(out[0], 5);
            if (rows_ == 1) {
                enc.dispatch_threadgroups(MTL::Size(1, 512, 1), MTL::Size(32, 4, 1));
            } else {
                enc.dispatch_threadgroups(MTL::Size(1, 64, 1), MTL::Size(32, 4, 1));
            }
            enc.barrier();
        }
    }
};

class TurboHCLayer {
    mx::Device dev_;
    mx::Stream stream_;
    const MTL::Buffer* scratch_;
    bool use_combine_;
    array norm_w_;
    array dn_w_, dn_s_, dn_b_;
    array up_w_, up_s_, up_b_;
    std::vector<HCPipelines> pipes_by_row_;

  public:
    TurboHCLayer(
        bool use_combine,
        const array& norm_w,
        const array& dn_w, const array& dn_s, const array& dn_b,
        const array& up_w, const array& up_s, const array& up_b)
        : dev_(mx::Device::gpu),
          stream_(mx::default_stream(dev_)),
          scratch_(shared_hc_scratch()),
          use_combine_(use_combine),
          norm_w_(norm_w),
          dn_w_(make_weight_view(dn_w, stream_)),
          dn_s_(make_weight_view(dn_s, stream_)),
          dn_b_(make_weight_view(dn_b, stream_)),
          up_w_(make_weight_view(up_w, stream_)),
          up_s_(make_weight_view(up_s, stream_)),
          up_b_(make_weight_view(up_b, stream_)) {
        mx::eval({norm_w_});
        auto* p_inj = get_pipe(dev_, "qwen4_hc_inject_norm");
        pipes_by_row_.resize(17);
        for (int r = 1; r <= 16; ++r) {
            const auto rs = std::to_string(r);
            pipes_by_row_[r] = {
                p_inj,
                get_pipe(dev_, "qwen4_hc_down_" + rs),
                get_pipe(dev_, "qwen4_hc_up_mix_" + rs),
            };
        }
    }

    std::pair<array, nb::object> forward(const array& normed) const {
        const int rows = (normed.ndim() == 3) ? int(normed.shape(1)) : int(normed.shape(0));
        if (rows < 1 || rows > 16) {
            throw std::invalid_argument("rows must be in 1..16");
        }
        Arrays inputs{normed, dn_w_, dn_s_, dn_b_, up_w_, up_s_, up_b_};
        auto op = std::make_shared<Qwen4HyperConnOp>(
            stream_, pipes_by_row_[rows], scratch_, rows, use_combine_, false);
        if (use_combine_) {
            auto outs = array::make_arrays(
                {{1, rows, 2048}, {1, rows, 4}},
                {mx::bfloat16, mx::bfloat16},
                op,
                std::move(inputs));
            return {outs[0], nb::cast(outs[1])};
        }
        auto outs = array::make_arrays(
            {{1, rows, 2048}},
            {mx::bfloat16},
            op,
            std::move(inputs));
        return {outs[0], nb::none()};
    }

    std::tuple<array, array, array> forward_after_inject(
        const array& h, const array& x_sub, const array& prev_inj) const {
        const int rows = int(h.shape(1));
        if (rows < 1 || rows > 16 || !use_combine_) {
            throw std::invalid_argument("forward_after_inject requires 1<=rows<=16 and combine");
        }
        Arrays inputs{h, x_sub, prev_inj, norm_w_, dn_w_, dn_s_, dn_b_, up_w_, up_s_, up_b_};
        auto op = std::make_shared<Qwen4HyperConnOp>(
            stream_, pipes_by_row_[rows], scratch_, rows, true, true);
        auto outs = array::make_arrays(
            {{1, rows, 8192}, {1, rows, 2048}, {1, rows, 4}},
            {mx::bfloat16, mx::bfloat16, mx::bfloat16},
            op,
            std::move(inputs));
        return {outs[0], outs[1], outs[2]};
    }
};

// ========================= 3. Qwen4GDNCoreOp =========================

struct GDNPipelines {
    MTL::ComputePipelineState* conv_qk;
    MTL::ComputePipelineState* conv_qk_tree;
    MTL::ComputePipelineState* ba_gates;
    MTL::ComputePipelineState* delta_hist;
    MTL::ComputePipelineState* delta_hist_tree;
    MTL::ComputePipelineState* rms_gated;
};

class Qwen4GDNCoreOp final : public mx::Primitive {
    GDNPipelines pipes_;
    const MTL::Buffer* scratch_;
    int rows_;
    int record_rollback_;
    int tree_mode_;

  public:
    Qwen4GDNCoreOp(
        mx::Stream stream,
        GDNPipelines pipes,
        const MTL::Buffer* scratch,
        int rows,
        bool record_rollback,
        bool tree_mode = false)
        : Primitive(stream),
          pipes_(pipes),
          scratch_(scratch),
          rows_(rows),
          record_rollback_(record_rollback ? 1 : 0),
          tree_mode_(tree_mode ? 1 : 0) {}

    const char* name() const override { return "Qwen4GDNCoreOp"; }

    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("Qwen4GDNCoreOp requires GPU stream");
    }

    // Inputs:
    //   0: x [1, R, 2048] bf16
    //   1: qkvz [1, R, 12288] bf16
    //   2: prev_cstate [1, 3, 8192] bf16
    //   3: old_state [1, 32, 128, 128] fp32
    //   4: conv_w [8192, 4, 1] bf16
    //   5..7: ba_w, ba_s, ba_b (8-bit views [64, 2048])
    //   8: A_log [32] fp32
    //   9: dt_bias [32] bf16
    //  10: norm_w [128] bf16
    //  (if tree_mode_): 11: parent [R] i32, 12: conv_idx [R, 4] i32
    void eval_gpu(const Arrays& in, Arrays& out) override {
        auto& enc = mx::metal::get_command_encoder(stream());
        for (auto& a : out) {
            a.set_data(mx::allocator::malloc(a.nbytes()));
        }

        // Stage 1 (pipelined): strided conv+silu+qknorm + parallel in_proj_ba+gates
        if (tree_mode_) {
            enc.set_compute_pipeline_state(pipes_.conv_qk_tree);
            enc.set_input_array(in[2], 0);
            enc.set_input_array(in[1], 1);
            enc.set_input_array(in[4], 2);
            enc.set_input_array(in[12], 3);
            enc.set_buffer(scratch_, 4, GDNScratch::Q);
            enc.set_buffer(scratch_, 5, GDNScratch::K);
            enc.set_buffer(scratch_, 6, GDNScratch::V);
            enc.set_output_array(out[3], 7);
            enc.set_bytes(rows_, 8);
            enc.dispatch_threadgroups(MTL::Size(64, 1, 1), MTL::Size(32, 1, 1));
        } else {
            enc.set_compute_pipeline_state(pipes_.conv_qk);
            enc.set_input_array(in[2], 0);
            enc.set_input_array(in[1], 1);
            enc.set_input_array(in[4], 2);
            enc.set_output_array(out[1], 3);
            enc.set_buffer(scratch_, 4, GDNScratch::Q);
            enc.set_buffer(scratch_, 5, GDNScratch::K);
            enc.set_buffer(scratch_, 6, GDNScratch::V);
            enc.set_output_array(record_rollback_ ? out[3] : out[1], 7);
            enc.set_bytes(record_rollback_, 8);
            enc.dispatch_threadgroups(MTL::Size(64, 1, 1), MTL::Size(32, 1, 1));
        }

        enc.set_compute_pipeline_state(pipes_.ba_gates);
        enc.set_input_array(in[0], 0);
        enc.set_input_array(in[5], 1);
        enc.set_input_array(in[6], 2);
        enc.set_input_array(in[7], 3);
        enc.set_input_array(in[8], 4);
        enc.set_input_array(in[9], 5);
        enc.set_buffer(scratch_, 6, GDNScratch::G);
        enc.set_buffer(scratch_, 7, GDNScratch::BETA);
        if (rows_ == 1) {
            enc.dispatch_threadgroups(MTL::Size(1, 64, 1), MTL::Size(32, 1, 1));
        } else {
            enc.dispatch_threadgroups(MTL::Size(1, 8, 1), MTL::Size(32, 2, 1));
        }
        enc.barrier();

        // Stage 2: packed gated delta recurrence -> scratch OUT + state_out (or hist)
        if (tree_mode_) {
            enc.set_compute_pipeline_state(pipes_.delta_hist_tree);
            enc.set_buffer(scratch_, 0, GDNScratch::Q);
            enc.set_buffer(scratch_, 1, GDNScratch::K);
            enc.set_buffer(scratch_, 2, GDNScratch::V);
            enc.set_buffer(scratch_, 3, GDNScratch::G);
            enc.set_buffer(scratch_, 4, GDNScratch::BETA);
            enc.set_input_array(in[3], 5);
            enc.set_input_array(in[11], 6);
            enc.set_buffer(scratch_, 7, GDNScratch::OUT);
            enc.set_output_array(out[2], 8);
            enc.set_bytes(rows_, 9);
            enc.dispatch_threadgroups(MTL::Size(1, 8, 32), MTL::Size(32, 2, 1));
        } else {
            enc.set_compute_pipeline_state(pipes_.delta_hist);
            enc.set_buffer(scratch_, 0, GDNScratch::Q);
            enc.set_buffer(scratch_, 1, GDNScratch::K);
            enc.set_buffer(scratch_, 2, GDNScratch::V);
            enc.set_buffer(scratch_, 3, GDNScratch::G);
            enc.set_buffer(scratch_, 4, GDNScratch::BETA);
            enc.set_input_array(in[3], 5);
            enc.set_buffer(scratch_, 6, GDNScratch::OUT);
            enc.set_output_array(out[2], 7);
            enc.set_bytes(rows_, 8);
            enc.set_bytes(record_rollback_, 9);
            enc.dispatch_threadgroups(MTL::Size(1, 8, 32), MTL::Size(32, 2, 1));
        }
        enc.barrier();

        // Stage 3: fused rms_norm_gated reading scratch OUT and strided Z from QKVZ
        enc.set_compute_pipeline_state(pipes_.rms_gated);
        enc.set_buffer(scratch_, 0, GDNScratch::OUT);
        enc.set_input_array(in[1], 1);
        enc.set_input_array(in[10], 2);
        enc.set_output_array(out[0], 3);
        enc.dispatch_threadgroups(MTL::Size(rows_ * 32, 1, 1), MTL::Size(32, 1, 1));
        enc.barrier();
    }
};

class TurboGDNLayer {
    mx::Device dev_;
    mx::Stream stream_;
    const MTL::Buffer* scratch_;
    array qkvz_w_, qkvz_s_, qkvz_b_;
    array ba_w_, ba_s_, ba_b_;
    array conv_w_;
    array a_log_;
    array dt_bias_;
    array norm_w_;
    array out_w_, out_s_, out_b_;
    std::vector<GDNPipelines> pipes_by_row_;

  public:
    TurboGDNLayer(
        const array& qkvz_w, const array& qkvz_s, const array& qkvz_b,
        const array& ba_w, const array& ba_s, const array& ba_b,
        const array& conv_w,
        const array& a_log,
        const array& dt_bias,
        const array& norm_w,
        const array& out_w, const array& out_s, const array& out_b)
        : dev_(mx::Device::gpu),
          stream_(mx::default_stream(dev_)),
          scratch_(shared_gdn_scratch()),
          qkvz_w_(qkvz_w), qkvz_s_(qkvz_s), qkvz_b_(qkvz_b),
          ba_w_(make_weight_view(ba_w, stream_)),
          ba_s_(make_weight_view(ba_s, stream_)),
          ba_b_(make_weight_view(ba_b, stream_)),
          conv_w_(mx::contiguous(mx::astype(conv_w, mx::bfloat16, stream_), false, stream_)),
          a_log_(mx::contiguous(mx::astype(a_log, mx::float32, stream_), false, stream_)),
          dt_bias_(mx::contiguous(mx::astype(dt_bias, mx::bfloat16, stream_), false, stream_)),
          norm_w_(mx::contiguous(mx::astype(norm_w, mx::bfloat16, stream_), false, stream_)),
          out_w_(out_w), out_s_(out_s), out_b_(out_b) {
        mx::eval({qkvz_w_, qkvz_s_, qkvz_b_, conv_w_, a_log_, dt_bias_, norm_w_, out_w_, out_s_, out_b_});
        auto* p_dh = get_pipe(dev_, "qwen4_gdn_packed_hist");
        auto* p_dht = get_pipe(dev_, "qwen4_gdn_packed_hist_tree");
        auto* p_ct = get_pipe(dev_, "qwen4_gdn_conv_qknorm_tree");
        auto* p_ng = get_pipe(dev_, "qwen4_gdn_rms_norm_gated");
        pipes_by_row_.resize(17);
        for (int r = 1; r <= 16; ++r) {
            const auto rs = std::to_string(r);
            pipes_by_row_[r] = {
                get_pipe(dev_, "qwen4_gdn_conv_qknorm_" + rs),
                p_ct,
                get_pipe(dev_, "qwen4_gdn_ba_gates_" + rs),
                p_dh,
                p_dht,
                p_ng,
            };
        }
    }

    std::tuple<array, array, array, nb::object> forward(
        const array& x,
        const array& prev_cstate,
        const array& old_state,
        bool record_rollback) const {
        const int rows = int(x.shape(1));
        if (rows < 1 || rows > 16) {
            throw std::invalid_argument("rows must be in 1..16");
        }
        const array qkvz = mx::quantized_matmul(
            x, qkvz_w_, qkvz_s_, qkvz_b_, true, 64, 8, "affine", stream_);
        Arrays inputs{
            x, qkvz, prev_cstate, old_state, conv_w_,
            ba_w_, ba_s_, ba_b_, a_log_, dt_bias_, norm_w_,
        };
        auto op = std::make_shared<Qwen4GDNCoreOp>(
            stream_, pipes_by_row_[rows], scratch_, rows, record_rollback);
        if (record_rollback) {
            auto outs = array::make_arrays(
                {{1, rows, 4096}, {1, 3, 8192}, {rows, 32, 128, 128}, {1, 3 + rows, 8192}},
                {mx::bfloat16, mx::bfloat16, mx::float32, mx::bfloat16},
                op,
                std::move(inputs));
            const array attn_out = mx::quantized_matmul(
                outs[0], out_w_, out_s_, out_b_, true, 64, 8, "affine", stream_);
            return {attn_out, outs[1], outs[2], nb::cast(outs[3])};
        }
        auto outs = array::make_arrays(
            {{1, rows, 4096}, {1, 3, 8192}, {1, 32, 128, 128}},
            {mx::bfloat16, mx::bfloat16, mx::float32},
            op,
            std::move(inputs));
        const array attn_out = mx::quantized_matmul(
            outs[0], out_w_, out_s_, out_b_, true, 64, 8, "affine", stream_);
        return {attn_out, outs[1], outs[2], nb::none()};
    }

    std::tuple<array, array, array> forward_tree(
        const array& x,
        const array& prev_cstate,
        const array& old_state,
        const array& parent,
        const array& conv_idx) const {
        const int rows = int(x.shape(1));
        if (rows < 1 || rows > 16) {
            throw std::invalid_argument("tree rows must be in 1..16");
        }
        auto pc = mx::contiguous(mx::astype(parent, mx::int32, stream_), false, stream_);
        auto cic = mx::contiguous(mx::astype(conv_idx, mx::int32, stream_), false, stream_);
        const array qkvz = mx::quantized_matmul(
            x, qkvz_w_, qkvz_s_, qkvz_b_, true, 64, 8, "affine", stream_);
        Arrays inputs{
            x, qkvz, prev_cstate, old_state, conv_w_,
            ba_w_, ba_s_, ba_b_, a_log_, dt_bias_, norm_w_,
            pc, cic,
        };
        auto op = std::make_shared<Qwen4GDNCoreOp>(
            stream_, pipes_by_row_[rows], scratch_, rows, true, true);
        auto outs = array::make_arrays(
            {{1, rows, 4096}, {1, 3, 8192}, {rows, 32, 128, 128}, {1, 3 + rows, 8192}},
            {mx::bfloat16, mx::bfloat16, mx::float32, mx::bfloat16},
            op,
            std::move(inputs));
        const array attn_out = mx::quantized_matmul(
            outs[0], out_w_, out_s_, out_b_, true, 64, 8, "affine", stream_);
        return {attn_out, outs[2], outs[3]};
    }
};

// M3-OFF production build: Qwen4QSASparseOp intentionally omitted (opt-1a).

NB_MODULE(_qwen4_turbo, m) {
    m.attr("kernel_build") = qwen4_shader_key;
    nb::class_<TurboMoEHCLayer>(m, "TurboMoEHCLayer")
        .def(nb::init<
             int,
             const array&,
             const array&,
             const array&, const array&, const array&,
             const array&, const array&, const array&,
             const array&, const array&, const array&,
             const array&, const array&, const array&,
             const array&, const array&, const array&,
             const nb::object&>(),
             nb::arg("slots_cap"),
             nb::arg("gate_w_f32_T"),
             nb::arg("sgate_w"),
             nb::arg("gw"), nb::arg("gs"), nb::arg("gb"),
             nb::arg("uw"), nb::arg("us"), nb::arg("ub"),
             nb::arg("dw"), nb::arg("ds"), nb::arg("db"),
             nb::arg("sgu_w"), nb::arg("sgu_s"), nb::arg("sgu_b"),
             nb::arg("sdn_w"), nb::arg("sdn_s"), nb::arg("sdn_b"),
             nb::arg("next_norm_w").none())
        .def("forward", &TurboMoEHCLayer::forward,
             nb::arg("x"),
             nb::arg("h"),
             nb::arg("inject_m"),
             nb::arg("row_mask") = nb::none());
    nb::class_<TurboHCLayer>(m, "TurboHCLayer")
        .def(nb::init<
             bool,
             const array&,
             const array&, const array&, const array&,
             const array&, const array&, const array&>())
        .def("forward", &TurboHCLayer::forward, nb::arg("normed"))
        .def("forward_after_inject", &TurboHCLayer::forward_after_inject,
             nb::arg("h"), nb::arg("x_sub"), nb::arg("prev_inj"));
    nb::class_<TurboGDNLayer>(m, "TurboGDNLayer")
        .def(nb::init<
             const array&, const array&, const array&,
             const array&, const array&, const array&,
             const array&,
             const array&,
             const array&,
             const array&,
             const array&, const array&, const array&>())
        .def("forward", &TurboGDNLayer::forward,
             nb::arg("x"), nb::arg("prev_cstate"), nb::arg("old_state"), nb::arg("record_rollback"))
        .def("forward_tree", &TurboGDNLayer::forward_tree,
             nb::arg("x"), nb::arg("prev_cstate"), nb::arg("old_state"), nb::arg("parent"), nb::arg("conv_idx"));
}
