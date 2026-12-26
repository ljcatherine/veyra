# The kernels: every SPIR-V variant and how it is made from its source.
# From Quarkstar's Makefile (MIT, LICENSE.quarkstar) with our own kernels (vy_*).
# Upstream puts a slower or a different kernel in place of one that does not compile,
# and says nothing. Here the build stops.
GLSLC ?= glslc

VULKAN_SHADERS := \
	vulkan/flash_silu_q8.spv \
	vulkan/flash_copy.spv \
	vulkan/flash_quantize_compact.spv \
	vulkan/flash_bf16_batch.spv \
	vulkan/flash_bf16_pair.spv \
	vulkan/flash_hc_down_pair.spv \
	vulkan/flash_hc_down.spv \
	vulkan/flash_delta.spv vulkan/qwen4_delta.spv vulkan/qwen4_delta_verify.spv vulkan/vy_delta_from.spv \
	vulkan/flash_bf16_r4.spv \
	vulkan/qwen4_ops64.spv vulkan/qwen4_ops_fma.spv vulkan/qwen4_span128.spv vulkan/qwen4_norm64.spv \
	vulkan/qwen4_router.spv vulkan/qwen4_router_fma.spv vulkan/qwen4_router_proj.spv \
	vulkan/flash_matvec_batch.spv \
	vulkan/qwen4_hc_quant.spv vulkan/qwen4_hc_up.spv vulkan/qwen4_iq_tile.spv vulkan/qwen4_iq_tile_vy.spv vulkan/quant_matvec_vy.spv vulkan/vy_page.spv vulkan/vy_expert_18.spv vulkan/vy_expert_18w.spv vulkan/vy_expert_21.spv vulkan/vy_expert_23.spv vulkan/vy_expert_12.spv vulkan/vy_expert_18s.spv vulkan/vy_expert_21s.spv vulkan/vy_expert_23s.spv vulkan/vy_expert_12s.spv vulkan/vy_quant.spv vulkan/vy_read.spv vulkan/vy_hc_in.spv vulkan/vy_hc_out.spv vulkan/vy_q8_down.spv vulkan/vy_q6_1.spv vulkan/vy_q6_2.spv vulkan/vy_q8_64.spv vulkan/vy_q8_64_2.spv vulkan/vy_q8_128.spv vulkan/vy_q8_packed.spv vulkan/vy_q8_glu.spv vulkan/vy_k_rows.spv vulkan/qwen4_expert_pack.spv vulkan/qwen4_k_pair.spv vulkan/qwen4_k_pair_i16.spv vulkan/qwen4_k_tile_i16.spv vulkan/qwen4_k_tile_q4.spv vulkan/qwen4_k_tile_q6.spv vulkan/qwen4_q8.spv vulkan/qwen4_q8_wide.spv vulkan/qwen4_q8_packed_batch.spv vulkan/qwen4_q8_packed_wide.spv vulkan/qwen4_q8_packed_decode64.spv vulkan/qwen4_q8_packed_decode256.spv vulkan/q8_residual_quant.spv vulkan/qwen4_q8_pair.spv vulkan/qwen4_q8_packed_pair.spv vulkan/qwen4_shared_q8.spv vulkan/qwen4_shared_q8_pair.spv vulkan/qwen4_q8_decode64.spv vulkan/qwen4_q8_decode256.spv vulkan/qwen4_gate_up.spv \
	vulkan/qwen4_hc_precise_quant.spv vulkan/qwen4_hc_precise_up.spv vulkan/hc_batch_quant.spv vulkan/hc_batch_projection.spv \
	vulkan/qwen4_hc_q8_quant.spv vulkan/qwen4_hc_q8_up.spv \
	vulkan/qwen4_hc_q8_decode64.spv vulkan/qwen4_hc_q8_decode256.spv \
	vulkan/flash_q8_batch.spv \
	vulkan/flash_quantize.spv \
	vulkan/flash_iq2.spv \
	vulkan/flash_iq2_s.spv vulkan/qwen4_iq2_down.spv vulkan/qwen4_iq3_down.spv \
	vulkan/flash_q2.spv \
	vulkan/flash_iq4_nl_tile.spv \
	vulkan/stream_q8_dot_tile.spv \
	vulkan/flash_iq4_nl.spv \
	vulkan/stream_q8_dot.spv \
	vulkan/stream_q2_0.spv \
	vulkan/stream_bf16.spv \
	vulkan/stream_bf16_split.spv \
	vulkan/muse.spv vulkan/muse_gqa.spv vulkan/muse_decode.spv vulkan/muse_verify.spv vulkan/muse_dflash.spv \
	vulkan/muse_q4k_verify.spv vulkan/muse_iq2_s_verify.spv vulkan/muse_iq3_s_verify.spv \
	vulkan/vy_muse_attn.spv vulkan/vy_muse_attn_2.spv vulkan/vy_muse_attn_q4.spv vulkan/vy_muse_attn_q4_2.spv vulkan/vy_muse_fold.spv vulkan/vy_muse_store.spv \
	vulkan/vy_wide.spv $(patsubst %,vulkan/vy_dense_%.spv,10 11 16 17 18 19 21 22 29) \
	vulkan/tensor_ops.spv vulkan/inkling_dspark.spv vulkan/q8_matmul_verify.spv vulkan/quant_matvec.spv vulkan/quant_matvec_dot.spv vulkan/quant_matmul_tile.spv \
	vulkan/quant_matvec_fma.spv vulkan/qwen4_k_routed_tile.spv vulkan/quant_matvec_qwen4_routed_pair.spv vulkan/quant_matvec_iq.spv vulkan/quant_matmul_tile_fma.spv vulkan/quant_matmul_tile_half.spv vulkan/tensor_ops_fma.spv \
	vulkan/quant_matmul_tile_min.spv vulkan/quant_matvec_i16_tile.spv vulkan/inkling_situ_i16.spv vulkan/inkling_expert_verify.spv \
	vulkan/stream_matvec.spv \
	vulkan/qwen4_ops.spv \
	vulkan/gdn_front.spv \
	vulkan/gdn_front_bf16.spv \
	vulkan/gdn_front_batch.spv \
	vulkan/gdn_front_batch_bf16.spv \
	vulkan/matmul_f16.spv \
	vulkan/matmul_bf16.spv \
	vulkan/matmul_bf16_fast.spv \
	vulkan/vision_matmul_f16.spv \
	vulkan/vision_attention.spv vulkan/muse_vision_mm.spv vulkan/muse_vision_attn.spv \
	vulkan/matmul_f32.spv \
	vulkan/matmul_f32_fast.spv \
	vulkan/add.spv \
	vulkan/directional_steering.spv \
	vulkan/add_rms_norm.spv \
	vulkan/add_rms_norm_q8_k.spv \
	vulkan/rms_norm.spv \
	vulkan/rms_norm_partial.spv \
	vulkan/add_rms_norm_partial.spv \
	vulkan/rms_norm_finish.spv \
	vulkan/rms_norm_finish_q8_k.spv \
	vulkan/swiglu.spv \
	vulkan/swiglu_q8_k.spv \
	vulkan/rope_qwen.spv \
	vulkan/rope_qwen_mrope.spv \
	vulkan/rms_norm_rope_qwen.spv \
	vulkan/rms_norm_rope_kv_qwen.spv \
	vulkan/copy_rows.spv \
	vulkan/recur_window.spv \
	vulkan/conv_silu.spv \
	vulkan/recur_conv_silu_decode.spv \
	vulkan/recur_norm_gate.spv \
	vulkan/recur_norm_gate_q8_k.spv \
	vulkan/delta_qk.spv \
	vulkan/delta_qkv.spv \
	vulkan/delta_gates.spv \
	vulkan/quantize_q8_0.spv \
	vulkan/quantize_q8_k.spv \
	vulkan/predequant_b16.spv vulkan/predequant_pairs.spv \
	vulkan/dense_pack_q4k_bm64_mmq.spv vulkan/dense_pack_q4k_bm96_mmq.spv \
	vulkan/dense_pack_q4k_kv_mmq.spv vulkan/dense_pack_iq3_xxs_bm64_mmq.spv \
	vulkan/dense_pack_iq3_s_bm64_mmq.spv vulkan/dense_pack_iq3_s_bm96_mmq.spv vulkan/dense_pack_iq2_s_bm96_mmq.spv \
	vulkan/dense_q4k_decode_r2.spv vulkan/dense_iq3_s_decode_packed.spv \
	vulkan/preexpand_i16.spv \
	vulkan/matmul_q8_0.spv \
	vulkan/matmul_q8_0_q36.spv \
	vulkan/matmul_q8_0_f32b.spv \
	vulkan/matmul_q8_0_f32b_pair.spv \
	vulkan/shared_gate_up_decode.spv \
	vulkan/shared_gate_up_verify.spv \
	vulkan/shared_down_verify.spv \
	vulkan/shared_down_tail_decode.spv \
	vulkan/matmul_q8_0_mm.spv \
	vulkan/matmul_q8_0_mm_small.spv \
	vulkan/matmul_q8_0_mm_f16.spv \
	vulkan/matmul_q8_0_mm_f16_wide.spv \
	vulkan/matmul_q8_0_mm_f16_wide128.spv \
	vulkan/matmul_f32_batch.spv \
	vulkan/matmul_q8_0_mm_f16_out32.spv \
	vulkan/matmul_q8_0_f32b_vy.spv \
	vulkan/matmul_q8_0_prefill_exact.spv \
	vulkan/matmul_q8_0_verify.spv \
	vulkan/matmul_q8_0_verify_wave64.spv \
	vulkan/matmul_q8_0_decode.spv \
	vulkan/matmul_q8_0_decode_q36.spv \
	vulkan/matmul_q8_0_decode_b64.spv \
	vulkan/matmul_kquant.spv \
	vulkan/matmul_kquant_mmq.spv \
	vulkan/matmul_q5k_mmq.spv \
	vulkan/matmul_q6k_mmq.spv \
	vulkan/matmul_q5k_mmq_fast.spv \
	vulkan/matmul_q6k_mmq_fast.spv \
	vulkan/delta_net.spv \
	vulkan/delta_net_fast.spv \
	vulkan/delta_net_cols.spv \
	vulkan/delta_net_cols_f16.spv \
	vulkan/delta_net_decode.spv \
	vulkan/delta_net_decode_reg.spv \
	vulkan/delta_net_decode_reg_f16.spv \
	vulkan/delta_net_verify_reg_f16.spv \
	vulkan/delta_net_verify_from.spv \
	vulkan/delta_net_verify_from_f16.spv \
	vulkan/attn_scores.spv \
	vulkan/attn_post.spv \
	vulkan/attn_reduce.spv \
	vulkan/attn_decode_fused.spv \
	vulkan/attn_decode_split.spv \
	vulkan/attn_decode_gqa6.spv \
	vulkan/attn_decode_gqa8.spv \
	vulkan/attn_decode_gqa8_q4.spv \
	vulkan/attn_decode_gqa6_q4.spv \
	vulkan/attn_prefill_qtile.spv \
	vulkan/attn_prefill_qtile2.spv \
	vulkan/attn_prefill_qtile1_gqa6.spv \
	vulkan/attn_prefill_qtile1_gqa8.spv \
	vulkan/attn_prefill_qtile1_gqa6_q4.spv \
	vulkan/attn_prefill_qtile2_gqa6.spv \
	vulkan/attn_combine.spv \
	vulkan/moe_gate_up.spv \
	vulkan/moe_gate_up_iq4_xs.spv \
	vulkan/router_topk.spv \
	vulkan/router_topk_fast.spv \
	vulkan/moe_tiles.spv \
	vulkan/kv_store.spv \
	vulkan/kv_store_quant.spv \
	vulkan/kv_store_q4_key.spv \
	vulkan/kv_store_qwen4.spv \
	vulkan/rms_norm_rope_kv_qwen_quant.spv \
	vulkan/top2.spv \
	vulkan/mtp_head_mask.spv \
	vulkan/mtp_head_q8.spv \
	vulkan/mtp_head_q5k.spv \
	vulkan/mtp_head_iq4_xs.spv \
	vulkan/mtp_head_q5k_dot.spv \
	vulkan/moe_gate_up_f32b.spv \
	vulkan/moe_gate_up_decode.spv \
	vulkan/moe_down_q2k_f32b.spv \
	vulkan/moe_down_q2k_sum_decode.spv \
	vulkan/moe_down_q2k_decode_rows.spv \
	vulkan/moe_gate_up_q4k_f32b.spv \
	vulkan/moe_down_q4k_sum_decode.spv \
	vulkan/moe_gate_up_gemm.spv \
	vulkan/moe_down_gemm.spv \
	vulkan/moe_gate_up_gemm_bm128.spv \
	vulkan/moe_down_gemm_bm128.spv \
	vulkan/moe_matvec.spv \
	vulkan/moe_iq4_xs_single.spv \
	vulkan/moe_q4_k_single.spv \
	vulkan/moe_matvec_fast.spv \
	vulkan/dense_iq3_xxs_decode.spv \
	vulkan/dense_iq3_xxs_verify.spv \
	vulkan/dense_iq3_xxs_verify_signs.spv \
	vulkan/dense_iq3_xxs_decode_r4.spv \
	vulkan/dense_iq3_xxs_mmq.spv \
	vulkan/dense_iq3_xxs_pair_mmq.spv \
	vulkan/dense_iq3_xxs_bm96_mmq.spv \
	vulkan/dense_iq3_xxs_bm96_pair_mmq.spv \
	vulkan/dense_iq3_xxs_mmq_n2.spv \
	vulkan/dense_iq3_xxs_mmq_n4.spv \
	vulkan/dense_iq3_xxs_mmq_n8.spv \
	vulkan/dense_iq3_xxs_bm64_mmq.spv \
	vulkan/dense_iq3_xxs_bm64_pair_mmq.spv \
	vulkan/dense_iq3_s_decode.spv \
	vulkan/dense_iq3_s_decode_full.spv \
	vulkan/dense_iq3_s_decode_r4.spv \
	vulkan/dense_iq3_s_decode_r8.spv \
	vulkan/dense_iq3_s_verify.spv \
	vulkan/dense_iq3_s_verify_full.spv \
	vulkan/dense_iq3_s_verify_i16.spv \
	vulkan/dense_iq3_s_decode_r1.spv \
	vulkan/dense_iq3_s_mmq.spv \
	vulkan/dense_iq3_s_pair_mmq.spv \
	vulkan/dense_iq3_s_bm96_mmq.spv \
	vulkan/dense_iq3_s_bm96_pair_mmq.spv \
	vulkan/dense_iq3_s_mmq_n2.spv \
	vulkan/dense_iq3_s_mmq_n4.spv \
	vulkan/dense_iq3_s_mmq_n8.spv \
	vulkan/dense_iq3_s_bm64_mmq.spv \
	vulkan/dense_iq3_s_bm64_pair_mmq.spv \
	vulkan/dense_iq3_s_mmq_r4.spv \
	vulkan/dense_iq4_xs.spv \
	vulkan/dense_iq4_xs_decode.spv \
	vulkan/dense_iq4_xs_verify.spv \
	vulkan/dense_iq4_xs_verify_i16.spv \
	vulkan/dense_iq4_xs_decode_r2.spv \
	vulkan/dense_iq4_xs_mmq.spv \
	vulkan/dense_iq4_xs_bm64_mmq.spv \
	vulkan/dense_iq4_xs_bm96_mmq.spv \
	vulkan/dense_iq4_xs_bm96_k2_mmq.spv \
	vulkan/dense_iq4_xs_mmq_n2.spv \
	vulkan/dense_iq4_xs_mmq_n4.spv \
	vulkan/dense_iq4_xs_mmq_n8.spv \
	vulkan/dense_iq1_m.spv \
	vulkan/dense_iq2_xxs_packed_decode.spv \
	vulkan/dense_iq2_xxs_packed_verify.spv \
	vulkan/dense_iq2_xs_packed_decode.spv \
	vulkan/dense_iq2_xs_packed_verify.spv \
	vulkan/dense_iq1_s_packed_decode.spv \
	vulkan/dense_iq2_s_packed_decode.spv \
	vulkan/dense_iq2_s_packed_verify.spv \
	vulkan/dense_extra_decode.spv \
	vulkan/dense_extra_decode_float.spv \
	vulkan/dense_iq2_xxs_verify.spv \
	vulkan/dense_iq2_xs_verify.spv \
	vulkan/dense_iq2_s_verify.spv \
	vulkan/dense_extra_verify.spv \
	vulkan/dense_iq4_nl_decode.spv \
	vulkan/dense_iq2_s_decode.spv \
	vulkan/dense_iq2_s_decode_float.spv \
	vulkan/dense_extra_mmq.spv \
	vulkan/dense_iq1_m_mmq.spv \
	vulkan/dense_iq1_m_bm64_mmq.spv \
	vulkan/dense_extra_bm64_mmq.spv \
	vulkan/dense_extra_bm96_mmq.spv \
	vulkan/dense_extra_mmq_n2.spv \
	vulkan/dense_extra_mmq_n4.spv \
	vulkan/dense_extra_mmq_n8.spv \
	vulkan/dense_kquant_mmq.spv \
	vulkan/dense_kquant_bm64_mmq.spv \
	vulkan/dense_kquant_mmq_n2.spv \
	vulkan/dense_kquant_mmq_n4.spv \
	vulkan/dense_kquant_mmq_n8.spv \
	vulkan/dense_kquant_decode.spv \
	vulkan/dense_q2k_decode.spv \
	vulkan/dense_q2k_verify.spv \
	vulkan/dense_q3k_verify.spv \
	vulkan/dense_q4k_verify.spv \
	vulkan/dense_q5k_verify.spv \
	vulkan/dense_q6k_verify.spv \
	vulkan/inkling_draft_q4k.spv vulkan/inkling_draft_q5k.spv vulkan/inkling_draft_q6k.spv \
	vulkan/dense_q5k_prefill.spv \
	vulkan/dense_q4k_prefill.spv \
	vulkan/dense_q6k_prefill.spv \
	vulkan/dense_iq4_nl_prefill.spv \
	vulkan/dense_kquant_decode_r2.spv \
	vulkan/dense_q6k_decode_dot.spv \
	vulkan/dense_q5k_decode_r1.spv \
	vulkan/dense_q4k_decode_r1.spv \
	vulkan/dense_q3k_decode.spv \
	vulkan/dense_q3k_decode_dot.spv \
	vulkan/dense_q4k_decode.spv \
	vulkan/dense_q4k_decode_dot.spv \
	vulkan/dense_q5k_decode.spv \
	vulkan/dense_q5k_decode_dot.spv \
	vulkan/moe_reduce.spv \
	vulkan/ffn_tail.spv

vulkan/moe_iq4_xs_single.spv: vulkan/moe_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SINGLE_PAIR=1 -DQ36_TYPE=23 -o $@ $<

vulkan/moe_q4_k_single.spv: vulkan/moe_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SINGLE_PAIR=1 -DQ36_TYPE=12 -o $@ $<

vulkan/moe_matvec_fast.spv: vulkan/moe_matvec_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/top2.spv: vulkan/top2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/recur_norm_gate.spv: vulkan/recur_norm_gate.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/recur_norm_gate_q8_k.spv: vulkan/recur_norm_gate_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/swiglu_q8_k.spv: vulkan/swiglu_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_decode.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_decode_r4.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=1 -DQ36_WAVES=4 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_xxs_bm96_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_TOKEN_PAIRS=1 -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -o $@ $<

vulkan/dense_iq3_xxs_bm96_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq3_xxs_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=32 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_xxs_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_mmq_n%.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq3_xxs_bm64_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_xxs_bm64_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq3_s_decode.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_decode_full.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_xxs_verify.spv: vulkan/dense_iq3_xxs_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 $< -o $@

vulkan/dense_iq3_xxs_verify_signs.spv: vulkan/dense_iq3_xxs_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_VERIFY_SIGNS $< -o $@

vulkan/dense_iq4_xs_verify_i16.spv: vulkan/dense_iq4_xs_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_verify.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_extra_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_q%k_verify.spv: vulkan/dense_kquant_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_Q$*K_ONLY=1 $< -o $@

vulkan/inkling_draft_q%k.spv: vulkan/dense_kquant_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_VOCAB_MAP=1 -DQ36_Q$*K_ONLY=1 $< -o $@

vulkan/mtp_head_q5k.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY=1 -DQ36_HEAD_MASK=1 $< -o $@

vulkan/mtp_head_mask.spv: vulkan/mtp_head_mask.comp
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

vulkan/router_topk_fast.spv: vulkan/router_topk.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SUBGROUPS=1 $< -o $@

vulkan/attn_prefill_qtile1_gqa8.spv: vulkan/attn_prefill_qtile2.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=4 -DQ36_HEAD_GROUPS=2 $< -o $@

vulkan/attn_decode_gqa8.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA8=1 $< -o $@

vulkan/attn_decode_gqa8_q4.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA8=1 -DQ36_K_Q4=1 $< -o $@

vulkan/shared_gate_up_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GATE_UP=1 $< -o $@

vulkan/shared_down_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

vulkan/mtp_head_q8.spv: vulkan/matmul_q8_0_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HEAD_MASK=1 $< -o $@

vulkan/dense_iq2_s_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=22 $< -o $@

vulkan/dense_iq2_xs_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=17 $< -o $@

vulkan/dense_iq2_xxs_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=16 $< -o $@

vulkan/muse_q4k_verify.spv: vulkan/dense_kquant_decode.comp vulkan/dense_q4k_scales.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_I16 -DQ36_Q4K_ONLY -DQ36_INT_DOT $< -o $@

vulkan/muse_iq2_s_verify.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -DQ36_VERIFY -DQ36_I16 $< -o $@

vulkan/muse_iq3_s_verify.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_PACKED16 $< -o $@

vulkan/dense_iq3_s_verify.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_iq3_s_verify_full.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 $< -o $@

vulkan/dense_iq3_s_verify_i16.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=8 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_I16 $< -o $@

vulkan/dense_iq3_s_decode_r4.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_decode_r8.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=8 -o $@ $<

vulkan/dense_iq3_s_decode_r1.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_bm96_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_TOKEN_PAIRS=1 -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -o $@ $<

vulkan/dense_iq3_s_bm96_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq3_s_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=32 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_s_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_mmq_n%.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq3_s_bm64_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_s_bm64_mmq.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq3_s_mmq_r4.spv: vulkan/dense_iq3_s_mmq.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=4 -DQ36_BK=64 -o $@ $<

vulkan/dense_iq4_xs.spv: vulkan/dense_iq4_xs.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq4_xs_decode_r2.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_iq4_xs_decode.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_bm64_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq4_xs_bm96_k2_mmq.spv: vulkan/dense_iq4_xs_mmq.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_K_CHUNK=2 -o $@ $<

vulkan/dense_iq4_xs_bm96_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq4_xs_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq4_xs_mmq_n%.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq1_m.spv: vulkan/dense_iq1_m.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq2_s_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -DQ36_INT_DOT=1 -o $@ $<

vulkan/dense_iq2_s_decode_float.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -o $@ $<

vulkan/dense_iq4_nl_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=20 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_iq2_xxs_packed_decode.spv vulkan/dense_iq2_xxs_packed_verify.spv: IQ_TYPE = 16

vulkan/dense_iq2_xs_packed_decode.spv vulkan/dense_iq2_xs_packed_verify.spv: IQ_TYPE = 17

vulkan/dense_iq1_s_packed_decode.spv: IQ_TYPE = 19

vulkan/dense_iq2_s_packed_decode.spv vulkan/dense_iq2_s_packed_verify.spv: IQ_TYPE = 22

vulkan/dense_iq2_xxs_packed_verify.spv vulkan/dense_iq2_xs_packed_verify.spv vulkan/dense_iq2_s_packed_verify.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=$(IQ_TYPE) -DQ36_VERIFY $< -o $@

vulkan/dense_iq2_xxs_packed_decode.spv vulkan/dense_iq2_xs_packed_decode.spv vulkan/dense_iq1_s_packed_decode.spv vulkan/dense_iq2_s_packed_decode.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=$(IQ_TYPE) -o $@ $<

vulkan/dense_extra_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/dense_extra_decode_float.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_extra_mmq_n%.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_extra_bm64_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_extra_bm96_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_extra_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq1_m_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_F32_ACCUM=1 -o $@ $<

vulkan/dense_iq1_m_bm64_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_F32_ACCUM=1 -DQ36_BM=64 -o $@ $<

vulkan/preexpand_i16.spv: vulkan/preexpand_i16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/predequant_pairs.spv: vulkan/predequant_b16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKEN_PAIRS -o $@ $<

vulkan/dense_iq3_s_decode_packed.spv: vulkan/dense_iq3_s_decode.comp src/q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_BOUNDS=0 -DQ36_PACKED16 -o $@ $<

vulkan/dense_q4k_decode_r2.spv: vulkan/dense_kquant_decode.comp vulkan/dense_q4k_scales.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -DQ36_INT_DOT -DQ36_Q4K_ONLY -o $@ $<

vulkan/dense_pack_q4k_kv_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY -DQ36_BM=16 -DQ36_BN=32 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=8 -DQ36_K_CHUNK=16 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_iq3_xxs_bm64_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=4 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_iq2_s_bm96_mmq.spv: PACK_TYPE = -DQ36_IQ2_S

vulkan/dense_pack_q4k_bm64_mmq.spv vulkan/dense_pack_q4k_bm96_mmq.spv: PACK_TYPE = -DQ36_Q4K_ONLY

vulkan/dense_pack_%_bm64_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl src/q36_iq3s_grid_values.inc shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 $(PACK_TYPE) -DQ36_BM=64 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=4 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_%_bm96_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl src/q36_iq3s_grid_values.inc shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 $(PACK_TYPE) -DQ36_BM=96 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -DQ36_PAIR_LOAD=4 -o $@ $<

vulkan/predequant_b16.spv: vulkan/predequant_b16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_kquant_mmq_n%.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_kquant_bm64_mmq.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_kquant_mmq.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_prefill_exact.spv: vulkan/matmul_q8_0_verify.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_PREFILL=1 -o $@ $<

vulkan/dense_q3k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q3K_ONLY -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_decode_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY -DQ36_BOUNDS=0 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_q5k_decode_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY -DQ36_BOUNDS=0 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_kquant_decode_r2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_kquant_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_q4k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q3k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q3K_ONLY=1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q4K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q5K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q6K_ONLY=1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_prefill.spv: vulkan/dense_kquant_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=16 -DQ36_Q5K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_prefill.spv: vulkan/dense_kquant_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_Q4K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_prefill.spv: vulkan/dense_kquant_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_Q6K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_nl_prefill.spv: vulkan/dense_iq4_xs_decode.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_IQ4_NL=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/gdn_front_batch.spv: vulkan/gdn_front.comp vulkan/reference_math.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/gdn_front_batch_bf16.spv: vulkan/gdn_front.comp vulkan/reference_math.glsl shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -DQ36_BF16=1 -o $@ $<

vulkan/mtp_head_q5k_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q5K_ONLY=1 -DQ36_HEAD_MASK=1 -o $@ $<

vulkan/mtp_head_iq4_xs.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HEAD_MASK=1 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_q2k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q2K_ONLY=1 -o $@ $<

vulkan/matmul_q8_0_f32b.spv: vulkan/matmul_q8_0_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_f32b_pair.spv: vulkan/matmul_q8_0_f32b_pair.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/shared_gate_up_decode.spv: vulkan/shared_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/shared_down_tail_decode.spv: vulkan/shared_down_tail_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_small.spv: vulkan/matmul_q8_0_mm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SMALL=1 -o $@ $<

vulkan/matmul_q8_0_mm.spv: vulkan/matmul_q8_0_mm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16.spv: vulkan/matmul_q8_0_mm_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16_wide.spv: vulkan/matmul_q8_0_mm_f16_wide.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_f32_batch.spv: vulkan/matmul_f32_batch.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16_wide128.spv: vulkan/matmul_q8_0_mm_f16_wide.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/matmul_q8_0_mm_f16_out32.spv: vulkan/matmul_q8_0_mm_f16_out32.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_f32b_vy.spv: vulkan/matmul_q8_0_f32b_nx.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_verify_wave64.spv: vulkan/matmul_q8_0_verify.comp shaders.mk
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_WAVE64 $< -o $@

vulkan/matmul_q8_0_verify.spv: vulkan/matmul_q8_0_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_f32b.spv: vulkan/moe_gate_up_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_decode.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q2k_f32b.spv: vulkan/moe_down_q2k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q2k_decode_rows.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_EXPERT_ROWS=1 -o $@ $<

vulkan/moe_down_q2k_sum_decode.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_q4k_f32b.spv: vulkan/moe_gate_up_q4k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q4k_sum_decode.spv: vulkan/moe_down_q4k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_gemm.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_gemm_bm128.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/moe_down_gemm.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_gemm_bm128.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/delta_net_cols.spv: vulkan/delta_net_cols.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/delta_net_cols_f16.spv: vulkan/delta_net_cols.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -o $@ $<

vulkan/delta_net_decode_reg.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/delta_net_decode_reg_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -o $@ $<

vulkan/delta_net_verify_reg_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -DQ36_MTP_VERIFY=1 -o $@ $<

vulkan/delta_net_verify_from.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_SOURCE=1 -o $@ $<

vulkan/delta_net_verify_from_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_SOURCE=1 -DQ36_STATE_F16=1 -DQ36_MTP_VERIFY=1 -o $@ $<

vulkan/attn_decode_fused.spv: vulkan/attn_decode_fused.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_split.spv: vulkan/attn_decode_split.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_gqa6.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_gqa6_q4.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_K_Q4=1 -o $@ $<

vulkan/kv_store.spv: vulkan/reference_math.glsl

vulkan/kv_store_q4_key.spv: vulkan/kv_store_quant.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_KEYS=1 -o $@ $<

vulkan/kv_store_qwen4.spv: vulkan/kv_store_quant.comp vulkan/kv_store_q4_key.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_KEYS=1 -DQ36_QWEN4_KV=1 -o $@ $<

vulkan/attn_prefill_qtile.spv: vulkan/attn_prefill_qtile.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile1_gqa6.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=6 -o $@ $<

vulkan/attn_prefill_qtile1_gqa6_q4.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=6 -DQ36_K_Q4=1 -o $@ $<

vulkan/muse_verify.spv: vulkan/muse_decode.comp vulkan/muse_kv.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_MUSE_WAVES=4 -o $@ $<

vulkan/muse_gqa.spv vulkan/muse_decode.spv: vulkan/%.spv: vulkan/%.comp vulkan/muse_kv.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile2.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile2_gqa6.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA_HEADS=6 -o $@ $<

vulkan/quant_matvec.spv vulkan/quant_matvec_dot.spv vulkan/quant_matmul_tile.spv vulkan/tensor_ops.spv: vulkan/expf.glsl

vulkan/tensor_ops.spv: vulkan/reference_math.glsl

vulkan/tensor_ops_fma.spv: vulkan/tensor_ops.comp vulkan/expf.glsl vulkan/reference_math.glsl vulkan/tensor_ops.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -o $@ $<

vulkan/inkling_situ_i16.spv: vulkan/tensor_ops.comp vulkan/expf.glsl vulkan/reference_math.glsl vulkan/tensor_ops_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -DINK_SITU_I16=1 -o $@ $<

vulkan/quant_matvec_fma.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_dot.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -o $@ $<

vulkan/qwen4_k_routed_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_ROUTED_TILE=1 -o $@ $<

vulkan/quant_matvec_qwen4_routed_pair.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_ROUTED_PAIR=1 -o $@ $<

vulkan/quant_matvec_iq.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_dot.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_DECODE=1 -o $@ $<

vulkan/inkling_expert_verify.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_iq.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_DECODE=1 -DINK_EXPERT_PAIRS=1 -o $@ $<

vulkan/quant_matmul_tile_fma.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -o $@ $<

vulkan/quant_matmul_tile_half.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_HALF_WEIGHT=1 -o $@ $<

vulkan/quant_matmul_tile_min.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_MIN_TILE=1 -o $@ $<

vulkan/quant_matvec_i16_tile.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -o $@ $<

vulkan/quant_matmul_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -o $@ $<

vulkan/quant_matvec_dot.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -o $@ $<

vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O -o $@ $<

vulkan/inkling_dspark.spv vulkan/muse_dflash.spv: vulkan/%.spv: vulkan/%.comp vulkan/draft_attention.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/q8_matmul_verify.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -o $@ $<

vulkan/stream_bf16.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/stream_q2_0.spv: vulkan/stream_q2_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/stream_q8_dot.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/add_rms_norm_q8_k.spv: vulkan/add_rms_norm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q8=1 -o $@ $<

vulkan/add_rms_norm_partial.spv: vulkan/rms_norm_partial.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ADD=1 -o $@ $<

vulkan/rms_norm_finish.spv: vulkan/rms_norm_finish.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/rms_norm_finish_q8_k.spv: vulkan/rms_norm_finish_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/gdn_front.spv: vulkan/gdn_front.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/gdn_front_bf16.spv: vulkan/gdn_front.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_f32_fast.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_bf16.spv: vulkan/matmul_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_bf16_fast.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_q8_0.spv: vulkan/matmul_q8_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q5k_mmq_fast.spv: vulkan/matmul_q5k_mmq_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q6k_mmq_fast.spv: vulkan/matmul_q6k_mmq_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q5k_mmq.spv: vulkan/matmul_q5k_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q6k_mmq.spv: vulkan/matmul_q6k_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_ops.spv: vulkan/reference_math.glsl vulkan/expf.glsl

vulkan/delta_gates.spv vulkan/gdn_front.spv vulkan/gdn_front_bf16.spv: vulkan/reference_math.glsl

vulkan/qwen4_ops_fma.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_span128.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_LOCAL_SIZE=128 -o $@ $<

vulkan/qwen4_norm64.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_LOCAL_SIZE=64 -DQ36_QWEN4_NORM64=1 -o $@ $<

vulkan/qwen4_ops64.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O -DQ36_LOCAL_SIZE=64 -o $@ $<

vulkan/qwen4_router_proj.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_router.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTER_SUBGROUP=1 -o $@ $<

vulkan/qwen4_router_fma.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_ROUTER_SUBGROUP=1 -o $@ $<

vulkan/qwen4_delta.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_delta_verify.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_VERIFY=1 -o $@ $<

vulkan/vy_delta_from.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -DQ36_QWEN4_FMA=1 -DQ36_STATE_SOURCE=1 -o $@ $<

vulkan/flash_delta.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -o $@ $<

vulkan/flash_bf16_r4.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_ROWS=4 -o $@ $<

vulkan/stream_bf16_split.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_SPLIT=1 -o $@ $<

vulkan/flash_hc_down.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HC=1 -o $@ $<

vulkan/flash_bf16_pair.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_PAIR=1 -o $@ $<

vulkan/flash_hc_down_pair.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_PAIR=1 -DQ36_HC=1 -o $@ $<

vulkan/flash_iq2.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/flash_iq2_s.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_TYPE=22 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_gate_up.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_PAIRED=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_iq2_down.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_ROUTED_DOWN=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_iq3_down.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED_DOWN=1 -DQ36_ROWS=4 -o $@ $<

vulkan/flash_q2.spv: vulkan/stream_q2_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -o $@ $<

vulkan/flash_quantize.spv: vulkan/quantize_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -o $@ $<

vulkan/flash_iq4_nl.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -o $@ $<

vulkan/flash_iq4_nl_tile.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_ROWS=16 -DQ36_BLOCK_LANES=20 -DQ36_MAX_BLOCKS=20 -o $@ $<

vulkan/stream_q8_dot_tile.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=16 -DQ36_BLOCK_LANES=20 -DQ36_MAX_BLOCKS=20 -o $@ $<

vulkan/flash_bf16_batch.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/flash_matvec_batch.spv: vulkan/stream_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/qwen4_hc_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -o $@ $<

vulkan/qwen4_hc_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -o $@ $<

vulkan/qwen4_hc_precise_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -DQ36_QWEN4_HC_PRECISE=1 -o $@ $<

vulkan/qwen4_hc_precise_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -DQ36_QWEN4_HC_PRECISE=1 -o $@ $<

vulkan/qwen4_hc_q8_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -DQ36_QWEN4_HC_Q8=1 -o $@ $<

vulkan/qwen4_hc_q8_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -DQ36_QWEN4_HC_Q8=1 -o $@ $<

vulkan/hc_batch_quant.spv vulkan/hc_batch_projection.spv: vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_iq_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_IQ_TILE=1 -o $@ $<

vulkan/qwen4_iq_tile_vy.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_IQ_TILE=1 -DVY_EXPERT=1 -o $@ $<

vulkan/quant_matvec_vy.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_DECODE=1 -DVY_EXPERT=1 -o $@ $<

vulkan/vy_k_rows.spv: vulkan/vy_k_rows.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_page.spv: vulkan/vy_page.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_expert_%.spv: vulkan/vy_expert.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_TYPE=$(subst s,,$(subst w,,$*)) -DVY_WIDE=$(if $(findstring w,$*),1,0) -DVY_SPLIT=$(if $(findstring s,$*),1,0) -o $@ $<

vulkan/vy_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -DVY_WIDE=1 -o $@ $<

vulkan/vy_hc_%.spv: vulkan/vy_hc_%.comp vulkan/vy_hc.glsl vulkan/expf.glsl vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/vy_muse_attn.spv: vulkan/vy_muse_attn.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_muse_attn_2.spv: vulkan/vy_muse_attn.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DROWS=2 -o $@ $<

vulkan/vy_muse_attn_q4.spv: vulkan/vy_muse_attn.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DKEYS=4 -o $@ $<

vulkan/vy_muse_attn_q4_2.spv: vulkan/vy_muse_attn.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DKEYS=4 -DROWS=2 -o $@ $<

vulkan/vy_muse_fold.spv: vulkan/vy_muse_fold.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_muse_store.spv: vulkan/vy_muse_store.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_wide.spv: vulkan/vy_wide.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_dense_%.spv: vulkan/vy_dense.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DTYPE=$* -o $@ $<

vulkan/vy_q8_down.spv: vulkan/vy_q8_down.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/vy_q8_64.spv: vulkan/vy_q8.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_BLOCKS=64 -o $@ $<

vulkan/vy_q8_64_2.spv: vulkan/vy_q8.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_BLOCKS=64 -DVY_ROWS=2 -o $@ $<

vulkan/vy_q8_128.spv: vulkan/vy_q8.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_BLOCKS=128 -o $@ $<

vulkan/vy_q8_packed.spv: vulkan/vy_q8.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_BLOCKS=16 -DVY_PACKED=1 -o $@ $<

vulkan/vy_q8_glu.spv: vulkan/vy_q8.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_BLOCKS=64 -DVY_ROWS=2 -DVY_GLU=1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/vy_q6_%.spv: vulkan/vy_q6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DVY_STEP=$* -o $@ $<

vulkan/vy_read.spv: vulkan/vy_read.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_k_pair.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_K_PAIR=1 -o $@ $<

vulkan/qwen4_k_pair_i16.spv: vulkan/quant_matvec.comp vulkan/qwen4_k_pair.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_PAIR=1 -o $@ $<

vulkan/qwen4_k_tile_i16.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=0 -o $@ $<

vulkan/qwen4_k_tile_q4.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=12 -o $@ $<

vulkan/qwen4_k_tile_q6.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=14 -o $@ $<

vulkan/qwen4_q8_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -o $@ $<

vulkan/qwen4_shared_q8.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DQ36_QWEN4_FMA=1 -DQ36_SHARED_PAIR=1 -DQ36_Q8_GROUP=256 -o $@ $<

vulkan/qwen4_shared_q8_pair.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DQ36_QWEN4_FMA=1 -DQ36_SHARED_PAIR=1 -DQ36_Q8_VERIFY_PAIR=1 -o $@ $<

vulkan/q8_residual_quant.spv: vulkan/q8_residual_quant.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_q8_wide.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_WIDE=1 -o $@ $<

vulkan/qwen4_q8_packed_batch.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_packed_wide.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_WIDE=1 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_packed_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_hc_q8_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -DQ36_Q8_RESIDUAL=1 -o $@ $<

vulkan/qwen4_q8.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -o $@ $<

vulkan/qwen4_q8_packed_pair.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_VERIFY_PAIR=1 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_pair.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_VERIFY_PAIR=1 -o $@ $<

vulkan/flash_q8_batch.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/flash_quantize_compact.spv: vulkan/quantize_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INPUT_STRIDED=1 -o $@ $<

vulkan/flash_silu_q8.spv: vulkan/flash_silu_q8.comp vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

.DELETE_ON_ERROR:
.PHONY: kernels
kernels: $(VULKAN_SHADERS)
