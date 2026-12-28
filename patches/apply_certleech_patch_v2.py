"""Phase 36B Patcher v2: Adds GGML_TYPE_CERTLEECH_512/2048 + v2 High-Throughput CUDA Kernels
AND permanently fixes selective CUDA fusion (NO MORE GGML_CUDA_DISABLE_FUSION=1!)
+ adds native fused gate+up+SwiGLU for CertLeech decode (`n_toks < 8`).
"""
import os
import shutil
import sys

# Reuse base patcher from phase35 and layer the v2 fusion + kernel upgrades cleanly!
BASE_PATCHER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase35", "llama_patch"))


def patch_once(path, marker, anchor, insertion, mode="after"):
    txt = open(path, "r", encoding="utf-8").read()
    if marker in txt:
        print(f"[PATCH-V2 SKIP] Already patched: {path}")
        return
    idx = txt.find(anchor)
    assert idx != -1, f"Anchor not found in {path}:\n{anchor}"
    if mode == "after":
        out = txt[:idx + len(anchor)] + insertion + txt[idx + len(anchor):]
    elif mode == "before":
        out = txt[:idx] + insertion + txt[idx:]
    elif mode == "replace":
        out = txt[:idx] + insertion + txt[idx + len(anchor):]
    else:
        raise ValueError(mode)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"[PATCH-V2 OK] {path}")


def main():
    repo = sys.argv[1]
    v2_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. Run base patcher first (expects apply_certleech_patch.py either in BASE_PATCHER_DIR or /tmp/p36_work/small)
    base_py = os.path.join(BASE_PATCHER_DIR, "apply_certleech_patch.py")
    if not os.path.exists(base_py):
        base_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apply_certleech_patch.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("base_patch", base_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old_argv = sys.argv
    sys.argv = [base_py, repo]
    try:
        mod.main()
    finally:
        sys.argv = old_argv

    # 2. Overwrite certleech.cuh & certleech.cu with v2 high-throughput kernels!
    shutil.copyfile(os.path.join(v2_dir, "certleech_v2.cuh"), os.path.join(repo, "ggml/src/ggml-cuda/certleech.cuh"))
    shutil.copyfile(os.path.join(v2_dir, "certleech_v2.cu"),  os.path.join(repo, "ggml/src/ggml-cuda/certleech.cu"))
    print("[PATCH-V2 OK] Installed certleech_v2.cuh & certleech_v2.cu")

    # 3. Fix mmvq.cu: ggml_cuda_should_use_mmvq returns false for CERTLEECH_512 / CERTLEECH_2048
    #    (THIS PERMANENTLY ELIMINATES THE NEED FOR GGML_CUDA_DISABLE_FUSION=1!)
    patch_once(
        os.path.join(repo, "ggml/src/ggml-cuda/mmvq.cu"),
        "GGML_TYPE_CERTLEECH_512",
        "bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {\n    if (!ggml_is_quantized(type)) {\n        return false;\n    }",
        "\n    if (type == GGML_TYPE_CERTLEECH_512 || type == GGML_TYPE_CERTLEECH_2048) {\n        return false;\n    }",
        mode="after",
    )

    # 4. Fix fusion.cu:
    #    (a) include certleech.cuh
    #    (b) guard ggml_cuda_should_fuse_mul_mat_vec_q & ggml_cuda_should_fuse_mul_mat_q against CERTLEECH
    #    (c) add native fused gate+up+SwiGLU dispatch for CERTLEECH_2048 decode (n_toks < 8)
    fus_path = os.path.join(repo, "ggml/src/ggml-cuda/fusion.cu")
    patch_once(
        fus_path,
        '#include "certleech.cuh"',
        '#include "fusion.cuh"',
        '\n#include "certleech.cuh"',
        mode="after",
    )
    patch_once(
        fus_path,
        "CERTLEECH_FUSE_GUARD_MMVQ",
        "bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {\n    ggml_tensor *       src0 = tensor->src[0];",
        "\n    // CERTLEECH_FUSE_GUARD_MMVQ\n    if (src0->type == GGML_TYPE_CERTLEECH_512 || src0->type == GGML_TYPE_CERTLEECH_2048) { return false; }",
        mode="after",
    )
    patch_once(
        fus_path,
        "CERTLEECH_FUSE_GUARD_MMQ",
        "static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {",
        "\n    // CERTLEECH_FUSE_GUARD_MMQ\n    if (up->src[0]->type == GGML_TYPE_CERTLEECH_512 || up->src[0]->type == GGML_TYPE_CERTLEECH_2048) { return false; }",
        mode="after",
    )
    patch_once(
        fus_path,
        "ggml_cuda_op_mul_mat_certleech_glu",
        """            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;""",
        """            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (op == GGML_OP_MUL_MAT_ID &&
                src0->type == GGML_TYPE_CERTLEECH_2048 &&
                gate->src[0]->type == GGML_TYPE_CERTLEECH_2048 &&
                gate->src[1] == src1 && gate->src[2] == ids &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                ggml_get_op_params_i32(glu, 1) == 0 &&
                ggml_get_op_params_f32(glu, 3) == 0.0f &&
                ids->ne[1] < 8 &&
                !ggml_get_src_scale(up, 0) && !ggml_get_src_scale(gate, 0)) {
                ggml_cuda_op_mul_mat_certleech_glu(*cuda_ctx, gate->src[0], src0, src1, ids, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }""",
        mode="replace",
    )
    print("[ALL PATCH-V2 UPDATES APPLIED CLEANLY]")


if __name__ == "__main__":
    main()
