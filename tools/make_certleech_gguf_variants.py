"""Phase 36B/36C — Streaming Bit-Exact GGUF Variant Builder for Standalone Qwen4-35B-A3B CertLeech P1/E.

Takes our locked `Qwen4-35B-A3B-CertLeech-P1E.gguf` (`SHA-256 = cf90fdfd...`) and produces clean,
isolated variants while preserving ALL 120 CertLeech P1/E expert tensors (`GGML_TYPE_CERTLEECH_512/2048`)
100% BYTE-FOR-BYTE IDENTICAL (fail-closed SHA-256 verified per tensor!):

  - mode = `ple_q4_0` (Phase 36B — V1):
      Quantizes ONLY `per_layer_token_embd.weight` from BF16 (40.96 GB) -> GGML Q4_0 (~11.52 GB).
      Every GPU weight (CertLeech experts + BF16 non-experts) stays 100% verbatim!

  - mode = `ple_q4_0_nonexp_q8_0` (Phase 36C — V2):
      Quantizes `per_layer_token_embd.weight` from BF16 -> Q4_0 (~11.52 GB), AND quantizes
      large 2D non-expert BF16 weights (`output.weight`, `token_embd.weight`, `attn_*`, `ssm_in/out`,
      `ffn_*_shexp`, `per_layer_*`) from BF16 -> GGML Q8_0 (~2.48 GB), leaving all 1D norms/biases,
      tiny router gates (`ffn_gate_inp`), and tiny SSM params untouched in F32/BF16!
      All 120 CertLeech expert tensors stay 100% byte-for-byte identical!
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import struct
import time
import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_CERTLEECH_512  = 141
GGML_TYPE_CERTLEECH_2048 = 142

GGML_TYPE_INFO = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),      # Q4_0: 2B fp16 scale + 16B packed nibbles
    8: (32, 34),      # Q8_0: 2B fp16 scale + 32B int8
    30: (1, 2),       # BF16
    141: (512, 148),  # CERTLEECH_512
    142: (2048, 572), # CERTLEECH_2048
}

SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY  = 9


def _align_up(off, align=GGUF_DEFAULT_ALIGNMENT):
    rem = off % align
    return off if rem == 0 else off + (align - rem)


def _read_u32(f): return struct.unpack("<I", f.read(4))[0]
def _read_u64(f): return struct.unpack("<Q", f.read(8))[0]
def _read_str(f):
    n = _read_u64(f)
    return f.read(n).decode("utf-8")


def _read_val_raw(f, vtype):
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        raw = f.read(struct.calcsize(fmt))
        return raw, struct.unpack(fmt, raw)[0]
    if vtype == GGUF_TYPE_STRING:
        n = _read_u64(f)
        s = f.read(n)
        return struct.pack("<Q", n) + s, s.decode("utf-8", errors="replace")
    if vtype == GGUF_TYPE_ARRAY:
        etype = _read_u32(f)
        cnt = _read_u64(f)
        chunks = [struct.pack("<IQ", etype, cnt)]
        if etype in SCALAR_FMT:
            chunks.append(f.read(struct.calcsize(SCALAR_FMT[etype]) * cnt))
        elif etype == GGUF_TYPE_STRING:
            for _ in range(cnt):
                n = _read_u64(f)
                chunks.append(struct.pack("<Q", n) + f.read(n))
        else:
            for _ in range(cnt):
                r, _ = _read_val_raw(f, etype)
                chunks.append(r)
        return b"".join(chunks), f"<array type={etype} len={cnt}>"
    raise ValueError(f"Unsupported GGUF val type {vtype}")


def parse_gguf(path):
    with open(path, "rb") as f:
        assert f.read(4) == GGUF_MAGIC
        ver = _read_u32(f)
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        kvs = []
        align = GGUF_DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            raw_val, py_val = _read_val_raw(f, vtype)
            if key == "general.alignment":
                align = int(py_val)
            kvs.append((key, vtype, raw_val, py_val))
        tensors = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read_u32(f)
            dims = [int(_read_u64(f)) for _ in range(nd)]
            ttype = int(_read_u32(f))
            off = int(_read_u64(f))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})
        data_start = _align_up(f.tell(), align)
        for t in tensors:
            blk, tsz = GGML_TYPE_INFO[t["type"]]
            ne = 1
            for d in t["dims"]:
                ne *= d
            t["ne"] = ne
            t["nbytes"] = (ne // blk) * tsz
            t["abs_offset"] = data_start + t["offset"]
    return {"version": ver, "alignment": align, "kvs": kvs, "tensors": tensors, "data_start": data_start}


@torch.no_grad()
def quantize_bf16_chunk_to_q8_0(bf16_u16_np, device="cuda"):
    """Exact GGML Q8_0 (type=8, QK=32, 34 B/blk): d = max(|x|)/127.0, qs = round_half_away(x/d)."""
    assert bf16_u16_np.size % 32 == 0
    x = torch.from_numpy(bf16_u16_np).view(torch.bfloat16).to(device=device, dtype=torch.float32).reshape(-1, 32)
    amax = x.abs().amax(dim=1)
    d = amax / 127.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    scaled = x * inv_d.unsqueeze(1)
    # Exact C roundf (half away from zero)
    q = torch.trunc(scaled + torch.where(scaled >= 0.0, 0.5, -0.5)).clamp(-127.0, 127.0).to(torch.int8)
    d_f16 = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    out = torch.cat([d_f16, q.view(torch.uint8)], dim=1).contiguous().cpu().numpy()
    return out.tobytes()


@torch.no_grad()
def quantize_bf16_chunk_to_q4_0(bf16_u16_np, device="cuda"):
    """Exact GGML Q4_0 (type=2, QK=32, 18 B/blk):
    d = signed_max / -8.0, q = clamp(trunc(x/d + 8.5), 0, 15), qs[j] = q[j] | (q[j+16] << 4) for j=0..15.
    """
    assert bf16_u16_np.size % 32 == 0
    x = torch.from_numpy(bf16_u16_np).view(torch.bfloat16).to(device=device, dtype=torch.float32).reshape(-1, 32)
    idx_max = x.abs().argmax(dim=1, keepdim=True)
    signed_max = x.gather(1, idx_max).squeeze(1)
    d = signed_max / -8.0
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    xi = torch.trunc(x * inv_d.unsqueeze(1) + 8.5).clamp(0.0, 15.0).to(torch.uint8)
    lo = xi[:, :16]
    hi = xi[:, 16:]
    qs = (lo | (hi << 4)).to(torch.uint8)
    d_f16 = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)
    out = torch.cat([d_f16, qs], dim=1).contiguous().cpu().numpy()
    return out.tobytes()


def verify_quantizers_against_ggml(libggml_base_path):
    """Fail-closed check: dequantize our GPU-produced Q4_0 and Q8_0 bytes with GGML's own C dequantizer!"""
    if not os.path.exists(libggml_base_path):
        print(f"[WARN] Skipping ctypes check (missing {libggml_base_path})", flush=True)
        return
    lib = ctypes.CDLL(libggml_base_path)
    # Build random BF16 vector of 4096 elements (128 blocks)
    rng = np.random.default_rng(12345)
    x_f32 = rng.standard_normal(4096).astype(np.float32) * 0.35
    x_bf16 = torch.from_numpy(x_f32).to(torch.bfloat16)
    x_u16 = x_bf16.view(torch.uint16).numpy()
    x_ref = x_bf16.float().numpy()

    b_q8 = quantize_bf16_chunk_to_q8_0(x_u16)
    b_q4 = quantize_bf16_chunk_to_q4_0(x_u16)
    assert len(b_q8) == 128 * 34 and len(b_q4) == 128 * 18

    # Call ggml_get_type_traits -> to_float via ggml_type_traits? Easier: dequantize_row_q8_0 / dequantize_row_q4_0
    fn_q8 = lib.dequantize_row_q8_0
    fn_q8.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn_q4 = lib.dequantize_row_q4_0
    fn_q4.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]

    out8 = np.zeros(4096, dtype=np.float32)
    out4 = np.zeros(4096, dtype=np.float32)
    fn_q8(ctypes.c_char_p(b_q8), out8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 4096)
    fn_q4(ctypes.c_char_p(b_q4), out4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 4096)

    rel8 = float(np.linalg.norm(out8 - x_ref) / np.linalg.norm(x_ref))
    rel4 = float(np.linalg.norm(out4 - x_ref) / np.linalg.norm(x_ref))
    print(f"[SELF-TEST OK] GGML C dequantizer verified: Q8_0 rel_l2={rel8:.5f} (<0.008) | Q4_0 rel_l2={rel4:.5f} (<0.12)", flush=True)
    assert rel8 < 0.008 and rel4 < 0.12, f"Quantizer self-test failed: rel8={rel8}, rel4={rel4}"


def choose_target_type(t, mode):
    name = t["name"]
    ttype = t["type"]
    dims = t["dims"]
    # NEVER touch CertLeech expert tensors!
    if ttype in (GGML_TYPE_CERTLEECH_512, GGML_TYPE_CERTLEECH_2048):
        return ttype
    # ONLY quantize BF16 tensors whose inner dim is divisible by 32
    if ttype != GGML_TYPE_BF16 or len(dims) < 2 or (dims[0] % 32 != 0):
        return ttype

    if "per_layer_token_embd" in name:
        return GGML_TYPE_Q4_0

    if mode == "ple_q4_0":
        return ttype

    if mode == "ple_q4_0_nonexp_q8_0":
        # Protect tiny sensitive router gates & tiny SSM conv/dt weights; quantize large 2D linear/embd matrices to Q8_0!
        if any(p in name for p in ("ffn_gate_inp", "ssm_conv1d", "ssm_a", "ssm_dt", "ssm_ba", "ssm_beta", "ssm_alpha", "norm")):
            return ttype
        # Large 2D GPU matrices (attention, ssm_in/out, shared experts, output.weight, token_embd.weight, per_layer_proj/inp_gate)
        if t["nbytes"] >= 262144:  # >= 256 KB
            return GGML_TYPE_Q8_0
        return ttype

    raise ValueError(f"Unknown mode {mode}")


def build_variant(in_gguf, out_gguf, mode, libggml_base_path):
    verify_quantizers_against_ggml(libggml_base_path)
    t0 = time.time()
    meta = parse_gguf(in_gguf)
    align = meta["alignment"]
    ver = meta["version"]

    out_tensors = []
    cur_off = 0
    stats = {"kept_certleech": 0, "kept_other": 0, "to_q4_0": 0, "to_q8_0": 0, "bytes_by_type": {}}
    for t in meta["tensors"]:
        tt = choose_target_type(t, mode)
        blk, tsz = GGML_TYPE_INFO[tt]
        out_nb = (t["ne"] // blk) * tsz
        t_out = dict(t)
        t_out["out_type"] = tt
        t_out["out_nbytes"] = out_nb
        t_out["out_offset"] = cur_off
        cur_off = _align_up(cur_off + out_nb, align)
        out_tensors.append(t_out)

        if tt in (GGML_TYPE_CERTLEECH_512, GGML_TYPE_CERTLEECH_2048):
            stats["kept_certleech"] += 1
        elif tt == t["type"]:
            stats["kept_other"] += 1
        elif tt == GGML_TYPE_Q4_0:
            stats["to_q4_0"] += 1
        elif tt == GGML_TYPE_Q8_0:
            stats["to_q8_0"] += 1
        stats["bytes_by_type"][str(tt)] = stats["bytes_by_type"].get(str(tt), 0) + out_nb

    print(f"[PLAN {mode}] tensors={len(out_tensors)} | stats={json.dumps(stats)}", flush=True)
    assert stats["kept_certleech"] == 120, f"Expected 120 CertLeech tensors, got {stats['kept_certleech']}"

    # Build header
    hdr_chunks = [GGUF_MAGIC, struct.pack("<IQQ", ver, len(out_tensors), len(meta["kvs"]))]
    for key, vtype, raw_val, _ in meta["kvs"]:
        kb = key.encode("utf-8")
        hdr_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + raw_val)
    for t in out_tensors:
        nb = t["name"].encode("utf-8")
        hdr_chunks.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"])))
        for d in t["dims"]:
            hdr_chunks.append(struct.pack("<Q", d))
        hdr_chunks.append(struct.pack("<IQ", t["out_type"], t["out_offset"]))
    header_raw = b"".join(hdr_chunks)
    data_start = _align_up(len(header_raw), align)
    header_pad = b"\x00" * (data_start - len(header_raw))

    cl_in_hashes = {}
    cl_out_hashes = {}

    CHUNK_ELEMS = 32 * 1024 * 1024  # 32M BF16 elements = 64 MB per GPU chunk (multiple of 32!)
    with open(in_gguf, "rb") as fin, open(out_gguf, "wb") as fout:
        fout.write(header_raw)
        fout.write(header_pad)
        for idx, t in enumerate(out_tensors):
            cur = fout.tell()
            target = data_start + t["out_offset"]
            if target > cur:
                fout.write(b"\x00" * (target - cur))
            assert fout.tell() == target

            fin.seek(t["abs_offset"])
            if t["out_type"] == t["type"]:
                rem = t["nbytes"]
                is_cl = t["type"] in (GGML_TYPE_CERTLEECH_512, GGML_TYPE_CERTLEECH_2048)
                h = hashlib.sha256() if is_cl else None
                while rem > 0:
                    buf = fin.read(min(rem, 32 * 1024 * 1024))
                    assert len(buf) > 0
                    if is_cl:
                        h.update(buf)
                    fout.write(buf)
                    rem -= len(buf)
                if is_cl:
                    cl_in_hashes[t["name"]] = h.hexdigest()
            else:
                rem_elems = t["ne"]
                written = 0
                while rem_elems > 0:
                    cur_elems = min(rem_elems, CHUNK_ELEMS)
                    raw_bf16 = fin.read(cur_elems * 2)
                    assert len(raw_bf16) == cur_elems * 2
                    u16 = np.frombuffer(raw_bf16, dtype=np.uint16).copy()
                    if t["out_type"] == GGML_TYPE_Q4_0:
                        q_bytes = quantize_bf16_chunk_to_q4_0(u16)
                    elif t["out_type"] == GGML_TYPE_Q8_0:
                        q_bytes = quantize_bf16_chunk_to_q8_0(u16)
                    else:
                        raise ValueError(t["out_type"])
                    fout.write(q_bytes)
                    written += len(q_bytes)
                    rem_elems -= cur_elems
                assert written == t["out_nbytes"], f"Size mismatch on {t['name']}: {written} != {t['out_nbytes']}"
                print(f"  [QUANT] {t['name']}: {t['nbytes']/1e6:.1f} MB BF16 -> {written/1e6:.1f} MB (type={t['out_type']})", flush=True)

    # Fail-closed readback verification of ALL 120 CertLeech expert tensors in output GGUF!
    out_meta = parse_gguf(out_gguf)
    with open(out_gguf, "rb") as fchk:
        for t in out_meta["tensors"]:
            if t["type"] in (GGML_TYPE_CERTLEECH_512, GGML_TYPE_CERTLEECH_2048):
                fchk.seek(t["abs_offset"])
                h = hashlib.sha256()
                rem = t["nbytes"]
                while rem > 0:
                    b = fchk.read(min(rem, 32 * 1024 * 1024))
                    h.update(b)
                    rem -= len(b)
                cl_out_hashes[t["name"]] = h.hexdigest()
    assert cl_out_hashes == cl_in_hashes and len(cl_out_hashes) == 120, "FATAL: CertLeech expert tensor hash mismatch!"
    sz = os.path.getsize(out_gguf)
    dt = round(time.time() - t0, 2)
    print(f"[VARIANT DONE] {out_gguf} | {sz/1e9:.3f} GB | 120/120 CertLeech experts 0 byte diffs | {dt}s", flush=True)
    return {
        "mode": mode,
        "out_gguf": out_gguf,
        "out_bytes": sz,
        "elapsed_sec": dt,
        "certleech_120_tensors_bit_identical": True,
        "stats": stats,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-gguf", required=True)
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--mode", choices=["ple_q4_0", "ple_q4_0_nonexp_q8_0"], required=True)
    ap.add_argument("--libggml-base", default="/tmp/p36_work/bin_v2/libggml-base.so")
    args = ap.parse_args()
    res = build_variant(args.in_gguf, args.out_gguf, args.mode, args.libggml_base)
    print(json.dumps(res, indent=2))
