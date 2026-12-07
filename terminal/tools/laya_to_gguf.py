"""把 Laya（convaiinnovations/laya 系列的 HF 目錄）轉成 strata-laya 讀的 GGUF。

張量照 PyTorch 的 state_dict 名稱原樣寫入、保留原 dtype（BF16／F16／F32），不量化；量化與排列由引擎載入時決定。
safetensors 自行解析（8 bytes 標頭長度＋JSON 標頭＋原始位元組），不需要 torch。
metadata 帶齊引擎與伺服器要的東西：編碼器與決策頭的超參數、溫度表、tokenizer.json 原文、來源 revision。

用法：
  python laya_to_gguf.py --model <laya 目錄> --out laya.gguf [--revision <HF revision>] [--code-revision <rl_common.py 的 revision>]
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GGUF_PY = HERE.parent.parent / "engine" / "third_party" / "strata-gguf-py"

DTYPES = {"BF16": (np.uint16, "BF16"), "F16": (np.float16, None), "F32": (np.float32, None)}


def read_safetensors(path):
    """回傳 {名稱: (dtype 字串, 形狀, memoryview)}，資料不複製。"""
    raw = memoryview(Path(path).read_bytes())
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(bytes(raw[8:8 + n]))
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        out[name] = (info["dtype"], info["shape"], raw[base + a:base + b])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--revision", default="")
    p.add_argument("--code-revision", default="")
    p.add_argument("--gguf-py", default=str(GGUF_PY))
    a = p.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf

    m = Path(a.model)
    enc = json.loads((m / "encoder" / "config.json").read_text())
    rl = json.loads((m / "rl_agent_config.json").read_text())
    tok_json = (m / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
    tok_cfg = json.loads((m / "tokenizer" / "tokenizer_config.json").read_text())
    if enc.get("model_type") != "modernbert":
        raise SystemExit(f"encoder model_type {enc.get('model_type')!r}，只支援 modernbert")
    tensors = read_safetensors(m / "model.safetensors")

    layer_types = enc.get("layer_types") or []
    n_layers = int(enc["num_hidden_layers"])
    if len(layer_types) != n_layers or any(t not in ("full_attention", "sliding_attention") for t in layer_types):
        raise SystemExit(f"layer_types 不合預期：{layer_types}")
    rope = enc.get("rope_parameters") or {}
    theta_full = float(rope.get("full_attention", {}).get("rope_theta", enc.get("global_rope_theta", 160000.0)))
    theta_slide = float(rope.get("sliding_attention", {}).get("rope_theta", enc.get("local_rope_theta", 10000.0)))
    for key, want in (("hidden_activation", "gelu"), ("attention_bias", False), ("mlp_bias", False), ("norm_bias", False),
                      ("position_embedding_type", "sans_pos")):
        if enc.get(key, want) != want:
            raise SystemExit(f"encoder {key}={enc.get(key)!r}，引擎只實作 {want!r}")

    w = gguf.GGUFWriter(a.out, "laya")
    w.add_name("laya")
    w.add_string("laya.source.revision", a.revision)
    w.add_string("laya.source.code_revision", a.code_revision)
    w.add_uint32("laya.encoder.hidden_size", int(enc["hidden_size"]))
    w.add_uint32("laya.encoder.num_layers", n_layers)
    w.add_uint32("laya.encoder.num_heads", int(enc["num_attention_heads"]))
    w.add_uint32("laya.encoder.intermediate_size", int(enc["intermediate_size"]))
    w.add_uint32("laya.encoder.local_attention", int(enc["local_attention"]))
    w.add_array("laya.encoder.layer_is_global", [t == "full_attention" for t in layer_types])
    w.add_float32("laya.encoder.rope_theta_global", theta_full)
    w.add_float32("laya.encoder.rope_theta_local", theta_slide)
    w.add_float32("laya.encoder.norm_eps", float(enc.get("norm_eps", enc.get("layer_norm_eps", 1e-5))))
    w.add_uint32("laya.encoder.vocab_size", int(enc["vocab_size"]))
    for key in ("pad_token_id", "cls_token_id", "sep_token_id", "mask_token_id"):
        w.add_uint32(f"laya.token.{key.replace('_token_id', '')}", int(enc[key]))
    w.add_uint32("laya.head.num_layers", int(rl["head_layers"]))
    w.add_uint32("laya.head.num_heads", max(1, int(enc["hidden_size"]) // 64))
    w.add_uint32("laya.head.ffn_size", 4 * int(enc["hidden_size"]))
    w.add_uint32("laya.head.num_actions", len(rl.get("act_costs", {})) + 1)
    w.add_uint32("laya.max_len", int(rl["max_len"]))
    w.add_uint32("laya.head_max_len", int(rl["head_max_len"]))
    w.add_array("laya.temperature", [float(t) for t in rl["temperature"]])
    w.add_string("laya.temperature_by_options_json", json.dumps(rl.get("temperature_by_options", {}), ensure_ascii=False))
    w.add_string("laya.rl_agent_config_json", json.dumps(rl, ensure_ascii=False))
    w.add_string("laya.encoder_config_json", json.dumps(enc, ensure_ascii=False))
    w.add_string("laya.tokenizer.hf_json", tok_json)
    w.add_string("laya.tokenizer.config_json", json.dumps(tok_cfg, ensure_ascii=False))

    counts = {}
    for name in sorted(tensors):
        dt, shape, buf = tensors[name]
        if dt not in DTYPES:
            raise SystemExit(f"{name}: dtype {dt} 不支援")
        np_dtype, raw = DTYPES[dt]
        arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape if shape else [1])
        if raw == "BF16":
            w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            w.add_tensor(name, arr)
        counts[dt] = counts.get(dt, 0) + 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    n_params = sum(int(np.prod(s or [1])) for _, s, _ in tensors.values())
    print(f"wrote {a.out}: {len(tensors)} tensors {counts}, {n_params / 1e6:.1f}M parameters")


if __name__ == "__main__":
    main()
