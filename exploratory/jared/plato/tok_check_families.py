"""Tokenizer-only check of non-Qwen/Gemma candidates against plato.inputs/extract assumptions."""
import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # jared/, so `plato` imports from a checkout anywhere
from transformers import AutoTokenizer
from plato import inputs
from plato.extract import label_pair

MODELS = sys.argv[1:]
items = inputs.horizon_items()
S = [it for it in items if it["set"] == "S"][:40]
I = [it for it in items if it["set"] == "I" and it["phrase"]][:40]
texts = inputs.text_rows()[:300]
for m in MODELS:
    try:
        tok = AutoTokenizer.from_pretrained(m)
        chat = inputs.chat_text(tok, "Hello there.")
        think = "<think>" in chat or "thought" in chat
        lp = label_pair(tok, "a")
        bad = 0
        for it in S + I:
            e = inputs.encode_item(tok, it)
            piece = tok.decode(e["ids"][e["key"]]).strip()
            if not piece or piece not in it["phrase"]:
                bad += 1
        found = sum(k >= 0 for r in texts for k in inputs.encode_text(tok, r)["keys"]) / (4 * len(texts))
        bos_raw = tok("x")["input_ids"][:1] == [tok.bos_token_id] if tok.bos_token_id is not None else None
        suffix = chat[chat.index("Hello there.") + 12:]
        print(f"OK {m} | labels {lp} | key-pos misses {bad}/{len(S)+len(I)} | text anchors {found:.2f} | bos {tok.bos_token} raw-adds {bos_raw} | suffix {suffix!r}")
    except Exception as ex:
        print(f"FAIL {m}: {type(ex).__name__}: {str(ex)[:200]}")
