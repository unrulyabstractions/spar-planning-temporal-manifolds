"""Download the tokenizer and config files (no weights) that tests/test_plato.py and tests/test_bridge.py load with
local_files_only=True, into the HuggingFace cache. Needs network; run once per machine:

    python exploratory/jared/tests/cache_tokenizers.py

A repo that refuses the download (401/403) is gated: accept its terms on huggingface.co and log in (`hf auth login`).
"""

from huggingface_hub import snapshot_download

# test_plato.py: GEMMA, QWEN and RUN4_RECIPIENTS ("gemma-2" there is built from Gemma 4's tokenizer);
# test_bridge.py: GEMMA, QWEN and Mistral-7B-Instruct-v0.3
REPOS = ["google/gemma-4-31B-it", "Qwen/Qwen3-8B", "microsoft/phi-4", "mistralai/Mistral-7B-Instruct-v0.3",
         "ibm-granite/granite-3.3-8b-instruct", "Qwen/Qwen3-14B"]
# tokenizer.json/_config.json, vocab.json, merges.txt, tokenizer.model, chat templates and config.json
TOKENIZER_FILES = ["*.json", "*.jinja", "*.model", "*.txt"]


if __name__ == "__main__":
    for repo in REPOS:
        print(repo, "->", snapshot_download(repo, allow_patterns=TOKENIZER_FILES), flush=True)
