#!/usr/bin/env python3
"""用 HuggingFace tokenizers 生成分词黄金结果，供 test/tokenizer-parity.js 比对。

用法: python scripts/dump_tokenizer_ref.py [--tokenizer ../minimind-o-master/model/tokenizer.json]
输出: 标准输出的 JSON（{"texts": [...], "ids": [[...], ...]}）
"""

import argparse
import json
import os
import sys

TEXTS = [
    "hello world",
    "你好，世界",
    "Tell me an interesting fact about space.",
    "<|im_start|>user\nhi<|im_end|>\n",
    "  multiple   spaces\nnewline",
    "<|audio_pad|><|audio_pad|>abc",
    "</think>\n\n",
    "The quick brown fox jumps over the lazy dog. 12345 OK!",
    "<|im_start|>assistant\n",
    "Mixed 中英文 with 123 and punctuation!!!   ",
    "😊 emoji 与「引号」测试",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(os.path.dirname(__file__), "..", "..", "minimind-o-master", "model", "tokenizer.json"))
    args = ap.parse_args()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print(json.dumps({"error": "需要 pip install tokenizers==0.20.3"}), file=sys.stderr)
        sys.exit(2)
    tk = Tokenizer.from_file(args.tokenizer)
    ids = [tk.encode(t, add_special_tokens=False).ids for t in TEXTS]
    print(json.dumps({"texts": TEXTS, "ids": ids}, ensure_ascii=False))


if __name__ == "__main__":
    main()
