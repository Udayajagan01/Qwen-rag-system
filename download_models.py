"""
download_models.py — Downloads models directly to local folders.
Bypasses the HuggingFace cache which is broken on Windows.
Run once:  python download_models.py
"""
import os
import sys

def main():
    print("=" * 50)
    print("  Qwen RAG — Model Downloader")
    print("=" * 50)

    # Set token if available
    token = os.environ.get("HF_TOKEN", None)

    # ── 1. Download embedding model ──────────────────
    print("\n[1/2] Downloading all-MiniLM-L6-v2 embedder...")
    embed_dir = os.path.join(os.path.dirname(__file__), "models", "embedder")
    os.makedirs(embed_dir, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="sentence-transformers/all-MiniLM-L6-v2",
            local_dir=embed_dir,
            token=token,
        )
        print(f"  OK -> {embed_dir}")
    except ImportError:
        print("  huggingface_hub not found, trying transformers directly...")
        try:
            from transformers import BertTokenizer, BertModel
            t = BertTokenizer.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2",
                cache_dir=embed_dir,
            )
            t.save_pretrained(embed_dir)
            m = BertModel.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2",
                cache_dir=embed_dir,
            )
            m.save_pretrained(embed_dir)
            print(f"  OK -> {embed_dir}")
        except Exception as e:
            print(f"  FAILED: {e}")
            return

    # ── 2. Download Qwen model ───────────────────────
    print("\n[2/2] Downloading Qwen1.5-0.5B-Chat...")
    qwen_dir = os.path.join(os.path.dirname(__file__), "models", "qwen1.5-0.5b-chat")
    os.makedirs(qwen_dir, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="Qwen/Qwen1.5-0.5B-Chat",
            local_dir=qwen_dir,
            token=token,
        )
        print(f"  OK -> {qwen_dir}")
    except ImportError:
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            t = AutoTokenizer.from_pretrained(
                "Qwen/Qwen1.5-0.5B-Chat",
                trust_remote_code=True,
                cache_dir=qwen_dir,
            )
            t.save_pretrained(qwen_dir)
            m = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen1.5-0.5B-Chat",
                trust_remote_code=True,
                cache_dir=qwen_dir,
            )
            m.save_pretrained(qwen_dir)
            print(f"  OK -> {qwen_dir}")
        except Exception as e:
            print(f"  FAILED: {e}")
            return

    print("\n" + "=" * 50)
    print("  Done! Now run:  streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
