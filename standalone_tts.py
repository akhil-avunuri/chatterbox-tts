import argparse
import time
from pathlib import Path
from server.tts_service import TTSService
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("text", type=str, help="Text to synthesize")
    p.add_argument("text-file", type=Path, help="Path to file with one sentence per line")
    p.add_argument("language_id", type=str, default=None)
    p.add_argument("audio_prompt_path", type=Path, default=None)
    return p.parse_args()
def main():
    args = parse_args()
    svc = TTSService()
    texts = []
    if args.text:
        texts = [args.text]
    elif args.text_file:
        texts = [line.strip() for line in args.text_file.read_text(encoding="utf8").splitlines() if line.strip()]
    else:
        print("Provide text or text-file:")
        return
    start_total = time.time()
    results = []
    for t in texts:
        try:
            r = svc.generate_tts(t, args.language_id, str(args.audio_prompt_path) if args.audio_prompt_path else None)
            print("Wrote:", r["file_path"], "duration:", r["duration_sec"])
            results.append(r)
        except Exception as e:
            print("Error:", t, "->", e)
    total = time.time() - start_total
    avg = total / len(texts) if texts else 0
    print(f"Processing time: {total:.2f}s , Average: {avg:.2f}s")
if __name__ == "__main__":
    main()

