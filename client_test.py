import asyncio
import httpx
import time
import argparse
from statistics import mean
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("concurrency", type=int, default=5)
    p.add_argument("requests", type=int, default=20)
    p.add_argument("url", type=str, default="http://127.0.0.1:8000/tts")
    return p.parse_args()
async def worker(client: httpx.AsyncClient, queue: asyncio.Queue, stats: list, fails: list, url: str):
    while not queue.empty():
        text = await queue.get()
        start = time.time()
        try:
            resp = await client.post(url, json={"text": text})
            latency = time.time() - start
            if resp.status_code >= 200 and resp.status_code < 300:
                stats.append(latency)
            else:
                fails.append((resp.status_code, resp.text))
        except Exception as e:
            fails.append(("exception", str(e)))
        finally:
            queue.task_done()
async def run(concurrency: int, requests: int, url: str):
    texts = [f"Load test message {i}" for i in range(requests)]
    queue = asyncio.Queue()
    for t in texts:
        await queue.put(t)
    stats = []
    fails = []
    async with httpx.AsyncClient(timeout=None) as client:
        tasks = [asyncio.create_task(worker(client, queue, stats, fails, url)) for _ in range(concurrency)]
        await queue.join()
        for t in tasks:
            t.cancel()
    print("Request count:", requests)
    print("Successful requests:", len(stats))
    print("Failed requests:", len(fails))
    if stats:
        print("Avg:", mean(stats))
        print("Median:", sorted(stats)[len(stats)//2])
        print("Min:", min(stats))
        print("Max:", max(stats))
    if fails:
        print("Sample failures (first 5):")
        for f in fails[:5]:
            print(f)
if __name__ == "__main__":
    args = parse()
    try:
        asyncio.run(run(args.concurrency, args.requests, args.url))
    except KeyboardInterrupt:
        print("Interrupted")
