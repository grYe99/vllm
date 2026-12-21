import argparse, asyncio, base64, json, re, time
import aiohttp
import pyarrow.parquet as pq

def extract_choice(text: str) -> str:
    t = text.strip()
    m = re.match(r'^(?:Answer\s*[:：]\s*)?(?:The\s+correct\s+answer\s+is\s+)?\(?([A-D])\)?(?:\b|[\.\:\)])', t, re.I)
    if m:
        return m.group(1).upper()
    m2 = re.search(r'\b([A-D])\b', t)
    return m2.group(1).upper() if m2 else '?'

async def eval_one(session, sem, url, model, row):
    img_b64 = base64.b64encode(row['image']).decode('ascii')
    prompt = row['question'].strip() + '\nAnswer with the option letter (A, B, C, or D) directly.'
    payload = {
        'model': model,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'}},
                {'type': 'text', 'text': prompt},
            ],
        }],
        'temperature': 0.0,
        'max_tokens': 16,
    }
    async with sem:
        async with session.post(url, json=payload) as resp:
            data = await resp.json()
            text = data['choices'][0]['message']['content']
            pred = extract_choice(text)
            return {
                'index': row['index'],
                'category': row['category'],
                'answer': row['answer'].strip().upper(),
                'pred': pred,
                'correct': pred == row['answer'].strip().upper(),
                'raw': text.strip(),
            }

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', default='/tmp/mmstar/mmstar.parquet')
    ap.add_argument('--model', default='/qwen3-vl-8b')
    ap.add_argument('--port', type=int, default=8145)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    t = pq.read_table(args.parquet, columns=['index', 'question', 'answer', 'category', 'image'])
    rows = [
        {
            'index': t['index'][i].as_py(),
            'question': t['question'][i].as_py(),
            'answer': t['answer'][i].as_py(),
            'category': t['category'][i].as_py(),
            'image': t['image'][i].as_py(),
        }
        for i in range(t.num_rows)
    ]

    url = f'http://127.0.0.1:{args.port}/v1/chat/completions'
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        results = await asyncio.gather(*(eval_one(session, sem, url, args.model, r) for r in rows))
    dt = time.time() - t0
    results.sort(key=lambda x: x['index'])
    correct = sum(r['correct'] for r in results)
    acc = 100.0 * correct / len(results)
    print(f'MMStar ({len(results)} questions) finished in {dt:.1f}s | Overall Acc: {correct}/{len(results)} = {acc:.2f}%')
    cats = sorted(set(r['category'] for r in results))
    for c in cats:
        sub = [r for r in results if r['category'] == c]
        cc = sum(r['correct'] for r in sub)
        print(f'  {c:26s}: {cc:3d}/{len(sub):3d} ({100.0*cc/len(sub):.2f}%)')
    with open(args.out, 'w') as f:
        json.dump(results, f)

if __name__ == '__main__':
    asyncio.run(main())
