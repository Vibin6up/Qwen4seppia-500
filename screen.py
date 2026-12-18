"""Small synthetic single-stream screen, no third-party tasks or chat history."""
import argparse, hashlib, json, time, urllib.request

def evaluate(port, dest):
    endpoint=f"http://127.0.0.1:{port}/v1/chat/completions"
    def run(name, prompt, limit=256, expected=None, temp=0):
        messages=prompt if isinstance(prompt,list) else [{"role":"user","content":prompt}]
        body=dict(model="qwen4-35b-a3b",messages=messages,temperature=temp,max_tokens=limit,
                  reasoning_effort="none",stream=True,stream_options={"include_usage":True})
        if temp: body.update(seed=417,top_k=20,top_p=0.95)
        data=json.dumps(body).encode()
        req=urllib.request.Request(endpoint,data=data,headers={'Content-Type':'application/json'})
        usage, answer, reason, finish={}, "", "", None
        first=last=None
        t0=time.monotonic()
        with urllib.request.urlopen(req,timeout=50) as response:
            for line in response:
                if not line.startswith(b"data:") or b"[DONE]" in line: continue
                event=json.loads(line[5:])
                if "error" in event: raise RuntimeError(event["error"])
                usage=event.get("usage") or usage
                for choice in event.get("choices",[]):
                    d=choice.get("delta") or {}
                    finish=choice.get("finish_reason") or finish
                    if d.get("content") or d.get("reasoning_content"):
                        last=time.monotonic()
                        if first is None: first=last
                        answer+=d.get("content") or ""
                        reason+=d.get("reasoning_content") or ""
        end=time.monotonic()
        n=usage["completion_tokens"]
        if not answer or not n or first is None: raise RuntimeError("no output")
        row=dict(name=name,request_sha=hashlib.sha256(data).hexdigest(),prompt=usage['prompt_tokens'],
                 cached=usage.get('prompt_tokens_details',{}).get('cached_tokens'),n=n,limit=limit,
                 first_ms=round((first-t0)*1e3,2),elapsed=round(end-t0,5),
                 decode=round((n-1)/(last-first),2) if last>first else None,finish=finish,
                 reasoning=len(reason),check=answer.strip()==expected if expected is not None else None,
                 sha=hashlib.sha256(answer.encode()).hexdigest(),answer=answer)
        with open(dest,'a') as f: print(json.dumps(row),file=f)
        print(name,n,row['first_ms'],row['elapsed'],row['decode'],row['cached'],row['check'],flush=True)
    run('warm','What is 17 times 19? Respond with only the number.',32,'323')
    run('code0','Write a detailed Python module with type hints, docstrings and tests for a thread-safe LRU cache with per-key TTL and a fake clock. Return only code.')
    run('prose0','Explain how a database recovers after a power failure in 800 words, with concrete examples including checkpoints and concurrent transactions.')
    run('code1','Write a Rust module implementing a streaming UTF-8 line splitter with an error enum, tests, and documentation. Return only code.',512)
    run('prose1','A friend asks how a microphone turns a voice into a digital recording. Explain it conversationally in 500 words, with no headings or bullet points.')
    run('code2','Implement a Python asyncio bounded work queue with cancellation, a shutdown method and tests for exceptions, cancellation, and backpressure. Include docstrings. Return only code.',512)
    run('prose2','Explain to a new developer how to plan a migration from SQLite to PostgreSQL with no downtime. Use practical examples in about 500 words.')
    run('talk','I want to build a little robot with my daughter. Tell me a funny story about what might go wrong and how we could fix it, in about 350 words.',256,temp=0.6)
    run('fix','Python 3. Give only the resulting list, with spaces after commas. x=[10,20,30,40,50]; x[1:4]=x[3:0:-1]; print(x)',32,'[10, 40, 30, 20, 50]')
    run('plan','I have a meeting at 15:45 and need 35 minutes to travel, plus 12 minutes to set up. Reply with just my latest departure in HH:MM.',16,'14:58')
    def dataset(count):
        return ''.join(f'Item {k:04}: section {(k+2)%19:02}, count {(k*37+2)%997:03}, active.\n' for k in range(count))
    run('4k','Batch 3. Ignore these sample records for now.\n'+dataset(192)+'\nNew task. Implement a Python 3.12 parser for quoted CSV with embedded newlines using a finite state machine. Include error locations, documentation and 8 unit tests.')
    prefix='Project registers. Reply only with Ready.\n'+dataset(768)
    run('prime',prefix,16,'Ready')
    def follow(text,question):
        return [dict(role='user',content=text),dict(role='assistant',content='Ready'),dict(role='user',content=question)]
    code='Write a Python parser for the above format, including unit tests and documentation. Return only code.'
    run('follow',follow(prefix,code))
    edited=prefix.replace('Item 0700:', 'Item 0700: updated')
    run('edit',follow(edited,code))
    def correct(text,k,val):
        target=next(s for s in text.splitlines() if s.startswith(f'Item {k:04}:'))
        return text.replace(target,target.split('count ')[0]+'count '+val+', active.')
    def lookup(text,k):
        return follow(text,f'What is the count for item {k:04}? Reply only with the three digits.')
    run('late',lookup(correct(prefix,711,'813'),711),16,'813')
    run('late2',lookup(correct(prefix,711,'424'),711),16,'424')
    run('early',lookup(correct(prefix,102,'639'),102),16,'639')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('port',type=int)
    p.add_argument('dest')
    opts=p.parse_args()
    with open(opts.dest,'x'): pass
    evaluate(opts.port,opts.dest)
