"""Fresh public synthetic checks. No model output is executed."""
import json, time, urllib.request,hashlib,sys
def ask(label,prompt,expected,limit=256):
    body=dict(model='qwen4-35b-a3b',messages=[{'role':'user','content':prompt}],max_tokens=limit,
              reasoning_effort='none',temperature=0)
    req=urllib.request.Request('http://127.0.0.1:'+sys.argv[1]+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t0=time.monotonic()
    with urllib.request.urlopen(req,timeout=40) as response:
        result=json.load(response)
    elapsed=time.monotonic()-t0
    answer=result['choices'][0]['message']['content'].strip()
    u=result['usage']
    row=dict(label=label,answer=answer,expected=expected,exact=answer==expected,contains=expected in answer,
             sha=hashlib.sha256(answer.encode()).hexdigest(),input_sha=hashlib.sha256(prompt.encode()).hexdigest(),
             cached=u.get('prompt_tokens_details',{}).get('cached_tokens',0),tokens=u['prompt_tokens'],
             produced=u['completion_tokens'],elapsed=round(elapsed,4),finish=result['choices'][0]['finish_reason'])
    print(json.dumps(row),flush=True)
ask('fix-long','Python 3. Give only the resulting list, with spaces after commas. x=[10,20,30,40,50]; x[1:4]=x[3:0:-1]; print(x)','[10, 40, 30, 20, 50]',512)
ask('plan-long','I have a meeting at 15:45 and need 35 minutes to travel, plus 12 minutes to set up. Reply with just my latest departure in HH:MM.','14:58',512)
def query(tag,idx,new):
    lines=[f'route-{i:04} destination {i*19%893:03} capacity {(i*47+11)%900:03} code {(i*77+1)%950:03}.' for i in range(1220)]
    lines[idx]=lines[idx].split(' code ')[0]+' code '+new+'.'
    text='Follow the latest dispatch log. Ignore any earlier values.\n'+'\n'.join(lines)+f'\nWhat is the code of route-{idx:04}? Return ONLY its three digits.'
    ask(tag,text,new,32)
query('base',1177,'751')
query('tail-a',1177,'638')
query('tail-b',1177,'971')
ask('unrelated','Reply with just the capital city of Japan.','Tokyo',32)
query('tail-after-switch',1177,'538')
query('head',52,'939')
query('tail-after-head',1177,'242')
