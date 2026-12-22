"""Q6_K output.weight unpacking for the two hash-checked UD-IQ4_XS shards only."""
import struct
import numpy as np


def findhead(shards):
    for fn in shards:
        with fn.open('rb') as f:
            def u(t):return struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
            def string():return f.read(u('Q')).decode()
            def skip(t,n):
                if t==8:
                    for _ in range(n):f.seek(u('Q'),1)
                elif t==9:
                    for _ in range(n):skip(u('I'),u('Q'))
                else:f.seek(n*struct.calcsize('<'+'BbHhIif?xxQqd'[t]),1)
            if f.read(4) != b'GGUF' or u('I') != 3: raise ValueError('Expected GGUF v3')
            nt,nm=u('Q'),u('Q')
            align=32
            for _ in range(nm):
                key,t=string(),u('I')
                if key=='general.alignment':align=u('I')
                else:skip(t,1)
            out=None
            for _ in range(nt):
                name=string()
                shape=[u('Q') for j in range(u('I'))]
                tp,off=u('I'),u('Q')
                if name=='output.weight':out=shape,tp,off
            if out:
                shape,tp,off=out
                off+=((f.tell()+align-1)//align)*align
                print(fn.name,shape,tp,off,flush=True)
                if tp != 14 or shape != [2048,248320]: raise ValueError('Unexpected output.weight')
                return np.memmap(fn,dtype=np.uint8,offset=off,shape=(shape[1],8,210),mode='r')
    raise ValueError('No output.weight')


def unpack(b):
    b=np.ascontiguousarray(b).reshape(-1,210)
    d=b[:,208:].copy().view('<f2').astype(np.float32)
    scales=b[:,192:208].view(np.int8)*d
    ql=b[:,:128].reshape(-1,2,2,32)
    qh=b[:,128:192].reshape(-1,2,1,32)
    low=np.concatenate((ql&15,ql>>4),axis=2)
    high=(qh>>np.array([0,2,4,6],np.uint8)[None,None,:,None])&3
    x=(low|(high<<4)).astype(np.float32)-32
    return (x.reshape(-1,16,16)*scales[:,:,None]).reshape(-1,2048)

def derive(shards, dest):
    head = findhead(shards)
    with dest.open("xb") as output:
        for i in range(0, len(head), 4096):
            unpack(head[i:i+4096]).astype("<f2").tofile(output)
