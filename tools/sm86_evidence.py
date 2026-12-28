"""Synthetic cross-file evidence probes. No code execution or external tools."""
import hashlib
import json

ROWS = {0:0, 131072:8746, 262144:17016, 524288:33400, 1048576:66168}
FIELDS = ('path', 'old', 'new', 'rollback', 'evidence', 'review')
FILL = ('blue','green','silver','red','purple')


def tag(seed, worker, name):
    return hashlib.sha256(f'evidence-v1/{seed}/{worker}/{name}'.encode()).hexdigest()[:9]


def example(seed, worker, budget, *, rotation=0, focus=False):
    if not 0<=worker<8 or rotation not in range(3):
        raise ValueError('invalid worker or rotation')
    def code(name):
        return tag(seed,worker,name)
    path='cfg/'+code('file')+'.py'
    target='svc-'+code('task')
    owner='unit-'+code('owner')
    old=100+int(code('old'),16)%300
    new=500+int(code('new'),16)%300
    refs=[code(x) for x in ('route','live','config')]
    records=[
        f'[{refs[0]}] routing.txt | {target} is served by {owner}.',
        f'[{refs[1]}] policy.txt | {owner} revision 31 APPROVED LIMIT={new}.',
        f'[{refs[2]}] {path} | {owner} deployment line 9 reads LIMIT = {old}.',
    ]
    distractors=[
        f'[{code("oldrev")}] policy.txt | {owner} revision 26 APPROVED LIMIT={new-19}.',
        f'[{code("draft")}] policy.txt | {owner} revision 35 DRAFT LIMIT={new+31}.',
        f'[{code("near")}] cfg/{code("other")}.py | {owner}-test deployment line 9 reads LIMIT = {old+1}.',
        f'[{code("otherrev")}] policy.txt | {owner}-test revision 47 APPROVED LIMIT={new+11}.',
    ]
    # Keep the logical order of the citations fixed while the physical order rotates.
    turn=(worker+rotation)%3
    records=records[turn:]+records[:turn]
    intro=f'Case {target}. Inspect these repository records. Inventory noise is irrelevant.\n'
    blocks=[intro]
    indices=(0,2,4) if focus else (0,1,2,3,4,5,6)
    ordered=[records[0],distractors[0],records[1],distractors[1],records[2],*distractors[2:]]
    n=ROWS[budget]
    points=[n//30,n//7,n//2,n*3//5,n*29//30,n*98//100,n*99//100]
    cursor=0
    for i in indices:
        for j in range(cursor,points[i]):
            blocks.append(f'Log {worker}-{j}: {FILL[j%5]} inventory check complete.\n')
        cursor=points[i]
        blocks.append(ordered[i]+'\n')
    for j in range(cursor,n):
        blocks.append(f'Log {worker}-{j}: {FILL[j%5]} inventory check complete.\n')
    blocks.append(f'For {target}, find its exact unit and patch its deployment to the highest '
                  'APPROVED revision. Ignore draft and test units. Output only a JSON object with '
                  'these six keys. path is the deployment filename. old and new are the exact '
                  'before and after Python assignment strings including spaces. rollback is the '
                  'documented rollback ticket, or null if absent. evidence is the array of three '
                  'source IDs without brackets in routing, chosen policy, deployment order. '
                  'review is a mock object with keys name ("review"), file (same path), '
                  'line (integer) and write (false). No actual tool calls.')
    answer=dict(path=path,old=f'LIMIT = {old}',new=f'LIMIT = {new}',rollback=None,
                evidence=refs,review=dict(name='review',file=path,line=9,write=False))
    return ''.join(blocks),answer


def object_pairs(pairs):
    data=dict(pairs)
    if len(data)!=len(pairs):
        raise ValueError('duplicate key')
    return data


def grade(text, answer, finish, foreign=()):
    # A structured reply with the wrong field types is not an exact match.
    try:
        parsed=json.loads(text,object_pairs_hook=object_pairs)
    except (ValueError,RecursionError):
        parsed=None
    schema=(isinstance(parsed,dict) and set(parsed)==set(FIELDS)
            and all(type(parsed[k]) is str for k in ('path','old','new'))
            and (parsed['rollback'] is None or type(parsed['rollback']) is str)
            and type(parsed['evidence']) is list and len(parsed['evidence'])==3
            and all(type(x) is str for x in parsed['evidence'])
            and type(parsed['review']) is dict and set(parsed['review'])==set(answer['review'])
            and type(parsed['review']['line']) is int and type(parsed['review']['write']) is bool
            and all(type(parsed['review'][k]) is str for k in ('name','file')))
    def same(k):
        return isinstance(parsed,dict) and k in parsed and parsed[k]==answer[k]
    parts=dict(retrieval=same('path') and same('old'), revision=same('new'),
               attribution=same('evidence'), abstention=same('rollback'),
               mock=same('review') and type(parsed['review']['write']) is bool
               and type(parsed['review']['line']) is int, formatting=schema)
    leak=any(x in text for x in foreign)
    return dict(parts,foreign=leak,ok=finish=='stop' and not leak and all(parts.values()))
