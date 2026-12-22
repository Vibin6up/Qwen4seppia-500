"""Synthetic prompts and expected answers. No model responses or personal data."""

FIRST = [('My sister and I are very competitive.',
  'What do you compete at?',
  'Usually cards. Can you invent a game with a deck and one die that might make us laugh?'),
 ("I've been reading about ancient history.",
  'Which era?',
  'Rome. How did someone send a message to the other end of the empire?'),
 ('I have a new hobby.',
  'Tell me about it.',
  'I collect antique postcards. Give me a fun idea for displaying them.'),
 ("I think I'd like to live on a boat.",
  'What sort of boat?',
  "A narrowboat on a canal. What's daily life like?"),
 ('I have a question about birds.',
  "Sure, what's up?",
  'How do migrating birds know which way to go at night?'),
 ('I want to try making a podcast.',
  'What kind of show?',
  'Local history. How should I start my first interview?'),
 ('I managed to get tickets to the opera.',
  'Congratulations! Which show?',
  'The Magic Flute. Catch me up on the story without giving away the ending.'),
 ('My friend just got a telescope.',
  "What's the first thing you saw?",
  'The moon. Why are some impact craters so different from others?'),
 ('I lost a bet and now I have to make dinner.',
  'What ingredients do you have?',
  'Lemons, feta, pasta, and chickpeas. Can you talk me through a simple meal?'),
 ('I might take a ceramics class.', 'What would you make?', 'A mug. What rookie mistakes should I avoid?'),
 ('I have a question about our planet.',
  'What are you wondering about?',
  'Where did all the salt in the ocean come from?'),
 ('I love doing impressions.',
  "Who's your favorite character?",
  'A pompous squirrel. Help me write his acceptance speech for a lifetime achievement award.'),
 ("I've got a new roommate.",
  "How's it going?",
  'We want to split chores fairly without a formal rota. Any suggestions?'),
 ('I want to understand how machines work.',
  'Which one?',
  'A mechanical wristwatch. How does it keep time without electricity?'),
 ('I want to take better photos.', 'What are you shooting?', 'Dogs at the park with a phone. Any tricks?'),
 ('I need a bedtime story.',
  'Who is it for?',
  'My little nephew. Make it about a sock that wants to become a kite.')]

SECOND = [("I'm looking for a strange place to set a detective story.",
  'An elevator that only stops on odd floors. What could be the mystery?'),
 ('My family wants to make something to remember this year.',
  'Maybe a time capsule. What would you put in it?'),
 ('One thing about airplanes puzzles me.', 'Why do the windows have a tiny hole at the bottom?'),
 ("I'd like to explore a new genre of music.", 'Where would you start with bluegrass?'),
 ("I'm trying to waste less food.", 'What can I do with the last third of a loaf of stale bread?'),
 ("I've been taking my son on nature walks.",
  "Can you describe the life of a mushroom in a way he'd remember?"),
 ('I saw a stage magician last night.',
  'How does misdirection work when everyone is already paying attention?'),
 ("I'm learning a language on my own.",
  "What should I do if I understand most conversations but freeze when it's my turn?"),
 ("There's a community event next weekend.",
  "My small team needs a fun icebreaker that doesn't put anyone on the spot."),
 ("I'm learning to draw people.", 'What would help me make the hands look less stiff?'),
 ('My niece loves dinosaurs.', 'Help me make up a bedtime story where one gets lost in a shopping mall.'),
 ('I am comparing two cities to live in.',
  'How would you get a feel for a neighborhood over just one weekend?'),
 ("I'm sorting through my late grandfather's things.",
  'His film camera still has a roll in it. Why might that feel so strange?'),
 ("I've always wondered about deserts.", 'Why can a hot place like that get so cold at night?'),
 ('We have a guest coming to stay.', 'How can I make a tiny spare bedroom feel welcoming?'),
 ("I'm saving up for a record player.", 'What gives vinyl its distinctive sound?')]

THIRD = [('I agreed to host a repair cafe at the library.',
  'What kinds of repairs?',
  'Mostly clothes and small household items. How should I organize the first hour with two volunteers?'),
 ('Our bakery changed flour and the bread is dense.',
  'Did the dough feel different?',
  'Much stiffer. Can we isolate the reason with two loaves?'),
 ("I'm explaining reliable backups to my sister.",
  'What does she use?',
  'Just a phone and a laptop. Give me an analogy and a simple check she can do.'),
 ('I signed up for a local bird count.',
  'Are you familiar with the birds nearby?',
  'Only a few. What should I practice the week before?'),
 ('My game has a robot gardener on an abandoned space station.',
  'What kind of scene are you writing?',
  'The moment it sees its first bee. Write it with a little dry humor.'),
 ('Our kids want to see how a lock on a canal works.',
  'Do you have room for a model?',
  'A tabletop. Talk me through a demo with things from a kitchen.'),
 ('I have a lot of notes from user interviews.',
  'What outcome do you need?',
  'Two decisions for a design meeting. How do I keep one loud customer from skewing them?'),
 ('My friend is learning jazz piano.',
  'What have they played before?',
  'Classical music for years. Describe swing in a way that will make sense to them.'),
 ('My Python app sometimes writes duplicate reminders.',
  'Are two workers picking up the same job?',
  'Possibly. Walk me through what to log before I try a fix.'),
 ('We lost the captions for a family photo album.',
  'Is there a relative who might remember?',
  'An aunt. How do I ask good questions without guessing at the answers?'),
 ("I'm building a toy train timetable.",
  'How many tracks?',
  'One track and a passing loop halfway. Show me how two trains can meet without waiting long.'),
 ('I am donating a collection of board games.',
  'Are all the pieces accounted for?',
  'Some are missing. Draft a short friendly note to the neighborhood group.'),
 ('My balcony pots always dry unevenly.',
  'Do they all get the same light?',
  'Yes, but some are clay and some are plastic. What experiment could I try?'),
 ('Our club wants a quieter group chat.',
  'What is generating the most noise?',
  'Event planning and quick polls. Suggest two simple norms and how to introduce them.'),
 ('Could a moon have a moon?',
  'In principle, if the smaller orbit is stable.',
  'What would destabilize it? Explain without equations.'),
 ('I found two suspiciously similar versions of a project.',
  'Do you have revision history?',
  'No, just two folders. How should I compare them without losing my changes?')]

FRESH = [('Our repair cafe has a backlog.',
  'What usually takes longest?',
  'Sorting the parts. How would you set up a table for volunteers?'),
 ('I want a quieter Sunday.',
  'What usually gets in the way?',
  'Everyone texts me. Help me set a boundary without sounding annoyed.'),
 ('Could a dragon keep a lighthouse?',
  'What is the catch?',
  'It sneezes when it rains. Give me two ways that changes the story.'),
 ('My basil looks sad.', 'How often do you water it?', 'Every morning. How can I tell if that is too much?'),
 ('I keep losing our research context.',
  'How big is the team?',
  'Just two of us. Suggest a way to pick up a discussion after a week away.'),
 ('We might change our board game.',
  'What feels wrong?',
  'Whoever starts always wins. How could we test a new rule fairly?'),
 ('I need to introduce my band.',
  'What is your sound?',
  'A sax and two cellos playing funk. Try a dry joke before the first number.'),
 ('My nephew thinks all clouds are identical.',
  'What is the sky like today?',
  'Thin streaks above puffy ones. How should we compare what we see?'),
 ('A friend asked me for a recipe.',
  'What do you make?',
  'A skillet bread I measure by feel. How do I turn that into useful steps?'),
 ('We organize craft fairs.',
  'What needs improving?',
  'We lose time packing up. Talk through the last half hour with me.'),
 ('I am outlining a podcast.',
  'Who is it for?',
  'Night shift workers. Give me an opening about the sounds of a city at dawn.'),
 ('Can we simplify our workshop?',
  'Which part?',
  'The welcome. I want people to be talking within two minutes. What would you try?')]

CODE = [('chunks',
  'chunks(items, n) returns a list of consecutive lists of length n, including a final shorter list. Accept '
  'any iterable. Raise ValueError for n <= 0.',
  'assert chunks(iter(range(5)),2)==[[0,1],[2,3],[4]]\n'
  'assert chunks([],3)==[]\n'
  'try: chunks([1],0)\n'
  'except ValueError: pass\n'
  'else: assert False'),
 ('interval',
  'merge_ranges(pairs) merges closed intervals with integer endpoints that overlap or share an endpoint '
  '(keep [1,5] separate from [6,9]) in any order, returning sorted tuples, leaving the input unchanged.',
  'a=[(6,8),(1,3),(3,5),(7,9),(1,1)]\n'
  'assert merge_ranges(a)==[(1,5),(6,9)] and a[0]==(6,8)\n'
  'assert merge_ranges([])==[]\n'
  'assert merge_ranges([(4,6),(1,8),(8,9)])==[(1,9)]'),
 ('window',
  'best_span(nums, k) returns (earliest_start_index, sum) of the largest sum contiguous k elements of a list '
  'of integers in O(n). Raise ValueError if k is invalid.',
  'assert best_span([-2,-1,-5],2)==(0,-3)\n'
  'assert best_span([1,3,1,3],2)==(0,4)\n'
  'assert best_span([1,1,9,2],2)==(2,11)\n'
  'for k in [0,5,-1]:\n'
  ' try: best_span([1,2],k)\n'
  ' except ValueError: pass\n'
  ' else: assert False'),
 ('rle',
  'encode(text) returns runs as a list of (character, count) tuples. decode(runs) reverses it. Preserve '
  'Unicode, spaces and digits.',
  "assert encode('')==[] and decode([])==''\n"
  "assert encode('AA22  Ω')==[('A',2),('2',2),(' ',2),('Ω',1)]\n"
  "assert decode(encode('01  11ΩΩ'))=='01  11ΩΩ'"),
 ('paths',
  'shortest(graph, start, end) returns the minimum number of edges from start to end in a directed graph '
  'given as a dict of adjacency lists. Missing nodes have no outgoing edges. Return None if unreachable. '
  'Handle cycles.',
  'g={1:[2,3],2:[1,4],4:[5],3:[5]}\n'
  'assert shortest(g,1,5)==2\n'
  'assert shortest(g,4,2) is None\n'
  'assert shortest({},7,7)==0\n'
  'assert shortest(g,5,1) is None'),
 ('escape',
  'split_fields(s) splits at unescaped commas. A backslash escapes any following character and is removed. '
  'Preserve a lone trailing backslash and empty fields.',
  "assert split_fields('')==['']\n"
  "assert split_fields('a,,b,')==['a','','b','']\n"
  "assert split_fields(r'a\\,b,c')==['a,b','c']\n"
  "assert split_fields('a\\\\\\\\,b\\\\')==['a\\\\','b\\\\']\n"
  "assert split_fields(r'\\z')==['z']")]

FORMAT = [("Put these weekdays into calendar order, starting on Monday. Wednesday, Sunday, Tuesday, Saturday, Thursday, Friday, Monday.", "Today is {x} and I have a new plan for the day.",'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()),
("Give the results of 15+8, 53-12, 9*7, 12*12, 40/5 and 6+4 in order, using digits.", "The answer to this question is {x}.",'23 41 63 144 8 10'.split()),
("Name the capital cities of France, Japan, Italy, Spain, Portugal, and Germany, in that order.", "If you look at the map, you can find {x} there.",'Paris Tokyo Rome Madrid Lisbon Berlin'.split()),
("Write the first names of the first six US presidents, in order. Include repeats.", "I think it would be nice to meet {x} one day.",'George John Thomas James James John'.split()),
("List the months from January through June, in order.", "I have a feeling that {x} will be a good month.",'January February March April May June'.split()),
("List English words for the numbers from one to eight, lowercase in order.", "You can see {x} in the picture.",'one two three four five six seven eight'.split()),
("Give the past tense of these verbs in order, lowercase. go, choose, come, sing, run, keep.", "The word I was looking for is {x}.",'went chose came sang ran kept'.split()),
("Give the first six planets in increasing distance from the Sun.", "There is a lot to learn about {x}.",'Mercury Venus Earth Mars Jupiter Saturn'.split()),
("Give the first letter of each word in order, uppercase. silver, amber, quartz, zebra, tulip, rabbit.", "The first letter of the word is {x}.",'S A Q Z T R'.split()),
("List the English plurals of cat, child, foot, mouse, tooth, dog, all lowercase in order.", "I can see a lot of {x} from here.",'cats children feet mice teeth dogs'.split()),
("Give the opposites of hot, up, left, open, slow, tall in order, lowercase.", "In this case, the opposite is {x}.",'cold down right closed fast short'.split()),
("List the first seven primes in order as digits.", "One of the numbers I found was {x}.",'2 3 5 7 11 13 17'.split())]
CHECKS = [('Multiply 37 by 19. Output only the integer.', '703'),
 ('Reverse the letters of DRAFT. Output only uppercase letters.', 'TFARD'),
 ('Convert 9:45 PM to 24 hour time. Answer only HH:MM.', '21:45'),
 ('Which is the smallest prime above 20? Reply only with the number.', '23'),
 ('Sort numerically from smallest to largest: 5, 20, 8, 1, 11. Respond as a comma-separated list without '
  'spaces.',
  '1,5,8,11,20'),
 ('Give exactly the first ten square numbers starting at 1 as a comma-separated list with no spaces.',
  '1,4,9,16,25,36,49,64,81,100')]

def prefix(ask):
    def turn(text,q):
        return [dict(role='user',content=text),dict(role='assistant',content='Ready'),dict(role='user',content=q)]
    def records(name,count,i=-1,value=''):
        return f'{name} project registers. Reply only with Ready.\n'+''.join(
            f'Item {j:04}: section {(j+2)%19:02}, count '+(value if i==j else f'{(j*37+2)%997:03}')+', active.\n' for j in range(count))
    def lookup(name,count,i,v):
        return turn(records(name,count,i,v),f'What is the count for item {i:04}? Reply only with the three digits.')
    ask('warm','Reply with only the number of days in a week.','7')
    ask('chat','Explain why a compiler uses an intermediate representation in three sentences.',None,128,.6)
    ask('under8k',lookup('Short',220,204,'628'),'628')
    ask('under8k-edit',lookup('Short',220,204,'837'),'837')
    ask('cold16',records('Oak',768),'Ready')
    ask('append',turn(records('Oak',768),'Write a Python parser for the above format, including unit tests. Return only code.'),None,128)
    ask('edit16',turn(records('Oak',768,700,'716'),'Write a Python parser for the above format, including unit tests. Return only code.'),None,128)
    for label,index,value in [('late16',711,'813'),('late16b',711,'424'),('before-boundary',578,'361'),('early16',102,'639'),('after-early',711,'294')]:
        ask(label,lookup('Oak',768,index,value),value)
    ask('exact',lookup('Oak',768,711,'294'),'294')
    for label,v in [('cold28','382'),('late28','609'),('late28b','751')]:
        ask(label,lookup('Ash',1340,1280,v),v)
    ask('switch',lookup('Oak',768,711,'294'),'294')
    ask('return28',lookup('Ash',1340,1280,'218'),'218')
    for label,v in [('branch-base','cobalt'),('branch-revised','violet'),('branch-revised2','silver')]:
        ask(label,turn(records('Elm',490)+f'\nLatest synthetic tool result: {{"status":"ready","queue":"{v}"}}',
            'From the latest result return only the queue name.'),v)
    ask('sampled',turn(records('Elm',490)+'\nLatest result: completed.','Explain in one paragraph how to detect drift in these records.'),None,128,.8)


def extras(run):
    import base64, struct, zlib
    def image(r,g,b):
     def chunk(k,b):
        return struct.pack('>I',len(b))+k+b+struct.pack('>I',zlib.crc32(k+b))
     png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',224,224,8,2,0,0,0))
     png+=chunk(b'IDAT',zlib.compress((b'\0'+bytes([r,g,b])*224)*224))+chunk(b'IEND',b'')
     return dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(png).decode()})
    for count,cap,topic in [(30,1200,'garden'),(132,5000,'studio')]:
     notes='A community '+topic+' keeps a maintenance log. Here are recent entries.\n'+''.join(
        f'Day {j:02}: inspected shelf {j%8}, replaced {j%3} labels.\n' for j in range(count))
     run(topic,notes+'Using this information, suggest a friendly plan for next month. Write about 220 words and give concrete examples.',cap,None,0.8)
    for value in ('813','424'):
     doc='North project registers. Reply only with Ready.\n'+''.join(
        f'Item {j:04}: section {(j+2)%19:02}, count '+(value if j==711 else f'{(j*37+2)%997:03}')+', active.\n' for j in range(768))
     msgs=[dict(role='user',content=doc),dict(role='assistant',content='Ready'),dict(role='user',content='What is the count for item 0711? Reply only with the three digits.')]
     run('lookup'+value,msgs,32,value)
    for name,colors,expected in [('rb',[(255,0,0),(0,0,255)],'red blue'),('br',[(0,0,255),(255,0,0)],'blue red')]:
     run(name,[dict(role='user',content=[image(*c) for c in colors]+[dict(type='text',text='Identify the two solid colors in image order. Reply with just two lowercase color names separated by one space. No punctuation.')])],24,expected)
