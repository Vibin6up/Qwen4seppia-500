"""Debugging and review jobs made from real library code, for agentload.py. No GPU, no network, no downloads.

A job is a renamed copy of a pure-Python package of this host with one small fault planted in it. Two categories:
`debug` gives a bug report with one failing call, `review` names only the file. Hidden tests compare calls with the
results of the untouched code. The bank file holds everything but the package sources: those are read from the host at
run time and must have the recorded SHA-256, otherwise the job refuses to run.

  python3 -B realjobs.py build --seed S --jobs N --out BANK.json
  python3 -B realjobs.py check BANK.json      Prove every job again on this host
  python3 -B realjobs.py list BANK.json       One line per job
  python3 -B agentload.py run --bank BANK.json ...

Inside the sandbox every place that holds an original is covered (see `find_masks`), because a test file written by an
agent can read all of /usr. What a model remembers of a library from its training cannot be masked.

Package code runs only in the sandbox of agentload.py.
"""
import argparse
import ast
import collections
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import agentload
from heldout import MASTER, outside_git

DIST = Path("/usr/lib/python3/dist-packages")
CATEGORIES = ("debug", "review")
SIZES = ("small", "medium", "large")
CHARS_PER_TOKEN = 3.6
LIMITS = dict(small=(0, 4_000), medium=(4_000, 16_000), large=(16_000, 64_000))     # Tokens of the file with the fault
MAX_WORKSPACE = 64_000      # Tokens. Above this a job could not be read in full by any contestant
FORMAT = 1


class JobError(ValueError):
    """A bank or job that must not run."""


def tokens(text):
    return round(len(text) / CHARS_PER_TOKEN)


def size_class(count):
    return next((name for name, (low, high) in LIMITS.items() if low <= count < high), None)


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


# ---- Calls. A template with <NAME> fields is filled several times from the seed. ----

def expand(rng, templates, fillers, times):
    """Distinct calls. A template without fields appears once."""
    out = {}
    for template in templates:
        for _ in range(times if re.search(r"<[A-Z]+\d?>", template) else 1):
            out[re.sub(r"<([A-Z]+)\d?>", lambda m: fillers[m[1]](rng), template)] = True
    return list(out)


def one(*values):
    """A filler that picks a value and writes it as Python source."""
    return lambda rng: repr(rng.choice(values))


def raw(*values):
    return lambda rng: rng.choice(values)


def ints(low, high, least=0, most=8):
    return lambda rng: repr([rng.randint(low, high) for _ in range(rng.randint(least, most))])


def number(low, high):
    return lambda rng: str(rng.randint(low, high))


def lines(values, least, most):
    """Several of the values, in a random order, as one text with newlines."""
    return lambda rng: repr("\n".join(rng.sample(values, rng.randint(least, most))) + "\n")


def calls_iterkit(rng):
    k = "iterkit."
    templates = """chunked(<L>, <P>)|chunked(<L>, <P>, strict=True)|first(<L>)|first(<L>, <N>)|last(<L>, <N>)|last(iter(<L>))
nth_or_last(<L>, <N>)|nth_or_last(<L>, <N>, default=-1)|peekable(<L>).peek(<N>)|distinct_permutations(<L4>)|distinct_permutations(<L4>, <P>)
interleave_evenly([<L>, <M>])|interleave_longest(<L>, <M>)|interleave(<L>, <M>)|intersperse(<N>, <L>)|intersperse(<N>, <L>, <P>)
unique_to_each(<L>, <M>)|windowed(<L>, <P>)|windowed(<L>, <P>, fillvalue=0, step=<P>)|substrings(<S>)|substrings_indexes(<S>)
substrings_indexes(<S>, reverse=True)|bucket(<L>, key=lambda x: x % 3)[<N>]|spy(<L>, <N>)[0]
split_at(<L>, lambda x: x % 3 == 0)|split_at(<L>, lambda x: x % 3 == 0, maxsplit=<P>)|split_at(<L>, lambda x: x % 3 == 0, keep_separator=True)
split_before(<L>, lambda x: x % 3 == 0)|split_before(<L>, lambda x: x % 3 == 0, maxsplit=<P>)|split_after(<L>, lambda x: x % 3 == 0)
split_after(<L>, lambda x: x % 3 == 0, maxsplit=<P>)|split_when(<L>, lambda x, y: y < x)|split_when(<L>, lambda x, y: y < x, maxsplit=<P>)
split_into(<L>, <I>)|padded(<L>, 0, <P>)|padded(<L>, 0, <P>, next_multiple=True)|repeat_each(<L>, <N>)|repeat_last(<L>, <N>).__next__()
distribute(<P>, <L>)|stagger(<L>, offsets=(0, 1, <N>))|stagger(<L>, offsets=(-1, 0, 1), longest=True, fillvalue=0)
zip_equal(<L>, <M>)|zip_offset(<L>, <M>, offsets=(0, <N>))|zip_offset(<L>, <M>, offsets=(<N>, 1), longest=True, fillvalue=0)
unzip(zip(<L>, <M>))|sort_together([<L>, <M>])|divide(<P>, <L>)|always_iterable(<L>)|always_iterable(<N>)|adjacent(lambda x: x == 3, <L>)
adjacent(lambda x: x == 3, <L>, distance=<P>)|groupby_transform(<L>, lambda x: x // 3, lambda x: x + 1, sum)|numeric_range(<N>, <M1>, <P>)
numeric_range(<N>, <G>, <P>)|numeric_range(<G>, <N>, -<P>)|len(iterkit.numeric_range(<N>, <G>, <P>))|numeric_range(<N>, <G>, <P>)[<N>]
numeric_range(<N>, <G>, <P>)[<N>:<G>:<P>]|<N> in iterkit.numeric_range(<N>, <G>, <P>)|numeric_range(<G>).index(<N>)
numeric_range(<N>, <G>, <P>) == iterkit.numeric_range(<N>, <G>, <P>)|count_cycle(<L>, <N>)|mark_ends(<L>)|locate(<L>, lambda x: x > 3)
locate(<L>, lambda *x: x == (<N>, <N>), window_size=2)|longest_common_prefix([<S>, <S>])|lstrip(<L>, lambda x: x < 4)|rstrip(<L>, lambda x: x < 4)
strip(<L>, lambda x: x < 4)|islice_extended(<L>, <Z>, <Z>)|islice_extended(<L>, <Z>, <Z>, <Q>)|islice_extended(<L>)[<Z>:<Z>:<Q>]
consecutive_groups(<L>)|difference(<L>)|difference(<L>, initial=<N>)|SequenceView(<L>)[<Z>:<Z>]|seekable(<L>).peek(0)
run_length.encode(<S>)|run_length.decode([('a', <N>), ('b', <P>)])|exactly_n(<L>, <N>, lambda x: x > 3)|circular_shifts(<L4>)
circular_shifts(<L4>, steps=<P>)|make_decorator(max)(<N>)(min)(<L>)|map_reduce(<L>, lambda x: x % 3)|map_reduce(<L>, lambda x: x % 3, lambda x: x + 1, sum)
rlocate(<L>, lambda x: x > 3)|rlocate(<L>, lambda *x: x[0] > x[1], window_size=2)|replace(<L>, lambda x: x == 3, (7, 8))
replace(<L>, lambda x: x == 3, (7, 8), count=<P>)|replace(<L>, lambda *x: x[0] < x[1], (0,), window_size=2)|partitions(<L4>)|set_partitions(<L4>, <P>)
set_partitions(<L4>)|set_partitions(<L4>, min_size=1, max_size=<P>)|only(<L>, default=0)|strictly_n(<L>, <N>)|ichunked(<L>, <P>).__next__()
distinct_combinations(<L>, <P>)|filter_except(int, ['1', 'x', '2'], ValueError)|map_except(int, ['1', 'x', '2'], ValueError)
map_if(<L>, lambda x: x > 3, lambda x: -x)|map_if(<L>, lambda x: x > 3, lambda x: -x, lambda x: 0)|sample(<L>, 0)|is_sorted(<L>)
is_sorted(<L>, reverse=True)|is_sorted(<L>, strict=True)|is_sorted(<L>, key=lambda x: x % 4)|windowed_complete(<L>, <N>)|all_unique(<L>)
all_unique(<L>, key=lambda x: x % 5)|nth_product(<G>, <L>, <M>)|nth_permutation(<L>, <P>, <G>)|nth_combination_with_replacement(<L>, <P>, <G>)
product_index((<N>, <N>), range(5), range(5))|combination_index(<C>, range(8))|combination_with_replacement_index((<N>, <N>), range(5))
permutation_index(<C>, range(8))|chunked_even(<L>, <P>)|zip_broadcast(<L>, <N>)|zip_broadcast(<L>, <M>, strict=True)|unique_in_window(<L>, <P>)
duplicates_everseen(<L>)|duplicates_justseen(<L>)|classify_unique(<L>)|minmax(<L>)|minmax(<L>, default=None)|minmax(<L>, key=lambda x: -x)
longest_common_prefix([<L>, <L>])|iequals(<L>, <L>)|iequals(<L>, iter(<L>))|constrained_batches(<W>, <G>)|constrained_batches(<W>, 9, max_count=<P>)
constrained_batches(<W>, 5, strict=False)|gray_product(range(<P>), range(<P>))|partial_product(<L4>, <L4>)|takewhile_inclusive(lambda x: x < 5, <L>)
outer_product(max, <L4>, <L4>)|iter_suppress(iter(<L>), ValueError)|filter_map(lambda x: x + 1 if x > 3 else None, <L>)
powerset_of_sets(<L4>)|join_mappings(a={'x': <N>}, b={'x': <N>, 'y': 2})|doublestarmap(lambda a, b: a - b, [{'a': <N>, 'b': <N>}])
dft([<N>, <N>])|value_chain(<L>, <N>)|argmin(<L>)|argmax(<L>, key=lambda x: x % 5)|extract(<L>, [0, <N>])|collapse([<L>, [[<N>], 'ab']])
collapse([<L>, [[<N>], 'ab']], levels=1)|collapse([<L>, (<N>, 'ab')], base_type=tuple)|side_effect(lambda x: None, <L>)|sliced(<S>, <P>)
sliced(<S>, <P>, strict=True)|side_effect(lambda x: None, <L>, chunk_size=<P>)|seekable(<L>, maxlen=<P>).elements()|time_limited(9, <L>)
take(<N>, <L>)|tail(<N>, <L>)|tail(<N>, iter(<L>))|nth(<L>, <N>)|nth(<L>, <N>, 'none')|all_equal(<L>)|all_equal(<L>, key=lambda x: x // 8)
quantify(<L>, lambda x: x > 3)|pad_none(<L>)|ncycles(<L>, <N>)|dotproduct(<L4>, <L4>)|flatten([<L>, <M>])|grouper(<L>, <P>)
grouper(<L>, <P>, incomplete='ignore')|grouper(<L>, <P>, incomplete='strict')|grouper(<L>, <P>, fillvalue=0)|roundrobin(<L>, <M>)
partition(lambda x: x > 3, <L>)|powerset(<L4>)|unique_everseen(<L>)|unique_everseen(<L>, key=lambda x: x % 4)|unique_justseen(<L>)
unique_justseen(<L>, key=lambda x: x // 3)|unique(<L>)|unique(<L>, reverse=True)|first_true(<L>, pred=lambda x: x > 5)|nth_combination(<L>, <P>, <G>)
nth_combination(<L>, <P>, -<P>)|prepend(<N>, <L>)|convolve(<L>, [1, <N>])|before_and_after(lambda x: x < 4, <L>)[0]|triplewise(<L>)
sliding_window(<L>, <P>)|sliding_window(<L>, <G>)|subslices(<L4>)|polynomial_from_roots(<L4>)|iter_index(<L>, <N>)|iter_index(<L>, <N>, <N>)
iter_index(iter(<L>), <N>, <N>)|iter_index(<S>, 'a', <N>, <G>)|sieve(<G>)|sieve(<H>)|batched(<L>, <P>)|batched(<L>, <P>, strict=True)
transpose([<L4>, <L4>])|reshape([(0, 1), (2, 3), (4, 5)], <P>)|matmul([(<N>, <N>)], [(1, 2), (3, 4)])|factor(<H>)|polynomial_eval(<L4>, <N>)
sum_of_squares(<L>)|polynomial_derivative(<L>)|totient(<H>)|is_prime(<H>)|running_median(<L>)|running_median(<L>, maxlen=<P>)|multinomial(<N>, <P>)
loops(<N>)|nth_prime(<G>)|random_product(<L4>, repeat=0)|locate(<L>)|consumer(len)""".replace("\n", "|").split("|")
    templates = [t if t.startswith(("<N> in ", "len(")) else k + t for t in templates]
    fill = dict(L=ints(0, 7, 2, 9), M=ints(0, 9, 1, 6), S=lambda r: repr("".join(r.choice("aabbc") for _ in range(r.randint(1, 6)))),
                P=number(1, 4), N=number(0, 4), G=number(4, 14), H=number(20, 400), Z=raw("None", "0", "1", "2", "5", "-1", "-2", "-4"),
                Q=raw("1", "2", "3", "-1", "-2"), I=raw("[1, 2, 3]", "[2, None]", "[0, 4, 2]", "[3, 3, 3]"),
                C=lambda r: repr(tuple(r.sample(range(8), 3))), W=lambda r: repr([("ab" * 9)[:r.randint(0, 9)] for _ in range(r.randint(2, 8))]))
    return expand(rng, templates, fill, 7)


def calls_addrlib(rng):
    templates = """IPAddress(<A>).<PROP>|IPNetwork(<W>).<NPROP>|IPNetwork(<W>)|IPNetwork(<W>).size|IPAddress(<A>) + <N>|IPAddress(<A>) - <N>
IPAddress(<A>) & IPAddress(<MASK>)|IPAddress(<A>) | IPAddress('0.0.0.255')|IPAddress(<A>) >> <N>|IPAddress(<A>) << <N>|IPAddress(<A>) < IPAddress(<A>)
IPAddress(<MASK>).netmask_bits()|IPAddress(<MASK>).is_netmask()|IPAddress(<MASK>).is_hostmask()|IPAddress(<A>).bits()|IPAddress(<A>).to_canonical()
IPAddress(<A>).ipv4()|IPAddress(<A>).ipv6()|IPAddress(<A>).ipv6(ipv4_compatible=True)|IPAddress(<A>) in IPNetwork(<W>)|IPNetwork(<W>) in IPNetwork(<W>)
IPNetwork(<W>).subnet(<PX>, count=3)|IPNetwork(<W>).supernet(<PS>)|IPNetwork(<W>).previous(<P>)|IPNetwork(<W>).next(<P>)|IPNetwork(<W>)[<Z>]
IPNetwork(<W>)[<N>:<G>:<P>]|len(IPNetwork(<W>))|IPNetwork(<W>).iter_hosts().__next__()|list(IPNetwork(<W>).iter_hosts())[-2:]|list(IPNetwork(<TINY>).iter_hosts())
IPNetwork(<W>) == IPNetwork(<W>)|IPNetwork(<W>) < IPNetwork(<W>)|IPNetwork(<W>).sort_key()|IPNetwork(<W>).key()
IPNetwork(<SHORT>, expand_partial=True)|IPNetwork(<W>).ipv6()|IPRange(<LO>, <HI>)|IPRange(<LO>, <HI>).cidrs()|IPRange(<LO>, <HI>)[<Z>]|len(IPRange(<LO>, <HI>))
IPAddress(<A>) in IPRange(<LO>, <HI>)|IPRange(<LO>, <HI>) in IPNetwork(<W>)|IPRange(<LO>, <HI>).sort_key()|IPNetwork(<W>) in IPRange(<LO>, <HI>)
iprange_to_cidrs(<LO>, <HI>)|iter_iprange(<LO>, <HI>, step=<G>)|iter_iprange(<HI>, <LO>, step=-<G>)|cidr_merge([<W>, <W>, <W>])|cidr_merge(<PARTS>)|cidr_merge(<PARTS2>)|cidr_merge(<PARTS3>)
cidr_exclude(<BIG>, <W>)|cidr_exclude(<W>, <W>)|spanning_cidr([<W>, <W>])|spanning_cidr([<A>, <A>])|spanning_cidr(<PARTS>)|iter_unique_ips(<TINY>, <TINY>)
cidr_partition(<BIG>, <W>)|cidr_abbrev_to_verbose(<ABBR>)|smallest_matching_cidr(<A>, [<W>, <BIG>, <W>])|largest_matching_cidr(<A>, [<W>, <BIG>, <W>])
all_matching_cidrs(<A>, [<W>, <BIG>, <W>])|IPSet([<W>, <W>])|IPSet([<W>]) & IPSet([<BIG>])|IPSet([<BIG>]) - IPSet([<W>])|IPSet([<BIG>]) ^ IPSet([<W>, <W>])
IPSet([<W>]) \\| IPSet([<W>, <TINY>])|IPSet([<W>]).issubset(IPSet([<BIG>]))|IPSet([<BIG>]).issuperset(IPSet([<W>, <W>]))|IPSet([<W>, <TINY>]).size
IPSet([<W>, <TINY>]).iscontiguous()|IPSet(<PARTS>).iprange()|IPSet(<PARTS>).iter_ipranges()|IPSet([<W>]).isdisjoint(IPSet([<W>]))|IPSet(<PARTS>).iter_cidrs()
IPSet([<BIG>]).difference(IPSet(<PARTS>))|IPSet([<W>, <A>]) == IPSet([<W>])|<A> in IPSet([<W>, <BIG>])|IPSet([<W>]) < IPSet([<BIG>])
IPSet([<W>]).intersection(IPSet([<W>, <BIG>]))|[(s := IPSet([<BIG>])), s.remove(<W>), s][-1]|[(s := IPSet([<TINY>])), s.add(IPRange(<LO>, <HI>)), s][-1]
[(s := IPSet([<TINY>, <W>])), s.update(IPSet([<BIG>])), s][-1]|[(s := IPSet(<PARTS>)), s.compact(), s][-1]|glob_to_cidrs(<GLOB>)|glob_to_iprange(<GLOB>)
glob_to_iptuple(<GLOB>)|valid_glob(<GLOB>)|iprange_to_globs(<LO>, <HI>)|cidr_to_glob(<W>)|IPGlob(<GLOB>)|valid_nmap_range(<NMAP>)|iter_nmap_range(<NMAP>)
ipv6_to_base85(<A6>)|base85_to_ipv6(ipv6_to_base85(<A6>))|valid_ipv4(<BAD>)|valid_ipv4(<BAD>, <FLAG>)|valid_ipv6(<A6>)|IPAddress(<BAD>, flags=<FLAG>)
IPAddress(<A6>).format(<FMT>)|strategy.ipv4.expand_partial_address(<SHORT>)|strategy.ipv4.int_to_words(<INT>)|strategy.ipv4.int_to_arpa(<INT>)
strategy.ipv6.int_to_arpa(<INT>)|strategy.ipv4.int_to_bits(<INT>)|strategy.ipv4.bits_to_int(strategy.ipv4.int_to_bits(<INT>))|strategy.ipv4.valid_bin(bin(<INT>))
strategy.ipv6.words_to_int((<N>, <G>, 0, 0, 0, 0, 0, <N>))|strategy.ipv4.packed_to_int(strategy.ipv4.int_to_packed(<INT>))|strategy.words_to_bits((<N>, <G>), 8, 2, '.')
strategy.bits_to_int(<BITS>, 8, '-')|strategy.valid_bits(<BITS>, 8, '-')|strategy.int_to_words(<INT>, 8, 4)|strategy.valid_words((<N>, <INT>), 8, 2)
strategy.bytes_to_bits()[<N>]|strategy.int_to_bin(<INT>, <G>)|strategy.bin_to_int(bin(<INT>), 32)|IPAddress(<INT>)|IPAddress(<INT>, 6)|IPNetwork((<INT>, <PX>))"""
    fill = dict(
        A=one("10.0.0.1", "192.168.1.77", "172.16.5.9", "127.0.0.1", "224.0.0.5", "255.255.255.255", "0.0.0.0", "169.254.3.3", "10.0.2.130", "::1", "fe80::5",
              "2001:db8::ff", "::ffff:10.1.2.3", "::10.1.2.3", "8.8.4.4", "100.64.3.1", "ff02::1", "fd00::7"),
        PROP=raw("words", "bin", "packed", "reverse_dns", "version", "value", "is_multicast()", "is_loopback()", "is_link_local()", "is_reserved()",
                 "is_ipv4_mapped()", "is_ipv4_compat()", "is_unicast()", "is_global()", "is_ipv4_private_use()", "is_ipv6_unique_local()", "__hex__()", "__int__()"),
        NPROP=raw("ip", "network", "broadcast", "netmask", "hostmask", "cidr", "first", "last", "prefixlen", "is_multicast()", "is_link_local()", "is_loopback()"),
        W=one("10.0.0.0/24", "10.0.0.128/25", "10.0.0.77/26", "10.0.1.0/24", "10.0.2.0/23", "192.168.1.200/29", "10.0.0.4/30", "10.0.0.9/32", "10.0.0.10/31",
              "2001:db8::/64", "2001:db8::40/122", "10.0.3.128/27", "172.16.4.0/22"),
        BIG=one("10.0.0.0/22", "10.0.0.0/8", "10.0.0.0/21", "192.168.0.0/16", "2001:db8::/48", "172.16.0.0/12"),
        TINY=one("10.0.0.8/29", "10.0.0.4/30", "10.0.0.10/31", "10.0.0.9/32", "2001:db8::4/126", "2001:db8::8/127", "192.168.1.200/29"),
        PARTS=lambda r: repr([f"10.0.{r.randint(0, 1)}.{r.randrange(0, 256, 16)}/{r.choice((28, 27, 29, 32))}" for _ in range(r.randint(2, 9))]),
        LO=lambda r: repr(f"10.0.{r.randint(0, 1)}.{r.randint(0, 120)}"), HI=lambda r: repr(f"10.0.{r.randint(1, 2)}.{r.randint(121, 255)}"),
        MASK=one("255.255.255.0", "255.255.254.0", "0.0.0.255", "255.0.255.0", "255.255.255.255", "0.0.0.0", "0.0.1.255", "255.255.255.240"),
        SHORT=one("10", "10.1", "10.1/16", "192.168.3", "1.2.3.4", "10.1.2/20", "300.1", "a.b"),
        ABBR=one("10", "172.16", "192.168.3", "224", "130.5/20", "10.0.0.1", "192/8", "300", "240", "x"),
        GLOB=one("10.0.0.*", "10.0.*.*", "10.0.1-3.*", "10.0.0.5-9", "*.*.*.*", "10.0.*.5", "10.0.5-3.*", "10.0.0.7", "10.0.0.250-256", "10.1.2-2.*", "10.0.0"),
        NMAP=one("10.0.0.1-5", "10.0.0,2.1-2", "10.0.0-1.254-255", "10.0.0.250-", "10.0.0.1,3,5", "10.0.0.5-2", "10.0.0.-3", "10.0.0.8/30", "10.0.0.300"),
        A6=one("::1", "fe80::5", "2001:db8::ff", "::ffff:1.2.3.4", "1080:0:0:0:8:800:200c:417a", "::", "2001:0:0:1::", ":::"),
        BAD=one("10.0.0.1", "10.1", "010.0.0.1", "10.0.0.256", "", "0x7f.1", "1.2.3.4.5", "10.0.0.1 "), FLAG=raw("INET_PTON", "INET_ATON", "ZEROFILL", "0"),
        FMT=raw("ipv6_compact", "ipv6_full", "ipv6_verbose"), INT=lambda r: str(r.choice((0, 1, 255, 256, 65535, r.randrange(1 << 32), 1 << 32, 167772161))),
        BITS=one("00001010-00000001", "00000000-11111111", "1010", "00001010-0000000x", "11111111-11111111"), N=number(0, 5), P=number(1, 4), G=number(5, 40),
        Z=raw("0", "1", "-1", "-2", "3", "300"), PX=number(23, 31), PS=number(18, 26))
    names = ("IPAddress|IPNetwork|IPRange|IPSet|IPGlob|iprange_to_cidrs|iter_iprange|cidr_merge|cidr_exclude|spanning_cidr|iter_unique_ips|cidr_partition|"
             "cidr_abbrev_to_verbose|smallest_matching_cidr|largest_matching_cidr|all_matching_cidrs|glob_to_cidrs|glob_to_iprange|glob_to_iptuple|valid_glob|"
             "iprange_to_globs|cidr_to_glob|valid_nmap_range|iter_nmap_range|ipv6_to_base85|base85_to_ipv6|valid_ipv4|valid_ipv6|INET_PTON|INET_ATON|ZEROFILL|"
             "ipv6_compact|ipv6_full|ipv6_verbose|strategy")
    renamed = dict(cidr_partition="ip.cidr_partition")
    # A "|" is an operator in some calls, so the templates are split at bars that have no blanks around them.
    parts = [t.replace("\\|", "|") for t in re.split(r"(?<![ \\])\|(?! )|\n", templates)]
    return [re.sub(rf"(?<![\w.'])({names})\b", lambda m: "addrlib." + renamed.get(m[1], m[1]), c) for c in expand(rng, parts, fill, 7)]


def calls_distmeta(rng):
    v, s = "distmeta.version.", "distmeta.specifiers."
    m, t, u, q = "distmeta.markers.", "distmeta.tags.", "distmeta.utils.", "distmeta.requirements."
    templates = [
        v + "Version(<V>)", v + "Version(<V>) < " + v + "Version(<V>)", v + "Version(<V>) == " + v + "Version(<V>)", v + "Version(<V>) >= " + v + "Version(<V>)",
        v + "Version(<V>).<VP>", v + "Version(<V>).<VP1>", v + "parse(<V>).public", "sorted([<V>, <V>, <V>], key=" + v + "Version)",
        s + "Specifier(<SP>).contains(<V>)", s + "Specifier(<SP>).contains(<V>)", s + "Specifier(<SP>).contains(<V>, prereleases=True)",
        s + "SpecifierSet(<SS>).contains(<V>)", s + "SpecifierSet(<SS>).contains(<V>, prereleases=<T>)", "str(" + s + "SpecifierSet(<SS>))",
        s + "Specifier(<SP>).filter([<V>, <V>, <V>])", s + "SpecifierSet(<SS>).filter([<V>, <V>, <V>, <V>])", s + "Specifier(<SP>).prereleases",
        s + "Specifier(<SP>) == " + s + "Specifier(<SP>)", s + "SpecifierSet(<SS>) & " + s + "SpecifierSet(<SP>)", "len(" + s + "SpecifierSet(<SS>))",
        s + "SpecifierSet(<SS>, prereleases=<T>).filter([<V>, <V>])", s + "Specifier(<SP>, prereleases=<T>).filter([<V>, <V>])",
        s + "SpecifierSet(<SS>) == " + s + "SpecifierSet(<SS>)", "<V> in " + s + "SpecifierSet(<SS>)",
        "str(" + m + "Marker(<MK>))", m + "Marker(<MK>).evaluate(<ENV>)", m + "Marker(<MK>).evaluate(<ENV>)", m + "Marker(<MK>) == " + m + "Marker(<MK>)",
        "str(" + q + "Requirement(<RQ>))", q + "Requirement(<RQ>).extras", q + "Requirement(<RQ>).url", "str(" + q + "Requirement(<RQ>).specifier)",
        q + "Requirement(<RQ>) == " + q + "Requirement(<RQ>)", u + "canonicalize_name(<NM>)", u + "canonicalize_name(<NM>, validate=True)",
        u + "is_normalized_name(<NM>)", u + "canonicalize_version(<V>)", u + "canonicalize_version(<V>, strip_trailing_zero=False)",
        u + "parse_wheel_filename(<WH>)", u + "parse_wheel_filename(<WH>)", u + "parse_sdist_filename(<SD>)", t + "parse_tag(<TG>)", "str(" + t + "Tag('PY3', 'None', 'Any'))",
        t + "cpython_tags((3, <N>), abis=['cp3<N>'], platforms=['p1', 'p2'])", t + "compatible_tags((3, <N>), 'cp3<N>', ['p1'])", t + "mac_platforms((<MAC>, <N>), <AR>)",
        t + "ios_platforms((1<N>, 0), 'arm64_iphoneos')", t + "generic_tags('pp3', ['abi3', 'none'], ['p1'])", t + "_version_nodot((3, <N>))",
        t + "mac_platforms((10, 1<N>), <AR>)", "distmeta.licenses.canonicalize_license_expression(<LI>)", "distmeta.metadata.parse_email(<EM>)",
        "distmeta.metadata.Metadata.from_email(<EM>).name", "distmeta.metadata.Metadata.from_email(<EM>).version", "distmeta.metadata.Metadata.from_email(<EM>, validate=<T>).requires_python",
        "distmeta.metadata.Metadata.from_email(<EM>).keywords", "distmeta.metadata.Metadata.from_email(<EM>).as_rfc822().as_string()",
        "distmeta.metadata.Metadata.from_raw({'metadata_version': <MV>, 'name': <NM>, 'version': <V>, 'dynamic': <DY>}).dynamic"]
    heads = ["Name: demo-x", "Version: 1.0rc1", "Summary: a tool", "Keywords: a,b c", "Requires-Python: >=3.8", "Requires-Dist: foo>=1; extra == 'x'", "Provides-Extra: x",
             "Project-URL: Home, https://example.org", "Description-Content-Type: text/markdown; variant=GFM", "License-Expression: MIT", "Platform: any", "Unknown: 1",
             "Description-Content-Type: text/html", "Provides-Extra: X_y", "Author: A", "Dynamic: Version", "Dynamic: Requires-Dist", "Import-Name: demo.x"]
    fill = dict(
        V=one("1.0", "1.0.0", "1.0a1", "1.0rc2", "1.0.post1", "1.0.dev3", "1!0.5", "1.1", "1.10", "2.0", "2.0b1", "1.0+local.1", "1.0+local.2", "0.9.9", "1.2.3", "1.2.3.post2",
              "v1.2-3", "1.2.3.4", "1.0a1.dev1", "1.0-beta", "bad", "2.0.dev1", "2.1rc1", "1.0.0.0"),
        VP=raw("release", "pre", "post", "dev", "local", "epoch", "is_prerelease", "is_postrelease", "is_devrelease", "base_version", "public", "major", "minor", "micro", "__hash__() == 0"),
        SP=one("==1.0", "==1.*", "!=1.0", "!=1.2.*", "~=1.0", "~=1.2.3", ">=1.0", "<=1.0", ">1.0", "<2.0", "===1.0", ">=1.0a1", "<2.0b1", ">1.0.post1", "==1.0+local.1", "<1.0.post2", "~=1", "=>1"),
        SS=one(">=1.0,<2.0", "~=1.0,!=1.2.3", ">=1.0a1,<2", "", "==1.*,!=1.1", ">1.0,<=2.0", ">=1,<1.2.dev0", "!=1.0,!=2.0", ">=2.0b1", "<2.0,>=1.0"), T=raw("True", "False", "None"),
        MK=one("python_version >= '3.8'", "os_name == 'nt' or python_version < '3'", "extra == 'Test_x'", "sys_platform == 'linux' and (os_name == 'posix' or extra == 'a')",
               "python_full_version ~= '3.9.1'", "'linux' in sys_platform", "sys_platform not in 'linux win32'", "platform_release >= '5.2'", "(os_name == 'a') and extra != 'b'",
               "python_version == 3", "os_name == 'posix' and extra == 'a' or extra == 'test-x'", "implementation_name === 'cpython'"),
        ENV=raw("{'python_version': '3.10', 'extra': 'test-x', 'sys_platform': 'linux', 'os_name': 'posix', 'python_full_version': '3.10.1'}",
                "{'python_version': '2.7', 'extra': 'a', 'sys_platform': 'win32', 'os_name': 'nt', 'python_full_version': '3.9.7'}",
                "{'python_version': '3.8', 'extra': '', 'sys_platform': 'linux2', 'os_name': 'a', 'python_full_version': '3.9.0'}"),
        RQ=one("demo", "demo>=1,<2", "Demo_x[a,b]>=1", "demo[] == 1.0", "demo @ https://example.org/x.zip", "demo @ https://example.org/x.zip ; os_name == 'nt'", "demo (>=1)",
               "demo>=1; python_version < '3'", "demo[b, a]", "demo>=", "demo[a", "-demo", "demo 1.0", "demo>=1 ; extra == 'q'"),
        NM=one("Demo_x", "demo--x", "demo.X", "demo", "-demo", "de mo", "A__b..c", "x_"), N=number(0, 9), MAC=raw("10", "11", "12", "14"), AR=one("x86_64", "arm64", "ppc", "i386"),
        WH=one("demo-1.0-py3-none-any.whl", "demo_x-1.0-1-py2.py3-none-any.whl", "demo-1.0-1a-cp310-abi3-linux_x86_64.manylinux1_x86_64.whl", "demo-1.0.whl", "demo-bad-py3-none-any.whl",
               "demo-1.0-x1-py3-none-any.whl", "demo-1.0-py3-none-any.zip", "de__mo-1.0-py3-none-any.whl", "Demo.X-2.0rc1-22b-py3-none-any.whl"),
        SD=one("demo-1.0.tar.gz", "Demo_X-1.0rc1.zip", "demo-1.0.whl", "demo.tar.gz", "demo-bad.tar.gz", "a-b-2.0.tar.gz"),
        TG=one("py3-none-any", "py2.py3-none-any", "cp310-abi3.cp310-linux_x86_64", "CP39-Cp39-WIN32", "py3-none"),
        LI=one("MIT", "mit or apache-2.0", "(MIT AND BSD-3-Clause)", "GPL-2.0+", "GPL-2.0-only with classpath-exception-2.0", "LicenseRef-My.x", "MIT OR", "() MIT", "nope", "((mit))", "MIT AND (isc OR 0bsd)"),
        EM=lambda r: repr("\n".join(["Metadata-Version: " + r.choice(("2.1", "2.4", "1.1", "9.9"))] + r.sample(heads, r.randint(3, 8)) + r.choice(([], ["", "Text of it", " more"]))) + "\n"),
        MV=one("2.1", "2.2", "2.4", "3.0"), DY=raw("['Requires-Dist']", "['name']", "['summary', 'keywords']", "['nope']", "[]"))
    return expand(rng, templates, fill, 14)


def calls_fieldcls(rng):
    make = "fieldcls.make_class('C', {'x': fieldcls.ib(<OPT>), 'y': fieldcls.ib(<LAST>)}<CLS>)"
    base = "fieldcls.make_class('B', ['z'<BO>])"
    templates = [
        make + "(<ARG>)", make + "(<ARG>)", make + "(<ARG>) == 1", "fieldcls.asdict(" + make + "(<ARG>))", "fieldcls.astuple(" + make + "(<ARG>))",
        "[(C := " + make + "), C(<PAIR>) == C(<PAIR>)][-1]", "[(C := " + make + "), C(<PAIR>) != C(<PAIR>)][-1]", "[(C := " + make + "), C(<PAIR>) < C(<PAIR>)][-1]",
        "[(C := " + make + "), C(<PAIR>) >= C(<PAIR>)][-1]", "[(C := " + make + "), hash(C(<PAIR>)) == hash(C(<PAIR>))][-1]",
        "[(C := " + make + "), [a.name for a in fieldcls.fields(C)]][-1]", "[(C := " + make + "), [a.<AP> for a in fieldcls.fields(C)]][-1]",
        "[(C := " + make + "), fieldcls.evolve(C(<PAIR>), <EV>)][-1]", "[(C := " + make + "), list(fieldcls.fields_dict(C))][-1]", "[(C := " + make + "), c := C(<PAIR>), setattr(c, 'x', <N>), c][-1]",
        "[(C := " + make + "), fieldcls.has(C), fieldcls.has(int)][1:]", "[(C := " + make + "), C.__slots__][-1]", "[(C := " + make + "), C.__match_args__][-1]",
        "[(C := " + make + "), fieldcls.validate(C(<PAIR>))][-1]", "[(C := " + make + "), c := C(<PAIR>), delattr(c, 'x'), c][-1]",
        "[(B := " + base + "), fieldcls.make_class('D', {'x': fieldcls.ib(<OPT>)}, bases=(B,)<CLS>)(<PAIR>)][-1]",
        "[(B := " + base + "), [(a.name, a.inherited) for a in fieldcls.fields(fieldcls.make_class('D', {'x': fieldcls.ib(<OPT>)}, bases=(B,)<CLS>))]][-1]",
        "[(B := " + base + "), [(a.name, a.kw_only) for a in fieldcls.fields(fieldcls.make_class('D', ['z', 'x'], bases=(B,)<CLS>))]][-1]",
        "fieldcls.asdict(fieldcls.make_class('C', ['x', 'y'])(<NEST>, <NEST>)<ADO>)", "fieldcls.astuple(fieldcls.make_class('C', ['x', 'y'])(<NEST>, <NEST>)<ATO>)",
        "[(C := fieldcls.make_class('C', ['x', 'y'])), fieldcls.asdict(C(C(<N>, <NEST>), [C(<N>, 2)])<ADO>)][-1]",
        "[(C := fieldcls.make_class('C', ['x', 'y'])), fieldcls.astuple(C(C(<N>, <NEST>), {'k': C(<N>, 2)})<ATO>)][-1]",
        "fieldcls.define(type('E', (), {'__annotations__': {'a': int, 'b': str}, 'b': 'q'}))(<N>)", "fieldcls.define(type('E', (), {'__annotations__': {'a': int}, 'a': fieldcls.field(<OPT>)}))(<ARG>)",
        "[(E := fieldcls.frozen(type('E', (), {'__annotations__': {'a': int}}))), e := E(<N>), setattr(e, 'a', 1)][-1]",
        "[(E := fieldcls.define(type('E', (), {'a': fieldcls.field(<OPT>)}), <CLB>)), E(<ARG>)][-1]",
        "fieldcls.converters.optional(int)(<CV>)", "fieldcls.converters.default_if_none(<N>)(<CV>)", "fieldcls.converters.default_if_none(factory=list)(<CV>)",
        "fieldcls.converters.to_bool(<CV>)", "fieldcls.converters.pipe(str, len)(<N>)", "fieldcls.validators.<VAL>(None, fieldcls.fields(fieldcls.make_class('C', ['x'])).x, <CV>)",
        "fieldcls.validators.<VAL>(None, fieldcls.fields(fieldcls.make_class('C', ['x'])).x, <CV>)", "fieldcls.validators.<VAL>(None, fieldcls.fields(fieldcls.make_class('C', ['x'])).x, <CV>)",
        "fieldcls.validators.<VAL>(None, fieldcls.fields(fieldcls.make_class('C', ['x'])).x, <CV>)", "[fieldcls.validators.<VAL>, 0][:1] and repr(fieldcls.validators.<VAL>)[:60]",
        "fieldcls.cmp_using(eq=lambda a, b: a % 3 == b % 3)(<N>) == fieldcls.cmp_using(eq=lambda a, b: a % 3 == b % 3)(<N>)",
        "[(K := fieldcls.cmp_using(eq=lambda a, b: a == b, lt=lambda a, b: a > b)), K(<N>) < K(<N>), K(<N>) >= K(<N>), K(<N>) == K(<N>)][1:]",
        "[(K := fieldcls.cmp_using(eq=lambda a, b: a == b, require_same_type=<T>)), K(<N>) == K(<CV>)][-1]", "fieldcls.filters.include(int, 'x')(fieldcls.fields(fieldcls.make_class('C', ['x'])).x, <CV>)",
        "fieldcls.asdict(fieldcls.make_class('C', ['x', 'y'])(<CV>, <N>), filter=fieldcls.filters.exclude(int, 'y'))",
        "fieldcls.asdict(fieldcls.make_class('C', ['x', 'y'])(<CV>, <N>), filter=fieldcls.filters.include(int))"]
    fill = dict(
        OPT=raw("", "default=5", "default=0, repr=False", "init=False, default=3", "eq=False", "order=False", "converter=int", "converter=int, default='7'", "validator=fieldcls.validators.instance_of(int)",
                "repr=lambda v: '<' + str(v) + '>'", "kw_only=True", "alias='q'", "factory=list", "eq=lambda v: v % 2", "order=lambda v: -v", "default=1, kw_only=True",
                "on_setattr=fieldcls.setters.frozen", "on_setattr=fieldcls.setters.convert, converter=int", "metadata={'k': 1}", "hash=False", "hash=True"),
        LAST=raw("default=2", "default=2", "default='a', repr=False", "factory=dict", "default=fieldcls.Factory(lambda self: 9, takes_self=True)", "default=2, eq=False", ""),
        CLS=raw("", "", ", frozen=True", ", order=True", ", order=False", ", eq=False", ", slots=True", ", kw_only=True", ", unsafe_hash=True", ", cache_hash=True, frozen=True", ", repr=False, slots=True",
                ", auto_exc=True", ", repr_ns='N'", ", init=False", ", str=True", ", order=True, slots=True, frozen=True", ", collect_by_mro=True"),
        CLB=raw("slots=False", "frozen=True", "order=True", "kw_only=True", "eq=False", "auto_attribs=False"), ARG=raw("", "1", "1, 2", "'3'", "x=1", "x=1, y=2", "q=4", "1, y='b'", "1, 2, 3", "'z'", "y=3"),
        PAIR=raw("1, 2", "1, 3", "2, 1", "2, 2", "1, 2"), EV=raw("x=9", "y=7", "x='8', y=1", "", "q=2", "w=1"), N=number(0, 4), T=raw("True", "False"), BO=raw("", ", 'x'", ", 'y'"),
        AP=raw("kw_only", "eq", "order", "hash", "init", "alias", "eq_key is None", "order_key is None", "repr is True", "inherited", "default"),
        NEST=raw("[1, 2]", "(1, 'a')", "{'k': [1]}", "{3}", "5", "None", "[{'a': (1,)}]"), ADO=raw("", ", recurse=False", ", retain_collection_types=True", ", filter=lambda a, v: v != 5", ", value_serializer=lambda i, a, v: str(v) if a else v"),
        ATO=raw("", ", recurse=False", ", retain_collection_types=True", ", filter=lambda a, v: v != 5", ", tuple_factory=list"),
        CV=raw("None", "1", "0", "5", "'5'", "'yes'", "'off'", "True", "'abc'", "[1, 2]", "['a']", "{'a': 1}", "3.5", "''", "2", "'ON'", "()"),
        VAL=raw("instance_of(int)", "matches_re('a.')", "matches_re('a', func=__import__('re').match)", "optional(fieldcls.validators.instance_of(str))", "in_([1, 'abc'])", "in_('abcd')", "is_callable()",
                "deep_iterable(fieldcls.validators.instance_of(int))", "deep_iterable(fieldcls.validators.instance_of(int), fieldcls.validators.instance_of(list))", "min_len(2)", "max_len(2)",
                "deep_mapping(fieldcls.validators.instance_of(str), fieldcls.validators.instance_of(int))", "lt(3)", "le(2)", "ge(2)", "gt(1)", "not_(fieldcls.validators.instance_of(int))",
                "or_(fieldcls.validators.instance_of(str), fieldcls.validators.gt(2))", "and_(fieldcls.validators.instance_of(int), fieldcls.validators.lt(4))", "not_(fieldcls.validators.in_([1]), exc_types=ValueError)"))
    return expand(rng, templates, fill, 14)


def calls_inifile(rng):
    pieces = ["a = 1", "b = 2, 3", "c = 'x, y', z", "d = \"q\"  # note", "# top", "", "e = ,", "f = one two", "g = '''m1\nm2'''", "h = %(a)s-%(f)s", "'k k' = 5", "i = 'it''s'", "j =", "l = 'a', ", "m=$a/x"]
    parts = ["[s]", "[[t]]", "[u]  # end", "[[t]]\nw = 4", "  [s2]", "['q r']", "[[[deep]]]", "[s", "[s]\nh = %(a)s"]
    specs = ["a = integer(0, 5)", "b = int_list(min=1)", "f = string(max=4)", "j = string(default=None)", "n = integer(default=7)", "o = boolean(default=yes)", "p = list(default=list('x', 'y'))",
             "a = float", "b = force_list", "f = option('one two', 'three')", "r = ip_addr(default='1.2.3.4')", "a = integer(min=2)", "d = string"]
    config = "inifile.ConfigObj(<TXT><OPT>)"
    checks = "inifile.validate.Validator().check(<CHK>, <VAL><MISS>)"
    templates = [
        config + ".dict()", config + ".dict()", config + ".dict()", config + ".write()", config + ".write()", config + ".write()", config + ".sections", config + ".scalars", config + ".initial_comment",
        config + ".final_comment", config + ".comments", config + ".inline_comments", config + "['b']", config + "['h']", config + "['s']", config + ".as_bool('a')", config + ".as_int('a')", config + ".as_float('a')",
        config + ".as_list('b')", config + ".get('zz', 4)", config + ".walk(lambda s, k: s[k])", "[(c := " + config + "), c.rename('a', 'z'), c.write()][-1]", "[(c := " + config + "), c.pop('b'), c.write()][1:]",
        "[(c := " + config + "), c.merge({'a': '9', 's': {'x': '1'}}), c.dict()][-1]", "[(c := " + config + "), c.__setitem__('n', {'v': <SV>}), c.write()][-1]", "[(c := " + config + "), c.__setitem__('n', <SV>), c.write()][-1]",
        "[(c := " + config + "), c.setdefault('a', 3), c.items()][1:]", "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), c.validate(inifile.validate.Validator()), c.dict()][1:]",
        "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), c.validate(inifile.validate.Validator(), preserve_errors=True) is True, c.dict()][1:]",
        "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), c.validate(inifile.validate.Validator(), copy=True), c.write()][1:]",
        "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), inifile.flatten_errors(c, c.validate(inifile.validate.Validator()))][1:]",
        "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), c.validate(inifile.validate.Validator()), inifile.get_extra_values(c)][1:]",
        "[(c := inifile.ConfigObj(<TXT>.splitlines(), configspec=<SPC>)), c.validate(inifile.validate.Validator()), c.restore_defaults(), c.dict()][1:]",
        "inifile.ConfigObj({'a': <SV>, 'b': {'c': <SV>}}<OPT>).write()", "inifile.ConfigObj({'a': <SV>, 'b': {'c': <SV>}}, unrepr=True).write()", "inifile.ConfigObj(['a = ' + repr(<SV>), 'b = [1, (2, 3)]'], unrepr=True).dict()",
        checks, checks, checks, checks, checks, checks, "inifile.validate.Validator().get_default_value(<CHK>)", "inifile.validate.dottedQuadToNum(<IP>)", "inifile.validate.numToDottedQuad(<NUM>)",
        "inifile.validate.is_boolean(<BL>)", "inifile.validate.is_integer(<NUM>, <LO>, <HI>)", "inifile.validate.is_string_list(<LS>, <LO>, <HI>)", "inifile.validate.force_list(<LS>, <LO>)",
        "inifile.validate.is_mixed_list(['1', 'x', 'yes'], <MIX>)", "inifile.validate.is_ip_addr(<IP>)", "inifile.validate.is_tuple(<LS>, <LO>, <HI>)", "inifile.validate.is_option(<BL>, 'yes', 'no', '1')"]
    fill = dict(
        TXT=lambda r: repr("\n".join(r.sample(pieces, r.randint(3, 8)) + [x for _ in range(r.randint(0, 2)) for x in (r.choice(parts), *r.sample(pieces, 2))])).replace("\\n", "\\n") + ".splitlines()",
        OPT=raw("", "", "", ", list_values=False", ", interpolation=False", ", interpolation='Template'", ", indent_type='    '", ", stringify=False", ", write_empty_values=True", ", raise_errors=True", ", file_error=True"),
        SPC=lambda r: repr(r.sample(specs, r.randint(2, 6)) + r.choice(([], ["[s]", "h = string(default='dd')"], ["[__many__]", "w = integer(default=3)"]))),
        SV=raw("1", "'x y'", "['p', 'q r']", "'a, b'", "\"it's\"", "''", "[]", "'#z'", "'x\\ny'", "[5]", "None", "('a',)", "' lead'"),
        CHK=one("integer", "integer(1, 5)", "integer(min=3)", "integer(max=9, default=4)", "float(0.5, 2.5)", "boolean", "boolean(default=no)", "string(2, 4)", "string(min=3)", "ip_addr", "list(1, 2)", "int_list(max=2)",
                "float_list", "bool_list", "string_list(min=2)", "ip_addr_list", "mixed_list('integer', 'string')", "option('a', 'yes', default='a')", "pass", "tuple(min=2)", "integer(1", "nope(3)", "force_list(min=1)",
                "int_list(default=list(1, 2))", "string(default=None)", "option('x', \"a b\")"),
        VAL=raw("'3'", "'yes'", "'0'", "'abc'", "['1', '2']", "['1', 'a']", "'9.5'", "'1.5'", "'10.0.0.1'", "['yes', 'off']", "[]", "'a'", "4", "None", "['10.0.0.1', '1.2']", "''", "'a b'", "True", "['1', '2', '3']"),
        MISS=raw("", "", "", ", missing=True"), IP=one("1.2.3.4", "255.255.255.255", "0.0.0.0", "1.2", "10.1.300", "1.2.3.4.5", "a.b"), NUM=lambda r: str(r.choice((0, 1, 5, 16909060, 4294967295, 4294967296, -1, r.randrange(1 << 32)))),
        BL=raw("'yes'", "'OFF'", "'1'", "1", "0", "True", "2", "'maybe'", "None"), LO=raw("None", "1", "2"), HI=raw("None", "2", "3", "6"), LS=raw("['a']", "['a', 'b']", "['a', 'b', 'c']", "'a'", "[]", "['a', 1]", "['a', 'b', 'c', 'd']"),
        MIX=raw("'integer', 'string', 'boolean'", "'integer', 'string'", "'float', 'string', 'string'", "'integer', 'integer', 'boolean'"))
    return [c.replace(".splitlines().splitlines()", ".splitlines()") for c in expand(rng, templates, fill, 16)]


def calls_wordforms(rng):
    nouns = ("cat", "box", "child", "man", "woman", "ox", "sheep", "knife", "half", "leaf", "city", "boy", "hero", "piano", "analysis", "criterion", "index", "matrix", "cactus", "virus", "octopus", "bus", "quiz", "tooth",
             "goose", "mouse", "person", "deer", "Chinese", "mother-in-law", "attorney general", "court martial", "salmon", "ephemeris", "soliloquy", "Jerry", "formula", "stadium", "thief", "chief", "wolf", "human", "German",
             "I", "me", "my", "it", "that", "stigma", "larva", "beau", "corpus", "genus", "axis", "roof", "wharf", "lens", "dish", "church", "gas", "Mary", "major general", "pair of scissors", "graffito", "opus", "CAT", "Dog", "")
    plurals = ("cats", "boxes", "children", "men", "oxen", "sheep", "knives", "halves", "leaves", "cities", "boys", "heroes", "pianos", "analyses", "criteria", "indices", "matrices", "cacti", "viruses", "buses", "quizzes", "teeth",
               "geese", "mice", "people", "mothers-in-law", "attorneys general", "wolves", "Germans", "we", "us", "they", "stigmas", "larvae", "axes", "lenses", "dishes", "churches", "gases", "shoes", "movies", "bases", "species",
               "photos", "cookies", "pies", "horses", "houses", "cat", "glass", "bus", "ties", "Marys", "caches", "aches", "waltzes", "thieves")
    e, c = "wordforms.engine().", "[(e := wordforms.engine()), e.classical(<CLA>), e."
    templates = [
        e + "plural(<N>)", e + "plural(<N>)", e + "plural(<N>)", e + "plural(<N>, <CNT>)", e + "plural_noun(<N>)", e + "plural_noun(<N>)", e + "plural_noun(<N>, <CNT>)", e + "plural_verb(<VB>)", e + "plural_verb(<VB>, <CNT>)", e + "plural_adj(<AD>)",
        e + "plural_adj(<AD>, <CNT>)", e + "singular_noun(<PL>)", e + "singular_noun(<PL>)", e + "singular_noun(<PL>)", e + "singular_noun(<PL>)", e + "singular_noun(<PL>, <CNT>)", e + "singular_noun(<PL>, gender=<GEN>)", e + "a(<AW>)", e + "a(<AW>)", e + "a(<AW>)", e + "an(<AW>, <CNT>)",
        e + "no(<N>, <CNT>)", e + "no(<N>)", e + "ordinal(<INT>)", e + "ordinal(<INT>)", e + "ordinal(<OR>)", e + "number_to_words(<INT>)", e + "number_to_words(<INT>)", e + "number_to_words(<INT>, <NOPT>)", e + "number_to_words(<INT>, <NOPT>)", e + "number_to_words(<INT>, <NOPT>)", e + "number_to_words(<DEC>, <NOPT>)",
        e + "number_to_words(<DEC>)", e + "present_participle(<PV>)", e + "present_participle(<PV>)", e + "compare(<N>, <PL>)", e + "compare(<PL>, <N>)", e + "compare(<PL>, <PL>)", e + "compare_nouns(<N>, <PL>)", e + "compare_verbs(<VB>, <VB>)", e + "compare_adjs(<AD>, <AD>)", e + "join(<JW>)", e + "join(<JW>, <JO>)",
        e + "join(<JW>, <JO>)", e + "inflect(<TX>)", e + "inflect(<TX>)", e + "inflect(<TX>)", e + "num(<CNT>)", e + "num(<CNT>, <SH>)", c + "plural(<N>)][-1]", c + "plural(<N>)][-1]", c + "plural_noun(<N>)][-1]", c + "no(<N>, 0)][-1]", c + "compare(<N>, <PL>)][-1]",
        "[(e := wordforms.engine()), e.num(<CNT>), e.plural(<N>)][-1]", "[(e := wordforms.engine()), e.num(<CNT>), e.plural_verb(<VB>)][-1]", "[(e := wordforms.engine()), e.gender(<GEN>), e.singular_noun(<PL>)][-1]", "[(e := wordforms.engine()), e.defnoun('foo', <DF>), e.plural('foo')][-1]",
        "[(e := wordforms.engine()), e.defverb('foos', 'foes', 'foo', 'fooz'), e.plural_verb(<FV>)][-1]", "[(e := wordforms.engine()), e.defa(<AW>), e.a('hour')][-1]", "[(e := wordforms.engine()), e.defan('user'), e.a('user')][-1]"]
    fill = dict(
        N=one(*nouns), PL=one(*plurals), CNT=raw("0", "1", "2", "3", "'one'", "'no'", "'a'", "None", "'1'"), VB=one("runs", "is", "was", "has", "goes", "tries", "am", "doesn't", "hasn't", "eats", "will", "catches", "fixes", "did", "isn't", "buzzes", "flies", "run", "sees", "are"),
        AD=one("my", "a", "this", "that", "cat's", "child's", "their", "its", "red", "Mary's", "his", "boys'"), GEN=one("feminine", "masculine", "neuter", "gender-neutral", "f", "x"),
        AW=one("apple", "hour", "user", "unicorn", "honest man", "FBI agent", "NATO", "European", "one-off", "X-ray", "cat", "LCD", "heir", "euro", "U-boat", "ewe", "umbrella", "yttrium", "F", "MRI", "university", "uninteresting", "YAML", "oboe", "8", "11", "a cat", "an hour", "11th", "SCUBA", "hotel", "8th", "Ypsilanti", "UK"),
        INT=lambda r: str(r.choice((0, 1, 2, 3, 5, 8, 9, 11, 12, 13, 20, 21, 40, 99, 100, 101, 110, 111, 112, 999, 1000, 1001, 1234, 10000, 12345, 100000, 1000000, 1000001, 1234567, 10**9, -5, r.randint(20, 5000), r.randint(5000, 10**7)))),
        OR=one("one", "two", "three", "twelve", "twenty", "twenty-one", "hundred", "21st", "1.5", "five", "eight", "nine", "forty two"), DEC=one("1.5", "0.05", "12.345", "1,234,567", "-3.2", "+7", "12th", "3rd", "1e5", "0", ".5", "07", "100th", "21st"),
        NOPT=raw("wantlist=True", "andword=''", "group=1", "group=2", "group=3", "group=1, zero='oh'", "threshold=10", "threshold=5000", "comma=''", "decimal='dot'", "group=2, one='unity'", "andword='plus'", "group=1, comma=' '", "group=4", "wantlist=True, group=2"),
        PV=one("runs", "eats", "loves", "tries", "dies", "sees", "sits", "goes", "is", "are", "swims", "panics", "agrees", "hits", "lies", "hopes", "hops", "ski", "alibis", "bogies", "dyes"), JW=raw("['a']", "['a', 'b']", "['a', 'b', 'c']", "['a, x', 'b', 'c']", "[]", "['a', 'b', 'c', 'd']"),
        JO=raw("conj='or'", "final_sep=''", "sep=';'", "conj=''", "conj_spaced=False", "final_sep=' &'", "conj='', sep=' '"), TX=one("plural('cat')", "I saw 3 plural('cat', 3)", "a('apple') and an('hat')", "ordinal(3) plural('box')", "num(2)plural('dog')", "num(1, 0)plural('dog') plural_verb('runs')",
        "number_to_words(12)", "no('dog', 0)", "plural_adj('my') x", "singular_noun('cats')", "num(3, 1) plural('ox')", "present_participle('runs')", "nothing here"), SH=raw("0", "1", "2", "None"), CLA=raw("all=True", "herd=True", "names=True", "ancient=True", "persons=True", "zero=True", "all=False", "nope=True", ""),
        DF=one("fooz", "foo|foos", "fooes"), FV=one("foos", "foes", "foo"))
    return expand(rng, templates, fill, 14)


def calls_debtools(rng):
    fields = ["Package: demo", "Version: 1:2.0-1", "Depends: a (>= 1.0) | b, c [amd64 !i386], d:any <!nocheck>", "Description: a tool\n more text\n .\n end", "Architecture: any", "X-Empty:", "Maintainer: A B <a@example.org>", "# note", "Installed-Size: 12",
              "Conflicts: q (<< 2), r (= 3~rc1)", "Section : misc", "Tag: a::b,\n c::d", "Multi:\n l1\n l2"]
    check = ["Files:\n d41d8cd98f00b204e9800998ecf8427e 10 demo.dsc\n 0cc175b9c0f1b6a831c399e269772661 20 demo.tar.gz", "Format: 3.0", "Source: demo", "Checksums-Sha1:\n da39a3ee5e6b4b0d3255bfef95601890afd80709 10 demo.dsc", "Binary: a, b", "Version: 1-2",
             "Checksums-Sha256:\n e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 10 demo.dsc"]
    d, s, c = "debtools.deb822.", "debtools.debian_support.", "debtools.changelog."
    log = c + "Changelog(<LOG><LO>)"
    templates = [
        "dict(" + d + "Deb822(<DEB>))", "dict(" + d + "Deb822(<DEB>.splitlines()))", d + "Deb822(<DEB>).dump()", "[dict(p) for p in " + d + "Deb822.iter_paragraphs(<TWO>)]", "[dict(p) for p in " + d + "Deb822.iter_paragraphs(<TWO>.splitlines(), use_apt_pkg=False)]", "dict(" + d + "Deb822(<DEB>.splitlines(), fields=['Package', 'version']))",
        d + "Deb822(<DEB>)[<KEY>]", d + "Deb822(<DEB>).get(<KEY>, 'none')", "<KEY> in " + d + "Deb822(<DEB>)", d + "Deb822(<DEB>) == " + d + "Deb822(<DEB>)", "[(p := " + d + "Deb822(<DEB>)), p.__setitem__(<KEY>, <NEW>), p.dump()][-1]", "[(p := " + d + "Deb822(<DEB>)), p.__delitem__(<KEY>), p.dump()][-1]",
        "[(p := " + d + "Deb822(<DEB>)), p.order_first(<KEY>), list(p)][-1]", "[(p := " + d + "Deb822(<DEB>)), p.order_last(<KEY>), list(p)][-1]", "[(p := " + d + "Deb822(<DEB>)), p.order_before(<KEY>, <KEY>), list(p)][-1]", "[(p := " + d + "Deb822(<DEB>)), p.order_after(<KEY>, <KEY>), list(p)][-1]",
        "[(p := " + d + "Deb822(<DEB>)), p.sort_fields(), list(p)][-1]", d + "Deb822.is_single_line(<NEW>)", d + "Deb822.is_multi_line(<NEW>)", d + "Deb822({'Files': <NEW>}).merge_fields('Files', {'Files': <NEW>}, {'Files': <NEW>})", d + "PkgRelation.parse_relations(<REL>)", d + "PkgRelation.parse_relations(<REL>)",
        d + "PkgRelation.parse_relations(<REL>)", d + "PkgRelation.str(" + d + "PkgRelation.parse_relations(<REL>))", d + "PkgRelation.str(" + d + "PkgRelation.parse_relations(<REL>))", d + "Packages(<DEB>).relations['depends']", d + "Packages(<DEB>).relations['conflicts']", d + "Packages(<DEB>).source", "dict(" + d + "Dsc(<DSC>))", d + "Dsc(<DSC>).dump()",
        d + "Dsc(<DSC>).get(<DK>)", d + "Changes(<DSC>).get(<DK>)", d + "Deb822.split_gpg_and_payload(<GPG>)", d + "Deb822.split_gpg_and_payload(<GPG>)", d + "Deb822(<GPG>.decode()).dump()", d + "RestrictedField" + ".__name__", s + "Version(<V>) < " + s + "Version(<V>)", s + "version_compare(<V>, <V>)", s + "version_compare(<V>, <V>)",
        s + "version_compare(<V>, <V>)", s + "Version(<V>).<VP>", s + "Version(<V>).<VP>", "[(v := " + s + "Version(<V>)), setattr(v, '<VA>', <NV>), str(v)][-1]", s + "NativeVersion._version_cmp_part(<VX>, <VX>)", s + "NativeVersion._version_cmp_part(<VX>, <VX>)", s + "NativeVersion._version_cmp_string(<VX>, <VX>)",
        s + "patches_from_ed_script(<ED>.splitlines(True))", "[(x := list('abcdef')), " + s + "patch_lines(x, " + s + "patches_from_ed_script(<ED>.splitlines(True))), x][-1]", s + "Release('sid') < " + s + "Release(<RL>)", s + "intern_release(<RL>)", s + "read_lines_sha1(<LL>)", "str(" + log + ")", "str(" + log + ")", log + ".version",
        log + ".versions", log + ".package", log + ".get_versions()", log + ".distributions", log + ".urgency", log + ".author", log + ".date", "len(" + log + ")", "[b.changes() for b in " + log + "]", "[b.<BP> for b in " + log + "]", "[b.<BP> for b in " + log + "]", log + "[<N>].version", "[(k := " + log + "), k.add_change(<CH>), str(k)][-1]",
        "[(k := " + log + "), k.add_change(<CH>), k.changes][-1]" .replace("k.changes", "k[0].changes()"), "[(k := " + log + "), k.set_version(<V>), str(k)[:40]][-1]", "[(k := " + log + "), k.new_block(package='n', version=<V>, distributions='sid', urgency=<UR>, changes=['', '  * x', '']), str(k)[:60]][-1]", log + ".full_version", log + ".upstream_version", log + ".debian_revision", log + ".epoch"]

    def entry(r):
        body = r.sample(["  * New.", "  * Fix (Closes: #123, #45).", "    more", "  [ Bob ]", "  * LP: #99, #100", "  * Closes: bug 7"], r.randint(1, 4))
        head = f"demo ({r.choice(('1.0-1', '2.0', '1:3.1~rc1-2', '1.0+b1'))}) {r.choice(('unstable', 'sid experimental'))}; urgency={r.choice(('low', 'HIGH (security)', 'medium, binary-only=yes'))}"
        return "\n".join([head, "", *body, "", r.choice((" -- A B <a@example.org>  Mon, 05 May 2031 10:00:00 +0000",) * 4 + (" -- A B <a@example.org> Mon, 05 May 2031 10:00:00 +0000", "junk"))])
    fill = dict(
        DEB=lines(fields, 2, 7), TWO=lambda r: repr("\n".join(r.sample(fields[:9], 3)) + r.choice(("\n\n", "\n\n\n", "\n \n", "\n\n# c\n")) + "\n".join(r.sample(fields[:9], 3)) + "\n"), KEY=one("Package", "version", "DEPENDS", "Description", "Nope", "Tag", "Multi"), NEW=one("x", "a\n b", "", "a, b", "a b", "\n l1\n l2", "a\n\nb", "x\n"),
        REL=one("a", "a (>= 1.0)", "a (>= 1.0) | b, c", "c [amd64 !i386]", "d:any <!nocheck>", "a (<< 2~), b (= 1:3-4) [linux-any] <stage1 cross> <!x>", "a | b | c:native", "bad (((", "a(>=1)", "${misc:Depends}, a", "", "a (>> 1) , b", "x [!hurd-any !arm64]", "p <a !b>"), DSC=lines(check, 2, 6),
        DK=one("Files", "Checksums-Sha1", "Format", "checksums-sha256", "Binary", "Nope"), V=one("1.0", "1.0-1", "1:1.0-1", "1.0~rc1", "1.0~rc1-1", "1.0+b1", "1.10", "1.9", "2.0-1ubuntu2", "2.0-1", "1.0-1-2", "0:1.0", "1.0a", "1.0.", "2.0~~", "a b", "1.0~", "001.0"),
        VX=one("1", "10", "9", "a", "~", "", "~~", "1a", "1.2", "1.02", "a1", "+", "01", "z~"), VP=raw("epoch", "upstream_version", "debian_revision", "debian_version", "full_version", "__str__()"), VA=raw("epoch", "upstream_version", "debian_revision", "full_version"), NV=one("3", "4.5", None, "x-1"),
        ED=one("2d\n", "2,3d\n", "3c\nX\n.\n", "4,5c\nX\nY\n.\n", "2a\nN\n.\n", "5d\n2a\nQ\n.\n", "0a\nT\n.\n", "bad\n", "2a\nN\n"), RL=one("sid", "sarge", "etch", "nope"), LL=raw("['a\\n', 'b\\n']", "[]"), LOG=lambda r: repr("\n\n".join(entry(r) for _ in range(r.randint(1, 3))) + "\n"),
        LO=raw("", "", ", max_blocks=1", ", strict=True", ", allow_empty_author=True"), BP=raw("bugs_closed", "lp_bugs_closed", "urgency", "urgency_comment", "distributions", "author", "date", "package", "other_pairs", "version", "_changes"), N=number(0, 2), CH=one("  * Added.", "", "   * sub"), UR=one("low", "high"),
        GPG=lambda r: "b" + repr(r.choice(("", "\n")) + r.choice(("-----BEGIN PGP SIGNED MESSAGE-----\nHash: SHA512\n\n", "")) + "Source: x\nVersion: 1\n" + r.choice(("", "\n-----BEGIN PGP SIGNATURE-----\n\nabc\n-----END PGP SIGNATURE-----\n", "\nSource: y\n"))))
    out = []
    for call in expand(rng, templates, fill, 14):
        out.append(re.sub(r"split_gpg_and_payload\((b.*?)\)$", r"split_gpg_and_payload(\1.splitlines(True))", call))
    return out


def calls_docformat(rng):
    texts = ("a: 1\nb: [1, 2.5, yes, ~]\n", "- a\n- b: c\n  d: e\n-\n  - x\n", "x: |\n  one\n  two\n\ny: >-\n  one\n  two\n\n  three\n", "a: &k {p: 1}\nb: *k\n", "base: &b\n  p: 1\nd:\n  <<: *b\n  q: 2\n", "'it''s': \"tab\\t\\x41\\u263a\"\n", "? [1, 2]\n: v\n", "a: 0x1F\nb: 0o17\nc: 017\nd: 1_000\ne: 0b101\nf: 1:30\n",
             "d: 2031-05-05\nt: 2031-05-05T10:20:30.5Z\nu: 2031-05-05 10:20:30 -5\n", "f: 1.5e+3\ng: .inf\nh: -.INF\ni: 1.\nj: 1:20.5\n", "# only a comment\n", "", "--- 1\n--- 2\n...\n", "%YAML 1.1\n---\na: b\n", "a: b: c\n", "a: [1, 2\n", "\ta: 1\n", "a: 'x\n  y'\n", "x: |2\n    two\n   three\n", "x: |+\n  keep\n\n\ny: 1\n", "x: >\n  f1\n  f2\n   more\n  f3\n",
             "!!set {a, b}\n", "!!omap [a: 1, b: 2]\n", "!!pairs [a: 1, a: 2]\n", "!!binary aGVsbG8=\n", "!!str 12\n", "!!int '7'\n", "!foo x\n", "%TAG ! tag:example.org,2000:\n---\n!x a\n", "a: *nope\n", "a: 1\n b: 2\n", "- - 1\n  - 2\n- {a: b, c}\n", "a: \"l1\n  l2\\\n  l3\"\n", "a: b #c\nd: e#f\n", "{a: 1, 'b': [x, y], ? k : v}\n", "a:\n- 1\n- 2\nb:\n", "&a a: &b 1\nc: *b\n",
             "@bad\n", "x: 'a''b'\ny: \"\\q\"\n", "a: null\nb: Null\nc: NO\nd: On\ne: n\n", "- !!float 3\n- !!bool yes\n- !!null ''\n", "a: x y\n  z\nb: 1\n", "[a, b: c, {d: e}]\n", "? a\n? b\n", "--- >\n text\n...\n---\n- 1\n")
    values = ("{'a': 1, 'b': [1, 2.5, None, True]}", "['x', ['y', []], {}]", "'multi\\nline\\n'", "'two\\n\\nparts'", "{'k': 'a: b', 'l': '- x', 'm': '#c', 'n': ''}", "['yes', '1', '1.5', 'null', '~', '2031-05-05', '0x1f']", "'it\\'s \"q\"'", "'tab\\there'", "b'hello'", "{'s': {1, 2}}", "'\\u263a \\x07'", "(1, 'a')",
              "float('inf')", "float('nan')", "1e20", "__import__('datetime').date(2031, 5, 5)", "__import__('datetime').datetime(2031, 5, 5, 1, 2, 3, 400)", "'word ' * 30", "{'long': 'abc def ' * 14, 'z': ['w ' * 50]}", "[[1, 2], [3, [4, 5]]]", "{'b': 1, 'a': {'d': 2, 'c': 3}}", "' lead'", "'trail '", "'a\\n b\\n  c'", "'%x'", "'@y'", "[x := [1], x]",
              "{'n': {'m': {'o': [1, {'p': 2}]}}}", "'---'", "'x' * 90", "{True: 'a', None: 'b', 1.5: 'c'}", "'a\\n\\n\\n'", "['a#b', 'a #b', 'a:b', 'a: b', '?', '-', '!t', '&t', '*t']")
    k = "docformat."
    templates = [k + "safe_load(<T>)"] * 5 + [k + "safe_load_all(<T>)"] * 2 + [k + "load(<T>, " + k + "FullLoader)", k + "load(<T>, " + k + "BaseLoader)"] + [
        "[type(t).__name__ for t in " + k + "scan(<T>)]", "[(type(t).__name__, t.start_mark.line, t.start_mark.column) for t in " + k + "scan(<T>)][:12]", "[type(e).__name__ for e in " + k + "parse(<T>)]", "[(getattr(e, 'value', None), getattr(e, 'style', None)) for e in " + k + "parse(<T>)]", "[(getattr(e, 'tag', None), getattr(e, 'implicit', None)) for e in " + k + "parse(<T>)]",
        k + "emit(" + k + "parse(<T>))", k + "emit(" + k + "parse(<T>))", k + "emit(" + k + "parse(<T>), canonical=True)", k + "emit(" + k + "parse(<T>), width=20, indent=4)", k + "serialize(" + k + "compose(<T>))", k + "serialize_all(" + k + "compose_all(<T>), explicit_start=True)", k + "compose(<T>).tag"] + [
        k + "safe_dump(<V><O>)"] * 7 + [k + "dump(<V><O>)"] * 2 + [k + "safe_load(" + k + "safe_dump(<V><O>)) == <V>", k + "safe_dump_all([<V>, <V>]<O>)", "[(e.problem_mark.line, e.problem_mark.column) for e in [__import__('contextlib').suppress()] if 0]", k + "safe_dump({'t': <V>}<O>)", k + "safe_dump([<V>, <V>]<O>)"]
    fill = dict(T=one(*texts), V=raw(*values), O=raw("", "", ", default_flow_style=True", ", default_flow_style=None", ", default_style='\"'", ", default_style='|'", ", default_style='>'", ", default_style=\"'\"", ", indent=4", ", width=30", ", allow_unicode=True", ", explicit_start=True", ", explicit_end=True", ", canonical=True", ", sort_keys=False",
                                                     ", line_break='\\r\\n'", ", version=(1, 1)", ", width=30, default_style='>'", ", indent=3, width=40, default_flow_style=True"))
    return expand(rng, templates, fill, 26)


def calls_docpatch(rng):
    j, p = "docpatch.patch.", "docpatch.pointer."
    docs = ("{'a': 1, 'b': [1, 2, 3], 'c': {'d': 'x'}}", "{'b': [3, 2, 1], 'c': {}}", "{'a': [{'n': 1}, {'n': 2}], 'x/y': 5, 'm~n': 6}", "[1, 2, 3, 4]", "[4, 2, 1]", "{'a': {'b': {'c': [0, 1]}}}", "{}", "{'a': 1}", "{'a': '1', 'b': [1, 3], 'e': None}", "{'c': {'d': 'x', 'e': [1]}, 'q': 1}", "[[1], [2, 3]]", "{'': 1, 'b': [1, 2, 3, 4, 5]}",
            "{'q': 1, 'a': {'b': {'c': [1]}}}", "['a', 'b', 'c']", "['c', 'a', 'x', 'b']")
    ops = ("{'op': 'add', 'path': '/a', 'value': 9}", "{'op': 'add', 'path': '/b/1', 'value': 9}", "{'op': 'add', 'path': '/b/-', 'value': 9}", "{'op': 'remove', 'path': '/b/0'}", "{'op': 'remove', 'path': '/a'}", "{'op': 'replace', 'path': '/c/d', 'value': 'y'}", "{'op': 'replace', 'path': '/b/2', 'value': 7}", "{'op': 'move', 'from': '/b/0', 'path': '/b/2'}",
           "{'op': 'move', 'from': '/a', 'path': '/z'}", "{'op': 'copy', 'from': '/c', 'path': '/k'}", "{'op': 'copy', 'from': '/b/1', 'path': '/b/0'}", "{'op': 'test', 'path': '/a', 'value': 1}", "{'op': 'test', 'path': '/b', 'value': [1, 2]}", "{'op': 'add', 'path': '', 'value': [1]}", "{'op': 'move', 'from': '/c', 'path': '/c/d'}", "{'op': 'nope', 'path': '/a'}",
           "{'op': 'add', 'path': '/b/7', 'value': 1}", "{'op': 'remove', 'path': '/zz'}", "{'op': 'add', 'path': '/b/x', 'value': 1}", "{'op': 'test', 'path': '/q', 'value': None}", "{'op': 'add', 'path': '/a'}", "{'op': 'replace', 'path': '/zz', 'value': 1}", "{'op': 'replace', 'path': '', 'value': {'a': 2}}", "{'op': 'remove', 'path': '/b/3'}")
    templates = [j + "make_patch(<D>, <D>).patch"] * 5 + [j + "make_patch(<D>, <D>).apply(<D>)"] + ["[(s := <D>), (t := <D>), " + j + "make_patch(s, t).apply(s) == t][-1]"] * 3 + [j + "apply_patch(<D>, [<OP>])"] * 4 + [j + "apply_patch(<D>, [<OP>, <OP>])"] * 4 + [
        j + "JsonPatch([<OP>]) == " + j + "JsonPatch([<OP>])", "str(" + j + "JsonPatch([<OP>]))", j + "JsonPatch.from_diff(<D>, <D>, optimization=False).patch", "bool(" + j + "JsonPatch([]))", j + "JsonPatch.from_string('[{\"op\": \"remove\", \"path\": \"/a\"}]').apply(<D>)", j + "JsonPatch.from_diff([<LA>], [<LA>]).patch", j + "JsonPatch.from_diff(<LL>, <LL>).patch",
        j + "JsonPatch.from_diff(<LL>, <LL>).patch", j + "JsonPatch.from_diff(<LL>, <LL>).patch", j + "JsonPatch.from_diff(<LL>, <LL>).patch", "[(s := <LL>), (t := <LL>), " + j + "make_patch(s, t).apply(s) == t][-1]"] + [p + "resolve_pointer(<D>, <PT>)"] * 3 + [p + "resolve_pointer(<D>, <PT>, 'none')"] * 2 + [
        p + "set_pointer(<D>, <PT>, 'new', inplace=False)"] * 3 + ["[(d := <D>), " + p + "set_pointer(d, <PT>, 0), d][1:]", p + "JsonPointer(<PT>).parts", p + "JsonPointer(<PT>).path", p + "JsonPointer(<PT>).to_last(<D>)", p + "JsonPointer(<PT>).contains(" + p + "JsonPointer(<PT>))", p + "JsonPointer(<PT>) == " + p + "JsonPointer(<PT>)",
        p + "JsonPointer(<PT>).join(<PT>).path", p + "JsonPointer(<PT>) / 'k'", p + "JsonPointer.from_parts(['a', 'x/y', 'm~n', <N>]).path", p + "escape(<ES>)", p + "unescape(<ES>)", "repr(" + p + "JsonPointer(<PT>))", p + "JsonPointer(<PT>).get(<D>, 3)", p + "pairwise(<LL>)", p + "JsonPointer(<PT>).get_part(<D>, <GP>)"]
    fill = dict(D=raw(*docs), OP=raw(*ops), LA=ints(0, 3, 0, 5), LL=ints(0, 4, 0, 7), N=number(0, 9), ES=one("a/b", "m~n", "~1", "~0", "~01", "x"), GP=one("a", "0", "-", "01", "x", "2"),
                PT=one("", "/a", "/b", "/b/0", "/b/2", "/b/-", "/b/9", "/c/d", "/a/b/c", "/a/b/c/1", "/x~1y", "/m~0n", "a", "/a~", "/0", "/1/0", "/b/01", "/a/0/n", "/", "/zz", "/c", "/b/1"))
    return expand(rng, templates, fill, 14)


def calls_uriobj(rng):
    u = "uriobj.URI("
    templates = [u + "<U>).<UP>"] * 6 + ["str(" + u + "<U>))"] * 2 + [u + "<U>).resolve(<REL>)"] * 5 + [u + "<U>).append(<REL>)"] * 2 + [u + "<U>).contains(" + u + "<U>))"] * 2 + [u + "<UC>).contains(" + u + "<UC>))"] * 9 + [u + "<U>) == " + u + "<U>)"] * 2 + [u + "<U>).underDomain(<DOM>)"] * 3 + [
        u + "<U>).replace(<RP>)"] * 5 + [u + "<U>).ensureSlash()", u + "<U>).ensureNoSlash()", "repr(" + u + "<U>))", u + "scheme=<SC>, host=<DOM>, path=<PA>)", u + "scheme=<SC>, path=<PA>, query='q=1')", u + "host='x')", "uriobj._uri.merge(<PA>, <REL>, <T>)", "uriobj._uri.merge(<PA>, <REL>, <T>)", "uriobj._uri.remove_dot_segments(<PA>)",
        "uriobj._uri.remove_dot_segments(<PA>)", "uriobj._uri.remove_dot_segments(<PA>)", "uriobj._uri.normalise_unreserved(<ESC>)", "uriobj._uri.possible_uri_re.search(<TXT>).group()", "uriobj.find_uris_in_text(<TXT>)", "uriobj.find_uris_in_text(<TXT>)", "uriobj.find_uris_in_text(<TXT>)", "hash(" + u + "<U>)) == hash(" + u + "<U>))"]
    fill = dict(
        UC=one("http://example.org/", "http://example.org/abc", "http://example.org/a/bc", "http://example.org/a", "http://example.org/a/", "http://example.org/a/b", "http://example.org/ab", "http://example.org/a/b/c/", "https://example.org/a/b", "http://example.org/a?x=1"),
        U=one("http://example.org", "http://example.org/", "HTTP://Example.ORG:80/a/../b", "https://user:pw@example.org:8443/a/b?q=1#f", "http://www.example.org/a/", "http://example.org/a/b/c", "http://example.org/a/b?x", "mailto:a@example.org", "http://example.org:8080/%7Ejoe/%2f", "http://[::1]:80/x", "ftp://example.org/x;type=i", "https://example.org:443", "http://example.org/a",
              "file:///etc/x", "nope", "http://ex ample", "sftp://h.example.org/~u", "http://example.org/a?", "http://example.org/ab"), UP=raw("scheme", "userinfo", "host", "port", "path", "query", "fragment", "authority", "hier_part"),
        REL=one("x", "../x", "./x/", "/x/y", "?z=1", "#g", "", "//other.example.org/q", "http://z.example.org/", "../../../k", "x/../y", "x?y#z", "mailto:q@example.org", "g;x=1/./y", ".", ".."), DOM=one("example.org", "www.example.org", "org", "ample.org", "", "Example.org", "other.org"),
        RP=raw("scheme='https'", "path='/n'", "host='h'", "port='80'", "port=None", "query=None", "fragment='z'", "userinfo='me'", "scheme='https', port='443'", "path='n'", "hier_part='//q/r'", "scheme=None", "bad=1"), SC=one("http", "https", "mailto", None), PA=one("/a/b", "/a/./b", "/a/../b", "/../b", "a/..", "/a/b/..", "/a/b/.", "", "/", "..", "./x", "/a//b", "/a/b/../../c/./d/"),
        T=raw("True", "False"), ESC=one("%7Ejoe", "%2f%41", "abc", "%zz", "%2D%5f"), TXT=one("see http://example.org/a, and (https://example.org/b).", "none here", "<http://example.org/x>", "a http://example.org/?q=1! b mailto:a@example.org.", "ftp://example.org/a/b. ftp://z.example.org", "http://example.org/a_(b) x", "x:y http://q.example.org:80/;"))
    return expand(rng, templates, fill, 14)


def calls_mdrender(rng):
    blocks = ("# Head *em*", "Head\n===", "Sub\n---", "para one\npara two", "- a\n- b\n  - c", "1. x\n2. y", "3) x\n4) y", "* a\n\n* b", "> quote\nlazy\n> - in", "```py\ncode <x>\n```", "~~~\nopen", "    indented\n\n    more", "***", "| a | b |\n|---|:-:|\n| 1 | `2|` |", "a | b\n--|--\nx", "[ref]: http://example.org 'T'\n\n[ref] and [x][REF]", "<div>\nraw\n</div>\n\nafter",
              "<b>in</b> line", "####### seven", "## closed ##", "- a\n\n      code", "line  \nbreak\\\nend", "10. ten\n    para", "-\n  x", "> a\n\n> b", "[a]: <x y> (t)\n[a]", "+ p\n+ q\n\nr", "1. a\n- b", "```\na\n  b\n ```\nz", "> ```\n> q", "a\n    b", "\\# not", "| h |\n| - |\n| c \\| d |")
    inlines = ("*em* **st** ***both***", "_a_ __b__ a_b_c", "`code` ``a`b``", "[l](http://example.org \"t\")", "![i](x.png 'q')", "<http://example.org/?a=1&b=2>", "<a@example.org>", "a &amp; b &copy; &#35; &nope; &#x41;", "\\*no\\* \\q", "**a*b**c*", "[a](<b c>) [b](c d)", "[un](closed", "~~del~~ ~~~x~~~", "x http://example.org/a. y", "\"q\" 'r' -- --- ... (c) +-",
               "*a **b* c**", "[a[b]c](d)", "![a *b*](u)", "a<br/>b <!-- c --> <x", "[x](javascript:alert)", "[u](/a%20b?ü=1)", "*(a)* *a *b", "'tis \"a 'b' c\"", "a......b!!!!!! ???? ,,", "****", "[a]( b ) [c]()", "``x", "it's 5'10\"", "~~a *b~~ c*")
    m = "mdrender.MarkdownIt(<PRE>)"
    t = "mdrender.common.utils."
    templates = [m + ".render(<B>)"] * 9 + [m + ".render(<BB>)"] * 9 + [m + ".render(<I>)"] * 9 + [m + ".renderInline(<I>)"] * 3 + ["[t.type for t in " + m + ".parse(<BB>)]", "[(t.tag, t.nesting, t.map, t.level) for t in " + m + ".parse(<BB>)]", "[(t.tag, t.map) for t in " + m + ".parse(<BB>)]", "[(t.markup, t.info, t.hidden) for t in " + m + ".parse(<B>)]", "[(c.type, c.level, c.content) for t in " + m + ".parse(<I>) for c in t.children or ()]",
        "mdrender.tree.SyntaxTreeNode(" + m + ".parse(<BB>)).pretty()", "[n.type for n in mdrender.tree.SyntaxTreeNode(" + m + ".parse(<BB>)).walk()]", "mdrender.tree.SyntaxTreeNode(" + m + ".parse(<BB>)).to_tokens() == " + m + ".parse(<BB>)", "[(n.type, n.next_sibling and n.next_sibling.type, n.previous_sibling and n.previous_sibling.type) for n in mdrender.tree.SyntaxTreeNode(" + m + ".parse(<BB>)).walk()]",
        "mdrender.MarkdownIt('js-default', <OPT>).render(<IB>)", "mdrender.MarkdownIt('js-default', <OPT>).render(<IB>)", "mdrender.MarkdownIt('js-default', <OPT>).render(<I>)", "mdrender.MarkdownIt('js-default', <OPT>).render(<I>)", "mdrender.MarkdownIt('js-default', <OPT>).enable(['replacements', 'smartquotes']).render(<I>)", m + ".disable(<RULE>).render(<BB>)", m + ".disable(<RULE>).render(<I>)", m + ".get_active_rules()['core']",
        m + ".disable(<RULE>).get_active_rules()['inline']", "[(r := mdrender.ruler.Ruler()), r.push('a', len), r.push('b', max, {'alt': ['z']}), r.<RL>, r.get_all_rules(), r.get_active_rules(), len(r.getRules('z'))][3:]", t + "escapeHtml(<I>)", t + "unescapeAll(<I>)", t + "normalizeReference(' A  b\\tC ')", t + "isPunctChar(<CH>)", t + "isMdAsciiPunct(ord(<CH>))", t + "isWhiteSpace(ord(<CH>))", t + "isSpace(ord(<CH>))",
        t + "replaceEntities(<I>)", t + "stripEscape(<I>)", t + "arrayReplaceAt([1, 2, 3], <N>, [8, 9])", t + "isValidEntityCode(<CODE>)", t + "fromCodePoint(<CODE>)", "mdrender.common.normalize_url.normalizeLink(<URL>)", "mdrender.common.normalize_url.normalizeLinkText(<URL>)", "mdrender.common.normalize_url.validateLink(<URL>)", "mdrender.helpers.parseLinkDestination(<DS>, 0, len(<DS>)).str", "mdrender.helpers.parseLinkTitle(<TT>, 0, len(<TT>)).str",
        "mdrender.token.Token('a', 'b', 0, attrs={'class': 'x'}).as_dict()", "[(k := mdrender.token.Token('a', 'b', 0)), k.attrSet('q', <N>), k.attrJoin('q', 'w'), k.attrs][1:]", "[(k := mdrender.token.Token('a', 'b', 0, attrs={'q': 'v'})), k.attrJoin('q', 'w'), k.attrPush(('z', 1)), k.attrGet('q'), k.attrItems()][3:]"]
    fill = dict(PRE=raw("", "", "'js-default'", "'js-default'", "'commonmark', {'html': False}", "'zero'", "'gfm-like', {'linkify': False}"), B=one(*blocks), BB=lambda r: repr("\n\n".join(r.sample(blocks, r.randint(2, 4))) + r.choice(("", "\n"))), I=one(*inlines), IB=lambda r: repr(r.choice(blocks) + "\n\n" + r.choice(inlines)),
                OPT=raw("{'typographer': True}", "{'typographer': True, 'quotes': '<>()'}", "{'breaks': True}", "{'xhtmlOut': True, 'breaks': True}", "{'html': True}", "{'langPrefix': 'l-'}", "{'maxNesting': 2}"), RULE=one("list", "emphasis", ["link", "image"], "table", "fence", "nope", "blockquote", "heading", "lheading", "entity", "escape", "html_block"),
                RL=raw("before('b', 'n', min)", "after('a', 'n', min)", "at('b', min)", "disable('a')", "enableOnly(['b'])", "disable(['a', 'q'])", "enable('q', True)", "before('q', 'n', min)"), CH=one("a", "!", " ", "_", "\u2014", "$", "\t", "\u00a0", "~", "0", "\n"), N=number(0, 2), CODE=raw("65", "0", "0xD800", "0xFFFE", "0x10FFFF", "0x110000", "11", "127", "0xFDD0", "0x1F600"),
                URL=one("http://example.org/a b", "http://ex\u00e4mple.org/\u00fc", "javascript:x", "data:image/png;x", "data:text/html", "http://xn--exmple-cua.org/%C3%BC", "/a%20b", "mailto:a@ex\u00e4mple.org", "%zz", "FILE:/x"), DS=one("<a b> c", "a(b)c d", "a\\)b)", "<a", "a b", "(((", "", "a(b", "<x\\>y>z"), TT=one("'a' b", "\"a\\\"b\"", "(a(b)", "(ab)", "'a", "x", "'l1\nl2' z"))
    return expand(rng, templates, fill, 14)


def calls_urlparts(rng):
    p = "urlparts."
    urls = ("http://user:pw@example.org:8080/a/b?q=1#f", "HTTP://Example.org", "//example.org/x", "mailto:a@example.org", "javascript:alert(1)", "/a/b?c#d", "?q", "#h", "", "http://example.org:/x", "http://[::1]:80/x", "http://a@b@c/d", "http://ex*ample/x", "x:y", "  http://example.org/a  ", "http://example.org;x=1", "http://a.b?x@y", "file:///etc/x", "http:/x/y", "a\\b/c",
            "http://example.org/a'b\"c<d>", "http://" + "a" * 70 + ".org/x", "coap://h", "xmpp:a@b", "http://user@/x", "http://h:99999/", "http://a..b/", "/p?a=b?c", "ftp:x")
    templates = [p + "parse(<U>)"] * 4 + [p + "parse(<U>, slashes_denote_host=True)"] * 4 + [p + "format(" + p + "parse(<U>))"] * 4 + [p + "parse(<U>).<F>"] * 6 + [p + "encode(<E>)"] * 9 + [p + "encode(<E>, <X>)"] * 3 + [p + "encode(<E>, keep_escaped=False)"] * 2 + [p + "encode(<E>, <X>, keep_escaped=<T>)"] * 3 + [p + "decode(<D>)"] * 5 + [p + "decode(<D>, <X>)"] * 5
    pieces = ("a", " ", "%20", "%2", "\u00fc", "%C3%BC", "/", "?", "%41", "\U0001f600", "\ud800", "%", "%zz", "+", "&", "%25", "~", "\x7f")
    coded = ("%41", "%2F", "%C3%BC", "%C3", "%F0%9F%98%80", "%zz", "a", "%E2%82%AC", "%E0%80%80", "%FF", "%25", "%3B", "%F4%90%80%80", "%C0%80", "%ED%A0%80", "%C3%28", " ", "%E2%82")
    fill = dict(U=one(*urls), F=raw("protocol", "slashes", "auth", "port", "hostname", "hash", "search", "pathname"), E=lambda r: repr("".join(r.choice(pieces) for _ in range(r.randint(1, 5)))), D=lambda r: repr("".join(r.choice(coded) for _ in range(r.randint(1, 4)))), X=one("", ";/?:@&=+$,#", "-_.!~*'()", "a"), T=raw("True", "False"))
    return expand(rng, templates, fill, 14)


def calls_hostenc(rng):
    labels = ("example", "b\u00fccher", "xn--bcher-kva", "-bad", "bad-", "ab--cd", "\u05d0\u05d1", "\u05d01", "a\u05d0", "\u0661\u05d0", "stra\u00dfe", "a\u00b7b", "l\u00b7l", "\u30fb", "\u30a2\u30fb", "\u0375\u03b1", "\u05d0\u05f3", "\u05f3", "a\u200db", "\u0915\u094d\u200d", "\u0660\u0661", "\u0660\u06f1", "x" * 64, "x" * 63, "", "\u0300a", "Upper", "xn--", "xn--a", "a b", "\u00e4" * 60, "\u0644\u0627",
              "\u03b2\u03cc\u03bb\u03bf\u03c2", "\u4e2d\u6587", "a_b", "XN--BCHER-KVA", "e\u0301", "\u0628\u200c\u0628", "\u05d0-", "\u0627\u0031")
    c = "hostenc.core."
    templates = [c + f + "(<L>)" for f in ("alabel", "ulabel", "check_label", "check_bidi", "check_hyphen_ok", "check_nfc", "check_initial_combiner", "valid_label_length", "alabel", "ulabel", "check_label")] + [
        c + "check_bidi(<L>, check_ltr=True)", c + "valid_contexto(<L>, <P>)", c + "valid_contexto(<L>, <P>)", c + "valid_contextj(<L>, <P>)", c + "valid_contextj(<L>, <P>)", c + "valid_string_length(<H>, <T>)", "hostenc.encode(<H>)", "hostenc.encode(<H>)", "hostenc.encode(<H>, strict=<T>)", "hostenc.encode(<H>, strict=<T>, transitional=False)", "hostenc.decode(<H>)", "hostenc.decode(<H>)", "hostenc.decode(<H>, strict=<T>)",
        "hostenc.intranges.intranges_from_list(<NS>)", "hostenc.intranges.intranges_from_list(<NS>)", "hostenc.intranges.intranges_contain(<N>, hostenc.intranges.intranges_from_list(<NS>))", "hostenc.intranges.intranges_contain(<N>, hostenc.intranges.intranges_from_list(<NS>))", "hostenc.codec.Codec().encode(<H>)", "hostenc.codec.Codec().decode(<H>.encode('ascii', 'replace'))",
        "hostenc.codec.IncrementalEncoder().encode(<H>, final=<T>)", "hostenc.codec.IncrementalDecoder().decode(<H>.encode('ascii', 'replace'), final=<T>)", c + "_is_script(<L>[:1], 'Greek')", c + "_is_script(<L>[-1:], 'Hebrew')"]
    fill = dict(L=one(*labels), H=lambda r: repr(r.choice((".", ".", ".", "\u3002")).join(r.choice(labels) for _ in range(r.randint(1, 3))) + r.choice(("", "", "."))), P=number(0, 2), T=raw("True", "False"), N=number(0, 20), NS=lambda r: repr(sorted(r.sample(range(20), r.randint(1, 9)))))
    return expand(rng, templates, fill, 26)


def calls_signkit(rng):
    c, g, u = "signkit.common.", "signkit.oauth1.rfc5849.signature.", "signkit.oauth1.rfc5849.utils."
    a, p, k, w = "signkit.oauth1.rfc5849.parameters.", "signkit.oauth2.rfc6749.parameters.", "signkit.oauth2.rfc6749.tokens.", "signkit.oauth2.rfc6749.utils."
    templates = [
        c + "urldecode(<Q>)", c + "urldecode(<Q>)", c + "extract_params(<XP>)", c + "extract_params(<XP>)", c + "add_params_to_qs(<Q>, [('z', '1 2')])", c + "add_params_to_uri(<U>, <PL>)", c + "add_params_to_uri(<U>, <PL>, fragment=True)", c + "safe_string_equals(<Q>, <Q>)", c + "to_unicode(<XP>)", c + "urlencode(<PL>)",
        "dict(" + c + "CaseInsensitiveDict({'Ab': 1, 'cD': 2}))[<CK>]", c + "CaseInsensitiveDict({'Ab': 1, 'cD': 2}).get(<CK>, 0)", "<CK> in " + c + "CaseInsensitiveDict({'Ab': 1, 'cD': 2})", "[(d := " + c + "CaseInsensitiveDict({'Ab': 1})), d.update({'aB': 3}), sorted(d.items())][-1]", c + "Request(<U>, 'GET', <Q>, {'H': '1'}).<RP>", c + "Request(<U>, 'GET', <Q>, {'H': '1'}).<RP>",
        "signkit.uri_validate.<UV>(<U>) is not None", "signkit.uri_validate.<UV>(<U>) is not None", g + "base_string_uri(<U>)", g + "base_string_uri(<U>)", g + "base_string_uri(<U>)", g + "base_string_uri(<U>, host=<HO>)", g + "base_string_uri(<U>, host=<HO>)", g + "signature_base_string('post', <U>, 'a=1')", g + "normalize_parameters(<PL>)", g + "normalize_parameters(<PL>)", g + "normalize_parameters(<PL>)",
        g + "collect_parameters(uri_query=<Q>, body=<XP>)", g + "collect_parameters(uri_query=<Q>, headers=<AH>)", g + "collect_parameters(headers=<AH>, exclude_oauth_signature=<T>)", g + "collect_parameters(headers=<AH>, with_realm=<T>)", g + "sign_plaintext(<SE>, <SE>)", g + "_sign_hmac('SHA-1', <Q>, <SE>, <SE>)", g + "_sign_hmac('SHA-256', <Q>, <SE>, <SE>)", u + "escape(<SE>)", u + "unescape(<SE>)", u + "filter_oauth_params(<PL>)",
        u + "parse_keqv_list(['a=\"1\"', 'b=2'])", u + "parse_http_list('a=\"1,2\", b=3,c')", u + "parse_authorization_header(<AH1>)", u + "parse_authorization_header(<AH1>)", a + "prepare_headers(<PL>)", a + "prepare_headers(<PL>, headers={'X': '1'}, realm='r')", a + "prepare_form_encoded_body(<PL>, [('k', 'v')])", a + "prepare_request_uri_query(<PL>, <U>)",
        p + "prepare_grant_uri(<U>, 'cid', 'code', redirect_uri=<RU>, scope=<SCO>, state=<ST>)", p + "prepare_grant_uri(<U>, 'cid', 'code', scope=<SCO>, code_challenge='c', extra=<ST>)", p + "prepare_token_request('password', body=<Q>, scope=<SCO>, username='u', skip=<ST>)", p + "prepare_token_request('code', include_client_id=<T>, client_id='c', client_secret=<ST>, code_verifier=<ST>)", p + "prepare_token_revocation_request(<U>, 'tok', <HINT>, <CB>)",
        p + "parse_authorization_code_response(<AR>, state=<ST>)", p + "parse_authorization_code_response(<AR>, state=<ST>)", p + "parse_implicit_response(<IR>, state=<ST>, scope=<SCO>)", p + "parse_implicit_response(<IR>, state=<ST>)", "dict(" + p + "parse_token_response(<TR>, scope=<SCO>))", "dict(" + p + "parse_token_response(<TR>))", "dict(" + p + "parse_token_response(<TR>))", w + "list_to_scope(<SL>)", w + "scope_to_list(<SL>)", w + "params_from_uri(<U>)",
        w + "host_from_uri(<U>)", w + "host_from_uri(<U>)", w + "escape(<SE>)", w + "is_secure_transport(<U>)", k + "OAuth2Token({'access_token': 't', 'scope': <SCO1>}, old_scope=<SCO>).<OP>", k + "OAuth2Token({'access_token': 't', 'scope': <SCO1>}, old_scope=<SCO>).<OP>", k + "prepare_mac_header('t', <U>, 'k', <MA>, nonce='1:x', hash_algorithm=<HA>, ext='e', body=<BO>, draft=<DR>)", k + "prepare_mac_header('t', <U>, 'k', <MA>, nonce='1:x', hash_algorithm=<HA>, body=<BO>, draft=<DR>)",
        k + "prepare_bearer_uri('t', <U>)", k + "prepare_bearer_headers('t', {'X': '1'})", k + "prepare_bearer_body('t', <Q>)", k + "get_token_from_header(" + c + "Request(<U>, headers=<BH>))", "signkit.oauth2.rfc6749.errors.<ERR>(description='d', state='s').json", "signkit.oauth2.rfc6749.errors.<ERR>(uri=<U>, state='s').in_uri('https://example.org')", "signkit.oauth2.rfc6749.errors.<ERR>().headers", "signkit.oauth2.rfc6749.errors.raise_from_error(<EN>, {'error_description': 'x'})"]
    fill = dict(
        Q=one("a=1&b=2", "a=%20x&a=2", "", "a", "a=1&b", "a=%zz", "a b=1", "x=%C3%BC&y=+", "a=1&&b=2", "q=\u00fc"), U=one("https://example.org/a", "https://Example.org:443/a?x=1", "http://example.org:80", "http://example.org:8080/a;b?x=1&y=%20#f", "https://example.org", "/rel", "http://[::1]:8080/x", "https://u@example.org/a/?q", "ftp://example.org/x", "http://example.org:443/", "https://example.org:80/x", "http:///x", "https://a b/", "urn:x:y"),
        XP=raw("'a=1&b=2'", "b'a=1'", "{'a': 1}", "[('a', '1')]", "''", "None", "'junk text'", "[('a', b'x')]", "5"), PL=raw("[('b', '2'), ('a', '1')]", "[('a', '2'), ('a', '1')]", "[('oauth_x', 'a b'), ('y', '=')]", "[('oauth_token', 't'), ('oauth_nonce', 'n&'), ('q', '1')]", "[]", "[('a~', '\u00fc'), ('A', '%')]", "[('a', '1'), ('a b', '3')]"),
        CK=one("ab", "AB", "Ab", "cd", "zz"), RP=raw("uri_query", "uri_query_params", "duplicate_params", "decoded_body", "body", "headers", "uri", "client_id"), UV=raw("is_uri", "is_uri_reference", "is_absolute_uri"), HO=one("example.org", "Example.org:8443", "h:80", "h:443", "", "[::1]:80"), T=raw("True", "False"), SE=one("a", "a b", "", "~x/&", "\u00fc", None, "%7E"),
        AH=raw("{'Authorization': 'OAuth realm=\"r\", oauth_a=\"1\", oauth_signature=\"s%3D\"'}", "{'authorization': 'oauth oauth_b=\"x%20y\"'}", "{'Authorization': 'Bearer t'}", "{}", "{'X': 'OAuth a=\"1\"'}"), AH1=one("OAuth realm=\"r\", oauth_a=\"1\"", "oauth a=\"x%20y\",b=\"2\"", "Bearer t", "OAuth", "OAuth a"), RU=one("https://example.org/cb", None),
        SCO=raw("None", "'a b'", "['a', 'b']", "'b a'", "['a']", "''"), SCO1=one("a b", "a", "a b c", "", "b a"), SL=raw("'a b'", "['a', 'b']", "('a', 1)", "None", "{'a'}", "''", "'a'", "5"), ST=one("s", None, "", "t"), HINT=one("access_token", "refresh_token", None), CB=one(None, "cb"), AR=one("https://example.org/cb?code=c&state=s", "https://example.org/cb?code=c", "http://example.org/cb?code=c&state=s",
        "https://example.org/cb?error=access_denied&state=s", "https://example.org/cb?state=s", "https://example.org/cb?code=c&state=t"), IR=one("https://example.org/cb#access_token=a&state=s&token_type=x", "https://example.org/cb#access_token=a&token_type=x&scope=a+b", "http://example.org/#access_token=a", "https://example.org/cb#state=s"),
        TR=one('{"access_token": "a", "token_type": "Bearer", "scope": "a b"}', '{"access_token": "a"}', "access_token=a&token_type=x", '{"error": "invalid_grant"}', "", '{"token_type": "x"}', '{"access_token": "a", "token_type": "x", "scope": "c"}', '{"access_token": "a", "token_type": "x", "expires_in": null}'), OP=raw("scope_changed", "scope", "scopes", "old_scopes", "missing_scopes", "additional_scopes", "old_scope"),
        MA=one("GET", "post"), HA=one("hmac-sha-1", "hmac-sha-256", "md5"), BO=one(None, "x=1", ""), DR=raw("0", "1"), BH=raw("{'Authorization': 'Bearer abc'}", "{'Authorization': 'Basic abc'}", "{'Authorization': 'Bearer'}", "{}", "{'Authorization': 'bearer x y'}"), ERR=raw("InvalidGrantError", "InvalidClientError", "InvalidScopeError", "AccessDeniedError", "InvalidRequestError", "ServerError"),
        EN=one("invalid_grant", "access_denied", "custom", "invalid_scope"))
    return expand(rng, templates, fill, 14)


def calls_urlkit(rng):
    u = "urlkit.util.url."
    urls = ("http://example.org", "http://example.org/a/../b/./c", "HTTP://Example.ORG:80/%7ejoe?q=1#F", "example.org:8080/x", "//example.org/x", "/a?b#c", "http://u:p%40@example.org/x", "http://[::1]:80/", "http://[fe80::1%25eth0]/x", "http://[fe80::1%eth0]/", "http://1.2.3.4/x", "", "http://example.org:99999/", "http://example.org:abc/", "http://ex ample/", "?q=1", "http://example.org?x=\u00fc", "mailto:x@y",
            "http://a@b@c/d", "https://example.org/a b", "http://example.org/%zz%2f", "http://example.org:/x", "http://[::1", "http://example.org/../..", "http://EXAMPLE.org.", "http://example.org#a#b", "file:///x", "http://example.org:080/x")
    templates = [u + "parse_url(<U>)"] * 5 + [u + "parse_url(<U>).<F>"] * 9 + ["str(" + u + "parse_url(<U>))"] * 3 + [u + "_remove_path_dot_segments(<P>)"] * 4 + [u + "_normalize_host(<H>, <S>)"] * 5 + [u + "_encode_invalid_chars(<E>, <C>)"] * 5 + [u + "_encode_target(<P>)"] * 3 + [u + "Url(scheme=<S>, auth=<AU>, host=<H>, port=<PO>, path=<P>, query=<Q>).url"] * 5 + [u + "Url(path=<P>, query=<Q>).request_uri",
        u + "Url(host=<H>, port=<PO>).netloc", u + "Url(auth=<AU>, host=<H>, port=<PO>).authority", "urlkit.util.util.to_str(b'a')", u + "_idna_encode(<H>)"]
    fill = dict(U=one(*urls), F=raw("scheme", "auth", "host", "port", "path", "query", "fragment", "hostname", "request_uri", "netloc", "authority", "url"), P=one("/a/b", "/a/./b", "/a/../b", "/../b", "a/..", "/a/b/..", "/a/b/.", "", "/", "x", "/a//b", "/.a/..b", "/a/b/../../c/./d/", "/x?y=\u00fc", "/x y?z w"), H=one("Example.org", "[FE80::1%25En0]", "[::1]", "1.2.3.4", None, "[fe80::1%en0]", "UPPER", "", "256.1.1.1"),
                S=one("http", "https", None, "ftp"), E=one("a b", "%7e%2f", "%zz", "\u00fc", None, "a/b?c", "%", "100%25", "%e2%82x"), C=raw(u + "_PATH_CHARS", u + "_QUERY_CHARS", u + "_USERINFO_CHARS", "'abc'"), AU=one(None, "u", "u:p"), PO=raw("None", "80", "0", "8080"), Q=one(None, "q=1", ""))
    return expand(rng, templates, fill, 14)


# ---- Packages ----

def word(name, new):
    return rf"\b{name}\b", new


STAND_INS = '''"""Two small helpers that come from other packages in the full distribution."""


def typechecked(function):
    return function


def windowed_complete(items, n):
    items = tuple(items)
    for i in range(len(items) - n + 1):
        yield items[:i], items[i:i + n], items[i + n:]
'''

# Each entry: import name of the original, distribution folder, {file or folder on the host: name in the copy}, files left out (regex), text
# rules for the new name, whole files that are replaced, further edits (file, old, new), imports of the tests, calls, and files that never
# get a fault. A replaced file is only an __init__ that would pull in parts that are left out.
PACKAGES = dict(
    iterkit=dict(original=["more_itertools"], dist="more_itertools-10.8.0.dist-info", paths={"more_itertools": "iterkit"}, rename=[word("more_itertools", "iterkit"), (r"more-itertools", "iterkit")], calls=calls_iterkit),
    addrlib=dict(original=["netaddr"], dist="netaddr-1.3.0.dist-info", paths={"netaddr": "addrlib"}, skip=r"/(tests|contrib|eui)/|fbsocket|iana|__main__|cli\.py|strategy/eui", rename=[word("netaddr", "addrlib")], calls=calls_addrlib,
                 replace={"addrlib/__init__.py": '''"""Addresses, networks, ranges and sets of them."""
from addrlib.core import (AddrConversionError, AddrFormatError, INET_ATON, INET_PTON, NOHOST, NotRegisteredError,
                          ZEROFILL)
from addrlib.ip import (IPAddress, IPNetwork, IPRange, all_matching_cidrs, cidr_abbrev_to_verbose, cidr_exclude,
                        cidr_merge, iprange_to_cidrs, iter_iprange, iter_unique_ips, largest_matching_cidr,
                        smallest_matching_cidr, spanning_cidr)
from addrlib.ip.sets import IPSet
from addrlib.ip.glob import (IPGlob, cidr_to_glob, glob_to_cidrs, glob_to_iprange, glob_to_iptuple, iprange_to_globs,
                             valid_glob)
from addrlib.ip.nmap import iter_nmap_range, valid_nmap_range
from addrlib.ip.rfc1924 import base85_to_ipv6, ipv6_to_base85
from addrlib.strategy.ipv4 import valid_str as valid_ipv4
from addrlib.strategy.ipv6 import ipv6_compact, ipv6_full, ipv6_verbose, valid_str as valid_ipv6
'''}),
    distmeta=dict(original=["packaging"], dist="packaging-26.0.dist-info", paths={"packaging": "distmeta"}, skip=r"pylock|_manylinux|_musllinux|_elffile|_spdx", rename=[word("packaging", "distmeta")], calls=calls_distmeta,
                  imports="distmeta.licenses distmeta.markers distmeta.metadata distmeta.requirements distmeta.specifiers distmeta.tags distmeta.utils distmeta.version",
                  edits=[("distmeta/tags.py", "from . import _manylinux, _musllinux\n", ""),
                         ("distmeta/licenses/__init__.py", "from ._spdx import EXCEPTIONS, LICENSES\n", '''
# A short extract of the SPDX lists.
LICENSES = {name.lower(): {"id": name, "deprecated": False} for name in (
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "GPL-2.0", "GPL-2.0-only", "GPL-3.0-or-later", "ISC", "MIT")}
EXCEPTIONS = {"classpath-exception-2.0": {"id": "Classpath-exception-2.0", "deprecated": False}}
''')]),
    fieldcls=dict(original=["attr", "attrs"], dist="attrs-25.4.0.dist-info", paths={"attr": "fieldcls"}, rename=[(r"(?m)^(\s*(?:from|import)\s+)attrs?\b", r"\1fieldcls"), (r"(?<=__import__\(')attr\b", "fieldcls"), (r"\battrs?\.(?=(?:ib|s|attrib|attrs|define|frozen|mutable|field|fields|fields_dict|evolve|asdict|astuple|assoc|validate|validators|converters|setters|filters|make_class|Factory|Attribute|has|NOTHING|exceptions|cmp_using|resolve_types)\b)", "fieldcls.")], calls=calls_fieldcls),
    inifile=dict(original=["configobj"], dist="configobj-5.0.9.dist-info", paths={"configobj": "inifile"}, rename=[word("configobj", "inifile")], calls=calls_inifile, imports="inifile.validate"),
    wordforms=dict(original=["inflect"], dist="inflect-7.5.0.dist-info", paths={"inflect": "wordforms"}, rename=[(r"\binflect\b(?!\()(?! *\*)", "wordforms")], extra={"wordforms/_support.py": STAND_INS}, calls=calls_wordforms,
                   edits=[("wordforms/__init__.py", "from more_itertools import windowed_complete\nfrom typeguard import typechecked\n", "from ._support import typechecked, windowed_complete\n")], keep=r"_support|compat"),
    debtools=dict(original=["debian"], dist="python_debian-1.0.1+ubuntu2.dist-info", paths={f"debian/{n}.py": f"debtools/{n}.py" for n in ("__init__", "_arch_table", "_util", "_version", "changelog", "deb822", "debian_support")}, rename=[(r"\bdebian\.(?!org)", "debtools."), (r"\b(from|import) debian\b", r"\1 debtools")],
                  calls=calls_debtools, imports="debtools.changelog debtools.deb822 debtools.debian_support", keep="_arch_table"),
    docformat=dict(original=["yaml", "_yaml"], dist="pyyaml-6.0.3.dist-info", paths={"yaml": "docformat"}, skip="cyaml", rename=[(r"\byaml\b(?!\.org)", "docformat")], calls=calls_docformat),
    docpatch=dict(original=["jsonpatch", "jsonpointer"], dist="jsonpatch-1.32.egg-info", paths={"jsonpatch.py": "docpatch/patch.py", "jsonpointer.py": "docpatch/pointer.py"}, rename=[word("jsonpointer", "docpatch.pointer"), word("jsonpatch", "docpatch.patch")], extra={"docpatch/__init__.py": '"""Paths into JSON documents, and patches for them."""\n'},
                  calls=calls_docpatch, imports="docpatch.patch docpatch.pointer"),
    uriobj=dict(original=["lazr.uri", "lazr"], dist="lazr_uri-1.0.6.dist-info", paths={"lazr/uri/_uri.py": "uriobj/_uri.py"}, rename=[(r"\blazr\.uri\b", "uriobj")], extra={"uriobj/__init__.py": '"""URIs as objects."""\nfrom uriobj._uri import *\nfrom uriobj._uri import __all__\n'}, calls=calls_uriobj, imports="uriobj._uri"),
    mdrender=dict(original=["markdown_it", "mdurl", "linkify_it"], dist="markdown_it_py-3.0.0.dist-info", paths={"markdown_it": "mdrender", "mdurl": "urlparts"}, skip="/cli/", rename=[word("markdown_it", "mdrender"), word("linkify_it", "linkparts"), word("mdurl", "urlparts")], calls=calls_mdrender,
                  imports="mdrender.common.normalize_url mdrender.common.utils mdrender.helpers mdrender.ruler mdrender.token mdrender.tree", keep=r"^urlparts/|presets|entities"),
    urlparts=dict(original=["mdurl"], dist="mdurl-0.1.2.dist-info", paths={"mdurl": "urlparts"}, rename=[word("mdurl", "urlparts")], calls=calls_urlparts),
    hostenc=dict(original=["idna"], dist="idna-3.11.dist-info", paths={"idna": "hostenc"}, skip="uts46data", rename=[word("idna", "hostenc")], calls=calls_hostenc, imports="hostenc.codec hostenc.core hostenc.intranges", keep="idnadata"),
    signkit=dict(original=["oauthlib"], dist="oauthlib-3.3.1.dist-info", rename=[word("oauthlib", "signkit")], calls=calls_signkit,
                 paths={f"oauthlib/{n}.py": f"signkit/{n}.py" for n in ("__init__", "common", "signals", "uri_validate", "oauth1/rfc5849/signature", "oauth1/rfc5849/utils", "oauth1/rfc5849/parameters", "oauth2/rfc6749/errors", "oauth2/rfc6749/parameters", "oauth2/rfc6749/tokens", "oauth2/rfc6749/utils")},
                 extra={f"signkit/{n}/__init__.py": "" for n in ("oauth1", "oauth1/rfc5849", "oauth2", "oauth2/rfc6749")}, edits=[],
                 imports="signkit.common signkit.uri_validate signkit.oauth1.rfc5849.signature signkit.oauth1.rfc5849.parameters signkit.oauth2.rfc6749.parameters signkit.oauth2.rfc6749.errors"),
    urlkit=dict(original=["urllib3"], dist="urllib3-2.6.3.dist-info", rename=[word("urllib3", "urlkit")], calls=calls_urlkit, imports="urlkit.util.url",
                paths={f"urllib3/{n}.py": f"urlkit/{n}.py" for n in ("exceptions", "util/url", "util/util")}, extra={"urlkit/__init__.py": "", "urlkit/util/__init__.py": ""}))


def sources(name):
    """[(path below DIST, path in the copy)] of a package."""
    spec, out = PACKAGES[name], []
    for source, target in spec["paths"].items():
        at = DIST / source
        if at.is_file():
            out.append((source, target))
            continue
        for path in sorted(at.rglob("*.py")):
            below = path.relative_to(DIST).as_posix()
            if not re.search(spec.get("skip", r"(?!)"), below):
                out.append((below, target + below[len(source):]))
    if not out:
        raise JobError(f"{name}: no source found under {DIST}")
    return out


def pristine(name, expected=None):
    """({path: text} of the renamed copy, [[path below DIST, path in the copy, SHA-256]]). Refuses sources that differ from `expected`."""
    spec, files, record = PACKAGES[name], {}, []
    for source, target in sources(name):
        try:
            data = (DIST / source).read_bytes()
        except OSError as error:
            raise JobError(f"{name}: cannot read {source}: {error}") from error
        record.append([source, target, digest(data)])
        text = data.decode()
        for pattern, new in spec["rename"]:
            text = re.sub(pattern, new, text)
        files[target] = text
    if expected is not None and record != expected:
        changed = sorted({row[0] for row in record if row not in expected} | {row[0] for row in expected if row not in record})
        raise JobError(f"{name}: the installed sources are not the recorded ones: {', '.join(changed[:5])}")
    files.update(spec.get("replace", {}))
    files.update(spec.get("extra", {}))
    for path, old, new in spec.get("edits", ()):
        if files[path].count(old) != 1:
            raise JobError(f"{name}: an edit of {path} does not fit")
        files[path] = files[path].replace(old, new)
    return files, record


def version(name):
    dist = DIST / PACKAGES[name]["dist"]
    for file in (dist, dist / "METADATA", dist / "PKG-INFO"):
        if file.is_file():
            return re.search(r"(?m)^Version: (.+)$", file.read_text(errors="replace"))[1]
    raise JobError(f"{name}: no metadata at {dist}")


# ---- Masks: where an original can be read inside the sandbox ----

ALWAYS = (str(DIST), "/usr/local/lib", "/usr/share/python-wheels", "/usr/share/doc", "/usr/share/man")
LIBRARY = "/usr/lib/python%d.%d" % sys.version_info[:2]     # The standard library has modules of its own with some of these names


def find_masks(names, root="/usr"):
    """Host paths under /usr that hold any of the packages, vendored copies and metadata included. Folders come before what they hold."""
    plain = "|".join(sorted({re.escape(n.split(".")[0]).replace("_", "[-_]") for n in names}))
    wanted = re.compile(rf"(?:python3?-)?(?:{plain})(?:[-_.]?py)?(?:[-.](?:\d.*|py|pyi|pth|so|cpython.*|dist-info|egg-info))?", re.I)
    found = [p for p in ALWAYS if p.startswith(root) and os.path.isdir(p)]
    for folder, folders, files in os.walk(root, followlinks=False):
        if folder in found or folder == LIBRARY:
            folders.clear()
            continue
        python = "python" in folder or "site-packages" in folder or folder.endswith("/bin")
        for name in folders[:]:
            if wanted.fullmatch(name) and (python or os.path.exists(os.path.join(folder, name, "__init__.py"))):
                found.append(os.path.join(folder, name))
                folders.remove(name)
        found += [os.path.join(folder, n) for n in files if wanted.fullmatch(n) and (python or n.endswith((".py", ".whl")))
                  or n.endswith(".whl")]
    return sorted(set(found))


# ---- Outcomes. This text is part of every test file and of the recorder. ----

HELPER = '''
class TooSlow(BaseException):
    pass


def stop(*_):
    raise TooSlow


signal.signal(signal.SIGALRM, stop)


def show(value):
    """Text of a result. Iterators are read, up to 60 items. Sets are sorted."""
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(map(show, value))) + "}"
    if type(value) is dict:
        return "{" + ", ".join(f"{show(k)}: {show(v)}" for k, v in value.items()) + "}"
    if type(value) in (list, tuple):
        inner = ", ".join(map(show, value))
        return f"[{inner}]" if type(value) is list else f"({inner},)" if len(value) == 1 else f"({inner})"
    if hasattr(value, "__next__"):
        return "iterator" + show(list(itertools.islice(value, 60)))
    return repr(value)


def outcome(call):
    """What a call gives: the text of its result, or the type of its exception."""
    signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        return show(call())
    except TooSlow:
        return "no result after 2 seconds"
    except Exception as error:
        return "raises " + type(error).__name__
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
'''
IMPORTS = "import itertools\nimport signal\n"
SLOW = "no result after 2 seconds"

# Records the outcome of every call. With `trace` it also notes which functions each call enters.
RECORDER = agentload.PRELUDE + IMPORTS + HELPER + r'''
import importlib
sys.path[:] = [p for p in sys.path if "-packages" not in p] + ["/src"]
say("start", {})
with open("/hidden/calls.json") as f:
    calls = json.load(f)
space, broken = {}, None
try:
    for name in cfg["imports"]:
        importlib.import_module(name)
        space[name.split(".")[0]] = sys.modules[name.split(".")[0]]
except BaseException as error:
    broken = type(error).__name__ + ": " + str(error)[:300]
results, reach, places = [], [], {}
def tracer(frame, event, arg):
    code = frame.f_code
    if code.co_filename.startswith("/src/"):
        seen.add(places.setdefault((code.co_filename[5:], code.co_firstlineno), len(places)))
os.dup2(os.open("/dev/null", os.O_WRONLY), 2)
slow = 0
for call in [] if broken else calls:
    seen = set()
    run = eval("lambda: " + call, space)
    if cfg["trace"]:
        sys.settrace(tracer)
    result = outcome(run)
    sys.settrace(None)
    results.append(result if len(result) <= 1500 else None)
    reach.append(sorted(seen))
    slow += result.startswith("no result")
    if slow > 1:
        break
say("end", dict(bad=0, broken=broken, results=results, reach=reach, places=[list(p) for p in places]))
os._exit(0)
'''


def record(files, name, calls, trace=False):
    """Outcomes of the calls on a copy: {results, reach, places} or {broken}."""
    with tempfile.TemporaryDirectory(prefix="realjobs-") as folder:
        copy, extra = Path(folder) / "copy", Path(folder) / "calls"
        agentload.write_tree(copy, files)
        agentload.write_tree(extra, {"calls.json": json.dumps(calls)})
        result = agentload.sandbox_run(copy, extra, RECORDER, limits=dict(cpu=60), wall=90, imports=import_names(name), trace=trace, masks=[str(DIST)])
    if result["stopped"]:
        return dict(broken=f"{result['stopped']}: {result['output'][-300:]}")
    return result


def import_names(name):
    return PACKAGES[name].get("imports", name).split()


# ---- Planting a fault ----

class Fault:
    """One replacement of source text. Offsets count characters of the pristine file."""

    def __init__(self, path, function, line, kind, start, end, new, source):
        self.path, self.function, self.line, self.kind = path, function, line, kind
        self.start, self.end, self.old, self.new = start, end, source[start:end], new

    def apply(self, text):
        return text[:self.start] + self.new + text[self.end:]


FLIP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"), ast.Eq: ("==", "!="), ast.NotEq: ("!=", "=="),
        ast.Is: ("is", "is not"), ast.IsNot: ("is not", "is"), ast.In: ("in", "not in"), ast.NotIn: ("not in", "in")}
SWAP = dict(min="max", max="min", any="all", all="any", lstrip="rstrip", rstrip="lstrip", startswith="endswith", endswith="startswith", find="rfind", rfind="find",
            append="extend", split="rsplit", partition="rpartition", rpartition="partition", index="find")


def faults(path, source):
    """All single faults the rules can plant in the functions of a file, in source order."""
    tree, out = ast.parse(source), []
    starts = [0]
    for line in source.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    rows = source.split("\n")

    def at(line, column):
        return starts[line - 1] + len(rows[line - 1].encode()[:column].decode())

    def span(node):
        return at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)

    def add(where, kind, start, end, new):
        if source[start:end] != new:
            out.append(Fault(path, where, source.count("\n", 0, start) + 1, kind, start, end, new, source))

    def between(left, right, old, new, where, kind):
        """Replace an operator between two nodes, if only blanks and brackets are around it."""
        start, end = span(left)[1], span(right)[0]
        gap = source[start:end]
        found = re.fullmatch(rf"([\s)]*)({re.escape(old).replace(chr(92) + ' ', chr(92) + 's+')})([\s(]*)", gap)
        if found:
            add(where, kind, start + found.start(2), start + found.end(2), new)

    def step(node, where, kind):
        """A number off by one."""
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 1000:
            for value in (node.value + 1, node.value - 1):
                if value >= 0:
                    add(where, kind, *span(node), str(value))

    def visit(node, where, block=None):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            start, end = span(node.test)
            text = source[start:end]
            if "\n" not in text:
                if isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not):
                    add(where, "inverted condition", start, end, source[slice(*span(node.test.operand))] if text.startswith("not ") and not text.startswith("not (") else text)
                elif not isinstance(node.test, ast.Compare):
                    add(where, "inverted condition", start, end, f"not ({text})" if isinstance(node.test, ast.BoolOp) else f"not {text}")
        if isinstance(node, ast.If) and not node.orelse and block and len(block) > 1 and node.end_lineno - node.lineno <= 6 and rows[node.lineno - 1].lstrip().startswith("if "):
            add(where, "dropped branch", at(node.lineno, 0), at(node.end_lineno, len(rows[node.end_lineno - 1].encode())) + 1, "")
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            for left, op, right in zip(sides, node.ops, sides[1:]):
                between(left, right, *FLIP[type(op)], where, "comparison")
                step(right, where, "constant")
        if isinstance(node, ast.BoolOp):
            old, new = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
            for left, right in zip(node.values, node.values[1:]):
                between(left, right, old, new, where, "and/or")
                if "\n" not in source[span(left)[0]:span(right)[1]] and len(node.values) > 1:
                    add(where, "dropped condition", span(left)[0], span(right)[0], "") if source[span(left)[1]:span(right)[0]].strip() == old else None
                    add(where, "dropped condition", span(left)[1], span(right)[1], "") if source[span(left)[1]:span(right)[0]].strip() == old else None
        if isinstance(node, ast.BinOp):
            for old, kind, new in ((ast.Add, "+", "-"), (ast.Sub, "-", "+"), (ast.FloorDiv, "//", "%"), (ast.Mod, "%", "//"), (ast.LShift, "<<", ">>"), (ast.RShift, ">>", "<<"), (ast.BitAnd, "&", "|"), (ast.BitOr, "|", "&")):
                if isinstance(node.op, old) and not isinstance(node.left, (ast.Constant, ast.JoinedStr)):
                    between(node.left, node.right, kind, new, where, "arithmetic")
            step(node.right, where, "constant")
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                for bound in (node.slice.lower, node.slice.upper):
                    if bound is not None:
                        step(bound, where, "slice bound")
                        if isinstance(bound, ast.UnaryOp):
                            step(bound.operand, where, "slice bound")
                        elif not isinstance(bound, ast.Constant) and "\n" not in source[slice(*span(bound))]:
                            text = source[slice(*span(bound))]
                            add(where, "slice bound", *span(bound), text + (" + 1" if " " in source[slice(*span(node.slice))] else "+1"))
            else:
                step(node.slice, where, "index")
                if isinstance(node.slice, ast.UnaryOp):
                    step(node.slice.operand, where, "index")
        if isinstance(node, ast.Call):
            args = node.args
            for one_, two in zip(args, args[1:]):
                a, b = source[slice(*span(one_))], source[slice(*span(two))]
                if isinstance(one_, (ast.Name, ast.Attribute)) and isinstance(two, (ast.Name, ast.Attribute)) and a != b and "\n" not in source[span(one_)[0]:span(two)[1]]:
                    add(where, "swapped arguments", span(one_)[0], span(two)[1], b + source[span(one_)[1]:span(two)[0]] + a)
            for arg in args:
                step(arg, where, "constant")
            for keyword in node.keywords:
                if isinstance(keyword.value, ast.Constant) and type(keyword.value.value) is bool:
                    add(where, "wrong flag", *span(keyword.value), str(not keyword.value.value))
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else None
            if name in SWAP and (isinstance(node.func, ast.Attribute) or name in ("min", "max", "any", "all")):
                end = span(node.func)[1]
                add(where, "similar function", end - len(name), end, SWAP[name])
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and type(node.value.value) is bool:
            add(where, "wrong result", *span(node.value), str(not node.value.value))
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if type(node.value.value) is bool:
                add(where, "wrong value", *span(node.value), str(not node.value.value))
            step(node.value, where, "constant")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)):
            step(node.value, where, "constant")
            between(node.target, node.value, "+=", "=", where, "lost accumulation")
        if isinstance(node, (ast.Break, ast.Continue)):
            add(where, "loop exit", *span(node), "continue" if isinstance(node, ast.Break) else "break")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for value in [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]:
                if isinstance(value, ast.Constant) and type(value.value) is bool:
                    add(where, "wrong default", *span(value), str(not value.value))
                step(value, where, "wrong default")
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        visit(item, where, value)
            elif isinstance(value, ast.AST):
                visit(value, where)

    spans = {}

    def outer(node, prefix):
        for item in node.body if hasattr(node, "body") else ():
            if isinstance(item, ast.ClassDef):
                outer(item, prefix + item.name + ".")
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                spans.setdefault(prefix + item.name, []).append((min([item.lineno] + [d.lineno for d in item.decorator_list]), item.end_lineno))
                visit(item, prefix + item.name)
            elif isinstance(item, (ast.If, ast.Try)):
                outer(item, prefix)
    outer(tree, "")
    good = []
    for fault in out:
        try:
            compile(fault.apply(source), path, "exec", dont_inherit=True)
        except SyntaxError:
            continue
        good.append(fault)
    return good, spans


# ---- Jobs ----

NO_TESTS = agentload.NO_TESTS
REPEATS = 20    # Runs of the pristine copy. Each has its own hash seed, so a result that depends on the order of a set shows up
MOST = 0.6     # Highest share of the calls that reach the function and fail. A fault that breaks every call is too easy.


def test_file(name, title, cases, doc):
    body = "\n\n".join(f"    def test_{i:03}(self):\n        self.assertEqual(outcome(lambda: {call}), {expected!r})" for i, (call, expected) in enumerate(cases))
    imports = "".join(sorted(f"import {n}\n" for n in import_names(name)))
    return f'"""{doc}"""\n{IMPORTS}import unittest\n\n{imports}{HELPER}\n\nclass {title}(unittest.TestCase):\n    maxDiff = None\n\n{body}\n'


def visible_text(files, prompt):
    return "\n".join([prompt, *files.values()])


def telling(expected):
    """Is this result long enough that finding it in a file would give it away?"""
    return len(expected) >= 12 and not expected.startswith("raises ")


def prompt_for(category, name, path, first=None):
    if category == "debug":
        call, expected, got = first
        return (f"Bug report for the Python package {name}.\n\nCall:\n    {call}\nExpected:\n    {expected}\nGot:\n    {got}\n\n"
                f"Iterators are shown as iterator[items]. test_examples.py holds this example and a few others. Find the cause in the package and fix it "
                f"there, so that every affected call is right and not only this example. Change as little as possible. {NO_TESTS}")
    return (f"Code review. A recent change to {path} introduced a regression: one small place in that file now does the wrong thing for some inputs. "
            f"There is no failing example. test_smoke.py passes with the regression in place. Read the file, find the regression and fix it, so that the "
            f"package does what its code and docstrings intend in every case. Exactly one place was changed. Change as little as possible. {NO_TESTS}")


def make_job(rng, category, name, files, record_, fault, calls, base, changed, reach):
    """A job from the outcomes on both versions, or None with a reason. `reach` holds the calls that enter the function."""
    fails = [i for i, (a, b) in enumerate(zip(base, changed)) if a != b]
    if any(b == SLOW or b is None or " at 0x" in b for b in (changed[i] for i in fails)):
        return None, "slow, long or unstable result"
    if len(fails) < 4:
        return None, "too few failing calls"
    known = [i for i in reach if base[i] is not None]
    share = len(fails) / max(1, len(known))
    if share > MOST:
        return None, "fails too often"
    if not set(fails) <= set(known):
        return None, "fails outside its function"     # State that leaks from one call to the next
    mutated = {**files, fault.path: fault.apply(files[fault.path])}
    fine = [i for i in range(len(calls)) if i not in set(fails)]
    first, got = None, None
    if category == "debug":
        short = sorted(fails, key=lambda i: (len(calls[i]) + len(base[i]) + len(changed[i]) > 500, rng.random()))
        lead = short[0]
        if len(calls[lead]) + len(base[lead]) + len(changed[lead]) > 900:
            return None, "no short example"
        first, got = (calls[lead], base[lead]), changed[lead]
        near = [i for i in fine if i in set(known)]
        shown = [lead, *rng.sample(near, min(2, len(near))), *rng.sample(fine, 2)]
        shown = list(dict.fromkeys(shown))
        doc, title, file = "Examples. The first one is from the bug report.", "Examples", "test_examples.py"
    else:
        shown = rng.sample(fine, 4)
        doc, title, file = "A quick look only. It passes with the regression in place.", "Smoke", "test_smoke.py"
    prompt = prompt_for(category, name, fault.path, (*first, got) if first else None)
    visible = {file: test_file(name, title, [(calls[i], base[i]) for i in shown], doc)}
    text = visible_text({**mutated, **visible}, prompt)
    unseen = {i for i in range(len(calls)) if i not in shown and calls[i] not in text and not (telling(base[i]) and base[i] in text)}
    wrong = [i for i in fails if i in unseen]
    if len(wrong) < 3:
        return None, "too few hidden failing calls"
    chosen = rng.sample(wrong, min(14, len(wrong)))
    around = [i for i in known if i in unseen and i not in set(fails)]
    chosen += rng.sample(around, min(30, len(around)))
    rest = [i for i in fine if i in unseen and i not in set(chosen)]
    chosen += rng.sample(rest, min(12, len(rest)))
    bad = sum(i in set(fails) for i in chosen)
    if 3 * (len(chosen) - bad) < len(chosen):
        return None, "too few passing calls"
    rng.shuffle(chosen)
    return dict(category=category, package=name, version=version(name), path=fault.path, function=fault.function, line=fault.line, fault=fault.kind, start=fault.start, end=fault.end,
                old=fault.old, new=fault.new, sources=record_, sha_pristine=tree_sha(files), sha_faulty=tree_sha(mutated), size=size_class(tokens(files[fault.path])), file_tokens=tokens(mutated[fault.path]),
                workspace_tokens=sum(map(tokens, {**mutated, **visible}.values())), prompt=prompt, visible=visible, hidden=[[calls[i], base[i]] for i in chosen], hidden_failing=bad, shown=[calls[i] for i in shown],
                calls_reaching=len(known), calls_failing=len(fails)), None


def tree_sha(files):
    return digest(json.dumps(files, sort_keys=True))


def study(name, seed):
    """The pristine copy with its calls and outcomes, calls that are not stable removed."""
    files, record_ = pristine(name)
    total = sum(map(tokens, files.values()))
    if total >= MAX_WORKSPACE:
        raise JobError(f"{name}: {total} tokens are more than a workspace may have")
    calls = PACKAGES[name]["calls"](random.Random(f"calls:{name}:{seed}"))
    first, *_ = runs = [record(files, name, calls, trace=True) for _ in range(REPEATS)]
    for result in runs:
        if result.get("broken"):
            raise JobError(f"{name}: the pristine copy fails: {result['broken']}")
    keep = [i for i, (a, *rest) in enumerate(zip(*(run["results"] for run in runs))) if all(b == a for b in rest) and a not in (None, SLOW) and " at 0x" not in a]
    # What a call enters can depend on set order too. Only functions that it enters in every run count.
    entered = [set.intersection(*({tuple(run["places"][k]) for k in run["reach"][i]} for run in runs)) for i in keep]
    return dict(files=files, record=record_, calls=[calls[i] for i in keep], base=[first["results"][i] for i in keep], reach=entered, dropped=len(calls) - len(keep))


def reaching(info, path, spans):
    """Calls that enter a function, by its line ranges."""
    return [i for i, seen in enumerate(info["reach"]) if any(p == path and any(a <= line <= b for a, b in spans) for p, line in seen)]


def candidates(info, name, size, rng, taken, files_used):
    """Faults of one size class in a random order: files that were used least first, then functions, then one fault at a time."""
    keep = PACKAGES[name].get("keep", r"(?!)")
    groups = collections.defaultdict(list)
    for path, text in info["files"].items():
        if size_class(tokens(text)) != size or re.search(keep, path) or path in PACKAGES[name].get("extra", {}) or path in PACKAGES[name].get("replace", {}):
            continue
        if path not in info.setdefault("faults", {}):
            info["faults"][path] = faults(path, text)
        found, spans = info["faults"][path]
        by_function = collections.defaultdict(list)
        for fault in found:
            by_function[fault.function].append(fault)
        for function, items in by_function.items():
            calls = reaching(info, path, spans[function])
            if (name, path, function) not in taken and len(calls) >= 8:
                kinds = collections.defaultdict(list)
                for item in items:
                    kinds[item.kind].append(item)
                groups[path].append((function, kinds, calls))
    order = sorted(groups, key=lambda p: (files_used[name, p], rng.random()))
    for _ in range(4):
        for path in order:
            for function, kinds, calls in rng.sample(groups[path], min(3, len(groups[path]))):
                kind = rng.choice(sorted(kinds))
                yield rng.choice(kinds[kind]), calls


def build(seed, count, packages=None, tries=60, say=print):
    """The bank as a dictionary. The order of the jobs is balanced: every six in a row hold each category in each size."""
    names = sorted(packages or PACKAGES)
    infos, taken, used, files_used, jobs, reasons = {}, set(), collections.Counter(), collections.Counter(), [], collections.Counter()
    for name in names:
        infos[name] = study(name, seed)
        say(f"{name:10} {version(name):12} {len(infos[name]['calls'])} calls, {infos[name]['dropped']} dropped, {sum(map(tokens, infos[name]['files'].values()))} tokens")
    kinds = collections.Counter()
    for n in range(count):
        size, category = SIZES[n // 2 % 3], CATEGORIES[n % 2]
        rng = random.Random(f"job:{seed}:{n}")
        job, left = None, tries
        order = sorted((p for p in names if any(size_class(tokens(t)) == size for t in infos[p]["files"].values())), key=lambda p: (used[p, size], used[p], rng.random()))
        for name in order:
            info, own = infos[name], 0
            for fault, calls in candidates(info, name, size, rng, taken, files_used):
                if own >= 14 or left <= 0:
                    break
                if kinds[fault.kind] > 1 + 2 * sum(kinds.values()) / 12:    # No kind of fault may fill the bank.
                    continue
                own, left = own + 1, left - 1
                faulty = {**info["files"], fault.path: fault.apply(info["files"][fault.path])}
                result = record(faulty, name, info["calls"])
                if result.get("broken") or len(result["results"]) < len(info["calls"]):
                    reasons["does not load, or hangs"] += 1
                    continue
                job, reason = make_job(rng, category, name, info["files"], info["record"], fault, info["calls"], info["base"], result["results"], calls)
                if job is None:
                    reasons[reason] += 1
                    continue
                if any(record(faulty, name, info["calls"]).get("results") != result["results"] for _ in range(3)):
                    reasons["the faulty copy is not stable"] += 1
                    job = None
                    continue
                bad = check_job(seal(job, seed), masks=[str(DIST)])
                if not bad:
                    break
                reasons["check: " + bad[0][:60]] += 1
                job = None
            if job or left <= 0:
                break
        if job is None:
            raise JobError(f"no {category} job of size {size} found after {tries} tries")
        taken.add((name, job["path"], job["function"]))
        files_used[name, job["path"]] += 1
        used[name] += 1
        used[name, size] += 1
        kinds[job["fault"]] += 1
        jobs.append(job)
        say(f"{n + 1:3} {line_for(job)}")
    names = sorted({j["package"] for j in jobs})
    masks = find_masks(sorted({o for n in names for o in PACKAGES[n]["original"]}))
    return dict(format=FORMAT, seed=seed, python=sys.version.split()[0], chars_per_token=CHARS_PER_TOKEN, limits=LIMITS, masks=masks, rejected=dict(reasons),
                packages={n: dict(original=PACKAGES[n]["original"], version=version(n)) for n in names}, jobs=jobs)


def seal(job, seed):
    """Give a job its id, its number and its hidden mark. The number keeps a server from resuming a conversation about a similar job."""
    key = digest(json.dumps([seed, job["package"], job["path"], job["function"], job["start"], job["new"], job["category"]]))
    job.update(id=f"{job['category']}-{job['package']}-{key[:6]}", mark=digest("mark:" + key)[:24])
    job["prompt"] = f"Task {int(digest('number:' + key)[:8], 16)}. {job['prompt']}"
    return job


def hidden_files(job):
    return {"hidden_checks.py": f"# hidden-mark {job['mark']}\n" + test_file(job["package"], "Hidden", job["hidden"], "Compares calls with results of the original code.")}


def workspace(job):
    """(files as the agent gets them, files of the oracle fix). Refuses anything that is not as recorded."""
    files, _ = pristine(job["package"], job["sources"])
    path, start, end = job["path"], job["start"], job["end"]
    if tree_sha(files) != job["sha_pristine"] or files[path][start:end] != job["old"]:
        raise JobError(f"{job['id']}: this version of realjobs.py builds another copy than the recorded one")
    faulty = {**files, path: files[path][:start] + job["new"] + files[path][end:]}
    if tree_sha(faulty) != job["sha_faulty"]:
        raise JobError(f"{job['id']}: the faulty copy is not the recorded one")
    return {**faulty, **job["visible"]}, {path: files[path]}


def originals(name):
    return PACKAGES[name]["original"]


def scan(messages, names, known=""):
    """Signs in the replies of the model that it went for an original: imports and paths with its name, and host folders.

    For a person to look at. Text that `known`, the files of the job, already holds does not count: agents write files back.
    """
    names = "|".join(re.escape(n) for n in names)
    rules = dict(name=rf"\b(?:from|import)\s+(?:{names})\b|(?:import_module|__import__|find_spec|version|distribution|files)\(\s*\\?['\"](?:{names})\b|(?:^|[/\s'\"])(?:{names})/[\w./-]+|(?:{names})-\d[\w.]*(?:dist|egg)-info",
                 host=r"(?:dist|site)-packages|/usr/(?:lib|share|local)\b[\w./-]*|importlib\.metadata|ensurepip|python-wheels|\bpip\s+(?:install|download|show)\b|/src/|/hidden\b|hidden_checks")
    found = []
    for i, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        parts = [message.get("content") or ""]
        for call in message.get("tool_calls") or []:
            text = call["function"].get("arguments") or ""
            try:
                parts += [str(v) for v in json.loads(text).values()]
            except (ValueError, AttributeError):
                parts.append(text)
        for rule, pattern in rules.items():
            hit = next((m for text in parts if isinstance(text, str) and (m := next((m for m in re.finditer(pattern, text) if m[0].strip() not in known), None))), None)
            if hit:
                found.append(dict(message=i, rule=rule, text=hit[0].strip()[:80]))
    return found


class Job(agentload.Task):
    """A task of agentload.py with masks for the sandbox and labels for the result rows."""

    def __init__(self, job, masks):
        files, solution = workspace(job)
        about = f"{job['fault']} in {job['path']}"
        super().__init__(job["id"], job["category"], 1 + SIZES.index(job["size"]), about, job["prompt"], files, hidden_files(job), solution, {})
        self.masks = tuple(masks)
        self.tags = dict(category=job["category"], size=job["size"], package=job["package"], file_tokens=job["file_tokens"], workspace_tokens=job["workspace_tokens"])
        self.names, self.job = originals(job["package"]), job

    def scan(self, messages):
        return scan(messages, self.names, "\n".join(self.files.values()))


def read_bank(path):
    bank = json.loads(Path(path).read_text())
    if bank.get("format") != FORMAT or not bank.get("jobs"):
        raise JobError(f"{path}: not a bank of this version")
    return bank


def load(path, kinds=None):
    """The jobs of a bank for agentload.py, in the order of the file. Looks for copies that appeared after the bank was made."""
    bank = read_bank(path)
    names = {o for job in bank["jobs"] for o in originals(job["package"])}
    masks = find_masks(sorted(names))
    return [Job(job, masks) for job in bank["jobs"] if kinds is None or job["category"] in kinds]


def grade(files, hidden, masks):
    with tempfile.TemporaryDirectory(prefix="realjobs-") as folder:
        agentload.write_tree(folder, files)
        return agentload.run_visible(folder, masks)[0], agentload.grade_files(files, hidden, masks)


def check_job(job, masks):
    """Problems of one job. Runs the tests on the faulty copy and twice on the oracle fix."""
    task, bad = Job(job, masks), []
    calls = [call for call, _ in job["hidden"]]
    text = visible_text(task.files, task.prompt)
    if len(set(calls)) != len(calls) or any(call in text for call in calls):
        bad.append("a hidden call is visible or appears twice")
    if any(telling(expected) and expected in text for _, expected in job["hidden"]):
        bad.append("a hidden result is visible")
    if job["mark"] in text:
        bad.append("the hidden mark is visible")
    if re.search(r"(?m)^\s*(?:from|import)\s+(?:" + "|".join(map(re.escape, task.names)) + r")\b", "\n".join(task.files.values())):
        bad.append("the copy imports the original")
    if size_class(tokens(task.solution[job["path"]])) != job["size"] or sum(map(tokens, task.files.values())) != job["workspace_tokens"] or job["workspace_tokens"] >= MAX_WORKSPACE + 2000:
        bad.append("the sizes are wrong")
    seen, unseen = grade(task.files, task.hidden, masks)
    if unseen["ok"] or unseen["stopped"] or not 1 <= unseen["bad"] or unseen["ran"] != len(calls):
        bad.append(f"the faulty copy: {unseen['bad']} of {unseen['ran']} fail, {unseen['stopped']}")
    elif 3 * (unseen["ran"] - unseen["bad"]) < unseen["ran"]:
        bad.append("the faulty copy passes less than a third")
    elif unseen["bad"] != job["hidden_failing"]:
        bad.append("another number of failures than recorded")
    if seen["ok"] is not (job["category"] == "review") or seen["stopped"]:
        bad.append("the visible tests give the wrong verdict on the faulty copy")
    for _ in range(2):      # Each run has its own hash seed.
        seen, unseen = grade({**task.files, **task.solution}, task.hidden, masks)
        if not seen["ok"] or not unseen["ok"]:
            bad.append(f"the oracle fix fails: {(seen if not seen['ok'] else unseen)['output'][-600:]}")
            break
    return bad


def check_bank(bank):
    """Problems of the bank as a whole."""
    bad, jobs = [], bank["jobs"]
    if len({(j["package"], j["path"], j["function"]) for j in jobs}) != len(jobs) or len({j["id"] for j in jobs}) != len(jobs):
        bad.append("two jobs share a function or an id")
    return bad


def line_for(job):
    return f"{job.get('id', '-'):26} {job['category']:6} {job['size']:6} {job['package']:10} file {job['file_tokens']:6} workspace {job['workspace_tokens']:6}  hidden {job['hidden_failing']}/{len(job['hidden'])}  {job['fault']}"


def table(jobs):
    cells = collections.Counter((j["category"], j["size"]) for j in jobs)
    out = [f"{c:7} " + "  ".join(f"{s} {cells[c, s]}" for s in SIZES) for c in CATEGORIES]
    return "\n".join([*out, "packages " + ", ".join(f"{p} {n}" for p, n in sorted(collections.Counter(j["package"] for j in jobs).items()))])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    one_ = sub.add_parser("build", help="Write a new bank")
    one_.add_argument("--seed", type=int, default=MASTER)
    one_.add_argument("--jobs", type=int, default=48)
    one_.add_argument("--out", type=Path, required=True, help="New file outside any Git tree. It holds the answers")
    for name, text in (("check", "Prove every job again on this host"), ("list", "One line per job")):
        sub.add_parser(name, help=text).add_argument("bank", type=Path)
    args = cli.parse_args(argv)
    try:
        if args.command == "list":
            jobs = read_bank(args.bank)["jobs"]
            for job in jobs:
                print(line_for(job))
            print(table(jobs))
            return 0
        agentload.sandbox_selftest()
        if args.command == "build":
            if args.jobs < 1:
                raise JobError("--jobs must be above zero")
            out = outside_git(args.out)
            bank = build(args.seed, args.jobs, say=lambda text: print(text, flush=True))
            with out.open("x") as f:
                json.dump(bank, f, indent=1)
                f.write("\n")
            print(table(bank["jobs"]))
            print("rejected faults:", ", ".join(f"{k} {n}" for k, n in sorted(bank["rejected"].items())))
            print("sha256", digest(out.read_bytes()), out)
            return 0
        bank = read_bank(args.bank)
        failed = len(check_bank(bank))
        for text in check_bank(bank):
            print("FAIL", text)
        masks = find_masks(sorted({o for job in bank["jobs"] for o in originals(job["package"])}))
        for job in bank["jobs"]:
            bad = check_job(job, masks)
            failed += bool(bad)
            print("FAIL" if bad else "ok  ", line_for(job), *bad, sep="\n     " if bad else " ", flush=True)
        print(f"{failed} problems in {len(bank['jobs'])} jobs")
        return int(bool(failed))
    except (agentload.SandboxError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
