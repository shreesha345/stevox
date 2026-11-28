import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stevox.ste import simplify, STEDictionary

CASES = [
    ("Um, so basically can you go ahead and like utilize the useAuth hook in src/app/login.tsx, you know, in order to get rid of the duplicated session logic?",
     ["useAuth", "src/app/login.tsx", "to remove"]),
    ("I want you to take a look at the parse_config function, it's kind of failing when the --verbose flag is passed I think maybe",
     ["parse_config", "--verbose", "Examine"]),
    ("Could you please leverage numpy.einsum instead of the loop and make sure that it's really fast, thanks",
     ["numpy.einsum", "Use", "make sure it's fast"]),
    ("The API returns HTTP 500 when the userId is null, figure out why", ["API", "HTTP", "500", "userId", "find why"]),
]
ok = True
for src, must in CASES:
    out = simplify(src).text
    good = all(m in out for m in must)
    ok &= good
    print(("OK  " if good else "FAIL"), len(src.split()), "->", len(out.split()), "words |", out)
# meaning-bearing words must survive
for src, keep in [("Change just the first file", "just"), ("Try to reuse the cache", "Try to"),
                  ("Add a couple of retries", "a couple of"), ("Log the error in case the request fails", "in case")]:
    out = simplify(src).text; good = keep in out; ok &= good
    print(("OK  " if good else "FAIL"), src, "->", out)
d = STEDictionary(alternatives={"terminate": ["stop"], "verify": ["make sure", "examine"]}, auto={"terminate"})
r = simplify("Verify the worker can terminate cleanly", d)
print(r.text, r.unapproved); ok &= "stop" in r.text and bool(r.unapproved)
assert simplify(simplify(CASES[0][0]).text).text == simplify(CASES[0][0]).text, "not idempotent"
print("ALL OK" if ok else "FAILURES"); sys.exit(0 if ok else 1)
