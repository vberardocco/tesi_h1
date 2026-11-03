"""Step 0: controlla che il registro dei run veda un commit pulito sul branch soglia."""
from tesi_h1 import results
commit, problems = results.code_version()
print("commit:", commit)
for p in problems:
    print("  problema:", p)
