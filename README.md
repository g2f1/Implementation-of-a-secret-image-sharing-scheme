# (3,3) Secret Image Sharing — Logistic-Chebyshev Map + CRT

## 1. Permutation phase — scrambling positions

Neighboring pixels in a real image are highly correlated (~0.9+). That
correlation is itself exploitable, so before splitting anything we shuffle
every pixel's *position* using a chaotic sequence.

**Logistic-Chebyshev map** (Eq. 1 in the paper) — a hybrid of the logistic
map and the Chebyshev map, iterated once per pixel:

```
LC_{i+1} = ( α·LC_i·(1-LC_i) + (4-α)·cos(A·arccos(LC_i)) ) / 4   (mod 1)
```

- `LC0 ∈ (0,1)` — initial condition (part of the shared secret key)
- `α ∈ (0,4)` — control parameter (part of the shared secret key)
- `A` — Chebyshev order; the paper doesn't pin this down, exposed as a
  free integer parameter here

Given `(LC0, α, A)`, this sequence is fully reproducible — that's what
lets the same permutation be regenerated at decrypt time without ever
storing or transmitting it.

**Building the permutation array `j`:**

```python
X = logistic_chebyshev_sequence(n, LC0, alpha, A)
j = np.argsort(-X, kind="stable")
```

- `np.argsort` returns *indices*, not sorted values — `argsort(X)[0]` is
  "the index of the smallest element," which is exactly the "who has
  this rank" info the permutation needs.
- The paper sorts **descending**; `argsort` only sorts ascending, so we
  sort `-X` instead — negating flips the order, giving the same result
  as descending on `X`.
- `kind="stable"` matters when two chaotic values tie (it happens): a
  non-stable sort could break ties in either direction, whereas the
  paper's worked example always resolves ties in favor of the lower
  original index. Stable sort reproduces that exactly.

**Applying it** — verified against the paper's own 3×3 worked example
(Fig. 1) by trial: the correct rule is a **scatter**, not a gather:

```python
new_vector[j] = old_vector      # forward (encrypt)
old_vector    = new_vector[j]   # inverse (decrypt) — same j, reused
```

i.e. "the pixel originally at position `k` moves to position `j[k]`."
No new randomness is introduced here — pure repositioning.

---

## 2. Sharing phase — Chinese Remainder Theorem split

Each pixel `X ∈ [0, 255]` gets split using `255 = 17 × 5 × 3` (three
pairwise-coprime factors):

```
share1 = (X mod 17) XOR K1
share2 = (X mod 5)  XOR K2
share3 = (X mod 3)  XOR K3
```

`K1, K2, K3` are random, image-sized key matrices (one extra scrambling
layer so the raw remainders — tiny numbers like 0–16, 0–4, 0–2 — don't
sit there as an obviously-modular pattern).

### Why 2 shares aren't enough (the actual security argument)

CRT says: knowing `X mod 17`, `X mod 5`, **and** `X mod 3` together
uniquely determines `X mod 255` — i.e. `X` itself, since `X < 255`.
Drop *any one* of the three remainders and you no longer have a unique
answer — you're left with a handful of equally-plausible values for `X`.
This isn't computational hardness (something a faster computer could
crack) — it's a genuine information gap. That's the whole `(3,3)`
threshold guarantee.

### Why XOR here doesn't break invertibility

XOR is exactly self-inverting, at any magnitude:

```
(a XOR k) XOR k == a      # always true, bit for bit
```

So decrypting a share is just `remainder = share XOR K` — no modular
reduction needed afterward, and none should be applied (doing so would
silently corrupt values whenever `a XOR k ≥ m`). This is one spot the
paper's Eq. 4 doesn't spell out explicitly; XOR-without-re-reducing is
the interpretation that actually round-trips.

---

## 3. Reconstruction

1. XOR each share back with its key → recover the 3 remainders exactly.
2. **CRT-combine** the remainders (Garner's algorithm) → exact pixel
   value `X` → gives back the *confused* (permuted) image.
3. Apply the inverse permutation with the same `j` → original image,
   pixel-perfect.

```python
def crt_reconstruct(shares, keys, moduli=MODULI):
    remainders = [(s ^ K) % m for s, K, m in zip(shares, keys, moduli)]
    return _crt_combine(remainders, moduli)
```
