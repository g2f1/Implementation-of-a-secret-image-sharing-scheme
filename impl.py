"""
(3,3) Secret Image Sharing based on the Logistic-Chebyshev chaotic map
and the Chinese Remainder Theorem.

Reference: A. Hilmi, S. Mezroui, A. El Oualkadi, "A Secret Image Sharing
Based on Logistic-Chebyshev Chaotic Map and Chinese Remainder Theorem",
Computer Science Journal of Moldova, vol.31, no.1(91), 2023.

"""

import numpy as np
from math import gcd


# --------------------------------------------------------------------------
# 1. Logistic-Chebyshev chaotic map
# --------------------------------------------------------------------------

def logistic_chebyshev_sequence(n, LC0, alpha, A=5):
    """Generate n iterations of the LC map (Eq. 1).

    LC_{i+1} = ( alpha*LC_i*(1-LC_i) + (4-alpha)*cos(A*arccos(LC_i)) ) / 4  mod 1

    Parameters
    ----------
    n     : number of samples to generate (== m*n pixels of the image)
    LC0   : initial condition, in (0,1)
    alpha : control parameter, in (0,4)
    A     : Chebyshev order (integer control parameter)
    """
    assert 0 < LC0 < 1, "LC0 must be in (0,1)"
    assert 0 < alpha < 4, "alpha must be in (0,4)"
    seq = np.empty(n, dtype=np.float64)
    LC = LC0
    for i in range(n):
        LC = np.clip(LC, -1.0, 1.0)
        LC = (alpha * LC * (1 - LC) + (4 - alpha) * np.cos(A * np.arccos(LC))) / 4.0
        LC = LC % 1.0
        seq[i] = LC
    return seq


# --------------------------------------------------------------------------
# 2. Permutation phase (Fig. 1)
# --------------------------------------------------------------------------

def permutation_indices(n, LC0, alpha, A=5):
    # Return the permutation array j such that new[j[k]] = old[k]
    X = logistic_chebyshev_sequence(n, LC0, alpha, A)
    # j[k] = position that the k-th element of X ends up at once X is
    # sorted in descending order
    j = np.argsort(-X, kind="stable")
    return j


def permute(vector, j):
    """Forward permutation: new[j[k]] = vector[k]."""
    out = np.empty_like(vector)
    out[j] = vector
    return out


def inverse_permute(vector, j):
    """Inverse permutation: old[k] = vector[j[k]]."""
    return vector[j]


# --------------------------------------------------------------------------
# 3. Sharing phase (Eq. 4, Fig. 2)  -- CRT with moduli 17, 5, 3 (255=17*5*3)
# --------------------------------------------------------------------------

MODULI = (17, 5, 3)  # 17*5*3 = 255


def make_key_matrices(shape, moduli=MODULI, seed=None):
    """Random key matrices K_m, one per modulus, values in [0, m)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, m, size=shape, dtype=np.int64) for m in moduli]


def crt_share(confused_image, keys, moduli=MODULI):
    """Create the n=3 shares from the (already permuted) secret image.

    share_i = (X mod m_i) XOR K_i         (Eq. 4)
    """
    X = confused_image.astype(np.int64)
    shares = []
    for m, K in zip(moduli, keys):
        remainder = X % m
        share = remainder ^ K  # XOR is exactly invertible, no range issue
        shares.append(share)
    return shares


def _crt_combine(remainders, moduli):
    """Standard CRT reconstruction (Eq. 2), vectorised over a numpy array."""
    N = 1
    for m in moduli:
        N *= m
    x = np.zeros_like(remainders[0], dtype=np.int64)
    for a_i, m_i in zip(remainders, moduli):
        Ni = N // m_i
        # modular inverse of Ni mod m_i
        inv = pow(int(Ni % m_i), -1, m_i)
        x = (x + a_i * Ni * inv) % N
    return x


def crt_reconstruct(shares, keys, moduli=MODULI):
    """Undo the sharing phase: XOR back, then CRT-combine to get X (0..254)."""
    remainders = []
    for share, K, m in zip(shares, keys, moduli):
        a_i = (share ^ K) % m  # exact recovery of X mod m_i since XOR self-inverts
        remainders.append(a_i)
    X = _crt_combine(remainders, moduli)
    return X


# --------------------------------------------------------------------------
# 4. Full pipeline over a grayscale image (H,W) uint8 array
# --------------------------------------------------------------------------

def encrypt_image(image, LC0=0.4, alpha=3.99, A=5, seed=None):
    """Returns (shares, keys, perm_idx) for a single grayscale channel."""
    h, w = image.shape
    n = h * w
    vector = image.flatten().astype(np.int64)

    j = permutation_indices(n, LC0, alpha, A)
    confused_vector = permute(vector, j)
    confused_image = confused_vector.reshape(h, w)

    keys = make_key_matrices((h, w), seed=seed)
    shares = crt_share(confused_image, keys)

    return shares, keys, j, confused_image


def decrypt_image(shares, keys, j, shape):
    h, w = shape
    confused_image = crt_reconstruct(shares, keys)
    confused_vector = confused_image.flatten()
    original_vector = inverse_permute(confused_vector, j)
    return original_vector.reshape(h, w).astype(np.uint8)


def decrypt_partial(shares_subset, keys_subset, moduli_subset, j, shape):
    """Reconstruct with < 3 shares -> should be garbage (Section 6.2)."""
    h, w = shape
    remainders = []
    for share, K, m in zip(shares_subset, keys_subset, moduli_subset):
        a_i = (share ^ K) % m
        remainders.append(a_i)
    confused_image = _crt_combine(remainders, moduli_subset)
    confused_vector = confused_image.flatten()
    original_vector = inverse_permute(confused_vector, j)
    return np.clip(original_vector, 0, 255).reshape(h, w).astype(np.uint8)


# --------------------------------------------------------------------------
# demo / self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    from PIL import Image


    # --- full pipeline on a real-ish synthetic grayscale image -------------
    print("\n=== Full pipeline on a synthetic 128x128 grayscale image ===")
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:128, 0:128]
    secret = (128 + 80 * np.sin(xx / 6) * np.cos(yy / 9)).astype(np.uint8)

    shares, keys, j, confused = encrypt_image(secret, LC0=0.37, alpha=3.98, A=7, seed=42)

    # correlation of neighboring pixels: secret vs share1 (horizontal)
    def horiz_corr(img):
        a = img[:, :-1].flatten().astype(np.float64)
        b = img[:, 1:].flatten().astype(np.float64)
        return np.corrcoef(a, b)[0, 1]

    print(f"Horizontal correlation - secret image : {horiz_corr(secret):.4f}")
    print(f"Horizontal correlation - share 1       : {horiz_corr(shares[0]):.4f}")

    # reconstruct with all 3 shares
    recovered = decrypt_image(shares, keys, j, secret.shape)
    print(f"\nAll 3 shares  -> PSNR: {psnr(secret, recovered, data_range=255):.2f} dB "
          f"(inf if lossless), SSIM: {ssim(secret, recovered, data_range=255):.4f}")
    print(f"Lossless reconstruction: {np.array_equal(secret, recovered)}")

    # reconstruct with only 2 shares (should be garbage, per Section 6.2)
    partial = decrypt_partial(shares[:2], keys[:2], MODULI[:2], j, secret.shape)
    print(f"\nOnly 2 shares -> PSNR: {psnr(secret, partial, data_range=255):.2f} dB, "
          f"SSIM: {ssim(secret, partial, data_range=255):.4f}  (expect low, per Table 6)")

    # save visuals
    Image.fromarray(secret).save("./1_secret.png")
    Image.fromarray(confused.astype(np.uint8)).save("./2_confused.png")
    Image.fromarray(np.clip(shares[0], 0, 255).astype(np.uint8)).save("./3_share1.png")
    Image.fromarray(np.clip(shares[1], 0, 255).astype(np.uint8)).save("./3_share2.png")
    Image.fromarray(np.clip(shares[2], 0, 255).astype(np.uint8)).save("./3_share3.png")
    Image.fromarray(recovered).save("./4_recovered.png")
    Image.fromarray(partial).save("./5_partial_2of3.png")
    print("\nSaved secret/confused/shares/recovered/partial PNGs to outputs.")