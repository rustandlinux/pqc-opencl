/*
 * NIST Round-4 Selected Code-Based KEM: HQC-128 OpenCL Kernels
 * - hqc128_keygen : 96B seed (sk_seed[40] || sigma[16] || pk_seed[40]) -> pk[2249B] + sk[2305B]
 * - hqc128_encaps : pk[2249B] + 32B seed (m[16] || salt[16]) -> ct[4433B] + ss[64B]
 * - hqc128_decaps : ct[4433B] + sk[2305B] -> ss[64B]
 */

#define HQC_PK_WORDS   563u /* ceil(2249 / 4) */
#define HQC_SK_WORDS   577u /* ceil(2305 / 4) */
#define HQC_CT_WORDS  1109u /* ceil(4433 / 4) */
#define HQC_SS_WORDS    16u /* 64 / 4 */

static inline void hqc_load_bytes(__global const uint32_t *src, size_t word_off, uint8_t *dst, size_t byte_len) {
    for (size_t i = 0; i < byte_len; i++) {
        uint32_t w = src[word_off + (i >> 2)];
        dst[i] = (uint8_t)((w >> ((i & 3u) * 8u)) & 0xffu);
    }
}

static inline void hqc_store_bytes(__global uint32_t *dst, size_t word_off, const uint8_t *src, size_t byte_len) {
    size_t words = (byte_len + 3u) >> 2;
    for (size_t i = 0; i < words; i++) {
        uint32_t w = 0u;
        for (size_t b = 0; b < 4u; b++) {
            size_t idx = i * 4u + b;
            if (idx < byte_len) {
                w |= ((uint32_t)src[idx]) << (b * 8u);
            }
        }
        dst[word_off + i] = w;
    }
}

__kernel void hqc128_keygen(
    __global const uint32_t *seeds_in,
    __global uint32_t *pks_out,
    __global uint32_t *sks_out
) {
    const size_t gid = get_global_id(0);
    uint8_t seed96[96];
    uint8_t pk[PUBLIC_KEY_BYTES];
    uint8_t sk[SECRET_KEY_BYTES];

    hqc_load_bytes(seeds_in, gid * 24u, seed96, 96u);
    PQCLEAN_HQC128_CLEAN_crypto_kem_keypair_det(pk, sk, seed96);
    hqc_store_bytes(pks_out, gid * HQC_PK_WORDS, pk, PUBLIC_KEY_BYTES);
    hqc_store_bytes(sks_out, gid * HQC_SK_WORDS, sk, SECRET_KEY_BYTES);
}

__kernel void hqc128_encaps(
    __global const uint32_t *pks_in,
    __global const uint32_t *seeds_in,
    __global uint32_t *cts_out,
    __global uint32_t *ss_out
) {
    const size_t gid = get_global_id(0);
    uint8_t pk[PUBLIC_KEY_BYTES];
    uint8_t seed32[32];
    uint8_t ct[CIPHERTEXT_BYTES];
    uint8_t ss[SHARED_SECRET_BYTES];

    hqc_load_bytes(pks_in, gid * HQC_PK_WORDS, pk, PUBLIC_KEY_BYTES);
    hqc_load_bytes(seeds_in, gid * 8u, seed32, 32u);
    PQCLEAN_HQC128_CLEAN_crypto_kem_enc_det(ct, ss, pk, seed32);
    hqc_store_bytes(cts_out, gid * HQC_CT_WORDS, ct, CIPHERTEXT_BYTES);
    hqc_store_bytes(ss_out, gid * HQC_SS_WORDS, ss, SHARED_SECRET_BYTES);
}

__kernel void hqc128_decaps(
    __global const uint32_t *cts_in,
    __global const uint32_t *sks_in,
    __global uint32_t *ss_out
) {
    const size_t gid = get_global_id(0);
    uint8_t ct[CIPHERTEXT_BYTES];
    uint8_t sk[SECRET_KEY_BYTES];
    uint8_t ss[SHARED_SECRET_BYTES];

    hqc_load_bytes(cts_in, gid * HQC_CT_WORDS, ct, CIPHERTEXT_BYTES);
    hqc_load_bytes(sks_in, gid * HQC_SK_WORDS, sk, SECRET_KEY_BYTES);
    PQCLEAN_HQC128_CLEAN_crypto_kem_dec(ss, ct, sk);
    hqc_store_bytes(ss_out, gid * HQC_SS_WORDS, ss, SHARED_SECRET_BYTES);
}
