#define FALCON_PK_BYTES PQCLEAN_FALCON512_CLEAN_CRYPTO_PUBLICKEYBYTES
#define FALCON_SK_BYTES PQCLEAN_FALCON512_CLEAN_CRYPTO_SECRETKEYBYTES
#define FALCON_SIG_MAX_BYTES PQCLEAN_FALCON512_CLEAN_CRYPTO_BYTES

#define FALCON_PK_U32 ((FALCON_PK_BYTES + 3) / 4)
#define FALCON_SK_U32 ((FALCON_SK_BYTES + 3) / 4)
#define FALCON_KEYPAIR_U32 (FALCON_PK_U32 + FALCON_SK_U32)
#define FALCON_KG_SEED_U32 (48 / 4)
#define FALCON_SIGN_SEED_U32 ((40 + 48) / 4)
#define FALCON_MSG_BYTES 32
#define FALCON_MSG_U32 (FALCON_MSG_BYTES / 4)
/* sig slot layout: word[0] = siglen (u32), word[1..189] = sig bytes (up to 752 B) */
#define FALCON_SIG_SLOT_U32 (1 + (FALCON_SIG_MAX_BYTES + 3) / 4)

__kernel void compute_keygen(__global const unsigned int *seeds,
                             __global unsigned int *keypairs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *seed_in =
      (const __global uint8_t *)(seeds + gid * (size_t)FALCON_KG_SEED_U32);
  __global uint8_t *pk_out =
      (__global uint8_t *)(keypairs + gid * (size_t)FALCON_KEYPAIR_U32);
  __global uint8_t *sk_out =
      (__global uint8_t *)(keypairs + gid * (size_t)FALCON_KEYPAIR_U32 + FALCON_PK_U32);

  uint8_t seed[48];
  uint8_t pk[FALCON_PK_BYTES];
  uint8_t sk[FALCON_SK_BYTES];

  for (int i = 0; i < 48; i++)
    seed[i] = seed_in[i];

  falcon512_keypair_derand(pk, sk, seed);

  for (int i = 0; i < FALCON_PK_BYTES; i++)
    pk_out[i] = pk[i];
  for (int i = 0; i < FALCON_SK_BYTES; i++)
    sk_out[i] = sk[i];
}

#define FALCON_SIGN_SCRATCH_U32 ((72 * 512) / 4)

__kernel void compute_sign(__global const unsigned int *sks,
                           __global const unsigned int *msgs,
                           __global const unsigned int *sign_seeds,
                           __global unsigned int *sigs,
                           __global unsigned int *scratch)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (size_t)FALCON_SK_U32);
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (size_t)FALCON_MSG_U32);
  const __global uint8_t *sseed_in =
      (const __global uint8_t *)(sign_seeds + gid * (size_t)FALCON_SIGN_SEED_U32);
  __global unsigned int *sig_slot = sigs + gid * (size_t)FALCON_SIG_SLOT_U32;
  __global uint8_t *sig_out = (__global uint8_t *)(sig_slot + 1);
#if defined(__OPENCL_C_VERSION__) && (__OPENCL_C_VERSION__ >= 200)
  __global uint8_t *my_tmp =
      (__global uint8_t *)(scratch + gid * (size_t)FALCON_SIGN_SCRATCH_U32);
#else
  (void)scratch;
#endif

  uint8_t sk[FALCON_SK_BYTES];
  uint8_t msg[FALCON_MSG_BYTES];
  uint8_t nonce_in[40];
  uint8_t seed_in[48];
  uint8_t sig[FALCON_SIG_MAX_BYTES];
  size_t siglen = 0;

  for (int i = 0; i < FALCON_SK_BYTES; i++)
    sk[i] = sk_in[i];
  for (int i = 0; i < FALCON_MSG_BYTES; i++)
    msg[i] = msg_in[i];
  for (int i = 0; i < 40; i++)
    nonce_in[i] = sseed_in[i];
  for (int i = 0; i < 48; i++)
    seed_in[i] = sseed_in[40 + i];

#if defined(__OPENCL_C_VERSION__) && (__OPENCL_C_VERSION__ >= 200)
  int rc = falcon512_sign_derand(sig, &siglen, msg, FALCON_MSG_BYTES, sk, nonce_in, seed_in, my_tmp);
#else
  int rc = falcon512_sign_derand(sig, &siglen, msg, FALCON_MSG_BYTES, sk, nonce_in, seed_in);
#endif
  if (rc == 0) {
    sig_slot[0] = (unsigned int)siglen;
    for (size_t i = 0; i < siglen; i++)
      sig_out[i] = sig[i];
  } else {
    sig_slot[0] = 0u;
  }
}

__kernel void compute_verify(__global const unsigned int *pks,
                             __global const unsigned int *msgs,
                             __global const unsigned int *sigs,
                             __global unsigned int *results)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *pk_in =
      (const __global uint8_t *)(pks + gid * (size_t)FALCON_PK_U32);
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (size_t)FALCON_MSG_U32);
  const __global unsigned int *sig_slot = sigs + gid * (size_t)FALCON_SIG_SLOT_U32;
  const __global uint8_t *sig_in = (const __global uint8_t *)(sig_slot + 1);
  size_t siglen = (size_t)sig_slot[0];

  uint8_t pk[FALCON_PK_BYTES];
  uint8_t msg[FALCON_MSG_BYTES];
  uint8_t sig[FALCON_SIG_MAX_BYTES];

  for (int i = 0; i < FALCON_PK_BYTES; i++)
    pk[i] = pk_in[i];
  for (int i = 0; i < FALCON_MSG_BYTES; i++)
    msg[i] = msg_in[i];
  if (siglen > FALCON_SIG_MAX_BYTES) {
    results[gid] = 0u;
    return;
  }
  for (size_t i = 0; i < siglen; i++)
    sig[i] = sig_in[i];

  int rc = PQCLEAN_FALCON512_CLEAN_crypto_sign_verify(sig, siglen, msg, FALCON_MSG_BYTES, pk);
  results[gid] = (rc == 0) ? 1u : 0u;
}
