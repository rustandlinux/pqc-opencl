#define ML_DSA_KEYPAIR_BYTES (CRYPTO_PUBLICKEYBYTES + CRYPTO_SECRETKEYBYTES)
#define ML_DSA_MSG_BYTES 32

__kernel void compute_keygen(__global const unsigned int *seeds,
                             __global unsigned int *keypairs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *seed_in =
      (const __global uint8_t *)(seeds + gid * (SEEDBYTES / 4));
  __global uint8_t *kp_out =
      (__global uint8_t *)(keypairs + gid * (ML_DSA_KEYPAIR_BYTES / 4));

  uint8_t coins[SEEDBYTES];
  uint8_t pk[CRYPTO_PUBLICKEYBYTES];
  uint8_t sk[CRYPTO_SECRETKEYBYTES];

  for (int i = 0; i < SEEDBYTES; i++)
    coins[i] = seed_in[i];

  crypto_sign_keypair_internal(pk, sk, coins);

  for (int i = 0; i < CRYPTO_PUBLICKEYBYTES; i++)
    kp_out[i] = pk[i];
  for (int i = 0; i < CRYPTO_SECRETKEYBYTES; i++)
    kp_out[CRYPTO_PUBLICKEYBYTES + i] = sk[i];
}

#define ML_DSA_SIGN_SCRATCH_U32 ((K * L + L + 2 * K) * N)

__kernel void compute_sign(__global const unsigned int *sks,
                           __global const unsigned int *msgs,
                           __global const unsigned int *rnds,
                           __global unsigned int *sigs,
                           __global int *scratch)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (CRYPTO_SECRETKEYBYTES / 4));
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (ML_DSA_MSG_BYTES / 4));
  const __global uint8_t *rnd_in =
      (const __global uint8_t *)(rnds + gid * (RNDBYTES / 4));
  __global uint8_t *sig_out =
      (__global uint8_t *)(sigs + gid * (CRYPTO_BYTES / 4));
  __global int32_t *my_scratch =
      (__global int32_t *)(scratch + gid * (size_t)ML_DSA_SIGN_SCRATCH_U32);

  uint8_t sk[CRYPTO_SECRETKEYBYTES];
  uint8_t m_ext[ML_DSA_MSG_BYTES + 2];
  uint8_t rnd[RNDBYTES];
  uint8_t sig[CRYPTO_BYTES];
  size_t siglen = 0;

  for (int i = 0; i < CRYPTO_SECRETKEYBYTES; i++)
    sk[i] = sk_in[i];
  /* FIPS 204 pure ML-DSA with empty context: M' = 0x00 || 0x00 || M */
  m_ext[0] = 0;
  m_ext[1] = 0;
  for (int i = 0; i < ML_DSA_MSG_BYTES; i++)
    m_ext[2 + i] = msg_in[i];
  for (int i = 0; i < RNDBYTES; i++)
    rnd[i] = rnd_in[i];

  crypto_sign_signature_internal(sig, &siglen, m_ext, ML_DSA_MSG_BYTES + 2, rnd, sk, my_scratch);

  for (int i = 0; i < CRYPTO_BYTES; i++)
    sig_out[i] = sig[i];
}

__kernel void compute_verify(__global const unsigned int *pks,
                             __global const unsigned int *msgs,
                             __global const unsigned int *sigs,
                             __global unsigned int *results)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *pk_in =
      (const __global uint8_t *)(pks + gid * (CRYPTO_PUBLICKEYBYTES / 4));
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (ML_DSA_MSG_BYTES / 4));
  const __global uint8_t *sig_in =
      (const __global uint8_t *)(sigs + gid * (CRYPTO_BYTES / 4));

  uint8_t pk[CRYPTO_PUBLICKEYBYTES];
  uint8_t m_ext[ML_DSA_MSG_BYTES + 2];
  uint8_t sig[CRYPTO_BYTES];

  for (int i = 0; i < CRYPTO_PUBLICKEYBYTES; i++)
    pk[i] = pk_in[i];
  m_ext[0] = 0;
  m_ext[1] = 0;
  for (int i = 0; i < ML_DSA_MSG_BYTES; i++)
    m_ext[2 + i] = msg_in[i];
  for (int i = 0; i < CRYPTO_BYTES; i++)
    sig[i] = sig_in[i];

  int rc = crypto_sign_verify_internal(sig, CRYPTO_BYTES, m_ext, ML_DSA_MSG_BYTES + 2, pk);
  results[gid] = (rc == 0) ? 1u : 0u;
}
