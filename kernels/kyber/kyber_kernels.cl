#define KEYPAIR_BYTES (KYBER_PUBLICKEYBYTES + KYBER_SECRETKEYBYTES)

__kernel void compute_keygen(__global const unsigned int *seeds,
                             __global unsigned int *keypairs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *seed_in =
      (const __global uint8_t *)(seeds + gid * (2 * KYBER_SYMBYTES / 4));
  __global uint8_t *kp_out =
      (__global uint8_t *)(keypairs + gid * (KEYPAIR_BYTES / 4));

  uint8_t coins[2 * KYBER_SYMBYTES];
  uint8_t pk[KYBER_PUBLICKEYBYTES];
  uint8_t sk[KYBER_SECRETKEYBYTES];

  for (int i = 0; i < 2 * KYBER_SYMBYTES; i++)
    coins[i] = seed_in[i];

  crypto_kem_keypair_derand(pk, sk, coins);

  for (int i = 0; i < KYBER_PUBLICKEYBYTES; i++)
    kp_out[i] = pk[i];
  for (int i = 0; i < KYBER_SECRETKEYBYTES; i++)
    kp_out[KYBER_PUBLICKEYBYTES + i] = sk[i];
}

__kernel void compute_enc(__global const unsigned int *pks,
                          __global const unsigned int *coins,
                          __global unsigned int *cts,
                          __global unsigned int *sss)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *pk_in =
      (const __global uint8_t *)(pks + gid * (KYBER_PUBLICKEYBYTES / 4));
  const __global uint8_t *coin_in =
      (const __global uint8_t *)(coins + gid * (KYBER_SYMBYTES / 4));
  __global uint8_t *ct_out =
      (__global uint8_t *)(cts + gid * (KYBER_CIPHERTEXTBYTES / 4));
  __global uint8_t *ss_out =
      (__global uint8_t *)(sss + gid * (KYBER_SSBYTES / 4));

  uint8_t pk[KYBER_PUBLICKEYBYTES];
  uint8_t m_in[KYBER_SYMBYTES];
  uint8_t ct[KYBER_CIPHERTEXTBYTES];
  uint8_t ss[KYBER_SSBYTES];

  for (int i = 0; i < KYBER_PUBLICKEYBYTES; i++)
    pk[i] = pk_in[i];
  for (int i = 0; i < KYBER_SYMBYTES; i++)
    m_in[i] = coin_in[i];

  crypto_kem_enc_derand(ct, ss, pk, m_in);

  for (int i = 0; i < KYBER_CIPHERTEXTBYTES; i++)
    ct_out[i] = ct[i];
  for (int i = 0; i < KYBER_SSBYTES; i++)
    ss_out[i] = ss[i];
}

__kernel void compute_dec(__global const unsigned int *sks,
                          __global const unsigned int *cts,
                          __global unsigned int *sss)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (KYBER_SECRETKEYBYTES / 4));
  const __global uint8_t *ct_in =
      (const __global uint8_t *)(cts + gid * (KYBER_CIPHERTEXTBYTES / 4));
  __global uint8_t *ss_out =
      (__global uint8_t *)(sss + gid * (KYBER_SSBYTES / 4));

  uint8_t sk[KYBER_SECRETKEYBYTES];
  uint8_t ct[KYBER_CIPHERTEXTBYTES];
  uint8_t ss[KYBER_SSBYTES];

  for (int i = 0; i < KYBER_SECRETKEYBYTES; i++)
    sk[i] = sk_in[i];
  for (int i = 0; i < KYBER_CIPHERTEXTBYTES; i++)
    ct[i] = ct_in[i];

  crypto_kem_dec(ss, ct, sk);

  for (int i = 0; i < KYBER_SSBYTES; i++)
    ss_out[i] = ss[i];
}

__kernel void verify_kem(__global const unsigned int *keypairs,
                         __global const unsigned int *coins,
                         __global unsigned int *results)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *kp =
      (const __global uint8_t *)(keypairs + gid * (KEYPAIR_BYTES / 4));
  const __global uint8_t *coin_in =
      (const __global uint8_t *)(coins + gid * (KYBER_SYMBYTES / 4));

  uint8_t pk[KYBER_PUBLICKEYBYTES];
  uint8_t sk[KYBER_SECRETKEYBYTES];
  uint8_t m_in[KYBER_SYMBYTES];
  uint8_t ct[KYBER_CIPHERTEXTBYTES];
  uint8_t ss_enc[KYBER_SSBYTES];
  uint8_t ss_dec[KYBER_SSBYTES];
  uint8_t ss_bad[KYBER_SSBYTES];

  for (int i = 0; i < KYBER_PUBLICKEYBYTES; i++)
    pk[i] = kp[i];
  for (int i = 0; i < KYBER_SECRETKEYBYTES; i++)
    sk[i] = kp[KYBER_PUBLICKEYBYTES + i];
  for (int i = 0; i < KYBER_SYMBYTES; i++)
    m_in[i] = coin_in[i];

  uint8_t h_pk[KYBER_SYMBYTES];
  uint8_t m_hash[KYBER_SYMBYTES];
  uint8_t m_dec[KYBER_SYMBYTES];
  hash_h(h_pk, pk, KYBER_PUBLICKEYBYTES);
  hash_h(m_hash, m_in, KYBER_SYMBYTES);

  crypto_kem_enc_derand(ct, ss_enc, pk, m_in);
  indcpa_dec(m_dec, ct, sk);
  int fail_ok = crypto_kem_dec_checked(ss_dec, ct, sk);

  int ss_match = (verify(ss_enc, ss_dec, KYBER_SSBYTES) == 0);
  int ss_nonzero = 0;
  for (int i = 0; i < KYBER_SSBYTES; i++)
    ss_nonzero |= (ss_enc[i] != 0);

  /* Tamper ciphertext to verify implicit rejection */
  ct[0] ^= 0x01;
  int fail_tamper = crypto_kem_dec_checked(ss_bad, ct, sk);
  int tamper_diff = (verify(ss_enc, ss_bad, KYBER_SSBYTES) != 0);

  unsigned int mask = 0;
  if (fail_ok == 0) mask |= 1u;
  if (ss_match) mask |= 2u;
  if (ss_nonzero) mask |= 4u;
  if (fail_tamper != 0) mask |= 8u;
  if (tamper_diff) mask |= 16u;
  if (verify(h_pk, sk + KYBER_SECRETKEYBYTES - 2 * KYBER_SYMBYTES, KYBER_SYMBYTES) == 0) mask |= 32u;
  if (verify(m_hash, m_dec, KYBER_SYMBYTES) == 0) mask |= 64u;
  results[gid] = mask;
}
