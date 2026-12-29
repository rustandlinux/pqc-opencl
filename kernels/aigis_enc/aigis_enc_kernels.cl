#define AIGIS_KEYPAIR_BYTES (PK_BYTES + SK_BYTES)

__kernel void compute_keygen(__global const unsigned int *seeds,
                             __global unsigned int *keypairs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *seed_in =
      (const __global uint8_t *)(seeds + gid * (2 * SEED_BYTES / 4));
  __global uint8_t *kp_out =
      (__global uint8_t *)(keypairs + gid * (AIGIS_KEYPAIR_BYTES / 4));

  uint8_t coins[2 * SEED_BYTES];
  uint8_t pk[PK_BYTES];
  uint8_t sk[SK_BYTES];

  for (int i = 0; i < 2 * SEED_BYTES; i++)
    coins[i] = seed_in[i];

  crypto_kem_keypair_internal(pk, sk, coins);

  for (int i = 0; i < PK_BYTES; i++)
    kp_out[i] = pk[i];
  for (int i = 0; i < SK_BYTES; i++)
    kp_out[PK_BYTES + i] = sk[i];
}

__kernel void compute_enc(__global const unsigned int *pks,
                          __global const unsigned int *coins,
                          __global unsigned int *cts,
                          __global unsigned int *sss)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *pk_in =
      (const __global uint8_t *)(pks + gid * (PK_BYTES / 4));
  const __global uint8_t *coin_in =
      (const __global uint8_t *)(coins + gid * (SEED_BYTES / 4));
  __global uint8_t *ct_out =
      (__global uint8_t *)(cts + gid * (CT_BYTES / 4));
  __global uint8_t *ss_out =
      (__global uint8_t *)(sss + gid * (SEED_BYTES / 4));

  uint8_t pk[PK_BYTES];
  uint8_t m_in[SEED_BYTES];
  uint8_t ct[CT_BYTES];
  uint8_t ss[SEED_BYTES];

  for (int i = 0; i < PK_BYTES; i++)
    pk[i] = pk_in[i];
  for (int i = 0; i < SEED_BYTES; i++)
    m_in[i] = coin_in[i];

  crypto_kem_enc_internal(ct, ss, pk, m_in);

  for (int i = 0; i < CT_BYTES; i++)
    ct_out[i] = ct[i];
  for (int i = 0; i < SEED_BYTES; i++)
    ss_out[i] = ss[i];
}

__kernel void compute_dec(__global const unsigned int *sks,
                          __global const unsigned int *cts,
                          __global unsigned int *sss)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (SK_BYTES / 4));
  const __global uint8_t *ct_in =
      (const __global uint8_t *)(cts + gid * (CT_BYTES / 4));
  __global uint8_t *ss_out =
      (__global uint8_t *)(sss + gid * (SEED_BYTES / 4));

  uint8_t sk[SK_BYTES];
  uint8_t ct[CT_BYTES];
  uint8_t ss[SEED_BYTES];

  for (int i = 0; i < SK_BYTES; i++)
    sk[i] = sk_in[i];
  for (int i = 0; i < CT_BYTES; i++)
    ct[i] = ct_in[i];

  crypto_kem_dec(ss, ct, sk);

  for (int i = 0; i < SEED_BYTES; i++)
    ss_out[i] = ss[i];
}

__kernel void verify_kem(__global const unsigned int *keypairs,
                         __global const unsigned int *coins,
                         __global unsigned int *results)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *kp =
      (const __global uint8_t *)(keypairs + gid * (AIGIS_KEYPAIR_BYTES / 4));
  const __global uint8_t *coin_in =
      (const __global uint8_t *)(coins + gid * (SEED_BYTES / 4));

  uint8_t pk[PK_BYTES];
  uint8_t sk[SK_BYTES];
  uint8_t m_in[SEED_BYTES];
  uint8_t ct[CT_BYTES];
  uint8_t ss_enc[SEED_BYTES];
  uint8_t ss_dec[SEED_BYTES];
  uint8_t ss_bad[SEED_BYTES];

  for (int i = 0; i < PK_BYTES; i++)
    pk[i] = kp[i];
  for (int i = 0; i < SK_BYTES; i++)
    sk[i] = kp[PK_BYTES + i];
  for (int i = 0; i < SEED_BYTES; i++)
    m_in[i] = coin_in[i];

  crypto_kem_enc_internal(ct, ss_enc, pk, m_in);
  int fail_ok = crypto_kem_dec_checked(ss_dec, ct, sk);

  int ss_match = (verify(ss_enc, ss_dec, SEED_BYTES) == 0);
  int ss_nonzero = 0;
  for (int i = 0; i < SEED_BYTES; i++)
    ss_nonzero |= (ss_enc[i] != 0);

  ct[0] ^= 0x01;
  int fail_tamper = crypto_kem_dec_checked(ss_bad, ct, sk);
  int tamper_diff = (verify(ss_enc, ss_bad, SEED_BYTES) != 0);

  unsigned int mask = 0;
  if (fail_ok == 0) mask |= 1u;
  if (ss_match) mask |= 2u;
  if (ss_nonzero) mask |= 4u;
  if (fail_tamper != 0) mask |= 8u;
  if (tamper_diff) mask |= 16u;
  results[gid] = mask;
}
