#define SLH_KEYPAIR_BYTES (SPX_PK_BYTES + SPX_SK_BYTES)
#define SLH_MSG_BYTES 32

__kernel void compute_keygen(__global const unsigned int *seeds,
                             __global unsigned int *keypairs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *seed_in =
      (const __global uint8_t *)(seeds + gid * (CRYPTO_SEEDBYTES / 4));
  __global uint8_t *kp_out =
      (__global uint8_t *)(keypairs + gid * (SLH_KEYPAIR_BYTES / 4));

  uint8_t seed[CRYPTO_SEEDBYTES];
  uint8_t pk[SPX_PK_BYTES];
  uint8_t sk[SPX_SK_BYTES];

  for (int i = 0; i < CRYPTO_SEEDBYTES; i++)
    seed[i] = seed_in[i];

  crypto_sign_seed_keypair(pk, sk, seed);

  for (int i = 0; i < SPX_PK_BYTES; i++)
    kp_out[i] = pk[i];
  for (int i = 0; i < SPX_SK_BYTES; i++)
    kp_out[SPX_PK_BYTES + i] = sk[i];
}

__kernel void compute_sign(__global const unsigned int *sks,
                           __global const unsigned int *msgs,
                           __global const unsigned int *optrands,
                           __global unsigned int *sigs)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (SPX_SK_BYTES / 4));
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (SLH_MSG_BYTES / 4));
  const __global uint8_t *rnd_in =
      (const __global uint8_t *)(optrands + gid * (SPX_N / 4));
  __global uint8_t *sig_out =
      (__global uint8_t *)(sigs + gid * (SPX_BYTES / 4));

  uint8_t sk[SPX_SK_BYTES];
  uint8_t m_ext[SLH_MSG_BYTES + 2];
  uint8_t optrand[SPX_N];

  for (int i = 0; i < SPX_SK_BYTES; i++)
    sk[i] = sk_in[i];
  /* FIPS 205 pure SLH-DSA with empty context: M' = 0x00 || 0x00 || M */
  m_ext[0] = 0;
  m_ext[1] = 0;
  for (int i = 0; i < SLH_MSG_BYTES; i++)
    m_ext[2 + i] = msg_in[i];
  for (int i = 0; i < SPX_N; i++)
    optrand[i] = rnd_in[i];

  /* Stream signature chunks to __global to avoid 17 KB private stack buffer */
  spx_ctx ctx;
  const uint8_t *sk_prf = sk + SPX_N;
  const uint8_t *pk = sk + 2 * SPX_N;
  uint8_t R[SPX_N];
  uint8_t mhash[SPX_FORS_MSG_BYTES];
  uint8_t root[SPX_N];
  uint64_t tree;
  uint32_t idx_leaf;
  uint32_t wots_addr[8] = {0};
  uint32_t tree_addr[8] = {0};

  memcpy(ctx.sk_seed, sk, SPX_N);
  memcpy(ctx.pub_seed, pk, SPX_N);
  initialize_hash_function(&ctx);

  set_type(wots_addr, SPX_ADDR_TYPE_WOTS);
  set_type(tree_addr, SPX_ADDR_TYPE_HASHTREE);

  gen_message_random(R, sk_prf, optrand, m_ext, SLH_MSG_BYTES + 2, &ctx);
  for (int i = 0; i < SPX_N; i++)
    sig_out[i] = R[i];
  sig_out += SPX_N;

  hash_message(mhash, &tree, &idx_leaf, R, pk, m_ext, SLH_MSG_BYTES + 2, &ctx);

  set_tree_addr(wots_addr, tree);
  set_keypair_addr(wots_addr, idx_leaf);

  {
    uint8_t fors_buf[SPX_FORS_BYTES];
    fors_sign(fors_buf, root, mhash, &ctx, wots_addr);
    for (int i = 0; i < SPX_FORS_BYTES; i++)
      sig_out[i] = fors_buf[i];
    sig_out += SPX_FORS_BYTES;
  }

  {
    uint8_t layer_buf[SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N];
    for (unsigned int i = 0; i < SPX_D; i++) {
      set_layer_addr(tree_addr, i);
      set_tree_addr(tree_addr, tree);

      copy_subtree_addr(wots_addr, tree_addr);
      set_keypair_addr(wots_addr, idx_leaf);

      merkle_sign(layer_buf, root, &ctx, wots_addr, tree_addr, idx_leaf);
      for (int j = 0; j < SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N; j++)
        sig_out[j] = layer_buf[j];
      sig_out += SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N;

      idx_leaf = (uint32_t)(tree & ((1u << SPX_TREE_HEIGHT) - 1u));
      tree = tree >> SPX_TREE_HEIGHT;
    }
  }
}

/* Multi-pass Sign: splits FORS + 22 hypertree layers into short dispatches
 * so embedded GPUs with kernel watchdogs (e.g. Mali-G610) never time out,
 * while keeping all state resident in VRAM between layers.
 * state layout per thread (8 x uint32_t = 32 bytes):
 *   [0..3]: root[16]
 *   [4..5]: tree (uint64_t, lo/hi)
 *   [6]:    idx_leaf (uint32_t)
 *   [7]:    current layer index (0..SPX_D)
 */
__kernel void compute_sign_init(__global const unsigned int *sks,
                                __global const unsigned int *msgs,
                                __global const unsigned int *optrands,
                                __global unsigned int *sigs,
                                __global unsigned int *states)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (SPX_SK_BYTES / 4));
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (SLH_MSG_BYTES / 4));
  const __global uint8_t *rnd_in =
      (const __global uint8_t *)(optrands + gid * (SPX_N / 4));
  __global uint8_t *sig_out =
      (__global uint8_t *)(sigs + gid * (SPX_BYTES / 4));
  __global unsigned int *st = states + gid * 8;

  uint8_t sk[SPX_SK_BYTES];
  uint8_t m_ext[SLH_MSG_BYTES + 2];
  uint8_t optrand[SPX_N];

  for (int i = 0; i < SPX_SK_BYTES; i++)
    sk[i] = sk_in[i];
  m_ext[0] = 0;
  m_ext[1] = 0;
  for (int i = 0; i < SLH_MSG_BYTES; i++)
    m_ext[2 + i] = msg_in[i];
  for (int i = 0; i < SPX_N; i++)
    optrand[i] = rnd_in[i];

  spx_ctx ctx;
  const uint8_t *sk_prf = sk + SPX_N;
  const uint8_t *pk = sk + 2 * SPX_N;
  uint8_t R[SPX_N];
  uint8_t mhash[SPX_FORS_MSG_BYTES];
  uint8_t root[SPX_N];
  uint64_t tree;
  uint32_t idx_leaf;
  uint32_t wots_addr[8] = {0};

  memcpy(ctx.sk_seed, sk, SPX_N);
  memcpy(ctx.pub_seed, pk, SPX_N);
  initialize_hash_function(&ctx);

  set_type(wots_addr, SPX_ADDR_TYPE_WOTS);

  gen_message_random(R, sk_prf, optrand, m_ext, SLH_MSG_BYTES + 2, &ctx);
  for (int i = 0; i < SPX_N; i++)
    sig_out[i] = R[i];
  sig_out += SPX_N;

  hash_message(mhash, &tree, &idx_leaf, R, pk, m_ext, SLH_MSG_BYTES + 2, &ctx);

  set_tree_addr(wots_addr, tree);
  set_keypair_addr(wots_addr, idx_leaf);

  {
    uint8_t fors_buf[SPX_FORS_BYTES];
    fors_sign(fors_buf, root, mhash, &ctx, wots_addr);
    for (int i = 0; i < SPX_FORS_BYTES; i++)
      sig_out[i] = fors_buf[i];
  }

  __global uint8_t *st_root = (__global uint8_t *)st;
  for (int i = 0; i < SPX_N; i++)
    st_root[i] = root[i];
  st[4] = (unsigned int)(tree & 0xFFFFFFFFUL);
  st[5] = (unsigned int)(tree >> 32);
  st[6] = (unsigned int)idx_leaf;
  st[7] = 0u;
}

__kernel void compute_sign_layer(__global const unsigned int *sks,
                                 __global unsigned int *sigs,
                                 __global unsigned int *states)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *sk_in =
      (const __global uint8_t *)(sks + gid * (SPX_SK_BYTES / 4));
  __global unsigned int *st = states + gid * 8;
  __global uint8_t *st_root = (__global uint8_t *)st;

  uint32_t layer = st[7];
  uint64_t tree = ((uint64_t)st[5] << 32) | (uint64_t)st[4];
  uint32_t idx_leaf = st[6];

  uint8_t sk[SPX_SK_BYTES];
  uint8_t root[SPX_N];
  for (int i = 0; i < SPX_SK_BYTES; i++)
    sk[i] = sk_in[i];
  for (int i = 0; i < SPX_N; i++)
    root[i] = st_root[i];

  spx_ctx ctx;
  memcpy(ctx.sk_seed, sk, SPX_N);
  memcpy(ctx.pub_seed, sk + 2 * SPX_N, SPX_N);
  initialize_hash_function(&ctx);

  uint32_t wots_addr[8] = {0};
  uint32_t tree_addr[8] = {0};
  set_type(wots_addr, SPX_ADDR_TYPE_WOTS);
  set_type(tree_addr, SPX_ADDR_TYPE_HASHTREE);

  set_layer_addr(tree_addr, layer);
  set_tree_addr(tree_addr, tree);
  copy_subtree_addr(wots_addr, tree_addr);
  set_keypair_addr(wots_addr, idx_leaf);

  uint8_t layer_buf[SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N];
  merkle_sign(layer_buf, root, &ctx, wots_addr, tree_addr, idx_leaf);

  size_t layer_stride = SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N;
  __global uint8_t *sig_out =
      (__global uint8_t *)(sigs + gid * (SPX_BYTES / 4)) +
      SPX_N + SPX_FORS_BYTES + (size_t)layer * layer_stride;
  for (size_t j = 0; j < layer_stride; j++)
    sig_out[j] = layer_buf[j];

  idx_leaf = (uint32_t)(tree & ((1u << SPX_TREE_HEIGHT) - 1u));
  tree = tree >> SPX_TREE_HEIGHT;

  for (int i = 0; i < SPX_N; i++)
    st_root[i] = root[i];
  st[4] = (unsigned int)(tree & 0xFFFFFFFFUL);
  st[5] = (unsigned int)(tree >> 32);
  st[6] = (unsigned int)idx_leaf;
  st[7] = layer + 1u;
}

__kernel void compute_verify(__global const unsigned int *pks,
                             __global const unsigned int *msgs,
                             __global const unsigned int *sigs,
                             __global unsigned int *results)
{
  size_t gid = get_global_id(0);
  const __global uint8_t *pk_in =
      (const __global uint8_t *)(pks + gid * (SPX_PK_BYTES / 4));
  const __global uint8_t *msg_in =
      (const __global uint8_t *)(msgs + gid * (SLH_MSG_BYTES / 4));
  const __global uint8_t *sig_in =
      (const __global uint8_t *)(sigs + gid * (SPX_BYTES / 4));

  uint8_t pk[SPX_PK_BYTES];
  uint8_t m_ext[SLH_MSG_BYTES + 2];

  for (int i = 0; i < SPX_PK_BYTES; i++)
    pk[i] = pk_in[i];
  m_ext[0] = 0;
  m_ext[1] = 0;
  for (int i = 0; i < SLH_MSG_BYTES; i++)
    m_ext[2 + i] = msg_in[i];

  /* Stream signature chunks from __global to avoid 17 KB private stack buffer */
  spx_ctx ctx;
  const uint8_t *pub_root = pk + SPX_N;
  uint8_t R[SPX_N];
  uint8_t mhash[SPX_FORS_MSG_BYTES];
  uint8_t wots_pk[SPX_WOTS_BYTES];
  uint8_t root[SPX_N];
  uint8_t leaf[SPX_N];
  uint64_t tree;
  uint32_t idx_leaf;
  uint32_t wots_addr[8] = {0};
  uint32_t tree_addr[8] = {0};
  uint32_t wots_pk_addr[8] = {0};

  memcpy(ctx.pub_seed, pk, SPX_N);
  initialize_hash_function(&ctx);

  set_type(wots_addr, SPX_ADDR_TYPE_WOTS);
  set_type(tree_addr, SPX_ADDR_TYPE_HASHTREE);
  set_type(wots_pk_addr, SPX_ADDR_TYPE_WOTSPK);

  for (int i = 0; i < SPX_N; i++)
    R[i] = sig_in[i];
  sig_in += SPX_N;

  hash_message(mhash, &tree, &idx_leaf, R, pk, m_ext, SLH_MSG_BYTES + 2, &ctx);

  set_tree_addr(wots_addr, tree);
  set_keypair_addr(wots_addr, idx_leaf);

  {
    uint8_t fors_buf[SPX_FORS_BYTES];
    for (int i = 0; i < SPX_FORS_BYTES; i++)
      fors_buf[i] = sig_in[i];
    sig_in += SPX_FORS_BYTES;
    fors_pk_from_sig(root, fors_buf, mhash, &ctx, wots_addr);
  }

  {
    uint8_t layer_buf[SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N];
    for (unsigned int i = 0; i < SPX_D; i++) {
      set_layer_addr(tree_addr, i);
      set_tree_addr(tree_addr, tree);

      copy_subtree_addr(wots_addr, tree_addr);
      set_keypair_addr(wots_addr, idx_leaf);
      copy_keypair_addr(wots_pk_addr, wots_addr);

      for (int j = 0; j < SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N; j++)
        layer_buf[j] = sig_in[j];
      sig_in += SPX_WOTS_BYTES + SPX_TREE_HEIGHT * SPX_N;

      wots_pk_from_sig(wots_pk, layer_buf, root, &ctx, wots_addr);
      thash(leaf, wots_pk, SPX_WOTS_LEN, &ctx, wots_pk_addr);
      compute_root(root, leaf, idx_leaf, 0, layer_buf + SPX_WOTS_BYTES,
                   SPX_TREE_HEIGHT, &ctx, tree_addr);

      idx_leaf = (uint32_t)(tree & ((1u << SPX_TREE_HEIGHT) - 1u));
      tree = tree >> SPX_TREE_HEIGHT;
    }
  }

  int rc = memcmp(root, pub_root, SPX_N);
  results[gid] = (rc == 0) ? 1u : 0u;
}
