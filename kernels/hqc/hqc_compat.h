#ifndef HQC_OPENCL_COMPAT_H
#define HQC_OPENCL_COMPAT_H

/* Bridge PQClean shake256incctx to pqc-opencl shared kernels/common/keccak/fips202.c */
typedef struct {
    uint64_t ctx[26];
} shake256incctx;

#define hqc_shake256_inc_init(st)            shake256_inc_init((st)->ctx)
#define hqc_shake256_inc_absorb(st, in, len) shake256_inc_absorb((st)->ctx, (in), (len))
#define hqc_shake256_inc_finalize(st)        shake256_inc_finalize((st)->ctx)
#define hqc_shake256_inc_squeeze(out, l, st) shake256_inc_squeeze((out), (l), (st)->ctx)
#define hqc_shake256_inc_ctx_release(st)     do { (void)(st); } while (0)

#endif
