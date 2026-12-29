#ifndef PQC_OPENCL_COMPAT_H
#define PQC_OPENCL_COMPAT_H

#ifdef __OPENCL_VERSION__
typedef signed char int8_t;
typedef signed short int16_t;
typedef signed int int32_t;
typedef signed long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long uint64_t;

#define CL_CONST __constant
#define CL_NOINLINE __attribute__((noinline))
#define PQMAGIC_EXPORT
#ifndef GLOBAL_NAMESPACE
#define GLOBAL_NAMESPACE(s) pqmagic_##s
#endif

static inline void pqc_memcpy(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) {
    dst[i] = src[i];
  }
}

static inline void pqc_memmove(uint8_t *dst, const uint8_t *src, size_t n) {
  if (dst < src) {
    for (size_t i = 0; i < n; i++) {
      dst[i] = src[i];
    }
  } else if (dst > src) {
    for (size_t i = n; i > 0; i--) {
      dst[i - 1] = src[i - 1];
    }
  }
}

static inline void pqc_memset(uint8_t *dst, int val, size_t n) {
  for (size_t i = 0; i < n; i++) {
    dst[i] = (uint8_t)val;
  }
}

static inline int pqc_memcmp(const uint8_t *a, const uint8_t *b, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (a[i] != b[i]) {
      return (int)a[i] - (int)b[i];
    }
  }
  return 0;
}

#define memcpy(dst, src, n) pqc_memcpy((uint8_t *)(dst), (const uint8_t *)(src), (n))
#define memmove(dst, src, n) pqc_memmove((uint8_t *)(dst), (const uint8_t *)(src), (n))
#define memset(dst, val, n) pqc_memset((uint8_t *)(dst), (val), (n))
#define memcmp(a, b, n) pqc_memcmp((const uint8_t *)(a), (const uint8_t *)(b), (n))
#else
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define CL_CONST const
#define CL_NOINLINE
#define PQMAGIC_EXPORT
#endif

#endif
