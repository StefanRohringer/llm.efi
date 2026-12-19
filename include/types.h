#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CACHE_LINE_BYTES 64
#define ALIGN_CACHE __attribute__((aligned(CACHE_LINE_BYTES)))
#define PACKED      __attribute__((packed))

static inline uint64_t align_up_u64(uint64_t val, uint64_t align) {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

/* Minimal freestanding string/memory primitives */
void *kmemset(void *dst, int c, size_t n);
void *kmemcpy(void *dst, const void *src, size_t n);
size_t kstrlen(const char *s);
int kstrcmp(const char *a, const char *b);
int kstrncmp(const char *a, const char *b, size_t n);
char *kstrcpy(char *dst, const char *src);
const char *kstrstr_ci(const char *haystack, const char *needle);

#ifdef __cplusplus
}
#endif
