#include "types.h"

void *kmemset(void *dst, int c, size_t n) {
    void *d = dst;
    size_t cnt = n;
    __asm__ volatile("cld; rep stosb"
                     : "+D"(d), "+c"(cnt)
                     : "a"((uint8_t)c)
                     : "memory");
    return dst;
}

void *kmemcpy(void *dst, const void *src, size_t n) {
    void *d = dst;
    const void *s = src;
    size_t cnt = n;
    __asm__ volatile("cld; rep movsb"
                     : "+D"(d), "+S"(s), "+c"(cnt)
                     :
                     : "memory");
    return dst;
}

/* Standard symbols required by GCC/G++ -O3 freestanding codegen */
void *memset(void *dst, int c, size_t n) { return kmemset(dst, c, n); }
void *memcpy(void *dst, const void *src, size_t n) { return kmemcpy(dst, src, n); }

void *memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
    return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

size_t kstrlen(const char *s) {
    if (!s) return 0;
    size_t len = 0;
    while (s[len]) len++;
    return len;
}

int kstrcmp(const char *a, const char *b) {
    while (*a && (*a == *b)) {
        a++;
        b++;
    }
    return (int)(uint8_t)*a - (int)(uint8_t)*b;
}

int kstrncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i] || a[i] == '\0' || b[i] == '\0') {
            return (int)(uint8_t)a[i] - (int)(uint8_t)b[i];
        }
    }
    return 0;
}

char *kstrcpy(char *dst, const char *src) {
    char *ret = dst;
    while ((*dst++ = *src++) != '\0') {}
    return ret;
}

static char to_lower_ascii(char c) {
    if (c >= 'A' && c <= 'Z') return (char)(c + ('a' - 'A'));
    return c;
}

const char *kstrstr_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle) return NULL;
    size_t nlen = kstrlen(needle);
    if (nlen == 0) return haystack;
    for (size_t i = 0; haystack[i] != '\0'; ++i) {
        size_t j = 0;
        while (j < nlen && haystack[i + j] != '\0' &&
               to_lower_ascii(haystack[i + j]) == to_lower_ascii(needle[j])) {
            j++;
        }
        if (j == nlen) return &haystack[i];
    }
    return NULL;
}
