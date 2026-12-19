#pragma once

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal SHA-256 declaration kept under security.h so nv_direct.c builds unmodified. */
void security_sha256(const void *data, size_t len, uint8_t out_digest[32]);

#ifdef __cplusplus
}
#endif
