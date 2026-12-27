/* Packed versions of enc() and the coordinate check of verify() in roundbench.py.
 * Pass CFFI pointers to the same three PyNaCl/libsodium routines. One task
 * covers at most one repetition. The caller bounds and partitions the buffers.
 * Intended for the local, honest-input benchmark only.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef unsigned char byte;
typedef int (*bmul)(byte *, const byte *);
typedef int (*binop)(byte *, const byte *, const byte *);
static const byte identity[32] = {1}, zero[32] = {0};

static int base(bmul fn, byte *dest, const byte *x) {
    if (memcmp(x, zero, 32) != 0) return fn(dest, x);
    memcpy(dest, identity, 32);
    return 0;
}

/* op = -1 for encryption, 0 for Enc(T,U) == B, 1 for Enc(T,U) == B+C. */
API int pifel_block(bmul gen, binop mul, binop add, size_t n, int op,
                    const byte *y, const byte *x, const byte *r, byte *commit,
                    const byte *ct) {
    if (op < -1 || op > 1 || (op == 1 && !ct)) return -1;
    for (size_t i = 0; i < n; ++i, x += 32, r += 32, commit += 64) {
        byte t[32], u[32], enc[64], rhs[64];
        if (base(gen,enc,r) || base(gen,t,x)) return -2;
        if (!memcmp(r,zero,32)) memcpy(u,identity,32);
        else if (mul(u,r,y)) return -3;
        if (add(enc+32,t,u)) return -4;
        if (op == -1) memcpy(commit,enc,64);
        else if (!op) {
            if (memcmp(enc,commit,64)) return 1;
        } else {
            if (add(rhs,ct,commit) || add(rhs+32,ct+32,commit+32)) return -5;
            if (memcmp(enc,rhs,64)) return 1;
            ct += 64;
        }
    }
    return 0;
}