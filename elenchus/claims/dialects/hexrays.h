/* Hex-Rays' decompiler C, for Elenchus claims (dialect "hexrays").
 *
 * The fixed-size types and the helper macros its output uses, with the
 * sizes of a 64-bit Windows program. The part-of-a-value macros are
 * lvalues, as in the decompiler's own output (`LODWORD(v) = x;`): they
 * read and write through a pointer to the part, which is why the dialect
 * builds with -fno-strict-aliasing. Written for Elenchus from the
 * documented meaning of each name; not Hex-Rays' own defs.h.
 */
#ifndef ELENCHUS_HEXRAYS_H
#define ELENCHUS_HEXRAYS_H

/* A function of the binary, called at its address (EQ18): any arguments,
 * its value what RAX holds. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ > 201710L
typedef unsigned long long elenchus_code(...);
#else
typedef unsigned long long elenchus_code();
#endif

/* The C library's types a decompiler's output names. Only types: with
 * <stdio.h> included, MinGW's own inline printf, putchar and the like
 * were built into K and ran there - taking locks, reading the runtime's
 * globals, writing a character at a time - where the binary called the
 * library, and two true claims were refuted (EQ17). Undeclared, a
 * library function is called as the binary called it. */
#include <stddef.h>
#include <stdint.h>
typedef struct _iobuf FILE;

/* The Windows types a decompiler prints from the binary's imports, the
 * sizes windows.h gives them; a claim may still include windows.h. */
typedef unsigned char BYTE;
typedef unsigned short WORD;
typedef unsigned long DWORD;
typedef unsigned long long QWORD;
typedef int BOOL;
typedef unsigned int UINT;
typedef long LONG;
typedef unsigned long ULONG;
typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;
typedef unsigned long long ULONG_PTR;
typedef unsigned long long SIZE_T;
typedef void *HANDLE;
typedef void *PVOID;
typedef void *LPVOID;
typedef const char *LPCSTR;
typedef char *LPSTR;
typedef const unsigned short *LPCWSTR;
typedef unsigned short *LPWSTR;
typedef unsigned short WCHAR;

#ifndef __int8
#define __int8 char
#endif
#ifndef __int16
#define __int16 short
#endif
#ifndef __int32
#define __int32 int
#endif
#ifndef __int64
#define __int64 long long
#endif

typedef unsigned char _BYTE;
typedef unsigned short _WORD;
typedef unsigned int _DWORD;
typedef unsigned long long _QWORD;
typedef unsigned __int128 _OWORD;
typedef char _BOOL1;
typedef short _BOOL2;
typedef int _BOOL4;
typedef long long _BOOL8;
typedef void _UNKNOWN;
typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef unsigned long long uint64;
typedef signed char int8;
typedef short int16;
typedef int int32;
typedef long long int64;
/* bool is a keyword from C23, and <stdbool.h> may already define it. */
#if !defined(__cplusplus) && !defined(bool) && \
    (!defined(__STDC_VERSION__) || __STDC_VERSION__ <= 201710L)
typedef _Bool bool;
#define true 1
#define false 0
#endif

#ifndef __fastcall
#define __fastcall
#endif
#ifndef __cdecl
#define __cdecl
#endif
#ifndef __stdcall
#define __stdcall
#endif
#define __noreturn __attribute__((noreturn))

/* Parts of a value, as lvalues: byte n, word n, dword n. */
#define ELENCHUS_PART(type, x, n) (*((type *)&(x) + (n)))
#define BYTEn(x, n) ELENCHUS_PART(_BYTE, x, n)
#define WORDn(x, n) ELENCHUS_PART(_WORD, x, n)
#define DWORDn(x, n) ELENCHUS_PART(_DWORD, x, n)
#define LOBYTE(x) BYTEn(x, 0)
#define LOWORD(x) WORDn(x, 0)
#define LODWORD(x) DWORDn(x, 0)
#define HIBYTE(x) BYTEn(x, sizeof(x) - 1)
#define HIWORD(x) WORDn(x, sizeof(x) / 2 - 1)
#define HIDWORD(x) DWORDn(x, sizeof(x) / 4 - 1)
#define BYTE1(x) BYTEn(x, 1)
#define BYTE2(x) BYTEn(x, 2)
#define BYTE3(x) BYTEn(x, 3)
#define BYTE4(x) BYTEn(x, 4)
#define BYTE5(x) BYTEn(x, 5)
#define BYTE6(x) BYTEn(x, 6)
#define BYTE7(x) BYTEn(x, 7)
#define WORD1(x) WORDn(x, 1)
#define WORD2(x) WORDn(x, 2)
#define WORD3(x) WORDn(x, 3)
#define SLOBYTE(x) (*((signed char *)&(x)))
#define SHIBYTE(x) (*((signed char *)&(x) + sizeof(x) - 1))
#define SLOWORD(x) (*((short *)&(x)))
#define SHIWORD(x) (*((short *)&(x) + sizeof(x) / 2 - 1))
#define SLODWORD(x) (*((int *)&(x)))
#define SHIDWORD(x) (*((int *)&(x) + sizeof(x) / 4 - 1))

/* Two 32-bit halves as one 64-bit value. */
#define __PAIR64__(high, low) \
    (((unsigned long long)(unsigned int)(high) << 32) | (unsigned int)(low))
#define __SPAIR64__(high, low) ((long long)__PAIR64__(high, low))

/* Rotations, by the width of the type named. */
#define ELENCHUS_ROL(type, bits, v, n) \
    ((type)(((type)(v) << ((n) & ((bits) - 1))) | \
            ((type)(v) >> ((bits) - ((n) & ((bits) - 1))) % (bits))))
#define ELENCHUS_ROR(type, bits, v, n) \
    ((type)(((type)(v) >> ((n) & ((bits) - 1))) | \
            ((type)(v) << ((bits) - ((n) & ((bits) - 1))) % (bits))))
#define __ROL1__(v, n) ELENCHUS_ROL(unsigned char, 8, v, n)
#define __ROL2__(v, n) ELENCHUS_ROL(unsigned short, 16, v, n)
#define __ROL4__(v, n) ELENCHUS_ROL(unsigned int, 32, v, n)
#define __ROL8__(v, n) ELENCHUS_ROL(unsigned long long, 64, v, n)
#define __ROR1__(v, n) ELENCHUS_ROR(unsigned char, 8, v, n)
#define __ROR2__(v, n) ELENCHUS_ROR(unsigned short, 16, v, n)
#define __ROR4__(v, n) ELENCHUS_ROR(unsigned int, 32, v, n)
#define __ROR8__(v, n) ELENCHUS_ROR(unsigned long long, 64, v, n)

/* Carry and overflow flags of an add and a subtract. */
#define ELENCHUS_UMASK(v) ((unsigned long long)(v) & (sizeof(v) == 8 ? ~0ULL \
    : ((1ULL << ((8 * sizeof(v)) & 63)) - 1)))
#define __CFADD__(a, b) \
    (ELENCHUS_UMASK(a) + ELENCHUS_UMASK(b) < ELENCHUS_UMASK(a) || \
     (sizeof(a) < 8 && ((ELENCHUS_UMASK(a) + ELENCHUS_UMASK(b)) >> \
                        ((8 * sizeof(a)) & 63)) != 0))
#define __OFADD__(a, b) ({ __typeof__((a) + (b)) elenchus_r_; \
    __builtin_add_overflow((a), (b), &elenchus_r_); })
#define __OFSUB__(a, b) ({ __typeof__((a) - (b)) elenchus_r_; \
    __builtin_sub_overflow((a), (b), &elenchus_r_); })

#endif
