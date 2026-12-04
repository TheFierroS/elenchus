/* Ghidra's decompiler C, for Elenchus claims (dialect "ghidra").
 *
 * Types are the sizes Ghidra gives them for a 64-bit Windows program:
 * `long` and `ulong` are 4 bytes there, as in the binary's own C. The
 * helper operations follow Ghidra's p-code: CONCATxy joins an x-byte high
 * part and a y-byte low part; SUBxy(v, n) takes y bytes of the x-byte v
 * from byte n; ZEXTxy and SEXTxy extend x bytes to y; CARRYx, SCARRYx and
 * SBORROWx are the unsigned carry and the signed overflow of an x-byte add
 * or subtract. Written for Elenchus; not Ghidra's own file.
 */
#ifndef ELENCHUS_GHIDRA_H
#define ELENCHUS_GHIDRA_H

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

typedef unsigned char undefined;
typedef unsigned char undefined1;
typedef unsigned short undefined2;
typedef unsigned int undefined3;
typedef unsigned int undefined4;
typedef unsigned long long undefined5;
typedef unsigned long long undefined6;
typedef unsigned long long undefined7;
typedef unsigned long long undefined8;
typedef unsigned __int128 undefined16;

typedef unsigned char byte;
typedef signed char sbyte;
typedef short sword;
typedef int sdword;
typedef long long sqword;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned short word;
typedef unsigned int uint;
typedef unsigned int dword;
typedef unsigned long ulong;
typedef long long longlong;
typedef unsigned long long ulonglong;
typedef unsigned long long qword;
typedef unsigned int uint3;
typedef unsigned long long uint5;
typedef unsigned long long uint6;
typedef unsigned long long uint7;
typedef unsigned __int128 uint16;
typedef int int3;
typedef long long int5;
typedef long long int6;
typedef long long int7;
typedef __int128 int16;
typedef float float4;
typedef double float8;
typedef long double float10;
typedef unsigned short wchar16;
typedef unsigned int wchar32;
/* What a pointer to code points at: a function of any arguments,
 * called as (*(code *)p)(a, b), its value used or not (it is what RAX
 * holds after the call). Before C23 that is `()`; from C23 `()`
 * means no arguments (GCC 15's default), and `(...)` says it instead. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ > 201710L
typedef unsigned long long code(...);
#else
typedef unsigned long long code();
#endif
typedef void *pointer;
typedef unsigned int ImageBaseOffset32;    /* an RVA: 4 bytes */
/* bool is a keyword from C23, and <stdbool.h> may already define it. */
#if !defined(__cplusplus) && !defined(bool) && \
    (!defined(__STDC_VERSION__) || __STDC_VERSION__ <= 201710L)
typedef _Bool bool;
#define true 1
#define false 0
#endif

/* An x-byte unsigned value, as a type: U1 .. U16. */
#define ELENCHUS_U1 unsigned char
#define ELENCHUS_U2 unsigned short
#define ELENCHUS_U3 unsigned int
#define ELENCHUS_U4 unsigned int
#define ELENCHUS_U5 unsigned long long
#define ELENCHUS_U6 unsigned long long
#define ELENCHUS_U7 unsigned long long
#define ELENCHUS_U8 unsigned long long
#define ELENCHUS_U16 unsigned __int128
#define ELENCHUS_S1 signed char
#define ELENCHUS_S2 short
#define ELENCHUS_S4 int
#define ELENCHUS_S8 long long
#define ELENCHUS_S16 __int128

#define ELENCHUS_MASK(bytes, v) \
    ((unsigned __int128)(v) & ((((unsigned __int128)1) << (8 * (bytes))) - 1))
#define ELENCHUS_CONCAT(hi, lo, x, y) \
    ((ELENCHUS_MASK(x, hi) << (8 * (y))) | ELENCHUS_MASK(y, lo))

#define CONCAT11(a, b) ((ELENCHUS_U2)ELENCHUS_CONCAT(a, b, 1, 1))
#define CONCAT12(a, b) ((ELENCHUS_U3)ELENCHUS_CONCAT(a, b, 1, 2))
#define CONCAT13(a, b) ((ELENCHUS_U4)ELENCHUS_CONCAT(a, b, 1, 3))
#define CONCAT14(a, b) ((ELENCHUS_U5)ELENCHUS_CONCAT(a, b, 1, 4))
#define CONCAT15(a, b) ((ELENCHUS_U6)ELENCHUS_CONCAT(a, b, 1, 5))
#define CONCAT16(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 1, 6))
#define CONCAT17(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 1, 7))
#define CONCAT21(a, b) ((ELENCHUS_U3)ELENCHUS_CONCAT(a, b, 2, 1))
#define CONCAT22(a, b) ((ELENCHUS_U4)ELENCHUS_CONCAT(a, b, 2, 2))
#define CONCAT23(a, b) ((ELENCHUS_U5)ELENCHUS_CONCAT(a, b, 2, 3))
#define CONCAT24(a, b) ((ELENCHUS_U6)ELENCHUS_CONCAT(a, b, 2, 4))
#define CONCAT25(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 2, 5))
#define CONCAT26(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 2, 6))
#define CONCAT31(a, b) ((ELENCHUS_U4)ELENCHUS_CONCAT(a, b, 3, 1))
#define CONCAT32(a, b) ((ELENCHUS_U5)ELENCHUS_CONCAT(a, b, 3, 2))
#define CONCAT33(a, b) ((ELENCHUS_U6)ELENCHUS_CONCAT(a, b, 3, 3))
#define CONCAT34(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 3, 4))
#define CONCAT35(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 3, 5))
#define CONCAT41(a, b) ((ELENCHUS_U5)ELENCHUS_CONCAT(a, b, 4, 1))
#define CONCAT42(a, b) ((ELENCHUS_U6)ELENCHUS_CONCAT(a, b, 4, 2))
#define CONCAT43(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 4, 3))
#define CONCAT44(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 4, 4))
#define CONCAT51(a, b) ((ELENCHUS_U6)ELENCHUS_CONCAT(a, b, 5, 1))
#define CONCAT52(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 5, 2))
#define CONCAT53(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 5, 3))
#define CONCAT61(a, b) ((ELENCHUS_U7)ELENCHUS_CONCAT(a, b, 6, 1))
#define CONCAT62(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 6, 2))
#define CONCAT71(a, b) ((ELENCHUS_U8)ELENCHUS_CONCAT(a, b, 7, 1))
#define CONCAT88(a, b) ((ELENCHUS_U16)ELENCHUS_CONCAT(a, b, 8, 8))

/* SUBxy(v, n): y bytes of the x-byte value v, starting at byte n. */
#define ELENCHUS_SUB(v, n, y) ELENCHUS_MASK(y, ((unsigned __int128)(v)) >> (8 * (n)))
#define SUB21(v, n) ((ELENCHUS_U1)ELENCHUS_SUB(v, n, 1))
#define SUB41(v, n) ((ELENCHUS_U1)ELENCHUS_SUB(v, n, 1))
#define SUB42(v, n) ((ELENCHUS_U2)ELENCHUS_SUB(v, n, 2))
#define SUB43(v, n) ((ELENCHUS_U3)ELENCHUS_SUB(v, n, 3))
#define SUB81(v, n) ((ELENCHUS_U1)ELENCHUS_SUB(v, n, 1))
#define SUB82(v, n) ((ELENCHUS_U2)ELENCHUS_SUB(v, n, 2))
#define SUB84(v, n) ((ELENCHUS_U4)ELENCHUS_SUB(v, n, 4))
#define SUB161(v, n) ((ELENCHUS_U1)ELENCHUS_SUB(v, n, 1))
#define SUB162(v, n) ((ELENCHUS_U2)ELENCHUS_SUB(v, n, 2))
#define SUB164(v, n) ((ELENCHUS_U4)ELENCHUS_SUB(v, n, 4))
#define SUB168(v, n) ((ELENCHUS_U8)ELENCHUS_SUB(v, n, 8))

/* ZEXTxy and SEXTxy: x bytes extended to y, without and with the sign. */
#define ELENCHUS_ZEXT(v, x) ELENCHUS_MASK(x, v)
#define ELENCHUS_SEXT(v, x) \
    ((__int128)(ELENCHUS_MASK(x, v) << (128 - 8 * (x))) >> (128 - 8 * (x)))
#define ZEXT12(v) ((ELENCHUS_U2)ELENCHUS_ZEXT(v, 1))
#define ZEXT14(v) ((ELENCHUS_U4)ELENCHUS_ZEXT(v, 1))
#define ZEXT18(v) ((ELENCHUS_U8)ELENCHUS_ZEXT(v, 1))
#define ZEXT24(v) ((ELENCHUS_U4)ELENCHUS_ZEXT(v, 2))
#define ZEXT28(v) ((ELENCHUS_U8)ELENCHUS_ZEXT(v, 2))
#define ZEXT48(v) ((ELENCHUS_U8)ELENCHUS_ZEXT(v, 4))
#define ZEXT816(v) ((ELENCHUS_U16)ELENCHUS_ZEXT(v, 8))
#define SEXT12(v) ((ELENCHUS_S2)ELENCHUS_SEXT(v, 1))
#define SEXT14(v) ((ELENCHUS_S4)ELENCHUS_SEXT(v, 1))
#define SEXT18(v) ((ELENCHUS_S8)ELENCHUS_SEXT(v, 1))
#define SEXT24(v) ((ELENCHUS_S4)ELENCHUS_SEXT(v, 2))
#define SEXT28(v) ((ELENCHUS_S8)ELENCHUS_SEXT(v, 2))
#define SEXT48(v) ((ELENCHUS_S8)ELENCHUS_SEXT(v, 4))
#define SEXT816(v) ((ELENCHUS_S16)ELENCHUS_SEXT(v, 8))

/* Carry and overflow of an add, borrow of a subtract, x bytes wide. */
#define ELENCHUS_CARRY(a, b, x) \
    ((ELENCHUS_MASK(x, a) + ELENCHUS_MASK(x, b)) >> (8 * (x)) != 0)
#define ELENCHUS_SCARRY(a, b, x) \
    ((ELENCHUS_SEXT(a, x) + ELENCHUS_SEXT(b, x)) != \
     ELENCHUS_SEXT(ELENCHUS_SEXT(a, x) + ELENCHUS_SEXT(b, x), x))
#define ELENCHUS_SBORROW(a, b, x) \
    ((ELENCHUS_SEXT(a, x) - ELENCHUS_SEXT(b, x)) != \
     ELENCHUS_SEXT(ELENCHUS_SEXT(a, x) - ELENCHUS_SEXT(b, x), x))
#define CARRY1(a, b) ELENCHUS_CARRY(a, b, 1)
#define CARRY2(a, b) ELENCHUS_CARRY(a, b, 2)
#define CARRY4(a, b) ELENCHUS_CARRY(a, b, 4)
#define CARRY8(a, b) ELENCHUS_CARRY(a, b, 8)
#define SCARRY1(a, b) ELENCHUS_SCARRY(a, b, 1)
#define SCARRY2(a, b) ELENCHUS_SCARRY(a, b, 2)
#define SCARRY4(a, b) ELENCHUS_SCARRY(a, b, 4)
#define SCARRY8(a, b) ELENCHUS_SCARRY(a, b, 8)
#define SBORROW1(a, b) ELENCHUS_SBORROW(a, b, 1)
#define SBORROW2(a, b) ELENCHUS_SBORROW(a, b, 2)
#define SBORROW4(a, b) ELENCHUS_SBORROW(a, b, 4)
#define SBORROW8(a, b) ELENCHUS_SBORROW(a, b, 8)

#define POPCOUNT(v) __builtin_popcountll((unsigned long long)(v))

/* Ghidra names a calling convention only where it is not the program's
 * default; on x64 there is one, so each means nothing here. */
#ifndef __fastcall
#define __fastcall
#endif
#ifndef __cdecl
#define __cdecl
#endif
#ifndef __stdcall
#define __stdcall
#endif
#ifndef __thiscall
#define __thiscall
#endif

#endif
