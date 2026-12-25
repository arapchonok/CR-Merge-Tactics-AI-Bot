#include "textflag.h"
#include "go_asm.h"

// A row of the input matrix. H is a multiple of 32.
#define ROW $(const_H*4)

// func evalAVX(acc, a *float32, idx *int32, w *float32, n int, c *float32) float32
// c · max(0, acc + Σ w[k]·a[idx[k]]) over H units, 32 at a time.
TEXT ·evalAVX(SB), NOSPLIT, $0-52
	MOVQ   acc+0(FP), DI
	MOVQ   a+8(FP), SI
	MOVQ   idx+16(FP), DX
	MOVQ   w+24(FP), CX
	MOVQ   n+32(FP), R8
	MOVQ   c+40(FP), R9
	VXORPS Y15, Y15, Y15
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13
	XORQ   R10, R10

block:
	VMOVUPS (DI)(R10*1), Y0
	VMOVUPS 32(DI)(R10*1), Y1
	VMOVUPS 64(DI)(R10*1), Y2
	VMOVUPS 96(DI)(R10*1), Y3
	XORQ    R11, R11
	JMP     test

row:
	MOVLQSX      (DX)(R11*4), R12
	IMUL3Q       ROW, R12, R12
	ADDQ         R10, R12
	VBROADCASTSS (CX)(R11*4), Y4
	VFMADD231PS  (SI)(R12*1), Y4, Y0
	VFMADD231PS  32(SI)(R12*1), Y4, Y1
	VFMADD231PS  64(SI)(R12*1), Y4, Y2
	VFMADD231PS  96(SI)(R12*1), Y4, Y3
	INCQ         R11

test:
	CMPQ        R11, R8
	JLT         row
	VMAXPS      Y15, Y0, Y0
	VMAXPS      Y15, Y1, Y1
	VMAXPS      Y15, Y2, Y2
	VMAXPS      Y15, Y3, Y3
	VFMADD231PS (R9)(R10*1), Y0, Y10
	VFMADD231PS 32(R9)(R10*1), Y1, Y11
	VFMADD231PS 64(R9)(R10*1), Y2, Y12
	VFMADD231PS 96(R9)(R10*1), Y3, Y13
	ADDQ        $128, R10
	CMPQ        R10, ROW
	JLT         block

	VADDPS       Y11, Y10, Y10
	VADDPS       Y13, Y12, Y12
	VADDPS       Y12, Y10, Y10
	VEXTRACTF128 $1, Y10, X1
	VADDPS       X1, X10, X10
	VHADDPS      X10, X10, X10
	VHADDPS      X10, X10, X10
	VMOVSS       X10, ret+48(FP)
	VZEROUPPER
	RET

// func addAVX(acc, a *float32, idx *int32, w *float32, n int)
// acc += Σ w[k]·a[idx[k]]
TEXT ·addAVX(SB), NOSPLIT, $0-40
	MOVQ acc+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ idx+16(FP), DX
	MOVQ w+24(FP), CX
	MOVQ n+32(FP), R8
	XORQ R10, R10

ablock:
	VMOVUPS (DI)(R10*1), Y0
	VMOVUPS 32(DI)(R10*1), Y1
	VMOVUPS 64(DI)(R10*1), Y2
	VMOVUPS 96(DI)(R10*1), Y3
	XORQ    R11, R11
	JMP     atest

arow:
	MOVLQSX      (DX)(R11*4), R12
	IMUL3Q       ROW, R12, R12
	ADDQ         R10, R12
	VBROADCASTSS (CX)(R11*4), Y4
	VFMADD231PS  (SI)(R12*1), Y4, Y0
	VFMADD231PS  32(SI)(R12*1), Y4, Y1
	VFMADD231PS  64(SI)(R12*1), Y4, Y2
	VFMADD231PS  96(SI)(R12*1), Y4, Y3
	INCQ         R11

atest:
	CMPQ    R11, R8
	JLT     arow
	VMOVUPS Y0, (DI)(R10*1)
	VMOVUPS Y1, 32(DI)(R10*1)
	VMOVUPS Y2, 64(DI)(R10*1)
	VMOVUPS Y3, 96(DI)(R10*1)
	ADDQ    $128, R10
	CMPQ    R10, ROW
	JLT     ablock
	VZEROUPPER
	RET

// func stepAVX(a, d *float32, idx *int32, w *float32, n int)
// a[idx[k]] += w[k]·d
TEXT ·stepAVX(SB), NOSPLIT, $0-40
	MOVQ a+0(FP), SI
	MOVQ d+8(FP), DI
	MOVQ idx+16(FP), DX
	MOVQ w+24(FP), CX
	MOVQ n+32(FP), R8
	XORQ R11, R11
	JMP  stest

srow:
	MOVLQSX      (DX)(R11*4), R12
	IMUL3Q       ROW, R12, R12
	ADDQ         SI, R12
	VBROADCASTSS (CX)(R11*4), Y4
	XORQ         R10, R10

sblock:
	VMOVUPS     (R12)(R10*1), Y0
	VMOVUPS     32(R12)(R10*1), Y1
	VFMADD231PS (DI)(R10*1), Y4, Y0
	VFMADD231PS 32(DI)(R10*1), Y4, Y1
	VMOVUPS     Y0, (R12)(R10*1)
	VMOVUPS     Y1, 32(R12)(R10*1)
	ADDQ        $64, R10
	CMPQ        R10, ROW
	JLT         sblock
	INCQ        R11

stest:
	CMPQ R11, R8
	JLT  srow
	VZEROUPPER
	RET

// func cpuid(eax, ecx uint32) (a, b, c, d uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL eax+0(FP), AX
	MOVL ecx+4(FP), CX
	CPUID
	MOVL AX, a+8(FP)
	MOVL BX, b+12(FP)
	MOVL CX, c+16(FP)
	MOVL DX, d+20(FP)
	RET

// func xgetbv() uint32
TEXT ·xgetbv(SB), NOSPLIT, $0-4
	XORL CX, CX
	XGETBV
	MOVL AX, ret+0(FP)
	RET
