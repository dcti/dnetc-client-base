/* -*-C-*-
 *
 * Copyright distributed.net 2026 - All Rights Reserved
 * For use in distributed.net projects only.
 * Any other distribution or use of this source violates copyright.
 *
 * ---------------------------------------------------------------------
 * Unique core IDs.
 *
 * Every RC5-72 core has one ID, which is the same in all clients that
 * include the core, whatever their version, OS or CPU. The ID is what users
 * see and select (-bench, -test, "core=" in the .ini), what is saved in the
 * buffer files, and what is reported with finished work.
 *
 * Rules:
 *  - NEVER change or recycle an ID, even when its core is removed. Finished
 *    work stays tagged with it forever. Leave the #define in place and mark
 *    it "retired".
 *  - A new core gets the next free ID in the range of its architecture.
 *  - A core that is optimized or fixed keeps its ID (the client version tells
 *    the builds apart). A different implementation is a new core.
 *  - The same core in another assembler syntax (.osx.s/.gas.s/.toc.s,
 *    gnu/gccsdk) is the same core.
 *  - 0-49 are the old per-platform core numbers, which meant something else
 *    on every platform. Never assign them.
 *  - IDs must fit in 16 bits.
 *
 *
 * Do not use C++ style comments ('//') in this file.
 * ---------------------------------------------------------------------
*/
#ifndef __CORES_H__
#define __CORES_H__

#define CORE_ID_FIRST                   50  /* anything below is an old number */

/* ---------------- 50-99: x86 (32-bit) ---------------- */
#define CORE_R72_X86_SES_1              50
#define CORE_R72_X86_SES_2              51
#define CORE_R72_X86_DG_2               52
#define CORE_R72_X86_DG_3               53
#define CORE_R72_X86_DG_3A              54
#define CORE_R72_X86_SS_2               55
#define CORE_R72_X86_GO_2               56
#define CORE_R72_X86_SGP_3              57
#define CORE_R72_X86_MA_4               58
#define CORE_R72_X86_MMX_4              59
#define CORE_R72_X86_GO_2A              60
#define CORE_R72_X86_GO_2B              61
#define CORE_R72_X86_AVX2               62

/* ---------------- 100-149: amd64 ---------------- */
#define CORE_R72_AMD64_SNJL_3           100
#define CORE_R72_AMD64_KBE_3            101
#define CORE_R72_AMD64_GO_2C            102
#define CORE_R72_AMD64_GO_2D            103
#define CORE_R72_AMD64_AVX2             104
#define CORE_R72_AMD64_KS_SPMD          105
#define CORE_R72_AMD64_MIX_ZMM          106

/* ---------------- 150-199: ARM (32-bit) ---------------- */
#define CORE_R72_ARM_STRONGARM          150
#define CORE_R72_ARM_ARM7               151
#define CORE_R72_ARM_XSCALE             152

/* ---------------- 200-249: ARM64 ---------------- */
#define CORE_R72_ARM64_MONIKA_4         200
#define CORE_R72_ARM64_MONIKA_2         201
#define CORE_R72_ARM64_NEON_8X4         202
#define CORE_R72_ARM64_MIX_NEON         203
#define CORE_R72_ARM64_MIX_HYBRID       204

/* ---------------- 250-299: PowerPC ---------------- */
#define CORE_R72_PPC_MH_2               250
#define CORE_R72_PPC_KKS_2              251
#define CORE_R72_PPC_KKS_604E           252
#define CORE_R72_PPC_KKS_7400           253
#define CORE_R72_PPC_KKS_7450           254
#define CORE_R72_PPC_MH_1               255
#define CORE_R72_PPC_MH_1_604E          256
#define CORE_R72_PPC_KKS_970            257  /* disabled */

/* ---------------- 300-349: Cell BE ---------------- */
#define CORE_R72_CELL_V1_PPE            300
#define CORE_R72_CELL_V1_SPE            301

/* ---------------- 350-399: SPARC ---------------- */
#define CORE_R72_SPARC_KKS_2            350
#define CORE_R72_SPARC_ANBE_1           351
#define CORE_R72_SPARC_ANBE_2           352

/* ---------------- 400-449: 68K ---------------- */
#define CORE_R72_68K_MH_030             400
#define CORE_R72_68K_MH_040             401
#define CORE_R72_68K_MH_060             402

/* ---------------- 450-499: MIPS ---------------- */
#define CORE_R72_MIPS_2                 450

/* ---------------- 500-549: S/390x ---------------- */
#define CORE_R72_S390X_GCC32_4          500
#define CORE_R72_S390X_GCC32_2          501
#define CORE_R72_S390X_GCC32_1          502

/* ---------------- 550-599: generic (all CPUs) ---------------- */
#define CORE_R72_ANSI_4                 550
#define CORE_R72_ANSI_2                 551
#define CORE_R72_ANSI_1                 552

/* ---------------- 600-999: free, for new CPU architectures ---------------- */

/* ---------------- 1000-1049: ATI Stream ---------------- */
#define CORE_R72_STREAM_IL4             1000
#define CORE_R72_STREAM_IL4A            1001
#define CORE_R72_STREAM_IL4_2T          1002
#define CORE_R72_STREAM_IL4_1I          1003

/* ---------------- 1050-1099: CUDA ---------------- */
#define CORE_R72_CUDA_1_64              1050
#define CORE_R72_CUDA_1_128             1051
#define CORE_R72_CUDA_1_256             1052
#define CORE_R72_CUDA_2_64              1053
#define CORE_R72_CUDA_2_128             1054
#define CORE_R72_CUDA_2_256             1055
#define CORE_R72_CUDA_4_64              1056
#define CORE_R72_CUDA_4_128             1057
#define CORE_R72_CUDA_4_256             1058
#define CORE_R72_CUDA_1_64_BW           1059
#define CORE_R72_CUDA_1_64_S0           1060
#define CORE_R72_CUDA_1_64_S1           1061

/* ---------------- 1100-1149: OpenCL ---------------- */
#define CORE_R72_OPENCL_REF             1100
#define CORE_R72_OPENCL_1               1101
#define CORE_R72_OPENCL_2               1102
#define CORE_R72_OPENCL_4               1103

/* ---------------------------------------------------------------------- */

#endif /* __CORES_H__ */
