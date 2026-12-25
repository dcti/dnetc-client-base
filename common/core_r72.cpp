/*
 * Copyright distributed.net 1998-2026 - All Rights Reserved
 * For use in distributed.net projects only.
 * Any other distribution or use of this source violates copyright.
*/

//#define TRACE

#include "cputypes.h"
#include "cores.h"     // CORE_R72_xxx, the unique core IDs
#include "client.h"    // MAXCPUS, Packet, FileHeader, Client class, etc
#include "baseincs.h"  // basic (even if port-specific) #includes
#include "problem.h"   // problem class
#include "cpucheck.h"  // cpu selection, GetTimesliceBaseline()
#include "logstuff.h"  // Log()/LogScreen()
#include "clicdata.h"  // GetContestNameFromID()
#include "bench.h"     // TBenchmark()
#include "selftest.h"  // SelfTest()
#include "selcore.h"   // keep prototypes in sync
#include "probman.h"   // GetManagedProblemCount()
#include "triggers.h"  // CheckExitRequestTriggerNoIO()
#include "util.h"      // TRACE_OUT, DNETC_UNUSED_*

#if defined(HAVE_RC5_72_CORES)

/* ======================================================================== */

/* A client has every core of its CPU by default. For a target that wants fewer,
   configure passes -DNO_<name in cores.h> for each core it leaves out. */

/* Cores that not every CPU can run need the core that replaces them, see
   apply_selcore_substitution_rules_rc572() */
#if (CLIENT_CPU == CPU_AMD64)
  #if defined(NO_CORE_R72_AMD64_AVX2) && \
      (!defined(NO_CORE_R72_AMD64_MIX_ZMM) || \
       (defined(USE_ISPC_CORE) && !defined(NO_CORE_R72_AMD64_KS_SPMD)))
    #error The AVX-512 cores need CORE_R72_AMD64_AVX2 as their substitute
  #endif
  #if defined(NO_CORE_R72_AMD64_GO_2D) && !defined(NO_CORE_R72_AMD64_AVX2)
    #error CORE_R72_AMD64_AVX2 needs CORE_R72_AMD64_GO_2D as its substitute
  #endif
#endif

/* ======================================================================== */

/* all the core prototypes
   note: we may have more prototypes here than cores in the client
   note2: if you need some 'cdecl' value define it in selcore.h to CDECL */

// These are the standard ANSI cores that are available for all platforms.
extern "C" s32 CDECL rc5_72_unit_func_ansi_4( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_ansi_2( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_ansi_1( RC5_72UnitWork *, u32 *, void * );

// These are (assembly-)optimized versions for each platform.
#if (CLIENT_CPU == CPU_X86) && !defined(HAVE_NO_NASM)
extern "C" s32 CDECL rc5_72_unit_func_ses( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_ses_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_dg_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_dg_3( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_dg_3a( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_ss_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_go_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_go_2a( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_go_2b( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_sgp_3( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_ma_4( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_mmx( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_avx2( RC5_72UnitWork *, u32 *, void *);
#elif (CLIENT_CPU == CPU_AMD64)
extern "C" s32 CDECL rc5_72_unit_func_snjl( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_kbe( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_go_2c( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_go_2d( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_avx2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_avx512z( RC5_72UnitWork *, u32 *, void *);
# if defined(USE_ISPC_CORE) && !defined(NO_CORE_R72_AMD64_KS_SPMD)
extern "C" s32 CDECL rc5_72_unit_func_ispc_16( RC5_72UnitWork *, u32 *, void *);
# endif
#elif (CLIENT_CPU == CPU_ARM)
extern "C" s32 rc5_72_unit_func_arm1( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 rc5_72_unit_func_arm2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 rc5_72_unit_func_arm3( RC5_72UnitWork *, u32 *, void *);
#elif (CLIENT_CPU == CPU_S390X)
extern "C" s32 rc5_72_unit_func_ansi_1_s390x_gcc32( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 rc5_72_unit_func_ansi_2_s390x_gcc32( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 rc5_72_unit_func_ansi_4_s390x_gcc32( RC5_72UnitWork *, u32 *, void *);
#elif (CLIENT_CPU == CPU_68K) && (defined(__GCC__) || defined(__GNUC__))
extern "C" s32 CDECL rc5_72_unit_func_060_mh_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_030_mh_1( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_040_mh_1( RC5_72UnitWork *, u32 *, void *);
#elif (CLIENT_CPU == CPU_POWERPC) && \
      (CLIENT_OS != OS_WIN32)
extern "C" s32 CDECL rc5_72_unit_func_ppc_mh_2( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_mh603e_addi( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_mh604e_addi( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_KKS2pipes( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_KKS604e( RC5_72UnitWork *, u32 *, void *);
# if defined(HAVE_ALTIVEC) /* OS+compiler support altivec */
extern "C" s32 CDECL rc5_72_unit_func_KKS7400( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_KKS7450( RC5_72UnitWork *, u32 *, void *);
extern "C" s32 CDECL rc5_72_unit_func_KKS970( RC5_72UnitWork *, u32 *, void *);
# endif
#elif (CLIENT_CPU == CPU_CELLBE)
extern "C" s32 CDECL rc5_72_unit_func_cellv1_spe( RC5_72UnitWork *, u32 *, void *);
# if defined(HAVE_ALTIVEC) /* OS+compiler support altivec */
extern "C" s32 CDECL rc5_72_unit_func_cellv1_ppe( RC5_72UnitWork *, u32 *, void *);
# endif
#elif (CLIENT_CPU == CPU_SPARC)
extern "C" s32 CDECL rc5_72_unit_func_KKS_2 ( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_anbe_1( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_anbe_2( RC5_72UnitWork *, u32 *, void * );
#elif (CLIENT_CPU == CPU_MIPS)
extern "C" s32 CDECL rc5_72_unit_func_MIPS_2 ( RC5_72UnitWork *, u32 *, void * );
#elif (CLIENT_CPU == CPU_CUDA)
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_64( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_128( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_256( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_2_64( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_2_128( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_2_256( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_4_64( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_4_128( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_4_256( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_64_bw( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_64_s0( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_cuda_1_64_s1( RC5_72UnitWork *, u32 *, void * );
#elif (CLIENT_CPU == CPU_ATI_STREAM)
extern "C" s32 CDECL rc5_72_unit_func_il4_nand( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_il4a_nand( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_il4_2t( RC5_72UnitWork *, u32 *, void * );
extern "C" s32 CDECL rc5_72_unit_func_il4_1i (RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
#elif (CLIENT_CPU == CPU_OPENCL)
extern "C" s32 rc5_72_unit_func_ocl_ref (RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_ocl_1pipe (RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_ocl_2pipe (RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_ocl_4pipe (RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
#elif (CLIENT_CPU == CPU_ARM64)
extern "C" s32 rc5_72_unit_func_monika_4pipe(RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_monika_2pipe(RC5_72UnitWork *rc5_72unitwork, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_neon_8x4(RC5_72UnitWork *w, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_neon_mix(RC5_72UnitWork *w, u32 *iterations, void *);
extern "C" s32 rc5_72_unit_func_neon_hyb(RC5_72UnitWork *w, u32 *iterations, void *);
#endif


/* ======================================================================== */

int InitializeCoreTable_rc572(int /*first_time*/)
{
  /* rc5-72 does not require any initialization */
  return 0;
}

void DeinitializeCoreTable_rc572()
{
  /* rc5-72 does not require any initialization */
}

/* ======================================================================== */


struct r72core
{
  int id;                 /* CORE_R72_xxx from cores.h */
  const char *name;
  gen_72_func *func;
  int pipeline_count;
};

/*
 Main table of rc5-72 cores. Each row lists the core's unique ID,
 human-readable name, the function prototype, and the pipeline count. Order
 only matters for display and for the order of tests and benchmarks. A core
 that isn't compiled in must not be listed.

 To add a core: assign it an ID in cores.h, add the prototype above, the line
 below, and the source to configure (and makefile.vc etc). Only cores that a
 target can leave out need the #if !defined(NO_CORE_R72_xxx).

 When selecting names, describe how (what optimization) they are different
 from their predecessor(s). If only one core, use the obvious "MIPS optimized"
 or similar.
*/
static const struct r72core r72cores[] =
/* ================================================================== */
{
  #if (CLIENT_CPU == CPU_X86)
      #if !defined(HAVE_NO_NASM)
      { CORE_R72_X86_SES_1,         "SES 1-pipe",                      rc5_72_unit_func_ses, 1 },
      { CORE_R72_X86_SES_2,         "SES 2-pipe",                      rc5_72_unit_func_ses_2, 2 },
      { CORE_R72_X86_DG_2,          "DG 2-pipe",                       rc5_72_unit_func_dg_2, 2 },
      { CORE_R72_X86_DG_3,          "DG 3-pipe",                       rc5_72_unit_func_dg_3, 3 },
      { CORE_R72_X86_DG_3A,         "DG 3-pipe alt",                   rc5_72_unit_func_dg_3a, 3 },
      { CORE_R72_X86_SS_2,          "SS 2-pipe",                       rc5_72_unit_func_ss_2, 2 },
      { CORE_R72_X86_GO_2,          "GO 2-pipe",                       rc5_72_unit_func_go_2, 2 },
      { CORE_R72_X86_SGP_3,         "SGP 3-pipe",                      rc5_72_unit_func_sgp_3, 3 },
      { CORE_R72_X86_MA_4,          "MA 4-pipe",                       rc5_72_unit_func_ma_4, 4 },
      { CORE_R72_X86_MMX_4,         "MMX 4-pipe",                      rc5_72_unit_func_mmx, 4 },
      { CORE_R72_X86_GO_2A,         "GO 2-pipe alt",                   rc5_72_unit_func_go_2a, 2 },
      { CORE_R72_X86_GO_2B,         "GO 2-pipe b",                     rc5_72_unit_func_go_2b, 2 },
      { CORE_R72_X86_AVX2,          "YK/RT AVX2",                      rc5_72_unit_func_avx2, 8 },
      #else /* no nasm -> only ansi cores */
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
      #endif
  #elif (CLIENT_CPU == CPU_AMD64)
      #if !defined(NO_CORE_R72_AMD64_SNJL_3)
      { CORE_R72_AMD64_SNJL_3,      "SNJL 3-pipe",                     rc5_72_unit_func_snjl, 3 },
      #endif
      #if !defined(NO_CORE_R72_AMD64_KBE_3)
      { CORE_R72_AMD64_KBE_3,       "KBE-64 3-pipe",                   rc5_72_unit_func_kbe, 3 },
      #endif
      #if !defined(NO_CORE_R72_AMD64_GO_2C)
      { CORE_R72_AMD64_GO_2C,       "GO 2-pipe c",                     rc5_72_unit_func_go_2c, 2 },
      #endif
      #if !defined(NO_CORE_R72_AMD64_GO_2D)
      { CORE_R72_AMD64_GO_2D,       "GO 2-pipe d",                     rc5_72_unit_func_go_2d, 2 },
      #endif
      #if !defined(NO_CORE_R72_AMD64_AVX2)
      { CORE_R72_AMD64_AVX2,        "YK AVX2",                         rc5_72_unit_func_avx2, 16 },
      #endif
      #if defined(USE_ISPC_CORE) && !defined(NO_CORE_R72_AMD64_KS_SPMD)
      { CORE_R72_AMD64_KS_SPMD,     "KS SPMD",                         rc5_72_unit_func_ispc_16, 16 },
      #endif
      #if !defined(NO_CORE_R72_AMD64_MIX_ZMM)
      { CORE_R72_AMD64_MIX_ZMM,     "MIX ZMM",                         rc5_72_unit_func_avx512z, 64 },  /* 4 x 16 */
      #endif
  #elif (CLIENT_CPU == CPU_ARM)
      { CORE_R72_ARM_STRONGARM,     "StrongARM 1-pipe",                rc5_72_unit_func_arm1, 1 },
      { CORE_R72_ARM_ARM7,          "ARM 2/3/6/7 1-pipe",              rc5_72_unit_func_arm2, 1 },
      { CORE_R72_ARM_XSCALE,        "XScale 1-pipe",                   rc5_72_unit_func_arm3, 1 },
  #elif (CLIENT_CPU == CPU_ARM64)
      #if !defined(NO_CORE_R72_ANSI_4)
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      #endif
      #if !defined(NO_CORE_R72_ANSI_2)
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      #endif
      #if !defined(NO_CORE_R72_ANSI_1)
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
      #endif
      #if !defined(NO_CORE_R72_ARM64_MONIKA_4)
      { CORE_R72_ARM64_MONIKA_4,    "KS-MONIKA 4-pipe",                rc5_72_unit_func_monika_4pipe, 4 },
      #endif
      #if !defined(NO_CORE_R72_ARM64_MONIKA_2)
      { CORE_R72_ARM64_MONIKA_2,    "KS-MONIKA 2-pipe",                rc5_72_unit_func_monika_2pipe, 2 },
      #endif
      #if !defined(NO_CORE_R72_ARM64_NEON_8X4)
      { CORE_R72_ARM64_NEON_8X4,    "NEON 8x4",                        rc5_72_unit_func_neon_8x4, 32 },
      #endif
      #if !defined(NO_CORE_R72_ARM64_MIX_NEON)
      { CORE_R72_ARM64_MIX_NEON,    "MIX NEON",                        rc5_72_unit_func_neon_mix, 32 },
      #endif
      #if !defined(NO_CORE_R72_ARM64_MIX_HYBRID)
      { CORE_R72_ARM64_MIX_HYBRID,  "MIX NEON HYBRID",                 rc5_72_unit_func_neon_hyb, 16 },
      #endif
  #elif (CLIENT_CPU == CPU_S390X)
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
      { CORE_R72_S390X_GCC32_4,     "ANSI 4-pipe gcc32",               rc5_72_unit_func_ansi_4_s390x_gcc32, 4 },
      { CORE_R72_S390X_GCC32_2,     "ANSI 2-pipe gcc32",               rc5_72_unit_func_ansi_2_s390x_gcc32, 2 },
      { CORE_R72_S390X_GCC32_1,     "ANSI 1-pipe gcc32",               rc5_72_unit_func_ansi_1_s390x_gcc32, 1 },
  #elif (CLIENT_CPU == CPU_68K) && (defined(__GCC__) || defined(__GNUC__))
      { CORE_R72_68K_MH_030,        "MH 1-pipe 68020/030",             rc5_72_unit_func_030_mh_1, 1 },
      { CORE_R72_68K_MH_040,        "MH 1-pipe 68000/040",             rc5_72_unit_func_040_mh_1, 1 },
      { CORE_R72_68K_MH_060,        "MH 2-pipe 68060",                 rc5_72_unit_func_060_mh_2, 2 },
  #elif (CLIENT_CPU == CPU_POWERPC) && (CLIENT_OS != OS_WIN32)
      /* gas, TOC and OSX formats */
      { CORE_R72_PPC_MH_2,          "MH 2-pipe",                       rc5_72_unit_func_ppc_mh_2, 2 },
      { CORE_R72_PPC_KKS_2,         "KKS 2-pipe",                      rc5_72_unit_func_KKS2pipes, 2 },
      { CORE_R72_PPC_KKS_604E,      "KKS 604e",                        rc5_72_unit_func_KKS604e, 2 },
      #if defined(HAVE_ALTIVEC)   /* gas and OSX format */
      { CORE_R72_PPC_KKS_7400,      "KKS 7400",                        rc5_72_unit_func_KKS7400, 4 },
      { CORE_R72_PPC_KKS_7450,      "KKS 7450",                        rc5_72_unit_func_KKS7450, 4 },
      #endif
      { CORE_R72_PPC_MH_1,          "MH 1-pipe",                       rc5_72_unit_func_mh603e_addi, 1 },
      { CORE_R72_PPC_MH_1_604E,     "MH 1-pipe 604e",                  rc5_72_unit_func_mh604e_addi, 1 },
      #if 0     // Disabled (kakace), gas and OSX format, AltiVec only
      { CORE_R72_PPC_KKS_970,       "KKS 970",                         rc5_72_unit_func_KKS970, 4 },
      #endif
  #elif (CLIENT_CPU == CPU_CELLBE)
      #if defined(HAVE_ALTIVEC)
      { CORE_R72_CELL_V1_PPE,       "Cell v1 PPE",                     rc5_72_unit_func_cellv1_ppe, 4 },
      #endif
      { CORE_R72_CELL_V1_SPE,       "Cell v1 SPE",                     rc5_72_unit_func_cellv1_spe, 16 },
  #elif (CLIENT_CPU == CPU_SPARC)
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
      { CORE_R72_SPARC_KKS_2,       "KKS 2-pipe",                      rc5_72_unit_func_KKS_2, 2 },
      { CORE_R72_SPARC_ANBE_1,      "AnBe 1-pipe",                     rc5_72_unit_func_anbe_1, 1 },
      { CORE_R72_SPARC_ANBE_2,      "AnBe 2-pipe",                     rc5_72_unit_func_anbe_2, 2 },
  #elif (CLIENT_CPU == CPU_MIPS)
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
      { CORE_R72_MIPS_2,            "MIPS 2-pipe",                     rc5_72_unit_func_MIPS_2, 2 },
  #elif (CLIENT_CPU == CPU_CUDA)
      { CORE_R72_CUDA_1_64,         "CUDA 1-pipe 64-thd",              rc5_72_unit_func_cuda_1_64, 1 },
      { CORE_R72_CUDA_1_128,        "CUDA 1-pipe 128-thd",             rc5_72_unit_func_cuda_1_128, 1 },
      { CORE_R72_CUDA_1_256,        "CUDA 1-pipe 256-thd",             rc5_72_unit_func_cuda_1_256, 1 },
      { CORE_R72_CUDA_2_64,         "CUDA 2-pipe 64-thd",              rc5_72_unit_func_cuda_2_64, 2 },
      { CORE_R72_CUDA_2_128,        "CUDA 2-pipe 128-thd",             rc5_72_unit_func_cuda_2_128, 2 },
      { CORE_R72_CUDA_2_256,        "CUDA 2-pipe 256-thd",             rc5_72_unit_func_cuda_2_256, 2 },
      { CORE_R72_CUDA_4_64,         "CUDA 4-pipe 64-thd",              rc5_72_unit_func_cuda_4_64, 4 },
      { CORE_R72_CUDA_4_128,        "CUDA 4-pipe 128-thd",             rc5_72_unit_func_cuda_4_128, 4 },
      { CORE_R72_CUDA_4_256,        "CUDA 4-pipe 256-thd",             rc5_72_unit_func_cuda_4_256, 4 },
      { CORE_R72_CUDA_1_64_BW,      "CUDA 1-pipe 64-thd busy wait",    rc5_72_unit_func_cuda_1_64_bw, 1 },
      { CORE_R72_CUDA_1_64_S0,      "CUDA 1-pipe 64-thd sleep 100us",  rc5_72_unit_func_cuda_1_64_s0, 1 },
      { CORE_R72_CUDA_1_64_S1,      "CUDA 1-pipe 64-thd sleep dynamic", rc5_72_unit_func_cuda_1_64_s1, 1 },
  #elif (CLIENT_CPU == CPU_ATI_STREAM)
      { CORE_R72_STREAM_IL4,        "IL 4-pipe c",                     rc5_72_unit_func_il4_nand, 4 },
      { CORE_R72_STREAM_IL4A,       "IL 4-pipe c alt",                 rc5_72_unit_func_il4a_nand, 4 },
      { CORE_R72_STREAM_IL4_2T,     "IL 4-pipe 2 threads",             rc5_72_unit_func_il4_2t, 4 },
      { CORE_R72_STREAM_IL4_1I,     "IL 4-pipe cs-1",                  rc5_72_unit_func_il4_1i, 4 },
  #elif (CLIENT_CPU == CPU_OPENCL)
      #if !defined(NO_CORE_R72_OPENCL_REF)
      { CORE_R72_OPENCL_REF,        "CL ANSI 1-pipe",                  rc5_72_unit_func_ocl_ref, 1 },
      #endif
      #if !defined(NO_CORE_R72_OPENCL_1)
      { CORE_R72_OPENCL_1,          "CL 1-pipe",                       rc5_72_unit_func_ocl_1pipe, 1 },
      #endif
      #if !defined(NO_CORE_R72_OPENCL_2)
      { CORE_R72_OPENCL_2,          "CL 2-pipe",                       rc5_72_unit_func_ocl_2pipe, 2 },
      #endif
      #if !defined(NO_CORE_R72_OPENCL_4)
      { CORE_R72_OPENCL_4,          "CL 4-pipe",                       rc5_72_unit_func_ocl_4pipe, 4 },
      #endif
  #else
      { CORE_R72_ANSI_4,            "ANSI 4-pipe",                     rc5_72_unit_func_ansi_4, 4 },
      { CORE_R72_ANSI_2,            "ANSI 2-pipe",                     rc5_72_unit_func_ansi_2, 2 },
      { CORE_R72_ANSI_1,            "ANSI 1-pipe",                     rc5_72_unit_func_ansi_1, 1 },
  #endif
};
/* ================================================================== */

/* compile error if no cores are selected */
typedef char no_rc5_72_cores_selected[(sizeof(r72cores) > 0) ? 1 : -1];

#define R72CORE_COUNT  (sizeof(r72cores) / sizeof(r72cores[0]))

unsigned int corecount_for_contest_rc572()
{
  return (unsigned int)R72CORE_COUNT;
}

/* 'pos' is the position in the table, 0..corecount-1 */
int coreid_for_contest_rc572(unsigned int pos)
{
  return (pos < R72CORE_COUNT) ? r72cores[pos].id : -1;
}

const char *corename_for_contest_rc572(unsigned int pos)
{
  return (pos < R72CORE_COUNT) ? r72cores[pos].name : "";
}

/* -------------------------------------------------------------------- */

/*
** Core numbers here and below are IDs from cores.h, not table positions.
**
** Apply substitution according to the same rules enforced by
** selcoreSelectCore() [ie, return the cindex of the core actually used
** after applying appropriate OS/architecture/#define limitations to
** ensure the client doesn't crash]
**
** This is necessary when the list of cores is a superset of the
** cores supported by a particular build. For example, all x86 clients
** display the same core list for RC5, but as not all cores may be
** available in a particular client/build/environment, this function maps
** between the ones that aren't available to the next best ones that are.
**
** Note that we intentionally don't do very intensive validation here. That's
** selcoreGetSelectedCoreForContest()'s job when the user chooses to let
** the client auto-select. If the user has explicitly specified a core #,
** they have to live with the possibility that the choice will at some point
** no longer be optimal.
*/
int apply_selcore_substitution_rules_rc572(int cindex, int device)
{
  DNETC_UNUSED_PARAM(device); /* In most cases, except GPU */

#if (CLIENT_CPU == CPU_POWERPC)
  int have_vec = 0;

# if defined(HAVE_ALTIVEC)
  /* OS+compiler support altivec */
  have_vec = GetProcessorFeatureFlags() & CPU_F_ALTIVEC;
# endif

  if (!have_vec && cindex == CORE_R72_PPC_KKS_7400) /* KKS 7400 */
    cindex = CORE_R72_PPC_KKS_2;                    /* KKS 2pipes */
  if (!have_vec && cindex == CORE_R72_PPC_KKS_7450) /* KKS 7450 */
    cindex = CORE_R72_PPC_KKS_604E;                 /* KKS 604e */
  if (!have_vec && cindex == CORE_R72_PPC_KKS_970)  /* KKS 970 */
    cindex = CORE_R72_PPC_KKS_2;                    /* KKS 2pipes, see micro-bench in #3310 */

#elif (CLIENT_CPU == CPU_X86)
  {
    long det = GetProcessorType(1);
    unsigned flags = GetProcessorFeatureFlags();
    int have_3486 = (det >= 0 && (det & 0xff)==1);

    #if !defined(HAVE_NO_NASM)
      if (have_3486 && cindex != CORE_R72_X86_SES_1 && cindex != CORE_R72_X86_SES_2) /* dg-* cores use the bswap instr that's not available on 386 */
        cindex = CORE_R72_X86_SES_1; /* "SES 1-pipe" */
    #endif

    if ( (flags & (CPU_F_MMX | CPU_F_AMD_MMX_PLUS)) != (CPU_F_MMX | CPU_F_AMD_MMX_PLUS) &&
         (flags & (CPU_F_MMX | CPU_F_SSE))          != (CPU_F_MMX | CPU_F_SSE)              ) {
      if (cindex == CORE_R72_X86_GO_2 || cindex == CORE_R72_X86_GO_2B) {  /* GO2 and GO2-B cores requires extended MMX */
        cindex = CORE_R72_X86_SES_2; /* default core */
      }
    }

    if ((flags & (CPU_F_SSE | CPU_F_SSE2)) != (CPU_F_SSE | CPU_F_SSE2)) {
      if (cindex == CORE_R72_X86_MA_4) {  /* MA4 core requires SSE2 */
        cindex = CORE_R72_X86_SES_2; /* default core */
      }
    }

    if (!(flags & CPU_F_MMX)) {
      if (cindex == CORE_R72_X86_MMX_4) {  /* MMX core requires MMX */
        cindex = CORE_R72_X86_SES_2; /* default core */
      }
    }

    if (!(flags & CPU_F_AVX2) && cindex == CORE_R72_X86_AVX2) /* AVX2 core */
      cindex = CORE_R72_X86_SES_2;
  }
#elif (CLIENT_CPU == CPU_AMD64)
  {
    unsigned long flags = GetProcessorFeatureFlags();

    if (!(flags & CPU_F_AVX512) && cindex == CORE_R72_AMD64_MIX_ZMM) /* MIX ZMM */
      cindex = CORE_R72_AMD64_AVX2;
    #if defined(USE_ISPC_CORE) && !defined(NO_CORE_R72_AMD64_KS_SPMD)
    if (!(flags & CPU_F_AVX512) && cindex == CORE_R72_AMD64_KS_SPMD) /* AVX512 ISPC core */
      cindex = CORE_R72_AMD64_AVX2;
    #endif

    if (!(flags & CPU_F_AVX2) && cindex == CORE_R72_AMD64_AVX2) /* AVX2 core */
      cindex = CORE_R72_AMD64_GO_2D;
  }
#elif (CLIENT_CPU == CPU_CUDA)
  // GetProcessorType() currently returns the number of registers
  if (GetProcessorType(1, device) < 256 * 36) {
    /* the 2/4-pipe cores require 36/35 registers per thread, so the 256-thread cores are only feasible on a GTX */
    if (cindex == CORE_R72_CUDA_2_256 || cindex == CORE_R72_CUDA_4_256) {
      cindex = CORE_R72_CUDA_1_64; /* default: 1-pipe 64-thread */
    }
  }
#elif (CLIENT_CPU == CPU_ATI_STREAM)
  if(GetProcessorType(1, device) < 8 ) { /* Need Cypress ASIC or later */
    if(cindex == CORE_R72_STREAM_IL4_1I)
      cindex = CORE_R72_STREAM_IL4;
  }
  if(GetProcessorType(1, device) >= 20 )  /* UAV support in Tahiti is currently broken */
    if(cindex == CORE_R72_STREAM_IL4_1I)
      cindex = CORE_R72_STREAM_IL4;
#endif

  return cindex;
}

/* ===================================================================== */

int selcoreGetPreselectedCoreForProject_rc572(int device)
{
  static long detected_type = -123;
  static unsigned long detected_flags = 0;
  int cindex = -1;

  if (detected_type == -123) /* haven't autodetected yet? */
  {
    detected_type = GetProcessorType(1 /* quietly */, device);
    if (detected_type < 0)
      detected_type = -1;
    detected_flags = GetProcessorFeatureFlags(device);
  }

  // PROJECT_NOT_HANDLED("you may add your pre-selected core depending on arch
  //  and cpu here, but leaving the defaults (runs micro-benchmark) is ok")

  // ===============================================================
  #if (CLIENT_CPU == CPU_ALPHA)
    if (detected_type > 0)
    {
      if (detected_type >= 7 /*EV56 and higher*/)
        cindex = CORE_R72_ANSI_4;
      else if ((detected_type <= 4 /*EV4 and lower*/) ||
              (detected_type == 6 /*EV45*/))
        cindex = CORE_R72_ANSI_1;
      else /* EV5 */
        cindex = -1;
    }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_68K)
    if (detected_type > 0)
    {
      #if defined(__GCC__) || defined(__GNUC__)
      switch (detected_type)
      {
        case 68020:
        case 68030:
          cindex = CORE_R72_68K_MH_030; /* 030 optimized (best for 68020 too) */
          break;
        case 68000:
        case 68040:
          cindex = CORE_R72_68K_MH_040; /* 040 optimized (best for 68000 too) */
          break;
        case 68060:
          cindex = CORE_R72_68K_MH_060; /* 060 optimized */
          break;
      }
      #else
      cindex = CORE_R72_ANSI_1; /* ANSI 1-pipe */
      #endif
    }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_POWERPC)
    if (detected_type > 0)
    {
      switch ( detected_type & 0xffff) // only compare the low PVR bits
      {
        case 0x0001: cindex = CORE_R72_PPC_MH_1;      break; // 601            == MH 1-pipe
        case 0x0003: cindex = CORE_R72_PPC_MH_1;      break; // 603            == MH 1-pipe
        case 0x0004: cindex = CORE_R72_PPC_MH_1_604E; break; // 604            == MH 1-pipe 604e
        case 0x0006: cindex = CORE_R72_PPC_MH_1;      break; // 603e           == MH 1-pipe
        case 0x0007: cindex = CORE_R72_PPC_MH_1;      break; // 603r/603ev     == MH 1-pipe
        case 0x0008: cindex = CORE_R72_PPC_MH_1;      break; // 740/750 (G3)   == MH 1-pipe
        case 0x0009: cindex = CORE_R72_PPC_MH_1_604E; break; // 604e           == MH 1-pipe 604e
        case 0x000A: cindex = CORE_R72_PPC_MH_1_604E; break; // 604ev          == MH 1-pipe 604e
        case 0x0081: cindex = CORE_R72_PPC_MH_1;      break; // 8240           == MH 1-pipe
        case 0x1302: cindex = CORE_R72_PPC_KKS_2;     break; // 460EX/GT       == KKS 2pipes
        case 0x4012: cindex = CORE_R72_PPC_KKS_2;     break; // 440GP          == KKS 2pipes
        case 0x4222: cindex = CORE_R72_PPC_KKS_2;     break; // 440EP/440GR    == KKS 2pipes
        case 0x51B2: cindex = CORE_R72_PPC_KKS_2;     break; // 440GX          == KKS 2pipes
        case 0x5322: cindex = CORE_R72_PPC_KKS_2;     break; // 440SP          == KKS 2pipes
        case 0x7000: cindex = CORE_R72_PPC_MH_1;      break; // 750FX          == MH 1-pipe
        case 0x8081: cindex = CORE_R72_PPC_MH_1;      break; // 5200 (G2)      == MH 1-pipe
        case 0x8082: cindex = CORE_R72_PPC_MH_1;      break; // 5200-LE (G2)   == MH 1-pipe
        /* non-altivec defaults, if no OS support */
        case 0x000C: cindex = CORE_R72_PPC_MH_2;      break; // 7400 (G4)      == MH 2-pipe
        case 0x8000: cindex = CORE_R72_PPC_KKS_604E;  break; // 7450 (G4+)     == KKS 604e
        case 0x8001: cindex = CORE_R72_PPC_KKS_604E;  break; // 7455 (G4+)     == KKS 604e
        case 0x8002: cindex = CORE_R72_PPC_KKS_604E;  break; // 7447/7457 (G4+) == KKS 604e
        case 0x8003: cindex = CORE_R72_PPC_KKS_604E;  break; // 7447A (G4+)    == KKS 604e
        case 0x8004: cindex = CORE_R72_PPC_KKS_604E;  break; // 7448 (G4+)     == KKS 604e
        case 0x800C: cindex = CORE_R72_PPC_MH_2;      break; // 7410 (G4)      == MH 2-pipe
        case 0x0039: cindex = CORE_R72_PPC_KKS_2;     break; // 970 (G5)       == KKS 2pipes
        case 0x003C: cindex = CORE_R72_PPC_KKS_2;     break; // 970FX (G5)     == KKS 2pipes
        case 0x0044: cindex = CORE_R72_PPC_KKS_2;     break; // 970MP (G5)     == KKS 2pipes
        default:     cindex =-1; break; // no default
      }

      #if defined(HAVE_ALTIVEC) /* OS+compiler support altivec */
      // Note : KKS 7540 (AltiVec) is now set as default for any unknown CPU ID
      // since new CPUs are likely to be improved G4/G5 class CPUs.
      if ((detected_flags & CPU_F_ALTIVEC) != 0) //altivec?
      {
        switch ( detected_type & 0xffff) // only compare the low PVR bits
        {
            case 0x000C: cindex = CORE_R72_PPC_KKS_7400; break; // 7400 (G4)   == KKS 7400
            case 0x8000: cindex = CORE_R72_PPC_KKS_7450; break; // 7450 (G4+)  == KKS 7450
            case 0x8001: cindex = CORE_R72_PPC_KKS_7450; break; // 7455 (G4+)  == KKS 7450
            case 0x8002: cindex = CORE_R72_PPC_KKS_7450; break; // 7457/7447 (G4+)  == KKS 7450
            case 0x8003: cindex = CORE_R72_PPC_KKS_7450; break; // 7447A (G4+)  == KKS 7450
            case 0x8004: cindex = CORE_R72_PPC_KKS_7450; break; // 7448 (G4+)  == KKS 7450
            case 0x800C: cindex = CORE_R72_PPC_KKS_7400; break; // 7410 (G4)   == KKS 7400
            #if 0       // Disabled (kakace)
            case 0x0039: cindex = CORE_R72_PPC_KKS_970; break; // 970 (G5)    == KKS 970
            case 0x003C: cindex = CORE_R72_PPC_KKS_970; break; // 970 FX
            case 0x0044: cindex = CORE_R72_PPC_KKS_970; break; // 970 MP
            #else
            case 0x0039: cindex = CORE_R72_PPC_KKS_7450; break; // Redirect G5 to KKS 7450
            case 0x003C: cindex = CORE_R72_PPC_KKS_7450; break; // Ditto (970FX)
            case 0x0044: cindex = CORE_R72_PPC_KKS_7450; break; // Ditto (970MP)
            #endif
            default:     cindex = CORE_R72_PPC_KKS_7450; break; // KKS 7450
        }
      }
      #endif
    }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_CELLBE)
    if (detected_type > 0)
    {
      switch ( detected_type & 0xffff) // only compare the low PVR bits
      {
        case 0x0070: cindex = CORE_R72_CELL_V1_SPE; break; // Cell BE        == Cell SPE
        default:     cindex =-1; break; // no default
      }

      #if defined(HAVE_ALTIVEC) /* OS+compiler support altivec */
      if ((detected_flags & CPU_F_ALTIVEC) != 0) //altivec?
      {
        switch ( detected_type & 0xffff) // only compare the low PVR bits
        {
            case 0x0070: cindex = CORE_R72_CELL_V1_PPE; break; // Cell BE
            default:     cindex = CORE_R72_CELL_V1_PPE; break; // KKS 7450
        }
      }
      #endif
    }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_X86)
  {
      int have_mmx = (detected_flags & CPU_F_MMX);
      if (detected_flags & CPU_F_AVX2)
        cindex = CORE_R72_X86_AVX2;
      else if (detected_type >= 0)
      {
        #if !defined(HAVE_NO_NASM)
        unsigned long hints = GetProcessorCoreHints();
        if (hints & CH_R72_X86_GO2B) /* force go-2b */
          cindex = CORE_R72_X86_GO_2B;
        else switch (detected_type)
        {
          case 0x00: cindex = (have_mmx?CORE_R72_X86_MMX_4   // P5 MMX     == MMX 4-pipe 
                                       :CORE_R72_X86_DG_2);  // P5         == DG 2-pipe
                                 break;
          case 0x01: cindex = CORE_R72_X86_SES_1; break; // 386/486        == SES 1-pipe
          case 0x02: cindex = CORE_R72_X86_GO_2A; break; // Pentium II     == GO 2-pipe-a
          case 0x03: cindex = CORE_R72_X86_SGP_3; break; // Cyrix Model 4  == SGP 3-pipe (#3665)
          case 0x04: cindex = CORE_R72_X86_SGP_3; break; // K5             == SGP 3-pipe
          case 0x05: cindex = CORE_R72_X86_MMX_4; break; // K6             == MMX 4-pipe (#3863)
          case 0x06: cindex = CORE_R72_X86_SES_1; break; // Cx486          == SES 1-pipe
          case 0x07: cindex =-1; break; // orig Celeron   == unused?
          case 0x08: cindex = CORE_R72_X86_SES_2; break; // PPro           == SES 2-pipe (#3708)
          case 0x09: cindex = CORE_R72_X86_GO_2; break; // K7/K8          == GO 2-pipe
          case 0x0A: cindex = CORE_R72_X86_SS_2; break; // Centaur C6     == SS 2-pipe (#3809)
//        case 0x0B: cindex = CORE_R72_X86_GO_2; break; // Most Pentium 4 == GO 2-pipe (#3960, #3265)
          case 0x0B: cindex = CORE_R72_X86_GO_2A; break; // Most Pentium 4 == GO 2-pipe-a (new)
          case 0x0C: cindex = CORE_R72_X86_DG_3A; break; // Via C3         == DG 3-pipe alt (#3477)
          case 0x0D: cindex = CORE_R72_X86_GO_2B; break; // Pentium M      == GO 2-pipe b (#4534)
          case 0x0E: cindex = CORE_R72_X86_GO_2; break; // Pentium III    == GO 2-pipe (#3602)
          case 0x0F: cindex = CORE_R72_X86_SGP_3; break; // Via C3 Nehemiah == SGP 3-pipe (#3621)
          case 0x10: cindex = CORE_R72_X86_SS_2; break; // Cyrix Model 5  == SS 2-pipe (#3580)
          case 0x11: cindex = CORE_R72_X86_DG_3A; break; // Cyrix Model 6  == DG 3-pipe alt (#3809)
          case 0x12: cindex = CORE_R72_X86_GO_2B; break; // Intel Core 2   == GO 2-pipe-b (#4193)
          case 0x13: cindex = CORE_R72_X86_SGP_3; break; // Other Pentium 4 == SGP 3-pipe
          case 0x14: cindex = CORE_R72_X86_GO_2; break; // Intel Atom     == GO 2-pipe (#4080)
          case 0x15: cindex = CORE_R72_X86_GO_2B; break; // Intel Core i7  == GO 2-pipe-b (#4193)
          case 0x16: cindex = CORE_R72_X86_GO_2; break; // AMD Opteron    == GO 2-pipe
          case 0x17: cindex = CORE_R72_X86_SGP_3; break; // Variation of 0x13 with another OGR-NG core (#4186)
          case 0x18: cindex = CORE_R72_X86_GO_2B; break; // Via Nano       == GO 2-pipe-b (#4299)
          case 0x19: cindex = CORE_R72_X86_GO_2; break; // Sandy Bridge   == GO 2-pipe
          case 0x1A: cindex = CORE_R72_X86_GO_2B; break; // Ivy Bridge     == GO 2-pipe-b (#4514)
          case 0x1B: cindex = CORE_R72_X86_GO_2; break; // Haswell        == GO 2-pipe (#4533)
          case 0x20: cindex =-1; break; // AMD Bobcat     == ?
          case 0x21: cindex = CORE_R72_X86_GO_2B; break; // AMD Bulldozer  == GO 2-pipe-b (#4455)
          case 0x22: cindex = CORE_R72_X86_GO_2B; break; // AMD Husky      == GO 2-pipe-b (#4485)
          default:   cindex =-1; break; // no default
        }
        #else
        switch (detected_type)
        {
          case 0x00: cindex = CORE_R72_ANSI_1; break; // P5             == ANSI 1-pipe
          case 0x01: cindex = CORE_R72_ANSI_1; break; // 386/486        == ANSI 1-pipe
          case 0x02: cindex = CORE_R72_ANSI_2; break; // Pentium II     == ANSI 2-pipe
          case 0x03: cindex = CORE_R72_ANSI_1; break; // Cyrix Model 4  == ANSI 1-pipe
          case 0x04: cindex = CORE_R72_ANSI_1; break; // K5             == ANSI 1-pipe
          case 0x05: cindex = CORE_R72_ANSI_2; break; // K6             == ANSI 2-pipe
          case 0x06: cindex = CORE_R72_ANSI_1; break; // Cx486          == ANSI 1-pipe
          case 0x07: cindex =-1; break; // orig Celeron   == unused?
          case 0x08: cindex =-1; break; // PPro           == ?
          case 0x09: cindex = CORE_R72_ANSI_4; break; // K7/K8          == ANSI 4-pipe
          case 0x0A: cindex =-1; break; // Centaur C6     == ?
          case 0x0B: cindex = CORE_R72_ANSI_4; break; // Pentium 4      == ANSI 4-pipe
          case 0x0C: cindex =-1; break; // Via C3         == ?
          case 0x0D: cindex =-1; break; // Pentium M      == ?  
          case 0x0E: cindex =-1; break; // Pentium III    == ?
          case 0x0F: cindex =-1; break; // Via C3 Nehemiah == ?
          case 0x10: cindex =-1; break; // Cyrix Model 5  == ?
          case 0x11: cindex =-1; break; // Cyrix Model 6  == ?
          case 0x12: cindex =-1; break; // Intel Core 2   == ?
          case 0x13: cindex =-1; break; // Other Pentium 4 == ?
          case 0x14: cindex =-1; break; // Intel Atom     == ?
          case 0x15: cindex =-1; break; // Intel Core i7  == ?
          case 0x16: cindex =-1; break; // AMD Opteron    == ?
          case 0x17: cindex =-1; break; // Variation of 0x13 with another OGR-NG core (#4186)
          case 0x18: cindex =-1; break; // Via Nano       == ?
          case 0x19: cindex =-1; break; // Sandy Bridge   == ?
          case 0x1A: cindex =-1; break; // Ivy Bridge     == ?
          case 0x1B: cindex =-1; break; // Haswell        == ?
          case 0x20: cindex =-1; break; // AMD Bobcat     == ?
          case 0x21: cindex =-1; break; // AMD Bulldozer  == ?
          case 0x22: cindex =-1; break; // AMD Husky      == ?
          default:   cindex =-1; break; // no default
        }
        #endif
      }
  }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_AMD64)
  {
    if (detected_flags & CPU_F_AVX512)
      cindex = CORE_R72_AMD64_MIX_ZMM;                                 /* MIX ZMM */
    else
    if (detected_flags & CPU_F_AVX2)
      cindex = CORE_R72_AMD64_AVX2;
    else if (detected_type >= 0)
    {
      switch (detected_type)
      {
        case 0x09: cindex = CORE_R72_AMD64_GO_2D; break; // K8               == GO 2-pipe d
        case 0x0B: cindex =-1; break; // Pentium 4        == KBE-64 3-pipe or GO 2???
        case 0x12: cindex = CORE_R72_AMD64_GO_2D; break; // Core 2           == GO 2-pipe d
        case 0x14: cindex = CORE_R72_AMD64_GO_2D; break; // Atom             == GO 2-pipe d
        case 0x15: cindex = CORE_R72_AMD64_GO_2D; break; // Intel Core i7    == GO 2-pipe d
        case 0x16: cindex = CORE_R72_AMD64_GO_2D; break; // AMD Athlon (Model 16) == GO 2-pipe d
        case 0x18: cindex = CORE_R72_AMD64_GO_2C; break; // Via Nano         == GO 2-pipe-c (#4437)
        case 0x19: cindex = CORE_R72_AMD64_GO_2D; break; // Sandy Bridge     == GO 2-pipe d
        case 0x1A: cindex = CORE_R72_AMD64_KBE_3; break; // Ivy Bridge       == KBE-64 3-pipe (#4514)
        case 0x1B: cindex = CORE_R72_AMD64_GO_2C; break; // Haswell          == GO 2-pipe c (#4533)
        case 0x20: cindex = CORE_R72_AMD64_GO_2D; break; // AMD Bobcat       == GO 2-pipe d (#4429)
        case 0x21: cindex = CORE_R72_AMD64_GO_2C; break; // AMD Bulldozer    == GO 2-pipe c (#4455)
        case 0x22: cindex = CORE_R72_AMD64_GO_2D; break; // AMD Husky        == GO 2-pipe d (#4485)
        default:   cindex =-1; break; // no default
      }
    }
  }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_ARM)
    {
      extern signed int default_r72_core;

      cindex = default_r72_core;
    }
#if 0
    if (detected_type > 0)
    {
      if (detected_type == 0x200  || /* ARM 2 */
          detected_type == 0x250  || /* ARM 250 */
          detected_type == 0x300  || /* ARM 3 */
          detected_type == 0x600  || /* ARM 600 */
          detected_type == 0x610  || /* ARM 610 */
          detected_type == 0x700  || /* ARM 700 */
          detected_type == 0x710  || /* ARM 710 */
          detected_type == 0x7500 || /* ARM 7500 */
          detected_type == 0x7500FE) /* ARM 7500FE */
        cindex = CORE_R72_ARM_ARM7;
      else if (detected_type == 0x810 || /* ARM 810 */
               detected_type == 0xA10 || /* StrongARM 110 */
               detected_type == 0xA11 || /* StrongARM 1100 */
               detected_type == 0xB11)   /* StrongARM 1110 */
        cindex = CORE_R72_ARM_STRONGARM;
    }
#endif
  // ===============================================================
  #elif (CLIENT_CPU == CPU_ARM64)
    if (detected_type > 0)
    {
      switch (detected_type)
      {
        case CPU_APPLE_M1:
        case CPU_APPLE_M2:
        case CPU_APPLE_M3:
        case CPU_APPLE_M3_PRO:
        case CPU_APPLE_M3_MAX_ULTRA:
        case CPU_APPLE_M4:
        case CPU_APPLE_M4_PRO_MAX:
        case CPU_APPLE_M5:
        case CPU_APPLE_M5_PRO_MAX_ULTRA:
        case CPU_APPLE_M6:
        case CPU_APPLE_A18_PRO:
                   cindex =  5; break; // NEON 8x4 (all of the above)
        default:   cindex = -1; break; // no default
      }
    }
  // ===============================================================
  #elif (CLIENT_CPU == CPU_SPARC)
    #if (CLIENT_OS == OS_SOLARIS)
    if (detected_type > 0)
    {
      switch (detected_type)
      {
        case  1: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation SLC == AnBe 1-pipe
        case  2: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation ELC == AnBe 1-pipe
        case  3: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation IPC == AnBe 1-pipe
        case  4: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation IPX == AnBe 1-pipe
        case  5: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation 1   == AnBe 1-pipe
        case  6: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation 1+  == AnBe 1-pipe
        case  7: cindex = CORE_R72_SPARC_ANBE_1; break; // SPARCstation 2   == AnBe 1-pipe
        case  8: cindex = CORE_R72_SPARC_ANBE_1; break; // microSPARC       == AnBe 1-pipe
        case  9: cindex = CORE_R72_SPARC_ANBE_1; break; // microSPARC II    == AnBe 1-pipe
        case 10: cindex = CORE_R72_SPARC_ANBE_1; break; // TurboSPARC       == AnBe 1-pipe
        case 11: cindex = CORE_R72_SPARC_ANBE_2; break; // hyperSPARC       == AnBe 2-pipe (#3797)
        case 12: cindex = CORE_R72_SPARC_ANBE_2; break; // SuperSPARC       == AnBe 2-pipe
        case 13: cindex = CORE_R72_SPARC_ANBE_2; break; // SuperSPARC SC    == AnBe 2-pipe
        case 14: cindex = CORE_R72_SPARC_ANBE_2; break; // SuperSPARC II    == AnBe 2-pipe
        case 15: cindex = CORE_R72_SPARC_ANBE_2; break; // SuperSPARC II SC == AnBe 2-pipe
        case 16: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-I     == AnBe 2-pipe
        case 17: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-II    == AnBe 2-pipe
        case 18: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-IIe   == AnBe 2-pipe
        case 19: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-IIi   == AnBe 2-pipe
        case 20: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-III   == AnBe 2-pipe
        case 21: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-IIIi  == AnBe 2-pipe
        case 22: cindex = CORE_R72_SPARC_ANBE_2; break; // UltraSPARC-IV    == AnBe 2-pipe
        case 23: cindex = CORE_R72_SPARC_ANBE_1; break; // UltraSPARC-T1/T2/T3 == AnBe 1-pipe
        case 24: cindex =-1; break; // SPARC-T4/T5      == no default
        case 25: cindex = CORE_R72_SPARC_ANBE_2; break; // SPARC64-IV       == AnBe 2-pipe (#3225)
        case 26: cindex = CORE_R72_SPARC_KKS_2; break; // SPARC64-V        == KKS 2-pipe (#3225)
        case 27: cindex =-1; break; // SPARC64-VI       == no default
        case 28: cindex =-1; break; // SPARC64-VII      == no default
        case 29: cindex =-1; break; // SPARC64-VIII     == no default 
        default: cindex =-1; break; // no default
      }
    }
    #else /* non-Solaris */
    /* cpu detection and core preselection for all the SPARC OSes needs a
       complete overhaul and generalization
       sparc v8: impl = %psr[31..28], vers = %psr[27..24]
       sparc v9: manufacturer = %ver[63..48], impl = %ver[47..32]
       should be used for the cpu id number (detected_type) and preselection
       derived from this value
    */
    #endif
  // ===============================================================
  #elif (CLIENT_OS == OS_PS2LINUX) // OUCH !!!! SELECT_BY_CPU !!!!! FIXME
  #error Please make this decision by CLIENT_CPU!
  #error CLIENT_OS may only be used for sub-selects (only if neccessary)
    cindex = CORE_R72_ANSI_2; // now we use ansi-2pipe
  #elif (CLIENT_CPU == CPU_CUDA)
    cindex = CORE_R72_CUDA_1_64; // 1-pipe 64-threads
  #elif (CLIENT_CPU == CPU_OPENCL)
    switch (detected_type)
    {
      case 9:               //Tahiti
      case 10:              //Pitcairn
        cindex = CORE_R72_OPENCL_1;
        break;
      case 12:              //Cayman
      case 13:              //Barts
      case 14:              //Cypress
      case 15:              //Juniper
      case 16:              //Redwood
        cindex = CORE_R72_OPENCL_4;
        break;
    }
  #elif (CLIENT_CPU == CPU_ATI_STREAM)
    switch (detected_type)
    {
      case 0: 		    // R600 GPU ISA
      case 1:		    // R610 GPU ISA
      case 2:		    // R630 GPU ISA
      case 3:		    // R670 GPU ISA
       cindex = CORE_R72_STREAM_IL4A;	    // IL 4-pipe alt
       break;

      case 4: 		    // R700 class GPU ISA
      case 5: 		    // RV770 GPU ISA
      case 6: 		    // RV710 GPU ISA
      case 7: 		    // RV730 GPU ISA
      case 8: 		    // CYPRESS
      case 9: 		    // JUNIPER
      case 10: 		    // REDWOOD
      case 11: 		    // CEDAR
       cindex = CORE_R72_STREAM_IL4;	    // IL 4-pipe
       break;

      case 20:		    // TAHITI
       cindex = CORE_R72_STREAM_IL4;
       break;
    
      default:
      cindex = CORE_R72_STREAM_IL4; 	    // IL 4-pipe
    }
  #endif

  return cindex;
}


/* ---------------------------------------------------------------------- */

int selcoreSelectCore_rc572(Client *client, unsigned int threadindex,
                            int *client_cpuP, struct selcore *selinfo)
{
  unsigned int pos;
  int coresel = selcoreGetSelectedCoreForContest(client, RC5_72);
#if (CLIENT_CPU == CPU_CELLBE)
  // Each Cell has 1 PPE, which is dual-threaded (so in fact the OS sees 2
  // processors), but it has been found that running 2 simultaneous threads
  // degrades performance, so let's pretend there's only one PPE.

  // Threads with threadindex = 0..PPE_count-1 will be scheduled on the PPEs
  // (PPE core); the rest are scheduled on the SPEs (SPE core).
  if (threadindex >= (unsigned)GetNumberOfPhysicalProcessors())
    coresel = CORE_R72_CELL_V1_SPE;
#else
  DNETC_UNUSED_PARAM(threadindex);
#endif

  if (coresel < 0)
    return -1;

/* pipeline counts filled in from the core table */
  for (pos = 0; pos < R72CORE_COUNT; pos++)
  {
    if (r72cores[pos].id == coresel)
    {
      if (client_cpuP)
        *client_cpuP = CLIENT_CPU;
      if (selinfo)
      {
        selinfo->client_cpu = CLIENT_CPU;
        selinfo->pipeline_count = r72cores[pos].pipeline_count;
        selinfo->use_generic_proto = 1;
        selinfo->cruncher_is_asynchronous = 0; /* on a co-processor or similar */
        memset( &(selinfo->unit_func), 0, sizeof(selinfo->unit_func) );
        selinfo->unit_func.gen_72 = r72cores[pos].func;
      }
      return coresel;
    }
  }

  return -1; /* core selection failed */
}

/* ------------------------------------------------------------- */

/*
** Estimate the maximum number of work units that can be processed on a daily
** basis.
*/
unsigned int estimate_nominal_rate_rc572()
{
  unsigned int rate = 0;   /* Unknown - Not available */

  #if (CLIENT_CPU == CPU_POWERPC) || (CLIENT_CPU == CPU_CELLBE)
    static long detected_type = -123;
    static int  cpu_count = 0;
    static unsigned long detected_flags = 0;
    static unsigned int  frequency = 0;
    unsigned int keyrate = 0;   /* keys/s/MHz */

    if (detected_type == -123) {
      detected_type  = GetProcessorType(1);
      detected_flags = GetProcessorFeatureFlags();
      frequency      = GetProcessorFrequency();
      cpu_count      = GetNumberOfDetectedProcessors();
    }

    if (detected_type > 0) {
      switch (detected_type & 0xffff) { // only compare the low PVR bits
        case 0x0001:      // 601
          keyrate = 1700; break;
        case 0x0003:      // 603
        case 0x0004:      // 604
        case 0x0006:      // 603e
        case 0x0007:      // 603r/603ev
        case 0x0008:      // 740/750
        case 0x0009:      // 604e
        case 0x000A:      // 604ev
        case 0x7000:      // 750FX
          keyrate = 3250; break;
        case 0x000C:      // 7400
        case 0x800C:      // 7410
          keyrate = (detected_flags & CPU_F_ALTIVEC) ? 9200: 3250; break;
        case 0x8000:      // 7450
        case 0x8001:      // 7455
        case 0x8002:      // 7457/7447
        case 0x8003:      // 7447A
        case 0x8004:      // 7448
          keyrate = (detected_flags & CPU_F_ALTIVEC) ? 10700 : 3500; break;
        case 0x0039:      // 970
        case 0x003C:      // 970FX
        case 0x0044:      // 970MP
        case 0x0070:      // Cell Broadband Engine
          keyrate = (detected_flags & CPU_F_ALTIVEC) ? 7500 : 2450; break;
      }

      if (cpu_count > 0)
        rate = (keyrate * frequency * cpu_count) / 49710;  /* 49710 = 2^32 / 86400 */
    }
  #endif

  return rate;
}

/* ------------------------------------------------------------- */

#endif  // HAVE_RC5_72_CORES
