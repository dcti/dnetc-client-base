/*
 * Copyright distributed.net 2026 - All Rights Reserved
 * For use in distributed.net projects only.
 * Any other distribution or use of this source violates copyright.
 */

#include <dlfcn.h>
#include "cputypes.h"
#include "logstuff.h"
#include "ocl_android.h"

#define OCL_FUNC(name) name##_fn name = NULL;
OCL_FUNCTIONS
#undef OCL_FUNC

// libOpenCL.so belongs to the device vendor. A program started from a shell
// cannot dlopen() it, so ask for the vendor namespace like Android's own
// loaders do (same order as TensorFlow Lite's OpenCL wrapper).
static void *OpenVendorLibrary(const char *name)
{
  void *lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  if (lib != NULL)
    return lib;

  void *vndk = dlopen("libvndksupport.so", RTLD_NOW);
  if (vndk == NULL)
    return NULL;

  typedef void *(*load_sphal_fn)(const char *, int);
  load_sphal_fn loadSphal = (load_sphal_fn) dlsym(vndk, "android_load_sphal_library");
  if (loadSphal == NULL)
    return NULL;

  return loadSphal(name, RTLD_NOW | RTLD_LOCAL);
}

bool LoadOpenCLLibrary(void)
{
  void *lib = OpenVendorLibrary("libOpenCL.so");
  if (lib == NULL)
  {
    Log("Unable to load libOpenCL.so\n");
    return false;
  }

  bool found = true;
  #define OCL_FUNC(name) \
    name = (name##_fn) dlsym(lib, #name); \
    if (name == NULL) \
    { \
      Log("libOpenCL.so has no %s\n", #name); \
      found = false; \
    }
  OCL_FUNCTIONS
  #undef OCL_FUNC

  return found;
}
