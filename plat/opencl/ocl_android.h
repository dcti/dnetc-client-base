/*
 * Copyright distributed.net 2026 - All Rights Reserved
 * For use in distributed.net projects only.
 * Any other distribution or use of this source violates copyright.
 */

#ifndef OCL_ANDROID_H
#define OCL_ANDROID_H

// Android: the client does not link libOpenCL.so, the OpenCL functions
// are pointers filled by LoadOpenCLLibrary(). Needs -DCL_NO_PROTOTYPES.

#include <CL/cl.h>
#include <CL/cl_function_types.h>

// every OpenCL function the client calls
#define OCL_FUNCTIONS \
  OCL_FUNC(clBuildProgram) \
  OCL_FUNC(clCreateBuffer) \
  OCL_FUNC(clCreateCommandQueue) \
  OCL_FUNC(clCreateContext) \
  OCL_FUNC(clCreateKernel) \
  OCL_FUNC(clCreateProgramWithSource) \
  OCL_FUNC(clEnqueueMapBuffer) \
  OCL_FUNC(clEnqueueNDRangeKernel) \
  OCL_FUNC(clEnqueueUnmapMemObject) \
  OCL_FUNC(clFlush) \
  OCL_FUNC(clGetDeviceIDs) \
  OCL_FUNC(clGetDeviceInfo) \
  OCL_FUNC(clGetEventProfilingInfo) \
  OCL_FUNC(clGetKernelWorkGroupInfo) \
  OCL_FUNC(clGetPlatformIDs) \
  OCL_FUNC(clGetPlatformInfo) \
  OCL_FUNC(clGetProgramBuildInfo) \
  OCL_FUNC(clReleaseCommandQueue) \
  OCL_FUNC(clReleaseContext) \
  OCL_FUNC(clReleaseEvent) \
  OCL_FUNC(clReleaseKernel) \
  OCL_FUNC(clReleaseMemObject) \
  OCL_FUNC(clReleaseProgram) \
  OCL_FUNC(clSetKernelArg) \
  OCL_FUNC(clWaitForEvents)

#define OCL_FUNC(name) extern name##_fn name;
OCL_FUNCTIONS
#undef OCL_FUNC

bool LoadOpenCLLibrary(void);

#endif // OCL_ANDROID_H
