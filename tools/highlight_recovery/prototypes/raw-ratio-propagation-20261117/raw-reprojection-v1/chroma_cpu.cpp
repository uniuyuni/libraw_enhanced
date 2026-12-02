#include "cpu_accelerator.h"
using namespace libraw_enhanced;
extern "C" int cleanup(float *rgb,int h,int w,float reference){
 ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
 CPUAccelerator cpu;cpu.initialize();
 if(!cpu.ca_axial_cleanup(b,b,6,1e-4f,0.3f,reference))return 1;
 if(!cpu.defringe(b,b,10.f,0.1f,0.15f,10.f,true,0.3f,reference,2.169f))return 2;
 return 0;
}
