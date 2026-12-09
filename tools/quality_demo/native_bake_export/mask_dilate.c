/* Validation only: packed uint8 masks and odd square kernels. */
#include <Accelerate/Accelerate.h>

int maximum8(const void *p, size_t w, size_t h, void *q, size_t k) {
    vImage_Buffer src = {(void *)p,h,w,w}, dst = {q,h,w,w};
    return (int)vImageMax_Planar8(&src,&dst,NULL,0,0,k,k,kvImageEdgeExtend);
}
