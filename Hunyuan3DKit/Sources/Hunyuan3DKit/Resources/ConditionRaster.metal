// Match the Quality renderer's fast arithmetic only for input views.
// The bake pass compiles the same source with the package's precise settings.
#include <metal_stdlib>
#pragma METAL fp math_mode(fast)
#define rasterize_depth condition_rasterize_depth
#define assign_faces condition_assign_faces
#define assign_faces_tiebreak condition_assign_faces_tiebreak
#define compute_barycentric condition_compute_barycentric
#define signed_area2 condition_signed_area2
#define compute_barycentric_coords condition_compute_barycentric_coords
#define bary_in_bounds condition_bary_in_bounds
#define clip_to_screen condition_clip_to_screen
#include "rasterizer.metal"
