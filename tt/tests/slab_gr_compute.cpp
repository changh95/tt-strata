// SPDX-License-Identifier: Apache-2.0
// The real GR compute kernel, compiled on the host for tt/tests/slab_gr_harness.cpp (gr_host/api/compute stands in for the compute
// API: its arithmetic and its rules).
#define kernel_main gr_compute_main
#include "../slab/kernels/gr_compute.cpp"

void host_compute_reset() { g_dest = HostDest{}; }
bool host_compute_idle() { return g_dest.phase == 0; }
