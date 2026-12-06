// SPDX-License-Identifier: Apache-2.0
// The real indexer expansion kernel, compiled on the host for tt/tests/slab_idx_harness.cpp (idx_host/ stands in for the dataflow API).
#define kernel_main idx_expand_main
#include "../slab/kernels/idx_expand.cpp"
