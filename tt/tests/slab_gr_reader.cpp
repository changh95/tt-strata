// SPDX-License-Identifier: Apache-2.0
// The real GR reader kernel, compiled on the host for tt/tests/slab_gr_harness.cpp (gr_host/ stands in for the dataflow API).
#define kernel_main gr_reader_main
#include "../slab/kernels/gr_reader.cpp"
