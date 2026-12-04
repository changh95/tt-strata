// SPDX-License-Identifier: Apache-2.0
// The real QSA writer kernel, compiled on the host for tt/tests/slab_qsa_cb_harness.cpp (qsa_host/ stands in for the dataflow API).
#define kernel_main qsa_writer_main
#include "../slab/kernels/qsa_writer.cpp"
