/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <rocsparse/rocsparse.h>

//
// ROCM-34443: the generic csrsm/spsm sizes are products of 64-bit extents. A size
// that is not representable must be rejected with rocsparse_status_invalid_size,
// not wrapped into a small grid or a small workspace.
//
// The buffer-size stage only computes sizes and never reads the matrix arrays, so
// placeholder pointers are enough and no matrix or vector memory is allocated.
//
namespace
{
    // Buffer size of rocsparse_spsm for an m x m lower CSR matrix with 64-bit row
    // pointer and column index types and a right hand side of nrhs columns stored
    // in the given order (B and C share the order).
    rocsparse_status
        spsm_buffer_size_i64(int64_t m, int64_t nrhs, rocsparse_order order, size_t& buffer_size)
    {
        rocsparse_handle handle = nullptr;
        rocsparse_status status = rocsparse_create_handle(&handle);
        if(status != rocsparse_status_success)
        {
            return status;
        }

        // Placeholder pointers; the buffer-size stage does not dereference them.
        void*   csr_row_ptr = reinterpret_cast<void*>(0x10);
        void*   csr_col_ind = reinterpret_cast<void*>(0x10);
        void*   csr_val     = reinterpret_cast<void*>(0x10);
        void*   B_values    = reinterpret_cast<void*>(0x10);
        double  alpha       = 1.0;
        int64_t nnz         = m;
        int64_t ld          = (order == rocsparse_order_row) ? nrhs : m;

        rocsparse_spmat_descr A = nullptr;
        rocsparse_dnmat_descr B = nullptr;
        rocsparse_dnmat_descr C = nullptr;

        status = rocsparse_create_csr_descr(&A,
                                            m,
                                            m,
                                            nnz,
                                            csr_row_ptr,
                                            csr_col_ind,
                                            csr_val,
                                            rocsparse_indextype_i64,
                                            rocsparse_indextype_i64,
                                            rocsparse_index_base_zero,
                                            rocsparse_datatype_f64_r);
        if(status == rocsparse_status_success)
        {
            status = rocsparse_create_dnmat_descr(
                &B, m, nrhs, ld, B_values, rocsparse_datatype_f64_r, order);
        }
        if(status == rocsparse_status_success)
        {
            status = rocsparse_create_dnmat_descr(
                &C, m, nrhs, ld, B_values, rocsparse_datatype_f64_r, order);
        }
        if(status == rocsparse_status_success)
        {
            status = rocsparse_spsm(handle,
                                    rocsparse_operation_none,
                                    rocsparse_operation_none,
                                    &alpha,
                                    A,
                                    B,
                                    C,
                                    rocsparse_datatype_f64_r,
                                    rocsparse_spsm_alg_default,
                                    rocsparse_spsm_stage_buffer_size,
                                    &buffer_size,
                                    nullptr);
        }

        rocsparse_destroy_dnmat_descr(C);
        rocsparse_destroy_dnmat_descr(B);
        rocsparse_destroy_spmat_descr(A);
        rocsparse_destroy_handle(handle);
        return status;
    }

    constexpr int64_t max_nrhs = std::numeric_limits<int64_t>::max();
}

// Ticket example: ceil(INT64_MAX / 1024) * 4194303 is not representable in int64_t,
// and the done_array byte count overflows as well.
TEST(csrsm_size_pre_checkin, RejectsNonRepresentableGridAndWorkspace)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_buffer_size_i64(4194303, max_nrhs, rocsparse_order_row, buffer_size),
              rocsparse_status_invalid_size);
}

// With blockdim = 1024 and nrhs = INT64_MAX the number of RHS panels is 2^53. The
// done_array needs m * 2^53 ints, i.e. m * 2^55 bytes, which is exactly 2^64 - 2^55
// for m = 511: the largest representable workspace for this nrhs. It must succeed.
TEST(csrsm_size_pre_checkin, AcceptsLargestRepresentableWorkspace)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_buffer_size_i64(511, max_nrhs, rocsparse_order_row, buffer_size),
              rocsparse_status_success);
    EXPECT_GE(buffer_size, static_cast<size_t>(511) << 55);
}

// One row more and the done_array byte count is 2^64, which does not fit in size_t.
TEST(csrsm_size_pre_checkin, RejectsOneRowBeyondRepresentableWorkspace)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_buffer_size_i64(512, max_nrhs, rocsparse_order_row, buffer_size),
              rocsparse_status_invalid_size);
}

// Column-major B and C make spsm add a copy of B to the workspace, sized
// rows * cols * sizeof(T). With m = 1 and nrhs = 2^61 the csrsm workspace still fits,
// but 8 * 2^61 = 2^64 does not fit in size_t, so the copy term must be rejected.
TEST(csrsm_size_pre_checkin, RejectsOverflowingColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(
        spsm_buffer_size_i64(1, static_cast<int64_t>(1) << 61, rocsparse_order_column, buffer_size),
        rocsparse_status_invalid_size);
}

// The copy of B is 8 * nrhs bytes. With nrhs = 2^61 - 32 it is 2^64 - 256, which fits,
// but adding it to the csrsm workspace overflows size_t.
TEST(csrsm_size_pre_checkin, RejectsOverflowingSumWithColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_buffer_size_i64(
                  1, (static_cast<int64_t>(1) << 61) - 32, rocsparse_order_column, buffer_size),
              rocsparse_status_invalid_size);
}

// With nrhs = 2^61 - 1 the copy of B is 2^64 - 8 bytes, and rounding it up to a multiple
// of 256 overflows size_t.
TEST(csrsm_size_pre_checkin, RejectsOverflowingRoundingOfColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_buffer_size_i64(
                  1, (static_cast<int64_t>(1) << 61) - 1, rocsparse_order_column, buffer_size),
              rocsparse_status_invalid_size);
}
