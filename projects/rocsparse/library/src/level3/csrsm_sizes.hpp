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

#pragma once

#include "csrsm_device.h"
#include "rocsparse_common.hpp"

#include <cstddef>
#include <cstdint>

namespace rocsparse
{
    //
    // Overflow-checked size arithmetic for the csrsm family.
    //
    // The grid and workspace sizes of csrsm are products of 64-bit extents: the
    // number of thread blocks is ceil(nrhs / blockdim) * m, the done_array holds
    // m * narrays * batch_count ints, and the temporary transposes scale with
    // m * nrhs or nnz. Forming these with plain operators wraps silently (and
    // signed overflow is undefined behavior), so a wrapped grid either launches
    // the wrong number of blocks or a wrapped workspace size allocates too little
    // memory. Every such size is formed with the helpers below, which return
    // rocsparse_status_invalid_size instead of a wrapped value.
    //
    // Each helper computes into a local and assigns its output only on success, so
    // a failing call leaves its output argument exactly as it was on entry.
    //

    template <typename T>
    inline bool csrsm_checked_mul(T a, T b, T& out)
    {
        T product{};
        if(__builtin_mul_overflow(a, b, &product))
        {
            return false;
        }
        out = product;
        return true;
    }

    template <typename T>
    inline bool csrsm_checked_add(T a, T b, T& out)
    {
        T sum{};
        if(__builtin_add_overflow(a, b, &sum))
        {
            return false;
        }
        out = sum;
        return true;
    }

    // out = a * b for non-negative extents.
    inline rocsparse_status csrsm_mul(int64_t a, int64_t b, int64_t& out)
    {
        int64_t product{};
        if(a < 0 || b < 0 || !csrsm_checked_mul(a, b, product))
        {
            return rocsparse_status_invalid_size;
        }
        out = product;
        return rocsparse_status_success;
    }

    // bytes = count * elem_size, for a non-negative count.
    inline rocsparse_status csrsm_bytes(int64_t count, size_t elem_size, size_t& bytes)
    {
        size_t product{};
        if(count < 0 || !csrsm_checked_mul(static_cast<size_t>(count), elem_size, product))
        {
            return rocsparse_status_invalid_size;
        }
        bytes = product;
        return rocsparse_status_success;
    }

    // bytes = count * elem_size rounded up to a multiple of 256, the granularity
    // of the workspace layout.
    inline rocsparse_status csrsm_aligned_bytes(int64_t count, size_t elem_size, size_t& bytes)
    {
        size_t product{};
        size_t rounded{};
        if(csrsm_bytes(count, elem_size, product) != rocsparse_status_success
           || !csrsm_checked_add(product, static_cast<size_t>(255), rounded))
        {
            return rocsparse_status_invalid_size;
        }
        bytes = (rounded / 256) * 256;
        return rocsparse_status_success;
    }

    // bytes = 256-aligned storage of a dense rows x cols matrix, or of batch_count
    // such matrices, with elem_size bytes per element. Use batch_count = 1 for a
    // single matrix.
    inline rocsparse_status csrsm_dense_bytes(
        int64_t rows, int64_t cols, int64_t batch_count, size_t elem_size, size_t& bytes)
    {
        int64_t count{};
        int64_t total{};
        if(csrsm_mul(rows, cols, count) != rocsparse_status_success
           || csrsm_mul(count, batch_count, total) != rocsparse_status_success)
        {
            return rocsparse_status_invalid_size;
        }
        return csrsm_aligned_bytes(total, elem_size, bytes);
    }

    // total += bytes, rejecting a sum that does not fit in size_t.
    inline rocsparse_status csrsm_add_bytes(size_t& total, size_t bytes)
    {
        size_t sum{};
        if(!csrsm_checked_add(total, bytes, sum))
        {
            return rocsparse_status_invalid_size;
        }
        total = sum;
        return rocsparse_status_success;
    }

    // total += aligned bytes of count elements of elem_size bytes.
    inline rocsparse_status csrsm_add_aligned_bytes(size_t& total, int64_t count, size_t elem_size)
    {
        size_t bytes{};
        size_t sum{};
        if(csrsm_aligned_bytes(count, elem_size, bytes) != rocsparse_status_success
           || !csrsm_checked_add(total, bytes, sum))
        {
            return rocsparse_status_invalid_size;
        }
        total = sum;
        return rocsparse_status_success;
    }

    // Number of thread blocks of the csrsm solve grid, ceil(nrhs / blockdim) * m.
    // The product is checked first, then the value is taken from
    // rocsparse::csrsm_num_blocks (csrsm_device.h) so the formula exists once.
    inline rocsparse_status
        csrsm_num_blocks_checked(int64_t m, int64_t nrhs, int64_t blockdim, int64_t& num_blocks)
    {
        if(m <= 0)
        {
            num_blocks = 0;
            return rocsparse_status_success;
        }
        // csrsm_num_blocks(1, nrhs, blockdim) is the number of RHS panels, narrays.
        // Taking it from the shared formula keeps the expression in one place.
        const int64_t narrays = rocsparse::csrsm_num_blocks(1, nrhs, blockdim);
        int64_t       product{};
        if(!csrsm_checked_mul(narrays, m, product))
        {
            return rocsparse_status_invalid_size;
        }
        num_blocks = product;
        return rocsparse_status_success;
    }

    // Number of int entries of the done_array, m * narrays * batch_count, where
    // narrays = ceil(nrhs / blockdim) is the number of RHS panels.
    inline rocsparse_status csrsm_done_array_count(
        int64_t m, int64_t nrhs, int64_t blockdim, int64_t batch_count, int64_t& count)
    {
        // Panel count from the shared grid formula, as in csrsm_num_blocks_checked.
        const int64_t narrays = rocsparse::csrsm_num_blocks(1, nrhs, blockdim);
        int64_t       per_batch{};
        int64_t       total{};
        if(m < 0 || batch_count < 0 || !csrsm_checked_mul(m, narrays, per_batch)
           || !csrsm_checked_mul(per_batch, batch_count, total))
        {
            return rocsparse_status_invalid_size;
        }
        count = total;
        return rocsparse_status_success;
    }
}
