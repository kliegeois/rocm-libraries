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

    template <typename T>
    inline bool checked_mul(T a, T b, T& out)
    {
        return !__builtin_mul_overflow(a, b, &out);
    }

    template <typename T>
    inline bool checked_add(T a, T b, T& out)
    {
        return !__builtin_add_overflow(a, b, &out);
    }

    // out = a * b for non-negative extents.
    inline rocsparse_status csrsm_mul(int64_t a, int64_t b, int64_t& out)
    {
        if(a < 0 || b < 0 || !checked_mul(a, b, out))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // bytes = count * elem_size, for a non-negative count.
    inline rocsparse_status csrsm_bytes(int64_t count, size_t elem_size, size_t& bytes)
    {
        if(count < 0 || !checked_mul(static_cast<size_t>(count), elem_size, bytes))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // bytes = count * elem_size rounded up to a multiple of 256, the granularity
    // of the workspace layout.
    inline rocsparse_status csrsm_aligned_bytes(int64_t count, size_t elem_size, size_t& bytes)
    {
        size_t product{};
        size_t rounded{};
        if(csrsm_bytes(count, elem_size, product) != rocsparse_status_success
           || !checked_add(product, static_cast<size_t>(255), rounded))
        {
            return rocsparse_status_invalid_size;
        }
        bytes = (rounded / 256) * 256;
        return rocsparse_status_success;
    }

    // total += bytes, rejecting a sum that does not fit in size_t.
    inline rocsparse_status csrsm_add_bytes(size_t& total, size_t bytes)
    {
        if(!checked_add(total, bytes, total))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // total += aligned bytes of count elements of elem_size bytes.
    inline rocsparse_status csrsm_add_aligned_bytes(size_t& total, int64_t count, size_t elem_size)
    {
        size_t bytes{};
        if(csrsm_aligned_bytes(count, elem_size, bytes) != rocsparse_status_success
           || !checked_add(total, bytes, total))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // Number of thread blocks of the csrsm solve grid, ceil(nrhs / blockdim) * m,
    // matching rocsparse::csrsm_num_blocks but rejecting a product that does not
    // fit in int64_t.
    inline rocsparse_status
        csrsm_num_blocks_checked(int64_t m, int64_t nrhs, int64_t blockdim, int64_t& num_blocks)
    {
        if(m <= 0)
        {
            num_blocks = 0;
            return rocsparse_status_success;
        }
        const int64_t narrays = (nrhs - 1) / blockdim + 1;
        if(!checked_mul(narrays, m, num_blocks))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // Number of int entries of the done_array, m * narrays * batch_count, where
    // narrays = ceil(nrhs / blockdim) is the number of RHS panels.
    inline rocsparse_status csrsm_done_array_count(
        int64_t m, int64_t nrhs, int64_t blockdim, int64_t batch_count, int64_t& count)
    {
        const int64_t narrays = (nrhs - 1) / blockdim + 1;
        int64_t       per_batch{};
        if(m < 0 || batch_count < 0 || !checked_mul(m, narrays, per_batch)
           || !checked_mul(per_batch, batch_count, count))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }
}
