/**
 * @file gpu_api.h
 * @brief Version-neutral GPU helpers callable from host-only code such as main.cpp: device name
 *        and the per-kernel profile written by --kernel-times.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include <string>

namespace pan
{
    // Documented in src/common/gpu_context.cu.
    std::string gpu_device_name();
    void gpu_profile_begin();
    bool gpu_profile_write(const std::string &path);

} // namespace pan
