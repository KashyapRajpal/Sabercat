// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Build-time facts the apps and tests share: whether this is an AddressSanitizer build.
#pragma once

namespace sabercat::app
{

// True in an AddressSanitizer build (MSVC defines __SANITIZE_ADDRESS__; clang uses __has_feature).
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAddressSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kAddressSanitizer = true;
#else
constexpr bool kAddressSanitizer = false;
#endif
#else
constexpr bool kAddressSanitizer = false;
#endif

} // namespace sabercat::app
