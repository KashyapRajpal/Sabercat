// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/logger.h"

#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <utility>
#include <version>

namespace sabercat
{

Logger::Level Logger::s_level = Logger::Level::Info;
std::string Logger::s_logFilePath;
std::ofstream Logger::s_logFile;
std::mutex Logger::s_mutex;

namespace
{

// The level is read by log() and written by setLevel() on any thread, so every
// access is a relaxed atomic operation. std::atomic_ref is used where the
// library provides it; the compiler builtins cover the rest.
template <typename L>
L loadLevel(L & slot)
{
#if defined(__cpp_lib_atomic_ref)
    static_assert(std::atomic_ref<L>::is_always_lock_free);
    static_assert(std::atomic_ref<L>::required_alignment <= alignof(L));
    std::atomic_ref<L> ref(slot);
    return ref.load(std::memory_order_relaxed);
#else
    L result;
    __atomic_load(&slot, &result, __ATOMIC_RELAXED);
    return result;
#endif
}

template <typename L>
void storeLevel(L & slot, L value)
{
#if defined(__cpp_lib_atomic_ref)
    static_assert(std::atomic_ref<L>::is_always_lock_free);
    static_assert(std::atomic_ref<L>::required_alignment <= alignof(L));
    std::atomic_ref<L> ref(slot);
    ref.store(value, std::memory_order_relaxed);
#else
    __atomic_store(&slot, &value, __ATOMIC_RELAXED);
#endif
}

} // namespace

void Logger::setLevel(Level level)
{
    storeLevel(s_level, level);
}

bool Logger::setLogFile(const std::string & utf8Path)
{
    std::lock_guard<std::mutex> lock(s_mutex);
    if (s_logFile.is_open())
    {
        s_logFile.close();
    }
    s_logFilePath.clear();
    if (utf8Path.empty())
    {
        return true;
    }

    std::ofstream file(std::filesystem::u8path(utf8Path), std::ios::out | std::ios::app);
    if (!file)
    {
        std::cerr << "[WARN] could not open log file " << utf8Path << std::endl;
        return false;
    }
    s_logFile = std::move(file);
    s_logFilePath = utf8Path;
    return true;
}

std::string Logger::logFilePath()
{
    std::lock_guard<std::mutex> lock(s_mutex);
    return s_logFilePath;
}

void Logger::debug(const std::string & message)
{
    log(Level::Debug, message);
}

void Logger::info(const std::string & message)
{
    log(Level::Info, message);
}

void Logger::warning(const std::string & message)
{
    log(Level::Warning, message);
}

void Logger::error(const std::string & message)
{
    log(Level::Error, message);
}

void Logger::critical(const std::string & message)
{
    log(Level::Critical, message);
}

void Logger::log(Level level, const std::string & message)
{
    if (level < loadLevel(s_level))
    {
        return;
    }

    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    // localtime_s / localtime_r fill the caller's struct, so concurrent log() calls
    // do not share the static buffer that std::localtime returns.
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &time);
#else
    localtime_r(&time, &tm);
#endif

    std::string level_str;
    std::ostream * output = &std::cout;

    switch (level)
    {
    case Level::Debug:
        level_str = "DEBUG";
        break;
    case Level::Info:
        level_str = "INFO";
        break;
    case Level::Warning:
        level_str = "WARN";
        output = &std::cerr;
        break;
    case Level::Error:
        level_str = "ERROR";
        output = &std::cerr;
        break;
    case Level::Critical:
        level_str = "CRITICAL";
        output = &std::cerr;
        break;
    }

    std::ostringstream line;
    line << "[" << std::put_time(&tm, "%H:%M:%S") << "] [" << level_str << "] " << message;

    std::lock_guard<std::mutex> lock(s_mutex);
    *output << line.str() << std::endl;
    if (s_logFile.is_open())
    {
        s_logFile << line.str() << '\n';
        s_logFile.flush();
    }
}

} // namespace sabercat
