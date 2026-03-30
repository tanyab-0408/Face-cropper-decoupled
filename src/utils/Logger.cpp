#include "Logger.h"
#include "json.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <exception>

using json = nlohmann::json;

Logger& Logger::getInstance() {
    static Logger instance;
    return instance;
}

void Logger::initialize(const std::string& logRootPath) {
    logRootPath_ = logRootPath;
    
    // Create log directory if it doesn't exist
    std::filesystem::create_directories(logRootPath_);
    
    std::cout << "📊 Logger initialized: " << logRootPath_ << std::endl;
}

void Logger::logState(
    const std::string& filename,
    FileStatus status,
    const std::string& boothCode,
    int progressPct,
    const std::string& errorMsg,
    long long processingTimeMs,
    double avgFps

) {
    try {
        // Build JSON manually (safer than using nlohmann::json which might be causing issues)
        std::stringstream jsonLine;
        jsonLine << "{"
                 << "\"filename\":\"" << filename << "\","
                 << "\"status\":\"" << statusToString(status) << "\","
                 << "\"timestamp\":\"" << getCurrentTimestamp() << "\","
                 << "\"progress_pct\":" << progressPct << ","
                 << "\"booth_code\":\"" << boothCode << "\","
                 << "\"error_msg\":";
        
        if (errorMsg.empty()) {
            jsonLine << "null";
        } else {
            // Escape quotes in error message
            std::string escapedMsg = errorMsg;
            size_t pos = 0;
            while ((pos = escapedMsg.find("\"", pos)) != std::string::npos) {
                escapedMsg.replace(pos, 1, "\\\"");
                pos += 2;
            }
            jsonLine << "\"" << escapedMsg << "\"";
        }
        // Add processing time if provided
        if (processingTimeMs >= 0) {
            jsonLine << ",\"processing_time_ms\":" << processingTimeMs;
        }
        
        // Add average FPS if provided
        if (avgFps >= 0) {
            // Format to 2 decimal places
            jsonLine << ",\"avg_fps\":" << std::fixed << std::setprecision(2) << avgFps;
        }
        
        
        jsonLine << "}";
        
        // Also print to console for debugging
        // std::cout << "[LOG] " << statusToString(status) 
        //           << " - File: " << filename 
        //           << " - Progress: " << progressPct << "%" << std::endl;
        if (processingTimeMs >= 0) {
            std::cout << " - Time: " << processingTimeMs << "ms";
        }
        if (avgFps >= 0) {
            std::cout << " - FPS: " << std::fixed << std::setprecision(2) << avgFps;
        }
        std::cout << std::endl;
        // Thread-safe append
        appendJsonLine(jsonLine.str());
        
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Logger exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[ERROR] Logger unknown exception" << std::endl;
    }
}

std::string Logger::statusToString(FileStatus status) {
    switch (status) {
        case FileStatus::QUEUED:      return "QUEUED";
        case FileStatus::PROCESSING:  return "PROCESSING";
        case FileStatus::INFERENCING: return "INFERENCING";
        case FileStatus::COMPLETED:   return "COMPLETED";
        case FileStatus::FAILED:      return "FAILED";
        case FileStatus::SKIPPED:     return "SKIPPED";
        default:                      return "UNKNOWN";
    }
}

std::string Logger::getCurrentTimestamp() {
    // Get current time with microseconds
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    auto now_us = std::chrono::duration_cast<std::chrono::microseconds>(
        now.time_since_epoch()
    ) % 1000000;
    
    // Format: 2025-12-01T12:50:30.123456Z
    std::stringstream ss;
    
    // Use gmtime_s on Windows (thread-safe)
    #ifdef _WIN32
        struct tm timeinfo;
        gmtime_s(&timeinfo, &now_time_t);
        ss << std::put_time(&timeinfo, "%Y-%m-%dT%H:%M:%S");
    #else
        ss << std::put_time(std::gmtime(&now_time_t), "%Y-%m-%dT%H:%M:%S");
    #endif
    
    ss << '.' << std::setfill('0') << std::setw(6) << now_us.count() << 'Z';
    
    return ss.str();
}

std::string Logger::getCurrentDate() {
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    
    // Format: YYYY-MM-DD
    std::stringstream ss;
    
    // Use gmtime_s on Windows (thread-safe)
    #ifdef _WIN32
        struct tm timeinfo;
        gmtime_s(&timeinfo, &now_time_t);
        ss << std::put_time(&timeinfo, "%Y-%m-%d");
    #else
        ss << std::put_time(std::gmtime(&now_time_t), "%Y-%m-%d");
    #endif
    
    return ss.str();
}

std::string Logger::getLogFilePath() {
    std::string date = getCurrentDate();
    return logRootPath_ + "/lifecycle_" + date + ".jsonl";
}

void Logger::appendJsonLine(const std::string& jsonLine) {
    try {
        // Lock for thread safety
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::string filePath = getLogFilePath();
        
        // Ensure directory exists
        std::filesystem::path logPath(filePath);
        std::filesystem::path logDir = logPath.parent_path();
        
        if (!std::filesystem::exists(logDir)) {
            std::filesystem::create_directories(logDir);
        }
        
        // Open file in append mode
        std::ofstream file(filePath, std::ios::app);
        
        if (!file.is_open()) {
            std::cerr << "[ERROR] Failed to open log file: " << filePath << std::endl;
            return;
        }
        
        // Write JSON line
        file << jsonLine << std::endl;
        file.close();
        
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Logger exception: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[ERROR] Logger unknown exception" << std::endl;
    }
}

void Logger::logError(const std::string& errorMsg) {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        
        std::stringstream jsonLine;
        jsonLine << "{"
                 << "\"type\":\"ERROR\","
                 << "\"timestamp\":\"" << getCurrentTimestamp() << "\","
                 << "\"message\":\"";
        
        // Escape quotes in error message
        std::string escapedMsg = errorMsg;
        size_t pos = 0;
        while ((pos = escapedMsg.find("\"", pos)) != std::string::npos) {
            escapedMsg.replace(pos, 1, "\\\"");
            pos += 2;
        }
        jsonLine << escapedMsg << "\"}";
        
        // Write directly to file (don't call appendJsonLine - would cause deadlock)
        std::string filePath = getLogFilePath();
        
        // Ensure directory exists
        std::filesystem::path logPath(filePath);
        std::filesystem::path logDir = logPath.parent_path();
        
        if (!std::filesystem::exists(logDir)) {
            std::filesystem::create_directories(logDir);
        }
        
        // Open file in append mode
        std::ofstream file(filePath, std::ios::app);
        
        if (file.is_open()) {
            file << jsonLine.str() << std::endl;
            file.close();
        }
        
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Logger exception in logError: " << e.what() << std::endl;
    }
}
