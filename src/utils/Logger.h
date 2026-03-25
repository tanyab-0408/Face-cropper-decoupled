#pragma once

#include <string>
#include <mutex>
#include <fstream>

/**
 * Logger - Thread-safe JSON Lines logger for scoreboard tracking
 * 
 * Features:
 * - Append-only JSON Lines format (one JSON object per line)
 * - Date-partitioned files (lifecycle_YYYY-MM-DD.jsonl)
 * - Thread-safe writes
 * - State tracking: QUEUED, PROCESSING, INFERENCING, COMPLETED, FAILED
 * 
 * C++ Concepts:
 * - std::mutex: Thread synchronization
 * - std::lock_guard: RAII-based lock management
 * - enum class: Strongly-typed enumerations
 */

enum class FileStatus {
    QUEUED,
    PROCESSING,
    INFERENCING,
    COMPLETED,
    FAILED,
    SKIPPED
};

class Logger {
public:
    static Logger& getInstance();
    
    // Initialize logger with root path
    void initialize(const std::string& logRootPath);
    
    // Log a state transition
    void logState(
        const std::string& filename,
        FileStatus status,
        const std::string& boothCode,
        int progressPct = 0,
        const std::string& errorMsg = "",
        long long processingTimeMs = -1,  // -1 means not set
        double avgFps = -1.0              // -1.0 means not set
    );
    
    // Log an error message
    void logError(const std::string& errorMsg);
    
    // Helper to convert status enum to string
    static std::string statusToString(FileStatus status);
    
    // Get current timestamp in ISO 8601 format
    static std::string getCurrentTimestamp();
    
    // Get current date in YYYY-MM-DD format
    static std::string getCurrentDate();

private:
    Logger() = default;
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;
    
    // Get the log file path for today
    std::string getLogFilePath();
    
    // Append a JSON line to the log file
    void appendJsonLine(const std::string& jsonLine);
    
    std::string logRootPath_;
    std::mutex mutex_;  // Protects file writes
};
