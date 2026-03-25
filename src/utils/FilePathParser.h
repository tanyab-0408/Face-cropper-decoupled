#pragma once

#include <string>
#include <optional>

/**
 * FilePathParser - Extracts metadata from video file paths
 * 
 * Example path:
 * E:\SFTP_Root\Storepulse3\FWD251117\QL9TJSIZBZP2FXGH\2025-11-30\video_001\14\14.53.04-14.53.34[M][0@0][0].dav
 * 
 * Extracts:
 * - Date: 2025-11-30 (from path)
 * - Start time: 14:53:04
 * - End time: 14:53:34
 * - Duration: 30 seconds
 * 
 * C++ Concepts:
 * - std::optional: May or may not contain a value (safer than null)
 * - struct: Data container
 */

struct VideoFileInfo {
    std::string date;           // YYYY-MM-DD format
    std::string dateCompact;    // YYYYMMDD format
    std::string startTime;      // HH:MM:SS
    std::string endTime;        // HH:MM:SS
    int durationSeconds;        // Duration in seconds
    std::string hour;           // HH (for folder structure)
    std::string batchNumber;    // e.g. FWD260113  (segment before serialNumber)
    std::string serialNumber;   // e.g. DWC9QY57G9QLQQBV
    bool valid;                 // Whether parsing was successful
    std::string errorMessage;   // Error message if parsing failed
};

class FilePathParser {
public:
    /**
     * Parse video file path and extract metadata
     * 
     * @param filePath Full path to video file
     * @return VideoFileInfo with extracted data
     */
    static VideoFileInfo parse(const std::string& filePath);

private:
    // Extract date from path (looks for YYYY-MM-DD pattern)
    static std::string extractDateFromPath(const std::string& filePath);
    
    // Extract batch and serial number from path segments relative to inputRoot
    // Path structure: {inputRoot}/{batch}/{serial}/{date}/{videoId}/{hour}/{filename}
    // We locate the date segment and walk backwards to get serial and batch
    static void extractPathSegments(
        const std::string& filePath,
        std::string& batchNumber,
        std::string& serialNumber
    );
    
    // Parse filename to extract start/end times
    // Format: HH.MM.SS-HH.MM.SS[M][0@0][0].dav
    static bool parseTimeFromFilename(
        const std::string& filename,
        std::string& startTime
    );
    
    // Convert HH.MM.SS to seconds since midnight
    static int timeToSeconds(const std::string& time);
    
    // Calculate duration between two times
    static int calculateDuration(const std::string& startTime, const std::string& endTime);
};
