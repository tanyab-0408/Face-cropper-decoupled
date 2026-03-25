#include "FilePathParser.h"
#include <regex>
#include <iostream>
#include <filesystem>
#include <sstream>

VideoFileInfo FilePathParser::parse(const std::string& filePath) {
    VideoFileInfo info;
    info.valid = false;
    
    // Extract date from path
    info.date = extractDateFromPath(filePath);
    if (info.date.empty()) {
        info.errorMessage = "Could not extract date from path";
        return info;
    }
    
    // Convert to compact format (YYYYMMDD)
    info.dateCompact = info.date;
    info.dateCompact.erase(
        std::remove(info.dateCompact.begin(), info.dateCompact.end(), '-'),
        info.dateCompact.end()
    );
    
    // Extract filename
    std::filesystem::path path(filePath);
    std::string filename = path.filename().string();
    
    // Parse time from filename
    if (!parseTimeFromFilename(filename, info.startTime)) {
        info.errorMessage = "Could not parse time from filename: " + filename;
        return info;
    }
    
    // Extract hour from start time (HH:MM:SS -> HH)
    if (info.startTime.length() >= 2) {
        info.hour = info.startTime.substr(0, 2);
    }

    // Extract batch and serial from path structure
    extractPathSegments(filePath, info.batchNumber, info.serialNumber);
    
    info.valid = true;
    return info;
}

void FilePathParser::extractPathSegments(
    const std::string& filePath,
    std::string& batchNumber,
    std::string& serialNumber
) {
    // Normalise separators to '/'
    std::string normalised = filePath;
    std::replace(normalised.begin(), normalised.end(), '\\', '/');

    // Split into segments
    std::vector<std::string> segments;
    std::stringstream ss(normalised);
    std::string token;
    while (std::getline(ss, token, '/')) {
        if (!token.empty()) segments.push_back(token);
    }

    // Find the segment that matches YYYY-MM-DD
    std::regex datePattern(R"(\d{4}-\d{2}-\d{2})");
    int dateIdx = -1;
    for (int i = 0; i < (int)segments.size(); ++i) {
        if (std::regex_match(segments[i], datePattern)) {
            dateIdx = i;
            break;
        }
    }

    // Structure: .../{batch}/{serial}/{date}/...
    // dateIdx - 1 = serial, dateIdx - 2 = batch
    if (dateIdx >= 2) {
        serialNumber = segments[dateIdx - 1];
        batchNumber  = segments[dateIdx - 2];
    } else if (dateIdx == 1) {
        serialNumber = segments[dateIdx - 1];
        batchNumber  = "";
    } else {
        serialNumber = "";
        batchNumber  = "";
    }
}

std::string FilePathParser::extractDateFromPath(const std::string& filePath) {
    // Look for YYYY-MM-DD pattern in path
    std::regex datePattern(R"((\d{4})-(\d{2})-(\d{2}))");
    std::smatch match;
    
    if (std::regex_search(filePath, match, datePattern)) {
        return match[0].str();
    }
    
    return "";
}

bool FilePathParser::parseTimeFromFilename(
    const std::string& filename,
    std::string& startTime
) {
    // Pattern: HH.MM.SS-HH.MM.SS[M][0@0][0].dav
    // Example: 14.53.04-14.53.34[M][0@0][0].dav
    // std::regex timePattern(R"((\d{2})\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})\.(\d{2}))");
    // Matches either single time or time range
    std::regex timePattern(R"((\d{2})\.(\d{2})\.(\d{2})(?:-(\d{2})\.(\d{2})\.(\d{2}))?)");
    std::smatch match;
    
    if (!std::regex_search(filename, match, timePattern)) {
        return false;
    }
    
    // Extract start time components
    std::string startHour = match[1].str();
    std::string startMin = match[2].str();
    std::string startSec = match[3].str();
    
    // // Extract end time components
    // std::string endHour = match[4].str();
    // std::string endMin = match[5].str();
    // std::string endSec = match[6].str();
    
    // Format as HH:MM:SS
    startTime = startHour + ":" + startMin + ":" + startSec;
    // endTime = endHour + ":" + endMin + ":" + endSec;
    
    // Calculate duration
    // durationSeconds = calculateDuration(startTime, endTime);
    
    return true;
}

int FilePathParser::timeToSeconds(const std::string& time) {
    // Parse HH:MM:SS to seconds
    int hours = 0, minutes = 0, seconds = 0;
    char colon;
    
    std::istringstream ss(time);
    ss >> hours >> colon >> minutes >> colon >> seconds;
    
    return hours * 3600 + minutes * 60 + seconds;
}

int FilePathParser::calculateDuration(const std::string& startTime, const std::string& endTime) {
    int startSeconds = timeToSeconds(startTime);
    int endSeconds = timeToSeconds(endTime);
    
    int duration = endSeconds - startSeconds;
    
    // Handle case where end time is past midnight
    if (duration < 0) {
        duration += 24 * 3600;  // Add 24 hours
    }
    
    return duration;
}
