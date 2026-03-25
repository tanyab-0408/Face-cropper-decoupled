#include "Config.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>


Config& Config::getInstance() {
    // Static local variable - created once, lives for program lifetime
    static Config instance;
    return instance;
}

void Config::load(const std::string& filename) {
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "Warning: Could not open " << filename << std::endl;
        return;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        // Skip empty lines and comments
        if (line.empty() || line[0] == '#') {
            continue;
        }
        
        // Find the '=' separator
        size_t pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        
        // Extract key and value
        std::string key = line.substr(0, pos);
        std::string value = line.substr(pos + 1);
        
        // Trim whitespace from key
        key.erase(0, key.find_first_not_of(" \t\r\n"));
        key.erase(key.find_last_not_of(" \t\r\n") + 1);
        
        // Trim whitespace from value
        value.erase(0, value.find_first_not_of(" \t\r\n"));
        value.erase(value.find_last_not_of(" \t\r\n") + 1);
        
        // Store in map
        configMap_[key] = value;
    }
    
    file.close();
    std::cout << "Loaded " << configMap_.size() << " configuration entries from " << filename << std::endl;
}

std::string Config::get(const std::string& key, const std::string& defaultValue) const {
    // auto: Compiler deduces the type automatically
    auto it = configMap_.find(key);
    
    // Check if key exists
    if (it != configMap_.end()) {
        return it->second;  // second is the value in key-value pair
    }
    
    return defaultValue;
}

int Config::getInt(const std::string& key, int defaultValue) const {
    std::string value = get(key);
    
    if (value.empty()) {
        return defaultValue;
    }
    
    try {
        return std::stoi(value);  // String to integer
    } catch (const std::exception& e) {
        std::cerr << "Error converting " << key << " to int: " << e.what() << std::endl;
        return defaultValue;
    }
}

float Config::getFloat(const std::string& key, float defaultValue) const {
    std::string value = get(key);
    
    if (value.empty()) {
        return defaultValue;
    }
    
    try {
        return std::stof(value);  // String to float
    } catch (const std::exception& e) {
        std::cerr << "Error converting " << key << " to float: " << e.what() << std::endl;
        return defaultValue;
    }
}
