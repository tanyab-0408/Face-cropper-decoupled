#pragma once

#include <string>
#include <map>

class Config {
public:
    // Static method to get the single instance (Singleton pattern)
    static Config& getInstance();
    
    // Load configuration from .env file
    void load(const std::string& filename = ".env");
    
    // Get configuration value by key
    std::string get(const std::string& key, const std::string& defaultValue = "") const;
    
    // Get integer value
    int getInt(const std::string& key, int defaultValue = 0) const;
    
    // Get float value
    float getFloat(const std::string& key, float defaultValue = 0.0f) const;

private:
    // Private constructor (Singleton pattern - only one instance allowed)
    Config() = default;
    
    // Delete copy constructor and assignment operator (prevent copying)
    Config(const Config&) = delete;
    Config& operator=(const Config&) = delete;
    
    // Storage for key-value pairs
    std::map<std::string, std::string> configMap_;
};
