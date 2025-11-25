#pragma once

#include <string>
#include <fstream>
#include <unordered_map>
#include <sstream>

struct NeuralNetworkParams
{
    size_t num_epochs{};
    size_t batch_size{};
    size_t hidden_size{};
    double learning_rate{};
    std::string rel_path_train_images{};
    std::string rel_path_train_labels{};
    std::string rel_path_test_images{};
    std::string rel_path_test_labels{};
    std::string rel_path_log_file{};
};

NeuralNetworkParams configfile_to_nnparams(std::string &filename)
{
    NeuralNetworkParams nn;
    std::ifstream configFile(filename);
    std::string line;
    while (std::getline(configFile, line))
    {
        std::istringstream iss(line);
        std::string key;
        if (std::getline(iss, key, '='))
        {
            std::string value;
            std::getline(iss, value);
            std::erase(key, ' ');
            std::erase(value, ' ');
            if (key == "num_epochs")
                nn.num_epochs = std::stoul(value);
            else if (key == "batch_size")
                nn.batch_size = std::stoul(value);
            else if (key == "hidden_size")
                nn.hidden_size = std::stoul(value);
            else if (key == "learning_rate")
                nn.learning_rate = std::stod(value);
            else if (key == "rel_path_train_images")
                nn.rel_path_train_images = value;
            else if (key == "rel_path_train_labels")
                nn.rel_path_train_labels = value;
            else if (key == "rel_path_test_images")
                nn.rel_path_test_images = value;
            else if (key == "rel_path_test_labels")
                nn.rel_path_test_labels = value;
            else if (key == "rel_path_log_file")
                nn.rel_path_log_file = value;
        }
    }
    return nn;
}
