#include "mnist_loader.hpp"
#include <iostream>
#include <fstream>
#include <Eigen/Dense>

int main(int argc, char const *argv[]) {
    if (argc != 4){
        std::cerr << "Usage: " << argv[0] << " <label_dataset_input> <label_tensor_output> <label_index>\n";
        return EXIT_FAILURE;
    }

    std::string label_dataset_input(argv[1]);
    std::string label_tensor_output(argv[2]);
    size_t label_index = std::stoull(argv[3]);

    try {
        int num_labels;

        Eigen::MatrixXd labels = read_mnist_labels(label_dataset_input, num_labels);

        if (label_index >= num_labels) {
            throw std::out_of_range("Label index out of range.");
        }

        Eigen::VectorXd single_label = labels.row(label_index);

        std::ofstream out(label_tensor_output);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to open output file.");
        }

        out << 1 << std::endl;
        out << 10 << std::endl;
        out << single_label << std::endl;
        out.close();

        std::cout << "Successfully wrote label at index " << label_index << " to " << label_tensor_output << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
