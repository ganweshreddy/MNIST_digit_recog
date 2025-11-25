#include "mnist_loader.hpp"
#include <iostream>
#include <fstream>
#include <Eigen/Dense>
void visualize(Eigen::MatrixXd mat, int nrows, int ncolumns)
{
    mat.resize(nrows, ncolumns);
    auto mat2 = mat.cast<bool>().transpose();
    std::cout << mat2 << std::endl;
}

int main(int argc, char const *argv[])
{
    std::string image_dataset_input;
    std::string image_tensor_output;
    size_t image_index;
    if (argc != 4)
    {
        std::cerr << "Usage: " << argv[0] << " <image_dataset_input> <image_tensor_output> <image_index>\n";
        // return EXIT_FAILURE;
        image_dataset_input = "../mnist-datasets/train-images.idx3-ubyte";
        image_tensor_output = "image_out.txt";
        image_index = std::stoull("0");
    }
    else
    {
        image_dataset_input = argv[1];
        image_tensor_output = argv[2];
        image_index = std::stoull(argv[3]);
    }
    try
    {
        int num_images, rows, cols;

        Eigen::MatrixXd images = read_mnist_images(image_dataset_input, num_images, rows, cols);

        if (image_index >= num_images)
        {
            throw std::out_of_range("Image index out of range.");
        }

        Eigen::MatrixXd single_image = images.row(image_index);
        visualize(single_image, rows, cols);

        std::ofstream out(image_tensor_output);
        if (!out.is_open())
        {
            throw std::runtime_error("Failed to open output file.");
        }

        Eigen::IOFormat CommaInitFmt(Eigen::StreamPrecision, 0, "\n", "\n", "", "", "", "\n");

        out << 2 << std::endl;
        out << rows << std::endl;
        out << cols << std::endl;
        out << single_image.transpose().format(CommaInitFmt) << std::endl;
        out.close();

        std::cout << "Successfully wrote image at index " << image_index << " to " << image_tensor_output << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
