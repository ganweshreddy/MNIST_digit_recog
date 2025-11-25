#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <bit>
#include <Eigen/Dense>

// Function to swap endianness
//uint32_t swap_endian(uint32_t val)
//{
//    return ((val >> 24) & 0x000000FF) |
//           ((val >> 8) & 0x0000FF00) |
//           ((val << 8) & 0x00FF0000) |
//           ((val << 24) & 0xFF000000);
//}

template <typename T>
T swap_endian(T u)
{
  static_assert(CHAR_BIT == 8, "CHAR_BIT != 8");

  union
  {
    T u;
    unsigned char u8[sizeof(T)];
  } source, dest;

  source.u = u;

  for (size_t k = 0; k < sizeof(T); k++)
    dest.u8[k] = source.u8[sizeof(T) - k - 1];

  return dest.u;
}

// Function to read MNIST images
Eigen::MatrixXd read_mnist_images(const std::string &filename, int &num_images, int &rows, int &cols)
{
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file: " + filename);

    uint32_t magic_number, num_items, num_rows, num_cols;
    file.read(std::bit_cast<char *>(&magic_number), sizeof(magic_number));
    file.read(std::bit_cast<char *>(&num_items), sizeof(num_items));
    file.read(std::bit_cast<char *>(&num_rows), sizeof(num_rows));
    file.read(std::bit_cast<char *>(&num_cols), sizeof(num_cols));

    // Convert from big-endian
    num_images = swap_endian(num_items);
    rows = swap_endian(num_rows);
    cols = swap_endian(num_cols);

    Eigen::MatrixXd images(num_images, rows * cols);
    std::vector<uint8_t> buffer(rows * cols);
    Eigen::VectorXd fillvec(rows * cols);

    for (auto col : images.rowwise())
    {
        for (int j = 0; j < rows * cols; ++j)
        {
            uint8_t val = 0;
            file.read(std::bit_cast<char *>(&val), 1);
            fillvec(j) = static_cast<double>(swap_endian(val)) / 255.0;
        }
        col = fillvec; // Normalize pixel values
    }

    file.close();
    return images;
}

// Function to read MNIST labels
Eigen::MatrixXd read_mnist_labels(const std::string &filename, int &num_labels)
{
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file: " + filename);

    uint32_t magic_number, num_items;
    file.read(reinterpret_cast<char *>(&magic_number), sizeof(magic_number));
    file.read(reinterpret_cast<char *>(&num_items), sizeof(num_items));

    num_labels = swap_endian(num_items);
    Eigen::MatrixXd labels = Eigen::MatrixXd::Zero(num_labels, 10);

    for (int i = 0; i < num_labels; i++)
    {
        uint8_t label;
        file.read(reinterpret_cast<char *>(&label), 1);
        labels(i, label) = 1.0; // One-hot encoding
    }
    file.close();
    return labels;
}
