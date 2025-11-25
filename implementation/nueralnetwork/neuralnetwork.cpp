#include <iostream>
#include <iomanip>
#include "mnist_loader.hpp"
#include "configreader.hpp"
#include "FCneuralNet.hpp"

int main(int argc, char const *argv[])
{
    bool debugprint = true;
    bool accurprint = true;
    std::string configfilepath;
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <mnist config file>\n";
        configfilepath = "../mnist-configs/input-ci.config";
    }
    else
        configfilepath = argv[1];

    auto nnparams = configfile_to_nnparams(configfilepath);

    int numimages;
    int numlabels;
    int rows;
    int cols;

    auto train_image = read_mnist_images(nnparams.rel_path_train_images, numimages, rows, cols);
    auto train_labels = read_mnist_labels(nnparams.rel_path_train_labels, numlabels);

    auto imagesize = rows * cols;
    auto outputclasses = 10;

    FCNeuralnet neuralnetwork(imagesize, outputclasses, nnparams);

    Eigen::MatrixXd images, labels, loss;
    for (size_t epochnum = 0; epochnum < nnparams.num_epochs; epochnum++)
    {
        for (size_t batchstart = 0; batchstart < numimages; batchstart += nnparams.batch_size)
        {

            images = train_image.middleRows(batchstart, nnparams.batch_size).transpose();
            labels = train_labels.middleRows(batchstart, nnparams.batch_size).transpose();
            auto loss = neuralnetwork.train(images, labels);
            auto avgloss = loss.sum() / nnparams.batch_size;
            if (debugprint && batchstart % 10000 == 0)
            {
                std::cout << "epoch is : " << std::setw(1) << epochnum
                          << " | batch start is: " << std::setw(2) << (batchstart)
                          << " | avgloss : " << std::fixed << std::setw(6) << std::setfill('0') << std::setprecision(3) << avgloss << std::endl;
            }
        }
    }

    int correct = 0, total = 0;
    size_t predicted = 0, actual = 0;
    auto test_image = read_mnist_images(nnparams.rel_path_test_images, total, rows, cols);
    auto test_labels = read_mnist_labels(nnparams.rel_path_test_labels, numlabels);

    std::ofstream logfile(nnparams.rel_path_log_file);

    auto total_batches = total / nnparams.batch_size;


    Eigen::MatrixXd outputs;

    for (size_t batchno = 0; batchno < total_batches; ++batchno)
    {
        int batchstart = batchno * nnparams.batch_size;
        logfile << "Current batch: " << batchno << std::endl;
        images = test_image.middleRows(batchstart, nnparams.batch_size).transpose();
        labels = test_labels.middleRows(batchstart, nnparams.batch_size).transpose();
        outputs = neuralnetwork.forward(images);
        for (size_t i = 0; i < nnparams.batch_size; ++i)
        {
            predicted = inverse_one_hot(outputs.col(i));
            actual = inverse_one_hot(labels.col(i));
            logfile << " - image " << i + batchstart
                    << ": Prediction=" << predicted
                    << ". Label=" << actual << std::endl;
            if (predicted == actual)
                ++correct;
        }
    }
    if (accurprint)
        std::cout << "accuracy on test data is " << 100 * static_cast<double>(correct) / total << "\n";
    return EXIT_SUCCESS;
}
