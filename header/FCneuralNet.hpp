#ifndef FCNEURALNET
#define FCNEURALNET

#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <cfloat>

#include "configreader.hpp"

class FCNeuralnet
{

public:
    FCNeuralnet(const size_t &inputsize, const size_t &no_of_outputs, const NeuralNetworkParams &nnparm) : inputsize(inputsize),
                                                                                                           outputsize(no_of_outputs),
                                                                                                           nnparams(nnparm),
                                                                                                           output()
    {
        weight_bias[0] = Eigen::MatrixXd::Random(nnparams.hidden_size, inputsize + 1);
        weight_bias[1] = Eigen::MatrixXd::Random(outputsize, nnparams.hidden_size + 1);
    }

    Eigen::MatrixXd train(const Eigen::MatrixXd &img, const Eigen::MatrixXd &labels)
    {
        forward(img);
        backward(img, labels);
        return crossentropyloss(labels);
    }

    inline Eigen::MatrixXd crossentropyloss(const Eigen::MatrixXd &actual_out) const
    {
        return -(actual_out.array() * output.array().log()).colwise().sum();
    }

    inline Eigen::MatrixXd forward(const Eigen::MatrixXd &images)
    {
        auto padded_data = pad_data(images);
        hiddernlayers = weight_bias[0] * padded_data;
        activationlayers = relu(hiddernlayers);
        padded_data = pad_data(activationlayers);
        output = softmax(weight_bias[1] * padded_data);
        return output;
    }

private: 
    inline void backward(const Eigen::MatrixXd &images, const Eigen::MatrixXd &actual_out)
    {
        auto &wb0 = weight_bias[0];
        auto &wb1 = weight_bias[1];
        Eigen::MatrixXd dz1 = output - actual_out;
        Eigen::MatrixXd dw = dz1 * activationlayers.transpose() / nnparams.batch_size;
        Eigen::MatrixXd db = dz1.rowwise().sum() / nnparams.batch_size;
        Eigen::MatrixXd gradval1(wb1.rows(), wb1.cols());
        gradval1 << dw, db;
        auto intenalcalc = wb1.leftCols(wb1.cols() - 1).transpose() * dz1;
        Eigen::MatrixXd dz0 = (intenalcalc).array() * relu_dev(hiddernlayers).array();
        dw = dz0 * images.transpose();
        db = dz0.rowwise().sum() / nnparams.batch_size;

        Eigen::MatrixXd gradval0(wb0.rows(), wb0.cols());
        gradval0 << dw, db;

        updateWeightsWithSGD(gradval0, gradval1);
    }

    inline Eigen::MatrixXd relu_dev(const Eigen::MatrixXd &mat)
    {
        return (mat.array() >= 0).cast<double>();
    }

    inline Eigen::MatrixXd relu(const Eigen::MatrixXd &hlayer)
    {
        return hlayer.cwiseMax(0);
    }

    inline Eigen::MatrixXd softmax(Eigen::MatrixXd alayer)
    {
        alayer.rowwise() -= alayer.colwise().maxCoeff();
        alayer = alayer.array().exp();
        Eigen::VectorXd val = alayer.colwise().sum();
        for (size_t i = 0; auto coloumref : alayer.colwise())
            coloumref /= val(i++);
        return alayer;
    }

    inline void updateWeightsWithSGD(const Eigen::MatrixXd &gval0, const Eigen::MatrixXd &gval1)
    {
        weight_bias[0] -= nnparams.learning_rate * gval0;
        weight_bias[1] -= nnparams.learning_rate * gval1;
    }

    Eigen::MatrixXd pad_data(const Eigen::MatrixXd &blk)
    {
        Eigen::MatrixXd newmat = Eigen::MatrixXd::Ones(blk.rows() + 1, blk.cols());
        newmat.topRows(blk.rows()) = blk;
        return newmat;
    }

private:
    const size_t inputsize;
    const size_t outputsize;
    const NeuralNetworkParams nnparams;
    std::array<Eigen::MatrixXd, 2> weight_bias;
    Eigen::MatrixXd hiddernlayers;
    Eigen::MatrixXd activationlayers;
    Eigen::MatrixXd output;
};

size_t inverse_one_hot(const Eigen::RowVectorXd &label)
{
    return std::distance(label.begin(), std::max_element(label.begin(), label.end()));
}

#endif