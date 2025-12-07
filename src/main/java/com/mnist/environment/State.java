package com.mnist.environment;

import org.nd4j.linalg.api.ndarray.INDArray;

public record State(INDArray image, int label) {
    public State {
        if (image == null) {
            throw new IllegalArgumentException("Image cannot be null");
        }
    }

    public INDArray flatten() {
        return image.reshape(1, -1);
    }
}