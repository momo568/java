package com.mnist.data;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

public class DataPreprocessor {

    /**
     * Normalise une image entre 0 et 1
     */
    public static INDArray normalize(INDArray image) {
        return image.div(255.0);
    }

    /**
     * Ajoute du bruit pour l'augmentation de données
     * Compatible ND4J 1.0.0-M2.1
     */
    public static INDArray addNoise(INDArray image, double noiseLevel) {
        INDArray noise = Nd4j.randn(image.shape()).mul(noiseLevel);

        INDArray noisy = image.add(noise);

        // Clamp / Clip manuel car "clip()" n'existe pas dans M2.1
        noisy = Transforms.max(noisy, 0.0);  // impose min = 0
        noisy = Transforms.min(noisy, 1.0);  // impose max = 1

        return noisy;
    }

    /**
     * Convertit un tableau de pixels en INDArray
     */
    public static INDArray fromPixels(double[] pixels) {
        return Nd4j.create(pixels).reshape(1, pixels.length);
    }
}
