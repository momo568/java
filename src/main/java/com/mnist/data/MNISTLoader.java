package com.mnist.data;

import com.mnist.app.Config;
import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;

public class MNISTLoader {
    private static final Logger log = LoggerFactory.getLogger(MNISTLoader.class);

    public static DataSetIterator getTrainingIterator() {
        try {
            log.info("Chargement des données d'entraînement MNIST...");
            return new MnistDataSetIterator(Config.BATCH_SIZE, true, 12345);
        } catch (IOException e) {
            log.error("Erreur lors du chargement des données d'entraînement", e);
            throw new RuntimeException(e);
        }
    }

    public static DataSetIterator getTestIterator() {
        try {
            log.info("Chargement des données de test MNIST...");
            return new MnistDataSetIterator(Config.BATCH_SIZE, false, 12345);
        } catch (IOException e) {
            log.error("Erreur lors du chargement des données de test", e);
            throw new RuntimeException(e);
        }
    }
}