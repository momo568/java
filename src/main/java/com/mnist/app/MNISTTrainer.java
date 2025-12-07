package com.mnist.app;

import com.mnist.data.MNISTLoader;
import com.mnist.evaluation.Evaluator;
import com.mnist.training.Trainer;
import com.mnist.ui.MNISTViewer;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;

public class MNISTTrainer {
    private static final Logger log = LoggerFactory.getLogger(MNISTTrainer.class);

    public static void main(String[] args) {
        try {
            log.info("=== MNIST Reinforcement Learning Agent ===");

            // Charger les données
            DataSetIterator trainData = MNISTLoader.getTrainingIterator();
            DataSetIterator testData = MNISTLoader.getTestIterator();

            // Entraîner
            Trainer trainer = new Trainer(trainData);

            // Lancer l'interface en parallèle AVANT l'entraînement
            new Thread(() -> javafx.application.Application.launch(MNISTViewer.class, String.valueOf(trainer))).start();

            long startTime = System.currentTimeMillis();
            trainer.train();  // ou trainer.train(100) selon votre méthode
            long duration = (System.currentTimeMillis() - startTime) / 1000;

            log.info("Entraînement terminé en {} secondes", duration);

            // Sauvegarder le modèle
            new File("models").mkdirs();
            trainer.getAgent().save(Config.MODEL_PATH);
            log.info("Modèle sauvegardé: {}", Config.MODEL_PATH);

            // Évaluer
            Evaluator.evaluate(trainer.getAgent(), testData, 1000);

        } catch (Exception e) {
            log.error("Erreur", e);
        }
    }
}
