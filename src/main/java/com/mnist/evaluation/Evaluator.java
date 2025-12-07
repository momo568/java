package com.mnist.evaluation;

import com.mnist.agent.DQNAgent;
import com.mnist.app.Config;
import com.mnist.environment.MNISTEnvironment;
import com.mnist.environment.State;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class Evaluator {
    private static final Logger log = LoggerFactory.getLogger(Evaluator.class);

    public static EvaluationResult evaluate(DQNAgent agent,
                                            DataSetIterator testData,
                                            int numSamples) {
        log.info("Évaluation sur {} échantillons...", numSamples);

        MNISTEnvironment env = new MNISTEnvironment(testData);
        ConfusionMatrix confusionMatrix = new ConfusionMatrix(Config.NUM_CLASSES);

        int correct = 0;
        for (int i = 0; i < numSamples; i++) {
            State state = env.reset();
            INDArray stateArray = state.flatten();

            INDArray qValues = agent.getQNetwork().output(stateArray);
            int predicted = Nd4j.argMax(qValues, 1).getInt(0);
            int actual = state.label();

            confusionMatrix.add(actual, predicted);
            if (predicted == actual) correct++;
        }

        double accuracy = (double) correct / numSamples * 100;
        log.info("Précision: {:.2f}% ({}/{})", accuracy, correct, numSamples);

        confusionMatrix.print();

        return new EvaluationResult(accuracy, correct, numSamples, confusionMatrix);
    }

    public record EvaluationResult(double accuracy, int correct, int total,
                                   ConfusionMatrix confusionMatrix) {}
}