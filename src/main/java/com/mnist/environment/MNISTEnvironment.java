package com.mnist.environment;

import com.mnist.app.Config;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;

public class MNISTEnvironment {
    private final DataSetIterator dataIterator;
    private DataSet currentBatch;
    private int currentIndex;
    private State currentState;
    private boolean done;

    public MNISTEnvironment(DataSetIterator iterator) {
        this.dataIterator = iterator;
        reset();
    }

    public State reset() {
        // Charger un nouveau batch si nécessaire
        if (currentBatch == null || currentIndex >= currentBatch.numExamples()) {
            if (dataIterator.hasNext()) {
                currentBatch = dataIterator.next();
            } else {
                dataIterator.reset();
                currentBatch = dataIterator.next();
            }
            currentIndex = 0;
        }

        // Sélectionner une image
        INDArray image = currentBatch.getFeatures().getRow(currentIndex);
        INDArray labelArray = currentBatch.getLabels().getRow(currentIndex);

        // CORRECTION : Déterminer l'axe correct selon le rank du labelArray
        int label;
        int axis = labelArray.rank() == 1 ? 0 : 1;
        label = Nd4j.argMax(labelArray, axis).getInt(0);

        currentState = new State(image, label);
        currentIndex++;
        done = false;

        return currentState;
    }

    public StepResult step(int action) {
        boolean correct = action == currentState.label();
        double reward = correct ? Config.CORRECT_REWARD : Config.INCORRECT_REWARD;

        done = true;
        State nextState = reset();

        return new StepResult(nextState, reward, done, correct);
    }

    public State getCurrentState() {
        return currentState;
    }

    public boolean isDone() {
        return done;
    }

    public record StepResult(State nextState, double reward, boolean done, boolean correct) {}
}
