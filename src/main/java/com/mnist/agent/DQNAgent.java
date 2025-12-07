package com.mnist.agent;

import com.mnist.app.Config;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.IOException;
import java.util.Random;

public class DQNAgent {
    private final MultiLayerNetwork qNetwork;
    private final MultiLayerNetwork targetNetwork;
    private final Random random;
    private double epsilon;

    public DQNAgent() {
        this.qNetwork = NeuralNetwork.createQNetwork();
        this.targetNetwork = NeuralNetwork.createQNetwork();
        this.random = new Random(42);
        this.epsilon = Config.EPSILON_START;
    }

    public int selectAction(INDArray state) {
        if (random.nextDouble() < epsilon) {
            return random.nextInt(Config.NUM_CLASSES);
        }
        INDArray qValues = qNetwork.output(state);
        return Nd4j.argMax(qValues, 1).getInt(0);
    }

    public void train(INDArray states, int[] actions, double[] rewards,
                      INDArray nextStates, boolean[] dones) {
        INDArray currentQ = qNetwork.output(states);
        INDArray targetQ = targetNetwork.output(nextStates);
        INDArray targets = currentQ.dup();

        for (int i = 0; i < actions.length; i++) {
            double target = rewards[i];
            if (!dones[i]) {
                target += Config.GAMMA * Nd4j.max(targetQ.getRow(i)).getDouble(0);
            }
            targets.putScalar(new int[]{i, actions[i]}, target);
        }

        qNetwork.fit(states, targets);
    }

    public void updateTargetNetwork() {
        targetNetwork.setParams(qNetwork.params());
    }

    public void decayEpsilon() {
        epsilon = Math.max(Config.EPSILON_MIN, epsilon * Config.EPSILON_DECAY);
    }

    public double getEpsilon() {
        return epsilon;
    }

    public MultiLayerNetwork getQNetwork() {
        return qNetwork;
    }

    public void save(String path) throws IOException {
        qNetwork.save(new File(path), true);
    }

    public void load(String path) throws IOException {
        MultiLayerNetwork loaded = MultiLayerNetwork.load(new File(path), true);
        qNetwork.setParams(loaded.params());
        targetNetwork.setParams(loaded.params());
    }

}