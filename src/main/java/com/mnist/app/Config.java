package com.mnist.app;

public class Config {
    // Hyperparamètres RL
    public static final double LEARNING_RATE = 0.001;
    public static final double GAMMA = 0.99;
    public static final double EPSILON_START = 1.0;
    public static final double EPSILON_MIN = 0.01;
    public static final double EPSILON_DECAY = 0.995;

    // Paramètres d'entraînement
    public static final int BATCH_SIZE = 32;
    public static final int MEMORY_SIZE = 10000;
    public static final int NUM_EPISODES = 100;
    public static final int STEPS_PER_EPISODE = 1000;
    public static final int TARGET_UPDATE_FREQ = 100;

    // MNIST
    public static final int IMAGE_SIZE = 28;
    public static final int INPUT_SIZE = 784; // 28x28
    public static final int NUM_CLASSES = 10; // 0-9

    // Récompenses
    public static final double CORRECT_REWARD = 1.0;
    public static final double INCORRECT_REWARD = -0.5;

    // Chemins
    public static final String MODEL_PATH = "models/mnist-dqn.zip";
    public static final String METRICS_PATH = "results/metrics.csv";
}