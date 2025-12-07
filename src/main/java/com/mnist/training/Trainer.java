package com.mnist.training;

import com.mnist.agent.DQNAgent;
import com.mnist.agent.ExperienceReplay;
import com.mnist.app.Config;
import com.mnist.environment.MNISTEnvironment;
import com.mnist.environment.State;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

public class Trainer {
    private static final Logger log = LoggerFactory.getLogger(Trainer.class);

    private final MNISTEnvironment environment;
    private final DQNAgent agent;
    private final ExperienceReplay replayBuffer;
    private final TrainingMetrics metrics;

    public Trainer(DataSetIterator trainData) {
        this.environment = new MNISTEnvironment(trainData);
        this.agent = new DQNAgent();
        this.replayBuffer = new ExperienceReplay(Config.MEMORY_SIZE);
        this.metrics = new TrainingMetrics();
    }

    public void train() {
        log.info("Début de l'entraînement: {} épisodes", Config.NUM_EPISODES);

        for (int episode = 1; episode <= Config.NUM_EPISODES; episode++) {
            State state = environment.reset();

            for (int step = 0; step < Config.STEPS_PER_EPISODE; step++) {
                INDArray stateArray = state.flatten();
                int action = agent.selectAction(stateArray);

                MNISTEnvironment.StepResult result = environment.step(action);

                replayBuffer.store(state, action, result.reward(),
                        result.nextState(), result.done());

                metrics.recordStep(result.reward(), result.correct());

                if (replayBuffer.size() >= Config.BATCH_SIZE) {
                    trainBatch();
                }

                state = result.nextState();
            }

            if (episode % Config.TARGET_UPDATE_FREQ == 0) {
                agent.updateTargetNetwork();
                log.info("Target network mis à jour à l'épisode {}", episode);
            }

            agent.decayEpsilon();
            metrics.recordEpisode(agent.getEpsilon());

            if (episode % 10 == 0) {
                metrics.printProgress(episode);
            }
        }

        log.info("Entraînement terminé!");
    }

    private void trainBatch() {
        List<ExperienceReplay.Experience> batch =
                replayBuffer.sample(Config.BATCH_SIZE);

        INDArray states = Nd4j.create(Config.BATCH_SIZE, Config.INPUT_SIZE);
        int[] actions = new int[Config.BATCH_SIZE];
        double[] rewards = new double[Config.BATCH_SIZE];
        INDArray nextStates = Nd4j.create(Config.BATCH_SIZE, Config.INPUT_SIZE);
        boolean[] dones = new boolean[Config.BATCH_SIZE];

        for (int i = 0; i < Config.BATCH_SIZE; i++) {
            var exp = batch.get(i);
            states.putRow(i, exp.state());
            actions[i] = exp.action();
            rewards[i] = exp.reward();
            nextStates.putRow(i, exp.nextState());
            dones[i] = exp.done();
        }

        agent.train(states, actions, rewards, nextStates, dones);
    }

    public DQNAgent getAgent() { return agent; }
    public TrainingMetrics getMetrics() { return metrics; }
}