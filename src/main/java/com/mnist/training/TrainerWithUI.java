package com.mnist.training;

import com.mnist.agent.DQNAgent;
import com.mnist.agent.ExperienceReplay;
import com.mnist.app.Config;
import com.mnist.environment.MNISTEnvironment;
import com.mnist.environment.State;
import com.mnist.ui.MNISTViewer;
import javafx.application.Application;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

/**
 * Trainer avec interface graphique JavaFX
 */
public class TrainerWithUI {
    private static final Logger log = LoggerFactory.getLogger(TrainerWithUI.class);

    private final MNISTEnvironment environment;
    private final DQNAgent agent;
    private final ExperienceReplay replayBuffer;
    private final TrainingMetrics metrics;
    private MNISTViewer viewer;

    public TrainerWithUI(DataSetIterator trainData) {
        this.environment = new MNISTEnvironment(trainData);
        this.agent = new DQNAgent();
        this.replayBuffer = new ExperienceReplay(Config.MEMORY_SIZE);
        this.metrics = new TrainingMetrics();
    }

    /**
     * Lance l'entraînement avec interface graphique
     */
    public void trainWithUI() {
        // Lancer l'UI dans un thread séparé
        Thread uiThread = new Thread(() -> {
            Application.launch(MNISTViewer.class);
        });
        uiThread.setDaemon(false);
        uiThread.start();

        // Attendre que l'UI soit prête
        while (MNISTViewer.getInstance() == null) {
            try {
                Thread.sleep(100);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }

        viewer = MNISTViewer.getInstance();
        log.info("🎨 Interface graphique lancée!");

        // Attendre un peu pour que la fenêtre s'affiche
        try {
            Thread.sleep(500);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }

        // Démarrer l'entraînement avec UI
        runTraining(true);
    }

    /**
     * Entraînement sans UI (version rapide)
     */
    public void train() {
        runTraining(false);
    }

    /**
     * Boucle d'entraînement principale
     * @param withUI si true, met à jour l'interface graphique
     */
    private void runTraining(boolean withUI) {
        log.info("🚀 Début de l'entraînement: {} épisodes", Config.NUM_EPISODES);

        for (int episode = 1; episode <= Config.NUM_EPISODES; episode++) {
            State state = environment.reset();

            // Mettre à jour l'épisode dans l'UI
            if (withUI && viewer != null) {
                viewer.updateEpisode(episode, Config.NUM_EPISODES);
            }

            for (int step = 0; step < Config.STEPS_PER_EPISODE; step++) {
                // Vérifier si en pause (seulement avec UI)
                if (withUI && viewer != null) {
                    viewer.waitIfPaused();
                }

                INDArray stateArray = state.flatten();
                int action = agent.selectAction(stateArray);

                MNISTEnvironment.StepResult result = environment.step(action);

                // Mettre à jour l'UI avec l'état actuel
                if (withUI && viewer != null) {
                    viewer.updateState(state, action, result.reward(), result.correct());
                }

                replayBuffer.store(state, action, result.reward(),
                        result.nextState(), result.done());

                metrics.recordStep(result.reward(), result.correct());

                if (replayBuffer.size() >= Config.BATCH_SIZE) {
                    trainBatch();
                }

                state = result.nextState();

                // Petit délai pour rendre l'UI visible (seulement avec UI)
                if (withUI) {
                    try {
                        Thread.sleep(50); // 50ms entre chaque step
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
            }

            if (episode % Config.TARGET_UPDATE_FREQ == 0) {
                agent.updateTargetNetwork();
                log.info("🎯 Target network mis à jour à l'épisode {}", episode);
            }

            agent.decayEpsilon();

            // Mettre à jour epsilon dans l'UI
            if (withUI && viewer != null) {
                viewer.updateEpsilon(agent.getEpsilon());
            }

            metrics.recordEpisode(agent.getEpsilon());

            if (episode % 10 == 0) {
                metrics.printProgress(episode);
            }
        }

        log.info("✅ Entraînement terminé!");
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

    public DQNAgent getAgent() {
        return agent;
    }

    public TrainingMetrics getMetrics() {
        return metrics;
    }

    public MNISTEnvironment getEnvironment() {
        return environment;
    }
}