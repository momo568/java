package com.mnist.training;

import java.util.ArrayList;
import java.util.List;

public class TrainingMetrics {
    private final List<Double> rewardHistory = new ArrayList<>();
    private final List<Double> accuracyHistory = new ArrayList<>();
    private final List<Double> lossHistory = new ArrayList<>();
    private final List<Double> epsilonHistory = new ArrayList<>();

    private double episodeReward = 0;
    private int correct = 0;
    private int total = 0;

    public void recordStep(double reward, boolean isCorrect) {
        episodeReward += reward;
        total++;
        if (isCorrect) correct++;
    }

    public void recordEpisode(double epsilon) {
        rewardHistory.add(episodeReward);
        accuracyHistory.add(total > 0 ? (double) correct / total : 0.0);
        epsilonHistory.add(epsilon);

        episodeReward = 0;
        correct = 0;
        total = 0;
    }

    public void printProgress(int episode) {
        if (rewardHistory.isEmpty()) return;

        double avgReward = rewardHistory.stream()
                .skip(Math.max(0, rewardHistory.size() - 10))
                .mapToDouble(Double::doubleValue)
                .average().orElse(0.0);

        System.out.printf("Épisode %d | Récompense: %.2f (moy: %.2f) | " +
                        "Précision: %.1f%% | Epsilon: %.4f%n",
                episode,
                rewardHistory.get(rewardHistory.size() - 1),
                avgReward,
                accuracyHistory.get(accuracyHistory.size() - 1) * 100,
                epsilonHistory.get(epsilonHistory.size() - 1));
    }

    // ============ MÉTHODES AJOUTÉES POUR MainApp ============

    /**
     * Retourne l'accuracy finale (dernière valeur)
     * @return accuracy entre 0.0 et 1.0
     */
    public double getAccuracy() {
        if (accuracyHistory.isEmpty()) {
            return 0.0;
        }
        return accuracyHistory.get(accuracyHistory.size() - 1);
    }

    /**
     * Retourne le reward moyen sur tous les épisodes
     * @return reward moyen
     */
    public double getAverageReward() {
        if (rewardHistory.isEmpty()) {
            return 0.0;
        }
        return rewardHistory.stream()
                .mapToDouble(Double::doubleValue)
                .average()
                .orElse(0.0);
    }

    /**
     * Retourne le reward moyen des N derniers épisodes
     * @param lastN nombre d'épisodes à considérer
     * @return reward moyen
     */
    public double getAverageReward(int lastN) {
        if (rewardHistory.isEmpty()) {
            return 0.0;
        }
        return rewardHistory.stream()
                .skip(Math.max(0, rewardHistory.size() - lastN))
                .mapToDouble(Double::doubleValue)
                .average()
                .orElse(0.0);
    }

    /**
     * Retourne l'accuracy moyenne sur tous les épisodes
     * @return accuracy moyenne entre 0.0 et 1.0
     */
    public double getAverageAccuracy() {
        if (accuracyHistory.isEmpty()) {
            return 0.0;
        }
        return accuracyHistory.stream()
                .mapToDouble(Double::doubleValue)
                .average()
                .orElse(0.0);
    }

    /**
     * Retourne le nombre total d'épisodes enregistrés
     */
    public int getTotalEpisodes() {
        return rewardHistory.size();
    }

    /**
     * Retourne le dernier epsilon enregistré
     */
    public double getLastEpsilon() {
        if (epsilonHistory.isEmpty()) {
            return 1.0;
        }
        return epsilonHistory.get(epsilonHistory.size() - 1);
    }

    // Getters existants
    public List<Double> getRewardHistory() {
        return new ArrayList<>(rewardHistory);
    }

    public List<Double> getAccuracyHistory() {
        return new ArrayList<>(accuracyHistory);
    }

    public List<Double> getEpsilonHistory() {
        return new ArrayList<>(epsilonHistory);
    }

    public List<Double> getLossHistory() {
        return new ArrayList<>(lossHistory);
    }
}