package com.mnist.app;

import com.mnist.training.TrainerWithUI;
import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;

/**
 * Point d'entrée principal de l'application MNIST RL
 */
public class MainApp {
    private static final Logger log = LoggerFactory.getLogger(MainApp.class);

    public static void main(String[] args) {
        try {
            printBanner();
            printConfiguration();

            // Charger les données MNIST
            log.info("📦 Chargement du dataset MNIST...");
            DataSetIterator trainData = new MnistDataSetIterator(
                    Config.BATCH_SIZE,
                    true,  // train set
                    12345  // seed
            );
            log.info("✅ Dataset chargé: 60000 images d'entraînement");
            log.info("");

            // Créer le trainer avec UI
            TrainerWithUI trainer = new TrainerWithUI(trainData);

            // Demander à l'utilisateur s'il veut l'UI
            boolean useUI = shouldUseUI(args);

            if (useUI) {
                log.info("🎨 Lancement avec interface graphique...");
                log.info("💡 Utilisez le bouton Pause pour contrôler l'entraînement");
                log.info("💡 L'interface se mettra à jour en temps réel");
                log.info("");
                trainer.trainWithUI();
            } else {
                log.info("⚡ Lancement sans interface (mode rapide)...");
                log.info("");
                trainer.train();
            }

            log.info("");
            printFinalStats(trainer);
            log.info("");
            log.info("====================================");
            log.info("✅ Programme terminé avec succès!");
            log.info("====================================");

        } catch (IOException e) {
            log.error("❌ Erreur lors du chargement des données MNIST", e);
            log.error("💡 Assurez-vous d'avoir une connexion Internet pour télécharger MNIST");
            System.exit(1);
        } catch (Exception e) {
            log.error("❌ Erreur inattendue", e);
            e.printStackTrace();
            System.exit(1);
        }
    }

    private static void printBanner() {
        log.info("╔════════════════════════════════════════╗");
        log.info("║  🎯 MNIST RL Agent avec Interface UI  ║");
        log.info("║                                        ║");
        log.info("║  Deep Q-Network pour classification   ║");
        log.info("║  de chiffres manuscrits                ║");
        log.info("╚════════════════════════════════════════╝");
        log.info("");
    }

    private static void printConfiguration() {
        log.info("📋 Configuration de l'entraînement:");
        log.info("┌────────────────────────────────────────┐");
        log.info("│ Épisodes             : {:>15} │", Config.NUM_EPISODES);
        log.info("│ Steps par épisode    : {:>15} │", Config.STEPS_PER_EPISODE);
        log.info("│ Batch size           : {:>15} │", Config.BATCH_SIZE);
        log.info("│ Learning rate        : {:>15} │", Config.LEARNING_RATE);
        log.info("│ Gamma (discount)     : {:>15} │", Config.GAMMA);
        log.info("│ Epsilon (start→min)  : {} → {} │",
                String.format("%.2f", Config.EPSILON_START),
                String.format("%.2f", Config.EPSILON_MIN));
        log.info("│ Epsilon decay        : {:>15} │", Config.EPSILON_DECAY);
        log.info("│ Memory size          : {:>15} │", Config.MEMORY_SIZE);
        log.info("│ Target update freq   : {:>15} │", Config.TARGET_UPDATE_FREQ);
        log.info("└────────────────────────────────────────┘");
        log.info("");

        log.info("🎁 Système de récompenses:");
        log.info("  ✅ Prédiction correcte   : +{}", Config.CORRECT_REWARD);
        log.info("  ❌ Prédiction incorrecte : {}", Config.INCORRECT_REWARD);
        log.info("");
    }

    private static void printFinalStats(TrainerWithUI trainer) {
        log.info("📊 Statistiques finales:");
        log.info("┌────────────────────────────────────────┐");

        var metrics = trainer.getMetrics();
        var agent = trainer.getAgent();

        // Calculer les stats
        double finalAccuracy = metrics.getAccuracy();
        double finalReward = metrics.getAverageReward();
        double finalEpsilon = agent.getEpsilon();

        log.info("│ Accuracy finale      : {:>14.2f}% │", finalAccuracy * 100);
        log.info("│ Reward moyen         : {:>15.3f} │", finalReward);
        log.info("│ Epsilon final        : {:>15.3f} │", finalEpsilon);
        log.info("└────────────────────────────────────────┘");
    }

    /**
     * Détermine si on doit utiliser l'UI
     */
    private static boolean shouldUseUI(String[] args) {
        // Vérifier les arguments de ligne de commande
        for (String arg : args) {
            if ("--no-ui".equalsIgnoreCase(arg) || "--headless".equalsIgnoreCase(arg)) {
                return false;
            }
            if ("--ui".equalsIgnoreCase(arg)) {
                return true;
            }
            if ("--help".equalsIgnoreCase(arg) || "-h".equalsIgnoreCase(arg)) {
                printHelp();
                System.exit(0);
            }
        }

        // Par défaut, avec UI
        return true;
    }

    private static void printHelp() {
        System.out.println("╔════════════════════════════════════════════════════════╗");
        System.out.println("║          MNIST RL Agent - Guide d'utilisation         ║");
        System.out.println("╚════════════════════════════════════════════════════════╝");
        System.out.println();
        System.out.println("Usage: java -jar mnist-rl-agent.jar [options]");
        System.out.println();
        System.out.println("Options:");
        System.out.println("  --ui          Lance avec l'interface graphique (défaut)");
        System.out.println("  --no-ui       Lance sans interface (mode console)");
        System.out.println("  --headless    Alias pour --no-ui");
        System.out.println("  --help, -h    Affiche cette aide");
        System.out.println();
        System.out.println("Exemples:");
        System.out.println("  java -jar mnist-rl-agent.jar");
        System.out.println("  java -jar mnist-rl-agent.jar --ui");
        System.out.println("  java -jar mnist-rl-agent.jar --no-ui");
        System.out.println();
        System.out.println("Avec Maven:");
        System.out.println("  mvn clean package");
        System.out.println("  mvn exec:java");
        System.out.println("  mvn exec:java -Dexec.args=\"--no-ui\"");
        System.out.println();
    }
}