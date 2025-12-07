package com.mnist.ui;

import com.mnist.analysis.ShapeAnalyzer;
import com.mnist.environment.MNISTEnvironment;
import com.mnist.environment.State;
import com.mnist.training.Trainer;
import javafx.animation.AnimationTimer;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.VBox;
import javafx.scene.paint.Color;
import javafx.scene.text.Font;
import javafx.scene.text.FontWeight;
import javafx.stage.Stage;
import org.nd4j.linalg.api.ndarray.INDArray;

/**
 * Interface JavaFX pour visualiser l'entraînement du modèle MNIST RL en temps réel
 */
public class MNISTViewer extends Application {

    // Singleton pour accès global
    private static MNISTViewer instance;

    // Composants UI
    private Canvas canvas;
    private Label labelVerdict;
    private Label labelMetrics;
    private Label labelEpisode;
    private Label labelReward;
    private Label labelShapeAnalysis;
    private Label labelScore;  // Score en haut à droite
    private ProgressBar progressBar;
    private Button btnPauseResume;

    // État
    private volatile boolean isPaused = false;
    private volatile State currentState;
    private volatile int predictedLabel = -1;
    private volatile boolean isCorrect = false;

    // Métriques
    private volatile int totalEpisodes = 0;
    private volatile int maxEpisodes = 1000;
    private volatile int correctPredictions = 0;
    private volatile double currentReward = 0.0;
    private volatile double averageReward = 0.0;
    private volatile double epsilon = 1.0;
    private volatile int totalScore = 0;  // Score cumulatif

    // Constantes visuelles
    private static final int PIXEL_SIZE = 20;
    private static final int CANVAS_SIZE = 28 * PIXEL_SIZE;

    public MNISTViewer() {
        instance = this;
    }

    public static MNISTViewer getInstance() {
        return instance;
    }

    @Override
    public void start(Stage stage) {
        initUI(stage);
        startAnimation();
    }

    private void initUI(Stage stage) {
        BorderPane root = new BorderPane();
        root.setPadding(new Insets(20));
        root.setStyle("-fx-background-color: linear-gradient(to bottom, #1a1a2e, #16213e);");

        // Label Score en haut à droite
        labelScore = new Label("Score: 0");
        labelScore.setFont(Font.font("Arial", FontWeight.BOLD, 20));
        labelScore.setStyle(
                "-fx-background-color: rgba(255, 215, 0, 0.2);" +
                        "-fx-text-fill: #ffd700;" +
                        "-fx-padding: 10 20;" +
                        "-fx-background-radius: 20;" +
                        "-fx-border-color: #ffd700;" +
                        "-fx-border-width: 2;" +
                        "-fx-border-radius: 20;" +
                        "-fx-effect: dropshadow(gaussian, rgba(255,215,0,0.5), 10, 0, 0, 0);"
        );

        // Container pour le score (aligné à droite)
        HBox scoreBox = new HBox();
        scoreBox.setAlignment(Pos.TOP_RIGHT);
        scoreBox.getChildren().add(labelScore);
        scoreBox.setPadding(new Insets(0, 0, 10, 0));

        // Canvas central pour afficher l'image MNIST
        canvas = new Canvas(CANVAS_SIZE, CANVAS_SIZE);
        canvas.setStyle("-fx-effect: dropshadow(gaussian, rgba(0,0,0,0.8), 20, 0, 0, 5);");

        // Label verdict (prédiction vs réalité)
        labelVerdict = new Label("🎯 En attente de l'image...");
        labelVerdict.setFont(Font.font("Arial", FontWeight.BOLD, 24));
        labelVerdict.setStyle(
                "-fx-background-color: linear-gradient(to right, #667eea, #764ba2);" +
                        "-fx-text-fill: white;" +
                        "-fx-padding: 15;" +
                        "-fx-background-radius: 15;" +
                        "-fx-effect: dropshadow(gaussian, rgba(0,0,0,0.5), 10, 0, 0, 3);"
        );
        labelVerdict.setMaxWidth(Double.MAX_VALUE);
        labelVerdict.setAlignment(Pos.CENTER);

        // Labels pour métriques
        labelEpisode = createMetricLabel("Épisodes: 0/0");
        labelReward = createMetricLabel("Reward moyen: 0.00 | ε: 1.00");
        labelMetrics = createMetricLabel("Accuracy: 0.0%");

        // Label pour l'analyse de forme
        labelShapeAnalysis = new Label("📐 Analyse de forme: En attente...");
        labelShapeAnalysis.setFont(Font.font("Consolas", FontWeight.NORMAL, 14));
        labelShapeAnalysis.setWrapText(true);
        labelShapeAnalysis.setStyle(
                "-fx-background-color: rgba(100, 180, 255, 0.2);" +
                        "-fx-text-fill: #ecf0f1;" +
                        "-fx-padding: 15;" +
                        "-fx-background-radius: 8;" +
                        "-fx-border-color: #64b4ff;" +
                        "-fx-border-width: 2;" +
                        "-fx-border-radius: 8;"
        );
        labelShapeAnalysis.setMaxWidth(Double.MAX_VALUE);
        labelShapeAnalysis.setAlignment(Pos.CENTER_LEFT);

        // Barre de progression
        progressBar = new ProgressBar(0);
        progressBar.setMaxWidth(Double.MAX_VALUE);
        progressBar.setStyle(
                "-fx-accent: #667eea;" +
                        "-fx-control-inner-background: #2a2a3e;"
        );

        // Bouton pause/resume
        btnPauseResume = new Button("⏸ Pause");
        btnPauseResume.setFont(Font.font(14));
        btnPauseResume.setStyle(
                "-fx-background-color: #f39c12;" +
                        "-fx-text-fill: white;" +
                        "-fx-padding: 10 20;" +
                        "-fx-background-radius: 10;" +
                        "-fx-cursor: hand;"
        );
        btnPauseResume.setOnAction(e -> togglePause());

        // Layout central
        VBox centerBox = new VBox(20);
        centerBox.setAlignment(Pos.CENTER);
        centerBox.getChildren().addAll(scoreBox, canvas, labelVerdict);

        // Layout bottom
        VBox metricsBox = new VBox(10);
        metricsBox.getChildren().addAll(
                labelEpisode,
                progressBar,
                labelReward,
                labelMetrics,
                labelShapeAnalysis,
                btnPauseResume
        );
        metricsBox.setAlignment(Pos.CENTER);
        metricsBox.setPadding(new Insets(20, 0, 0, 0));

        root.setCenter(centerBox);
        root.setBottom(metricsBox);

        Scene scene = new Scene(root, 650, 950);
        stage.setTitle("🎯 MNIST RL Agent - Live Training");
        stage.setScene(scene);
        stage.setResizable(false);
        stage.setOnCloseRequest(e -> {
            System.exit(0);
        });
        stage.show();
    }

    private Label createMetricLabel(String text) {
        Label label = new Label(text);
        label.setFont(Font.font("Consolas", FontWeight.NORMAL, 16));
        label.setStyle(
                "-fx-background-color: rgba(255, 255, 255, 0.1);" +
                        "-fx-text-fill: #ecf0f1;" +
                        "-fx-padding: 10;" +
                        "-fx-background-radius: 8;"
        );
        label.setMaxWidth(Double.MAX_VALUE);
        label.setAlignment(Pos.CENTER);
        return label;
    }

    private void startAnimation() {
        AnimationTimer timer = new AnimationTimer() {
            private long lastUpdate = 0;

            @Override
            public void handle(long now) {
                // Mise à jour à 30 FPS
                if (now - lastUpdate >= 33_000_000) {
                    updateDisplay();
                    lastUpdate = now;
                }
            }
        };
        timer.start();
    }

    private void updateDisplay() {
        if (currentState == null) {
            drawPlaceholder();
            return;
        }

        // Dessiner l'image MNIST actuelle
        drawMNISTImage(currentState.image());

        // Mettre à jour le verdict
        int trueLabel = currentState.label();
        String verdict = String.format(
                "Vrai: %d | Prédiction: %d | %s",
                trueLabel,
                predictedLabel,
                isCorrect ? "✅ Correct" : "❌ Erreur"
        );

        Color verdictColor = isCorrect ?
                Color.rgb(39, 174, 96) : Color.rgb(231, 76, 60);

        labelVerdict.setText(verdict);
        labelVerdict.setStyle(
                String.format(
                        "-fx-background-color: linear-gradient(to right, %s, %s);" +
                                "-fx-text-fill: white;" +
                                "-fx-padding: 15;" +
                                "-fx-background-radius: 15;" +
                                "-fx-effect: dropshadow(gaussian, rgba(0,0,0,0.5), 10, 0, 0, 3);",
                        toHexString(verdictColor.darker()),
                        toHexString(verdictColor)
                )
        );

        // Mettre à jour les métriques
        double accuracy = totalEpisodes > 0 ?
                (100.0 * correctPredictions / totalEpisodes) : 0.0;

        labelEpisode.setText(String.format("Épisodes: %d/%d", totalEpisodes, maxEpisodes));
        labelReward.setText(String.format("Reward: %.2f (moy: %.2f) | ε: %.3f",
                currentReward, averageReward, epsilon));
        labelMetrics.setText(String.format("Accuracy: %.1f%% (%d/%d)",
                accuracy, correctPredictions, totalEpisodes));

        progressBar.setProgress((double) totalEpisodes / maxEpisodes);

        // Mettre à jour le score
        updateScoreLabel();

        // Analyser et afficher les caractéristiques de forme
        if (currentState != null) {
            try {
                ShapeAnalyzer.ShapeFeatures shape = ShapeAnalyzer.analyzeShape(
                        currentState.image(),
                        predictedLabel,
                        1.0
                );

                String shapeText = String.format(
                        "📐 Analyse du chiffre %d:\n" +
                                "   • Forme: %s\n" +
                                "   • Caractéristique: %s\n" +
                                "   • %s",
                        shape.digit,
                        shape.features.get("forme"),
                        shape.features.get("caractéristique"),
                        shape.features.get("trous")
                );

                labelShapeAnalysis.setText(shapeText);
            } catch (Exception e) {
                // Si l'analyse échoue, afficher un message générique
                labelShapeAnalysis.setText("📐 Analyse de forme: En cours...");
            }
        }
    }

    private void updateScoreLabel() {
        String scoreText = String.format("Score: %d", totalScore);
        labelScore.setText(scoreText);

        // Couleur selon le score
        String color;
        String bgColor;
        if (totalScore > 50) {
            color = "#00ff00";
            bgColor = "rgba(0, 255, 0, 0.2)";
        } else if (totalScore > 0) {
            color = "#ffd700";
            bgColor = "rgba(255, 215, 0, 0.2)";
        } else if (totalScore < -50) {
            color = "#ff0000";
            bgColor = "rgba(255, 0, 0, 0.2)";
        } else {
            color = "#ff8800";
            bgColor = "rgba(255, 136, 0, 0.2)";
        }

        labelScore.setStyle(
                String.format(
                        "-fx-background-color: %s;" +
                                "-fx-text-fill: %s;" +
                                "-fx-padding: 10 20;" +
                                "-fx-background-radius: 20;" +
                                "-fx-border-color: %s;" +
                                "-fx-border-width: 2;" +
                                "-fx-border-radius: 20;" +
                                "-fx-effect: dropshadow(gaussian, rgba(255,215,0,0.5), 10, 0, 0, 0);",
                        bgColor, color, color
                )
        );
    }

    private void drawMNISTImage(INDArray imageData) {
        GraphicsContext gc = canvas.getGraphicsContext2D();

        // Fond noir
        gc.setFill(Color.BLACK);
        gc.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

        // Gérer différentes formes possibles
        long[] shape = imageData.shape();
        INDArray image2D;

        if (shape.length == 3) {
            image2D = imageData.reshape(28, 28);
        } else if (shape.length == 2) {
            if (shape[0] == 1 && shape[1] == 784) {
                image2D = imageData.reshape(28, 28);
            } else if (shape[0] == 784 && shape[1] == 1) {
                image2D = imageData.reshape(28, 28);
            } else {
                image2D = imageData;
            }
        } else if (shape.length == 1) {
            image2D = imageData.reshape(28, 28);
        } else {
            gc.setFill(Color.RED);
            gc.fillText("Shape non supportée: " + java.util.Arrays.toString(shape), 10, CANVAS_SIZE/2);
            return;
        }

        // Dessiner les pixels
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                double pixelValue = image2D.getDouble(y, x);

                if (pixelValue > 1.0) {
                    pixelValue = pixelValue / 255.0;
                }
                pixelValue = Math.max(0, Math.min(1, pixelValue));

                Color color = Color.gray(pixelValue);
                gc.setFill(color);
                gc.fillRect(x * PIXEL_SIZE, y * PIXEL_SIZE, PIXEL_SIZE, PIXEL_SIZE);
            }
        }

        // Grille légère
        gc.setStroke(Color.rgb(50, 50, 50, 0.3));
        gc.setLineWidth(0.5);
        for (int i = 0; i <= 28; i++) {
            gc.strokeLine(i * PIXEL_SIZE, 0, i * PIXEL_SIZE, CANVAS_SIZE);
            gc.strokeLine(0, i * PIXEL_SIZE, CANVAS_SIZE, i * PIXEL_SIZE);
        }
    }

    private void drawPlaceholder() {
        GraphicsContext gc = canvas.getGraphicsContext2D();
        gc.setFill(Color.rgb(30, 30, 40));
        gc.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

        gc.setFill(Color.WHITE);
        gc.setFont(Font.font("Arial", FontWeight.BOLD, 24));
        gc.fillText("En attente...", CANVAS_SIZE / 2 - 80, CANVAS_SIZE / 2);
    }

    private void togglePause() {
        isPaused = !isPaused;
        btnPauseResume.setText(isPaused ? "▶ Resume" : "⏸ Pause");
        btnPauseResume.setStyle(
                String.format(
                        "-fx-background-color: %s;" +
                                "-fx-text-fill: white;" +
                                "-fx-padding: 10 20;" +
                                "-fx-background-radius: 10;" +
                                "-fx-cursor: hand;",
                        isPaused ? "#27ae60" : "#f39c12"
                )
        );
    }

    private String toHexString(Color color) {
        return String.format("#%02X%02X%02X",
                (int) (color.getRed() * 255),
                (int) (color.getGreen() * 255),
                (int) (color.getBlue() * 255)
        );
    }

    // ============ MÉTHODES PUBLIQUES POUR INTÉGRATION AVEC TRAINER ============

    public void updateState(State state, int prediction, double reward, boolean correct) {
        Platform.runLater(() -> {
            this.currentState = state;
            this.predictedLabel = prediction;
            this.isCorrect = correct;
            this.currentReward = reward;
            this.totalEpisodes++;

            if (correct) {
                correctPredictions++;
                totalScore += 1;  // +1 si correct
            } else {
                totalScore -= 1;  // -1 si incorrect
            }

            // Calcul reward moyen glissant
            averageReward = (averageReward * 0.95) + (reward * 0.05);
        });
    }

    public void updateEpisode(int episode, int maxEpisodes) {
        Platform.runLater(() -> {
            this.totalEpisodes = episode;
            this.maxEpisodes = maxEpisodes;
        });
    }

    public void updateEpsilon(double epsilon) {
        Platform.runLater(() -> {
            this.epsilon = epsilon;
        });
    }

    public boolean isPaused() {
        return isPaused;
    }

    public void waitIfPaused() {
        while (isPaused) {
            try {
                Thread.sleep(100);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
        }
    }

    public static void main(String[] args) {
        launch(args);
    }
}